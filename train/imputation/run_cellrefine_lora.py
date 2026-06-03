import os
from datasets import load_from_disk
import torch.nn as nn, torch.nn.functional as F
import torch, json
from transformers import BertTokenizer, BertModel, BertConfig
from utils import SCRLForMaskedImputation, SCRLEvolve
from tokenizer import DataCollatorForCRL, DataCollatorForCRL_Markers
from tqdm import tqdm
from torch.utils.data import DataLoader, Dataset
import argparse
import subprocess
from sklearn.metrics import accuracy_score, f1_score
from collections import Counter
import datetime
import numpy as np
from sklearn.model_selection import train_test_split
from collections import defaultdict
from peft import LoraConfig, get_peft_model, TaskType
from peft import PeftModel
from safetensors.torch import load_file

from transformers import (
    TrainingArguments,
    Trainer,
    TrainerCallback,
    BertConfig,
    BertModel,
    EarlyStoppingCallback
)

import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--organ", type=str, required=True, help="Organ")
parser.add_argument("--data_path", type=str, required=True, help="Path to cell dataset")
parser.add_argument("--marker_path", type=str, required=True, help="Path to marker dataset")
parser.add_argument("--base_ckpt", type=str, required=True, help="Path to base checkpoint")
parser.add_argument("--ckpt_cells", type=str, required=True, help="Path to cell checkpoint")
parser.add_argument("--ckpt_markers", type=str, required=True, help="Path to marker checkpoint")
parser.add_argument("--output_path", type=str, required=True, help="Path to outputs")
parser.add_argument("--epochs", type=int, default=5)
parser.add_argument("--train_batchsize", type=int, default=12)
parser.add_argument("--test_batchsize", type=int, default=64)
parser.add_argument("--test_size", type=float, default=0.2)
parser.add_argument("--n_shot", type=int, default=100)
parser.add_argument("--trim_percentage", type=float, default=0.0)
parser.add_argument("--seed", type=int, default=2024)
parser.add_argument("--device", type=str, default="cuda", help="cuda or cpu")
parser.add_argument("--clear_cache", action="store_true", help="Clear HuggingFace cache before loading models")
parser.add_argument("--local_rank", type=int, default=0)

args = parser.parse_args()

print(f"Running Imputation Pipeline for {args.organ}")
# ----------------------------
# Output folder
# ----------------------------
datestamp = datetime.datetime.now().strftime("%y%m%d")


lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.FEATURE_EXTRACTION,
    target_modules=["query", "value"],
)



if os.path.isfile(os.path.join(args.output_path, "pytorch_model.bin")):
    raise Exception(f"Model already exists at {args.output_path}")

os.makedirs(args.output_path, exist_ok=True)

if args.clear_cache:
    print("Clearing HuggingFace cache...")
    subprocess.call("rm -rf ~/.cache/huggingface/transformers/", shell=True)

os.environ["TRANSFORMERS_CACHE"] = f"/tmp/transformers_cache_{os.getpid()}"
device = torch.device(args.device if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ----------------------------
# Load datasets
# ----------------------------
dataset = load_from_disk(args.data_path)
dataset_markers = load_from_disk(args.marker_path)

# ----------------------------
# Pre-filter datasets
# ----------------------------
def if_nondegenerating(ex): return ex["cell_type"] != "degenerating"
def if_noncancer(ex): return ex["cell_type"] != "cancer"
def if_noneosinophil(ex): return ex["cell_type"] != "eosinophil"
def if_nontype1(ex): return ex["cell_type"] != "Type 1"
def if_nontype2(ex): return ex["cell_type"] != "Type 2"

def if_not_rare_celltype(example):
    return example["cell_type"] in cells_to_keep


dataset = dataset.filter(if_noncancer, num_proc=1)
dataset = dataset.filter(if_nondegenerating, num_proc=1)
dataset = dataset.filter(if_noneosinophil, num_proc=1)
dataset = dataset.filter(if_nontype1, num_proc=1)
dataset = dataset.filter(if_nontype2, num_proc=1)

# define the whitelist of cell types to keep
if args.organ == 'colon':
    allowed_types = {
        'B', 'CD4+', 'CD8+', 'Endothelial',
        'Fibroblast', 'Macrophage', 'NK',
        'Neutrophil', 'Plasma'
    }

    dataset = dataset.filter(keep_selected, num_proc=1) 


# filter cell types
celltype_counter = Counter(dataset["cell_type"])
print("\n--- Cell Type Distribution Before Filtering ---")
print(celltype_counter)
total_cells = sum(celltype_counter.values())
cells_to_keep = [k for k, v in celltype_counter.items() if v > (0.00005 * total_cells)]
dataset = dataset.filter(lambda ex: ex["cell_type"] in cells_to_keep, num_proc=1)

# unify label column name
for label_name in ["celltype", "cell_type", "str_labels", "labels", "label"]:
    if label_name in dataset.column_names:
        dataset = dataset.rename_column(label_name, "celltype")
        break
dataset = dataset.filter(lambda ex: ex["celltype"] != "Other")

for label_name in ["celltype", "cell_type", "str_labels", "labels", "label"]:
    if label_name in dataset_markers.column_names:
        dataset_markers = dataset_markers.rename_column(label_name, "celltype")
        break
dataset_markers = dataset_markers.filter(lambda ex: ex["celltype"] != "Other")

rename_dict = {
    "T cell": "CD8+",
    "B cell": "B",
}


def rename_celltypes(example):
    if example["celltype"] in rename_dict:
        example["celltype"] = rename_dict[example["celltype"]]
    return example


if args.organ == 'liver':
    
    hard_classes = {
    "Central venous liver sinusoidal endothelial cells": ["Periportal liver sinusoidal endothelial cells"],
    "Periportal liver sinusoidal endothelial cells": ["Central venous liver sinusoidal endothelial cells"],
    "Portal endothelial cells": ["Periportal liver sinusoidal endothelial cells"],
    "Hepatocytes": ["cholangiocytes"],
    "cholangiocytes": ["Hepatocytes"],
    "Stellate cells": ["Periportal liver sinusoidal endothelial cells"],
    "Non-inflammatory Macs": ["Inflammatory Macs"],
    "Inflammatory Macs": ["Non-inflammatory Macs"],
    "ab T": ["gd T", "NK cells"],
    "gd T": ["ab T", "NK cells"],
    "NK cells": ["ab T", "gd T"],
    "Mature B cells": ["Plasma cells"],
    "Plasma cells": ["Mature B cells"]
    }

if args.organ == 'liverst':
    
    hard_classes = {
    "cholangiocyte": ["hepatocyte"],
    "hepatocyte": ["cholangiocyte"],
    "hsc": ["lsec"],
    "lsec": ["hsc"]
    }

if args.organ == 'pbmc_pert':

    hard_classes = {
    "CD8 T cells": ["NK cells"],
    "NK cells": ["CD8 T cells"],
    "CD14+ Monocytes": ["FCGR3A+ Monocytes", "Dendritic cells"],
    "FCGR3A+ Monocytes": ["CD14+ Monocytes"],
    "Dendritic cells": ["CD14+ Monocytes"]
    }

if args.organ == 'blood':

    rename_dict = {
    "CD34+": "CD34+",  # no change
    "CD4+_CD45RA+_CD25-_Naive_T": "CD4+/CD45RA+/CD25- Naive T",
    "CD8+_Cytotoxic_T": "CD8+ Cytotoxic T",
    "CD8+_CD45RA+_Naive_Cytotoxic": "CD8+/CD45RA+ Naive Cytotoxic",
    "Dendritic": "Dendritic",  # no change
    "CD19+_B": "CD19+ B",
    "CD4+_CD25_T_Reg": "CD4+/CD25 T Reg",
    "CD4+_CD45RO+_Memory": "CD4+/CD45RO+ Memory",
    "CD4+_T_Helper2": "CD4+ T Helper2",
    "CD14+_Monocyte": "CD14+ Monocyte",
    "CD56+_NK": "CD56+ NK",
    }
    dataset_markers = dataset_markers.map(rename_celltypes)

    hard_classes = {
    "CD14+ Monocyte": ["Dendritic"],
    "CD4+ T Helper2": ["CD4+/CD25 T Reg", "CD4+/CD45RA+/CD25- Naive T", "CD4+/CD45RO+ Memory"],
    "CD4+/CD25 T Reg": ["CD4+ T Helper2", "CD4+/CD45RA+/CD25- Naive T", "CD4+/CD45RO+ Memory"],
    "CD4+/CD45RA+/CD25- Naive T": ["CD4+ T Helper2", "CD4+/CD25 T Reg", "CD4+/CD45RO+ Memory"],
    "CD4+/CD45RO+ Memory": ["CD4+ T Helper2", "CD4+/CD25 T Reg", "CD4+/CD45RA+/CD25- Naive T"],
    "CD8+ Cytotoxic T": ["CD8+/CD45RA+ Naive Cytotoxic"],
    "CD8+/CD45RA+ Naive Cytotoxic": ["CD8+ Cytotoxic T"],
    "Dendritic": ["CD14+ Monocyte"]
    }

if args.organ == 'pancreas':
    
    hard_classes = {
    "acinar": ["ductal"],
    "alpha": ["beta", "delta", "PP", "epsilon"],
    "beta": ["alpha", "delta", "PP"],
    "delta": ["alpha", "beta"],
    "PP": ["alpha", "beta"],
    "epsilon": ["alpha", "beta"],
    "ductal": ["acinar"],
    "PSC": ["endothelial"],
    "endothelial": ["PSC"],
    "macrophage": ["mast"],
    "mast": ["macrophage"]
    }

if args.organ == 'pbmc10k':

    hard_classes = {
    "CD8 T cells": ["NK cells"],
    "NK cells": ["CD8 T cells"],
    "CD14+ Monocytes": ["FCGR3A+ Monocytes", "Dendritic Cells"],
    "FCGR3A+ Monocytes": ["CD14+ Monocytes"],
    "Dendritic Cells": ["CD14+ Monocytes"]
    }


if args.organ == 'myeloid':
    rename_dict = {
    "Mono_CD14CD16": "Mono_CD14"
    }
    dataset_markers = dataset_markers.map(rename_celltypes)
    hard_classes = {}



# rename before computing unique sets
dataset = dataset.map(rename_celltypes)

#dataset_markers = dataset_markers.map(lambda ex: {"cell_id": int(ex["cell_id"])})
def remove_cell_id(example):
    example.pop("cell_id", None)
    return example

dataset_markers = dataset_markers.map(remove_cell_id)
dataset = dataset.map(remove_cell_id)

# get unique cell types from each dataset
celltypes_dataset = set(dataset.unique("celltype"))
print("Dataset celltypes:", celltypes_dataset)
celltypes_markers = set(dataset_markers.unique("celltype"))
print("Marker celltypes:", celltypes_markers)
# intersection
common_celltypes = celltypes_dataset & celltypes_markers
print("Common celltypes:", common_celltypes)

# filter both datasets to retain only common celltypes
#dataset = dataset.filter(lambda ex: ex["celltype"] in common_celltypes)
#dataset_markers = dataset_markers.filter(lambda ex: ex["celltype"] in common_celltypes)

PAD_TOKEN_ID = 0
TRIM_PCT = args.trim_percentage

def trim_sequence(example):
    ids = example["input_ids"]

    # Convert to list (if needed)
    ids = list(ids)

    # 1. Keep first token unchanged
    first_token = ids[0]

    # 2. Remove padding tokens
    non_pad = [tok for tok in ids[1:] if tok != PAD_TOKEN_ID]

    # 3. Compute 90% length
    keep_len = max(1, int(len(non_pad) * (1-TRIM_PCT)))

    # 4. Trim
    trimmed_non_pad = non_pad[:keep_len]

    # 5. Reconstruct sequence
    new_ids = [first_token] + trimmed_non_pad

    # 6. Re-pad to original length (optional)
    # Comment this block out if you want variable-length sequences
    while len(new_ids) < len(ids):
        new_ids.append(PAD_TOKEN_ID)

    # 7. If new_ids > original length due to weird edge cases, truncate
    new_ids = new_ids[:len(ids)]

    return {"input_ids": new_ids}

dataset_markers = dataset_markers.map(trim_sequence)

#max_allowed_id = 25520

#def drop_invalid_ids(example):
#    example["input_ids"] = [t for t in example["input_ids"] if t <= max_allowed_id]
#    return example

#dataset = dataset.map(drop_invalid_ids)

# ----------------------------
# Label mapping
# ----------------------------
marker_types = list(dataset_markers["celltype"])

type2num = {t: i for i, t in enumerate(marker_types)}
test_type2num = {t: i for i, t in enumerate(test_types)}
num_classes = len(type2num)
print("Label mapping (from marker dataset only):", type2num)

dataset = dataset.filter(lambda ex: ex["celltype"] in type2num, num_proc=1)


def classes_to_ids(example):
    example["labels"] = type2num[example["celltype"]]
    return example

def classes_to_ids_test(example):
    example["labels"] = test_type2num[example["celltype"]]
    return example


cols_to_remove = ["celltype", "organ_major"]
if "neighborhood" in dataset.column_names:
    cols_to_remove.append("neighborhood")

dataset = dataset.map(classes_to_ids, num_proc=1).remove_columns(cols_to_remove)

dataset_markers = dataset_markers.map(classes_to_ids, num_proc=1).remove_columns(["celltype", "organ_major"])
if hard_classes != {}:
    hard_classes_num = {
        type2num[key]: [type2num[sub] for sub in value]
        for key, value in hard_classes.items()
    }
else:
    hard_classes_num = {}


# ----------------------------
# Configs
# ----------------------------

cell_config = BertConfig.from_pretrained(
    args.base_ckpt,
    local_files_only=True,
)
cell_config.num_labels = num_classes
cell_config.output_hidden_states = True
marker_config = BertConfig.from_pretrained(
    args.ckpt_markers,
    local_files_only=True,
)
marker_config.output_hidden_states = True

# ----------------------------
# Load models
# ----------------------------

'''
cell_encoder = SCRLForMaskedImputation.from_pretrained(
    args.ckpt_cells,
    config=cell_config,
    ignore_mismatched_sizes=True
)

'''
bert = BertModel.from_pretrained(
    args.base_ckpt,
    config=cell_config,
    ignore_mismatched_sizes=True,
    torch_dtype=torch.float32,)


bert = PeftModel.from_pretrained(
    bert,
    args.ckpt_cells,  
    is_trainable=True,
)


cell_encoder = SCRLForMaskedImputation(
    config=cell_config,
).to(device)

cell_encoder.bert = bert

heads = torch.load(
    f"{args.ckpt_cells}cell_encoder_heads.pt",
    map_location="cpu",
)

cell_encoder.bert.embeddings.word_embeddings.load_state_dict(
    heads["embeddings"],
    strict=False,
)

cell_encoder.cls.load_state_dict(
    heads["classifier"],
    strict=False,
)

cell_encoder.to(device)



marker_encoder = BertModel.from_pretrained(
    args.ckpt_markers,
    ignore_mismatched_sizes=True
)

# ----------------------------
# Training
# ----------------------------
training_args = TrainingArguments(
    output_dir=args.output_path,
    evaluation_strategy="steps",
    eval_steps=50,
    save_strategy="steps",
    save_steps=50,
    load_best_model_at_end=False, 
    learning_rate=1e-5,
    deepspeed=os.path.join(os.path.dirname(__file__), "../../ds_config.json"),
    per_device_train_batch_size=args.train_batchsize,
    per_device_eval_batch_size=args.test_batchsize,
    num_train_epochs=args.epochs,
    weight_decay=0.01,
    logging_dir="./logs",
    logging_steps=50,
    report_to=["tensorboard"],
    metric_for_best_model="cos_sim",
    save_total_limit=2,
    bf16=True,
    bf16_full_eval=True
)


def compute_metrics(eval_pred):
    preds, labels = eval_pred

    pred_emb = torch.from_numpy(preds[1]).float()
    true_emb = torch.from_numpy(preds[2]).float()

    # ---------- COSINE SIM -----------
    pred_norm = F.normalize(pred_emb, dim=-1)
    true_norm = F.normalize(true_emb, dim=-1)
    cosine_sim = (pred_norm * true_norm).sum(-1).mean().item()

    # ---------- CORRELATION -----------
    # z-normalize per sample
    t = (true_emb - true_emb.mean(-1, keepdim=True)) / (true_emb.std(-1, keepdim=True) + 1e-8)
    p = (pred_emb - pred_emb.mean(-1, keepdim=True)) / (pred_emb.std(-1, keepdim=True) + 1e-8)

    correlation = (t * p).mean(-1).mean().item()

    return {
        "cos_sim": cosine_sim,
        "correlation": correlation
    }


def few_shot_split(dataset, label_col="labels", n_shot=None, seed=42):
    """
    Return train and test splits with n_shot samples per class for training.
    """
    if n_shot is None:
        return dataset.train_test_split(test_size=0.2, seed=seed).values()

    np.random.seed(seed)
    train_idx, test_idx = [], []

    labels = set(dataset[label_col])
    for label in labels:
        idxs = [i for i, y in enumerate(dataset[label_col]) if y == label]
        np.random.shuffle(idxs)
        train_idx.extend(idxs[:n_shot])
        test_idx.extend(idxs[n_shot:])

    return dataset.select(train_idx), dataset.select(test_idx)

# ----------------------------
# Train/test stratified split
# ----------------------------

# args.n_shot == 100 -> 80:20 split
# args.n_shot == 1000 -> imbalanced split based on test_size
# else -> few_shot

labels = np.array(dataset["labels"])
unique_labels = sorted(set(labels))

if args.n_shot == 100:
    
    train_idx, test_idx = [], []
    
    for lbl in unique_labels:
        idx = np.where(labels == lbl)[0]
    
        # Exact per-class train/test split
        tr_idx, te_idx = train_test_split(
            idx,
            test_size=args.test_size,
            random_state=args.seed,
            shuffle=True
        )
    
        train_idx.extend(tr_idx)
        test_idx.extend(te_idx)
    
    # Build HF datasets
    train_dataset_raw = dataset.select(train_idx).shuffle(args.seed)
    test_dataset_raw =  dataset.select(test_idx).shuffle(args.seed)
elif args.n_shot == 1000:
    rng = np.random.RandomState(args.seed)

    # randomly split classes into two halves
    shuffled_labels = rng.permutation(unique_labels)
    half = len(shuffled_labels) // 2

    high_test_classes = set(shuffled_labels[:half])
    low_test_classes = set(shuffled_labels[half:])

    train_idx, test_idx = [], []

    for lbl in unique_labels:
        idx = np.where(labels == lbl)[0]

        test_size = (
            args.test_size if lbl in high_test_classes else 0.2
        )

        tr_idx, te_idx = train_test_split(
            idx,
            test_size=test_size,
            random_state=args.seed,
            shuffle=True
        )

        train_idx.extend(tr_idx)
        test_idx.extend(te_idx)

    train_dataset_raw = dataset.select(train_idx).shuffle(args.seed)
    test_dataset_raw = dataset.select(test_idx).shuffle(args.seed)
else:
    train_dataset_raw, test_dataset_raw = few_shot_split(dataset, label_col="labels", n_shot=args.n_shot, seed=args.seed)



# -----------------------------------
# Logging: class counts, train/test presence
# -----------------------------------
train_labels = np.array(train_dataset_raw["labels"])
test_labels = np.array(test_dataset_raw["labels"])

train_classes = set(train_labels)
test_classes = set(test_labels)

sample_counts = defaultdict(dict)

for lbl in unique_labels:
    sample_counts[lbl]["train_count"] = int(np.sum(train_labels == lbl))
    sample_counts[lbl]["test_count"] = int(np.sum(test_labels == lbl))


# Make JSON serializable
sample_counts_serializable = {
    int(k): {kk: int(vv) for kk, vv in v.items()}
    for k, v in sample_counts.items()
}

# Save split info
out_json = {
    "train_classes": sorted(list(map(int, train_classes))),
    "test_classes": sorted(list(map(int, test_classes))),
    "sample_counts": sample_counts_serializable,
    "type2num": {str(k): int(v) for k, v in type2num.items()},
}

json_path = f"{args.output_path}/class_splits.json"
with open(json_path, "w") as f:
    json.dump(out_json, f, indent=2)


# -----------------------------------
# Pretty Print
# -----------------------------------
print("\n--- Dataset Split Summary (Strict Per-Class 80/20) ---")
print(f"Total samples: {len(dataset)}")
print(f"Train samples: {len(train_dataset_raw)} | Train classes: {len(train_classes)}")
print(f"Test samples:  {len(test_dataset_raw)}  | Test classes: {len(test_classes)}")
print(f"Train class IDs: {sorted(list(train_classes))[:10]}{'...' if len(train_classes) > 10 else ''}")
print(f"Test class IDs:  {sorted(list(test_classes))[:10]}{'...' if len(test_classes) > 10 else ''}")
print(f"Split details saved in: {json_path}\n")


# %%
class CustomDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        return {
            'input_ids': item['input_ids'],
            'length': item['length'],
            'labels': item['labels']
        }

    def _create_cell_id_mapping(self):
        unique_cell_ids = list(set(item['cell_id'] for item in self.data))
        return {cell_id: idx for idx, cell_id in enumerate(unique_cell_ids)}

traindataset = CustomDataset(train_dataset_raw)
testdataset = CustomDataset(test_dataset_raw)

class LossLogger(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        outputs = kwargs.get("outputs", {})
        if outputs and "loss" in outputs:
            print(f"[Step {state.global_step}] Loss: {outputs['loss'].item():.4f}")


scrl_evolve = SCRLEvolve(cell_encoder, marker_encoder, dataset_markers, hard_classes_num)

#scrl_evolve.cell_encoder.bert = get_peft_model(scrl_evolve.cell_encoder.bert, lora_config)

embedding = scrl_evolve.cell_encoder.bert.embeddings.word_embeddings

'''
old_vocab_size = embedding.weight.shape[0]    # <-- replace with your actual old vocab size
new_vocab_size = 20276

num_new_tokens = new_vocab_size - old_vocab_size
embedding.weight.requires_grad = False

if num_new_tokens > 0:
    embedding.weight[-num_new_tokens:].requires_grad = True
'''

for param in scrl_evolve.cell_encoder.bert.embeddings.word_embeddings.parameters():
    param.requires_grad = True

for param in scrl_evolve.cell_encoder.gmm_latent.parameters():
    param.requires_grad = True

for param in scrl_evolve.cell_encoder.cls.parameters():
    param.requires_grad = True

for name, param in scrl_evolve.named_parameters():
    if param.requires_grad:
        print(name)

trainer = Trainer(
    model=scrl_evolve,
    args=training_args,
    train_dataset=traindataset,
    eval_dataset=testdataset,
    data_collator=DataCollatorForCRL(),
    compute_metrics=compute_metrics,
    callbacks=[
        LossLogger(),                      
    ],
)


print("\n--- Starting Training ---")
trainer.train()

# ============================
# Save models 

# Unwrap DeepSpeed / DDP
model = trainer.model
if hasattr(model, "module"):
    model = model.module

scrl_evolve = model

# ----------------------------
# Save cell encoder
# ----------------------------
cell_encoder_dir = f"{args.output_path}/cell_encoder"
os.makedirs(cell_encoder_dir, exist_ok=True)

scrl_evolve.cell_encoder.bert.save_pretrained(cell_encoder_dir)

torch.save(
    {
        "gmmv": scrl_evolve.cell_encoder.gmm_latent.state_dict(),
        "classifier": scrl_evolve.cell_encoder.cls.state_dict(),
        "embeddings": scrl_evolve.cell_encoder.bert.embeddings.word_embeddings.state_dict(),
    },
    f"{cell_encoder_dir}/cell_encoder_heads.pt",
)

# ----------------------------
# Save marker encoder
# ----------------------------
marker_encoder_dir = f"{args.output_path}/marker_encoder"
os.makedirs(marker_encoder_dir, exist_ok=True)
scrl_evolve.marker_encoder.save_pretrained(marker_encoder_dir)

# ----------------------------
# Save training logs
# ----------------------------
log_file_json = f"{args.output_path}/training_logs.json"
with open(log_file_json, "w") as f:
    json.dump(trainer.state.log_history, f, indent=2)

log_file_csv = f"{args.output_path}/training_logs.csv"
pd.DataFrame(trainer.state.log_history).to_csv(log_file_csv, index=False)

print(f"Training logs saved to {log_file_json} and {log_file_csv}")


# ============================
# Evaluation

print("\n--- Evaluation ---")

# Unwrap DeepSpeed engine if needed
model = trainer.model
if hasattr(model, "module"):
    model = model.module
scrl_evolve = model

scrl_evolve.eval()

# Allocate CPU storage
cell_embs = torch.zeros(
    len(dataset),
    scrl_evolve.cell_encoder.config.hidden_size
)
labels_list = []

device = next(scrl_evolve.parameters()).device

loader = DataLoader(
    dataset,
    batch_size=args.test_batchsize,
    shuffle=False,
    collate_fn=DataCollatorForCRL(),
)

with torch.no_grad():
    for i, batch in tqdm(enumerate(loader), total=len(loader)):
        batch = {k: v.to(device) for k, v in batch.items()}

        out = scrl_evolve.cell_encoder(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
        )

        cellemb = out["cellemb"]
        labels_list.append(batch["cat_labels"].cpu())

        start = i * args.test_batchsize
        end = start + cellemb.size(0)
        cell_embs[start:end] = cellemb.cpu()

labels = torch.cat(labels_list)

# ----------------------------
# Save embeddings
# ----------------------------
torch.save(
    {"cell_embs": cell_embs, "labels": labels},
    f"{args.output_path}/result_path.pt",
)

