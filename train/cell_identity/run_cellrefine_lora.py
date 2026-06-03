import multiprocessing as mp
mp.set_start_method("spawn", force=True)

import os
import argparse
import subprocess
import datetime
from collections import Counter, defaultdict
from tqdm import tqdm
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from datasets import load_from_disk
from sklearn.metrics import accuracy_score, f1_score, classification_report, recall_score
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

import json
import pandas as pd
import numpy as np
from collections import defaultdict
from sklearn.model_selection import train_test_split

from utils import SCRLEvolve_CellClassification, CRLForSequenceClassification
from tokenizer import (
    DataCollatorForCRL_Classification,
    DataCollatorForCRL_Markers,
)

# ----------------------------
# Args
# ----------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--organ", type=str, required=True, help="Organ")
parser.add_argument("--data_path", type=str, required=True, help="Path to cell dataset")
parser.add_argument("--data_path_test", type=str, required=True, help="Path to cell dataset")
parser.add_argument("--marker_path", type=str, required=True, help="Path to marker dataset")
parser.add_argument("--base_ckpt", type=str, required=True, help="Path to base checkpoint")
parser.add_argument("--ckpt_cells", type=str, required=True, help="Path to cell checkpoint")
parser.add_argument("--ckpt_markers", type=str, required=True, help="Path to marker checkpoint")
parser.add_argument("--output_path", type=str, required=True, help="Path to output")
parser.add_argument("--epochs", type=int, default=5)
parser.add_argument("--train_batchsize", type=int, default=12)
parser.add_argument("--test_batchsize", type=int, default=64)
parser.add_argument("--test_size", type=float, default=0.2)
parser.add_argument("--n_shot", type=int, default=100)
parser.add_argument("--seed", type=int, default=2024)
parser.add_argument("--device", type=str, default="cuda", help="cuda or cpu")
parser.add_argument("--clear_cache", action="store_true", help="Clear HuggingFace cache before loading models")
parser.add_argument("--local_rank", type=int, default=0)
args = parser.parse_args()

# ----------------------------
# Output folder
# ----------------------------
datestamp = datetime.datetime.now().strftime("%y%m%d")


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
dataset_test = load_from_disk(args.data_path_test)
dataset_markers = load_from_disk(args.marker_path)

# ----------------------------
# Pre-filter datasets
# ----------------------------

def keep_selected(example):
    return example["cell_type"] in allowed_types

    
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
    if label_name in dataset_test.column_names:
        dataset_test = dataset_test.rename_column(label_name, "celltype")
        break
dataset_test = dataset_test.filter(lambda ex: ex["celltype"] != "Other")

for label_name in ["celltype", "cell_type", "str_labels", "labels", "label"]:
    if label_name in dataset_markers.column_names:
        dataset_markers = dataset_markers.rename_column(label_name, "celltype")
        break
dataset_markers = dataset_markers.filter(lambda ex: ex["celltype"] != "Other")

rename_dict = {}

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
    
    rename_dict = {
    "NK, NKT and T cells": "ab T",
    "B cells": "Mature B cells",
    "Stellate and myofibroblasts": "Stellate cells",
    "LSEC": "Central venous liver sinusoidal endothelial cells",
    "MSEC": "Portal endothelial cells"
    }
    dataset_test = dataset_test.map(rename_celltypes)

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


#dataset_markers = dataset_markers.map(lambda ex: {"cell_id": int(ex["cell_id"])})
def remove_cell_id(example):
    example.pop("cell_id", None)
    return example

dataset_markers = dataset_markers.map(remove_cell_id)
dataset = dataset.map(remove_cell_id)
dataset_test = dataset_test.map(remove_cell_id)
# get unique cell types from each dataset
celltypes_dataset = set(dataset.unique("celltype"))
print("Dataset celltypes:", celltypes_dataset)
celltypes_markers = set(dataset_markers.unique("celltype"))
print("Marker celltypes:", celltypes_markers)
celltypes_dataset_test = set(dataset_test.unique("celltype"))
print("Dataset celltypes:", celltypes_dataset_test)

# filter both datasets to retain only common celltypes
#dataset = dataset.filter(lambda ex: ex["celltype"] in common_celltypes)
#dataset_markers = dataset_markers.filter(lambda ex: ex["celltype"] in common_celltypes)

#dataset_markers = dataset_markers.shuffle(seed=42)


#def drop_invalid_ids(example):
#    example["input_ids"] = [t for t in example["input_ids"] if t <= max_allowed_id]
#    return example

#dataset = dataset.map(drop_invalid_ids)

# ----------------------------
# Label mapping
# ----------------------------
marker_types = list(dataset_markers["celltype"])

type2num = {t: i for i, t in enumerate(marker_types)}
num_classes = len(type2num)
print("Label mapping (from marker dataset only):", type2num)

dataset = dataset.filter(lambda ex: ex["celltype"] in type2num, num_proc=1)

def classes_to_ids(example):
    example["labels"] = type2num[example["celltype"]]
    return example

cols_to_remove = ["celltype", "organ_major"]
if "neighborhood" in dataset.column_names:
    cols_to_remove.append("neighborhood")

dataset = dataset.map(classes_to_ids, num_proc=1).remove_columns(cols_to_remove)
dataset_markers = dataset_markers.map(classes_to_ids, num_proc=1).remove_columns(["celltype", "organ_major"])
dataset_test = dataset_test.map(classes_to_ids, num_proc=1).remove_columns(cols_to_remove)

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


print("\n--- Loading Models ---")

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


cell_encoder = CRLForSequenceClassification(
    config=cell_config
)

cell_encoder.bert = bert

heads = torch.load(
    f"{args.ckpt_cells}cell_encoder_heads.pt",
    map_location="cpu",
)


cell_encoder.gmm_latent.load_state_dict(
    heads["gmmv"],
    strict=False,
)

cell_encoder.bert.embeddings.word_embeddings.load_state_dict(
    heads["embeddings"],
    strict=False,
)

cell_encoder.to(device)


for param in cell_encoder.bert.embeddings.word_embeddings.parameters():
    param.requires_grad = True
    
for param in cell_encoder.gmm_latent.parameters():
    param.requires_grad = True

for param in cell_encoder.classifier.parameters():
    param.requires_grad = True

for name, param in cell_encoder.named_parameters():
    if param.requires_grad:
        print(name)
        
marker_encoder = BertModel.from_pretrained(
    args.ckpt_markers,
    config=marker_config,
    ignore_mismatched_sizes=True,
    local_files_only=True,
    torch_dtype=torch.float32,
).to(device)

print(f"Cell encoder device: {next(cell_encoder.parameters()).device}")
print(f"Marker encoder device: {next(marker_encoder.parameters()).device}")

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
    metric_for_best_model="eval_f1",
    save_total_limit=2,
    bf16=True,
    bf16_full_eval=True
)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"accuracy": accuracy_score(labels, preds),
            "f1": f1_score(labels, preds, average="macro")}

# ----------------------------
# Few-shot helper
# ----------------------------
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
    test_dataset_raw = dataset.select(test_idx).shuffle(args.seed)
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

# Save split info
train_classes = set(train_dataset_raw["labels"])
test_classes = set(test_dataset_raw["labels"])
sample_counts = defaultdict(dict)
for lbl in set(dataset["labels"]):
    sample_counts[lbl]["train_count"] = int(sum(np.array(train_dataset_raw["labels"]) == lbl))
    sample_counts[lbl]["test_count"] = int(sum(np.array(test_dataset_raw["labels"]) == lbl))

# Make serializable
sample_counts_serializable = {
    int(k): {kk: int(vv) for kk, vv in v.items()}
    for k, v in sample_counts.items()
}

with open(f"{args.output_path}/class_splits.json", "w") as f:
    json.dump({
        "train_classes": list(map(int, train_classes)),
        "test_classes": list(map(int, test_classes)),
        "sample_counts": sample_counts_serializable,
        "type2num": {str(k): int(v) for k, v in type2num.items()}
    }, f, indent=2)

print("\n--- Dataset Split Summary ---")
print(f"Train samples: {len(train_dataset_raw)} | Train classes: {len(train_classes)}")
print(f"Test samples: {len(test_dataset_raw)}  | Test classes: {len(test_classes)}")
print(f"Train class IDs: {sorted(list(train_classes))[:10]}{'...' if len(train_classes) > 10 else ''}")
print(f"Test class IDs:  {sorted(list(test_classes))[:10]}{'...' if len(test_classes) > 10 else ''}")
print("Class splits and type2num saved in class_splits.json\n")

# ----------------------------
# Torch dataset wrappers
# ----------------------------
class CellDataset(Dataset):
    def __init__(self, data): self.data = data
    def __len__(self): return len(self.data)
    def __getitem__(self, idx): return self.data[idx]

traindataset = CellDataset(train_dataset_raw)
testdataset = CellDataset(test_dataset_raw)

class LossLogger(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        outputs = kwargs.get("outputs", {})
        if outputs and "loss" in outputs:
            print(f"[Step {state.global_step}] Loss: {outputs['loss'].item():.4f}")

crl_evolve = SCRLEvolve_CellClassification(cell_encoder, marker_encoder, dataset_markers, dataset, device, hard_classes_num).to(device)

trainer = Trainer(
    model=crl_evolve,
    args=training_args,
    train_dataset=traindataset,
    eval_dataset=testdataset,
    data_collator=DataCollatorForCRL_Classification(),
    compute_metrics=compute_metrics,
    callbacks=[
        LossLogger(),                      # your existing callback
    ],
)

print("\n--- Starting Training ---")
trainer.train()

# ============================
# Save models 

# Unwrap DeepSpeed wrapper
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
        "classifier": scrl_evolve.cell_encoder.classifier.state_dict(),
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

scrl_evolve.eval()

num_samples = len(testdataset)

logits_preds = torch.zeros(num_samples, dtype=torch.long)
sim_preds = torch.zeros(num_samples, dtype=torch.long)
preds = torch.zeros(num_samples, dtype=torch.long)

logits_probs_store = torch.zeros(num_samples, num_classes)
sim_probs_store = torch.zeros(num_samples, num_classes)
cell_embs = torch.zeros(num_samples, cell_encoder.config.hidden_size)

labels = []

loader = DataLoader(
    testdataset,
    batch_size=args.test_batchsize,
    collate_fn=DataCollatorForCRL_Classification(),
    shuffle=False,
)

with torch.no_grad():
    marker_embs = scrl_evolve.compute_all_marker_embs().to(device)

    for i, d in tqdm(enumerate(loader), total=len(loader)):

        out = cell_encoder(
            input_ids=d["input_ids"].to(device),
            attention_mask=d["attention_mask"].to(device),
            labels=d["labels"].to(device),
            output_hidden_states=True,
        )

        logit_probs = F.softmax(out.logits, dim=-1)
        _, logit_pred = logit_probs.max(dim=-1)

        cellemb = scrl_evolve._get_cls_embedding(out.hidden_states[-1])
        sim = (cellemb @ marker_embs.T) / 0.05
        sim_probs = F.softmax(sim, dim=-1)
        _, sim_pred = sim_probs.max(dim=-1)

        final_pred = logit_pred  # confidence switching disabled

        start = i * args.test_batchsize
        end = start + d["input_ids"].size(0)

        labels.append(d["labels"].cpu())
        logits_preds[start:end] = logit_pred.cpu()
        sim_preds[start:end] = sim_pred.cpu()
        preds[start:end] = final_pred.cpu()
        logits_probs_store[start:end] = logit_probs.cpu()
        sim_probs_store[start:end] = sim_probs.cpu()
        cell_embs[start:end] = cellemb.cpu()

labels = torch.cat(labels)

# ----------------------------
# Save outputs
# ----------------------------
torch.save(
    {
        "cell_embs": cell_embs,
        "marker_embs": marker_embs.cpu(),
        "logits_probs": logits_probs_store,
        "sim_probs": sim_probs_store,
        "preds": preds,
        "labels": labels,
        "label_map": type2num,
    },
    f"{args.output_path}/result_path.pt",
)

# ----------------------------
# Metrics
# ----------------------------
global_acc = accuracy_score(labels, preds)
global_f1 = f1_score(labels, preds, average="macro")
global_recall = recall_score(labels, preds, average="macro")

report_dict = classification_report(labels, preds, output_dict=True, zero_division=0)
id2type = {v: k for k, v in type2num.items()}

per_class_metrics = {
    int(cid): {
        "cell_type": id2type.get(int(cid), "Unknown"),
        "precision": m["precision"],
        "recall": m["recall"],
        "f1": m["f1-score"],
        "support": m["support"],
    }
    for cid, m in report_dict.items()
    if cid.isdigit()
}

metrics_out = {
    "global": {
        "accuracy": global_acc,
        "macro_f1": global_f1,
        "macro_recall": global_recall,
    },
    "per_class": per_class_metrics,
}

with open(f"{args.output_path}/evaluation_metrics.json", "w") as f:
    json.dump(metrics_out, f, indent=2)

print("Final Acc/F1/Recall:", global_acc, global_f1, global_recall)
print("Per-class metrics saved")

# ============================
# Evaluation 2

print("\n--- Evaluation 2---")

scrl_evolve.eval()
testdataset = dataset
num_samples = len(testdataset)

logits_preds = torch.zeros(num_samples, dtype=torch.long)
sim_preds = torch.zeros(num_samples, dtype=torch.long)
preds = torch.zeros(num_samples, dtype=torch.long)

logits_probs_store = torch.zeros(num_samples, num_classes)
sim_probs_store = torch.zeros(num_samples, num_classes)
cell_embs = torch.zeros(num_samples, cell_encoder.config.hidden_size)

labels = []

loader = DataLoader(
    testdataset,
    batch_size=args.test_batchsize,
    collate_fn=DataCollatorForCRL_Classification(),
    shuffle=False,
)

with torch.no_grad():
    marker_embs = scrl_evolve.compute_all_marker_embs().to(device)

    for i, d in tqdm(enumerate(loader), total=len(loader)):

        out = cell_encoder(
            input_ids=d["input_ids"].to(device),
            attention_mask=d["attention_mask"].to(device),
            labels=d["labels"].to(device),
            output_hidden_states=True,
        )

        logit_probs = F.softmax(out.logits, dim=-1)
        _, logit_pred = logit_probs.max(dim=-1)

        cellemb = scrl_evolve._get_cls_embedding(out.hidden_states[-1])
        sim = (cellemb @ marker_embs.T) / 0.05
        sim_probs = F.softmax(sim, dim=-1)
        _, sim_pred = sim_probs.max(dim=-1)

        final_pred = logit_pred  # confidence switching disabled

        start = i * args.test_batchsize
        end = start + d["input_ids"].size(0)

        labels.append(d["labels"].cpu())
        logits_preds[start:end] = logit_pred.cpu()
        sim_preds[start:end] = sim_pred.cpu()
        preds[start:end] = final_pred.cpu()
        logits_probs_store[start:end] = logit_probs.cpu()
        sim_probs_store[start:end] = sim_probs.cpu()
        cell_embs[start:end] = cellemb.cpu()

labels = torch.cat(labels)

# ----------------------------
# Save outputs
# ----------------------------
torch.save(
    {
        "cell_embs": cell_embs,
        "marker_embs": marker_embs.cpu(),
        "logits_probs": logits_probs_store,
        "sim_probs": sim_probs_store,
        "preds": preds,
        "labels": labels,
        "label_map": type2num,
    },
    f"{args.output_path}/result_path.pt",
)

# ----------------------------
# Metrics
# ----------------------------
global_acc = accuracy_score(labels, preds)
global_f1 = f1_score(labels, preds, average="macro")
global_recall = recall_score(labels, preds, average="macro")

report_dict = classification_report(labels, preds, output_dict=True, zero_division=0)
id2type = {v: k for k, v in type2num.items()}

per_class_metrics = {
    int(cid): {
        "cell_type": id2type.get(int(cid), "Unknown"),
        "precision": m["precision"],
        "recall": m["recall"],
        "f1": m["f1-score"],
        "support": m["support"],
    }
    for cid, m in report_dict.items()
    if cid.isdigit()
}

metrics_out = {
    "global": {
        "accuracy": global_acc,
        "macro_f1": global_f1,
        "macro_recall": global_recall,
    },
    "per_class": per_class_metrics,
}

with open(f"{args.output_path}/evaluation_metrics.json", "w") as f:
    json.dump(metrics_out, f, indent=2)

print("Final Acc/F1/Recall:", global_acc, global_f1, global_recall)
print("Per-class metrics saved")

# ============================
# Evaluation 3

print("\n--- Evaluation 3---")

scrl_evolve.eval()
testdataset = dataset_test
num_samples = len(testdataset)

logits_preds = torch.zeros(num_samples, dtype=torch.long)
sim_preds = torch.zeros(num_samples, dtype=torch.long)
preds = torch.zeros(num_samples, dtype=torch.long)

logits_probs_store = torch.zeros(num_samples, num_classes)
sim_probs_store = torch.zeros(num_samples, num_classes)
cell_embs = torch.zeros(num_samples, cell_encoder.config.hidden_size)

labels = []

loader = DataLoader(
    testdataset,
    batch_size=args.test_batchsize,
    collate_fn=DataCollatorForCRL_Classification(),
    shuffle=False,
)

with torch.no_grad():
    marker_embs = scrl_evolve.compute_all_marker_embs().to(device)

    for i, d in tqdm(enumerate(loader), total=len(loader)):

        out = cell_encoder(
            input_ids=d["input_ids"].to(device),
            attention_mask=d["attention_mask"].to(device),
            labels=d["labels"].to(device),
            output_hidden_states=True,
        )

        logit_probs = F.softmax(out.logits, dim=-1)
        _, logit_pred = logit_probs.max(dim=-1)

        cellemb = scrl_evolve._get_cls_embedding(out.hidden_states[-1])
        sim = (cellemb @ marker_embs.T) / 0.05
        sim_probs = F.softmax(sim, dim=-1)
        _, sim_pred = sim_probs.max(dim=-1)

        final_pred = logit_pred  # confidence switching disabled

        start = i * args.test_batchsize
        end = start + d["input_ids"].size(0)

        labels.append(d["labels"].cpu())
        logits_preds[start:end] = logit_pred.cpu()
        sim_preds[start:end] = sim_pred.cpu()
        preds[start:end] = final_pred.cpu()
        logits_probs_store[start:end] = logit_probs.cpu()
        sim_probs_store[start:end] = sim_probs.cpu()
        cell_embs[start:end] = cellemb.cpu()

labels = torch.cat(labels)

# ----------------------------
# Save outputs
# ----------------------------
torch.save(
    {
        "cell_embs": cell_embs,
        "marker_embs": marker_embs.cpu(),
        "logits_probs": logits_probs_store,
        "sim_probs": sim_probs_store,
        "preds": preds,
        "labels": labels,
        "label_map": type2num,
    },
    f"{args.output_path}/result_path.pt",
)

# ----------------------------
# Metrics
# ----------------------------
global_acc = accuracy_score(labels, preds)
global_f1 = f1_score(labels, preds, average="macro")
global_recall = recall_score(labels, preds, average="macro")

report_dict = classification_report(labels, preds, output_dict=True, zero_division=0)
id2type = {v: k for k, v in type2num.items()}

per_class_metrics = {
    int(cid): {
        "cell_type": id2type.get(int(cid), "Unknown"),
        "precision": m["precision"],
        "recall": m["recall"],
        "f1": m["f1-score"],
        "support": m["support"],
    }
    for cid, m in report_dict.items()
    if cid.isdigit()
}

metrics_out = {
    "global": {
        "accuracy": global_acc,
        "macro_f1": global_f1,
        "macro_recall": global_recall,
    },
    "per_class": per_class_metrics,
}

with open(f"{args.output_path}/evaluation_metrics.json", "w") as f:
    json.dump(metrics_out, f, indent=2)

print("Final Acc/F1/Recall:", global_acc, global_f1, global_recall)
print("Per-class metrics saved")
