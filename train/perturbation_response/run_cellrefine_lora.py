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
)

import json
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics.pairwise import cosine_similarity

from utils import SCRLEvolve_CellClassification, CRLForSequenceClassification, CRLForPerturbationResponse
from tokenizer import (
    DataCollatorForCRLPerturbation
)

# ----------------------------
# Args
# ----------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--organ", type=str, required=True, help="Organ")
parser.add_argument("--data_path", type=str, required=True, help="Path to cell dataset")
parser.add_argument("--marker_path", type=str, required=True, help="Path to marker dataset")
parser.add_argument("--base_ckpt", type=str, required=True, help="Path to cell checkpoint")
parser.add_argument("--ckpt_cells", type=str, required=True, help="Path to cell checkpoint")
parser.add_argument("--ckpt_markers", type=str, required=True, help="Path to marker checkpoint")
parser.add_argument("--output_path", type=str, required=True, help="Path to output")
parser.add_argument("--epochs", type=int, default=5)
parser.add_argument("--train_batchsize", type=int, default=12)
parser.add_argument("--test_batchsize", type=int, default=64)
parser.add_argument("--test_size", type=float, default=0.2)
parser.add_argument("--seed", type=int, default=2024)
parser.add_argument("--held_out_label", type=int, default=-1)
parser.add_argument("--hold_out_ratio", type=float, default=0.2)
parser.add_argument("--device", type=str, default="cuda", help="cuda or cpu")
parser.add_argument("--clear_cache", action="store_true", help="Clear HuggingFace cache before loading models")
parser.add_argument("--local_rank", type=int, default=0)
args = parser.parse_args()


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

dataset = dataset.filter(if_noncancer, num_proc=1)
dataset = dataset.filter(if_nondegenerating, num_proc=1)
dataset = dataset.filter(if_noneosinophil, num_proc=1)
dataset_markers = dataset_markers.filter(if_nontype1, num_proc=1)
dataset_markers = dataset_markers.filter(if_nontype2, num_proc=1)
dataset = dataset.filter(if_nontype1, num_proc=1)
dataset = dataset.filter(if_nontype2, num_proc=1)

def keep_selected(example):
    return example["cell_type"] in allowed_types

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

def add_response(batch):
    # batch["control"], batch["perturbed"]: (B, G)
    batch["labels"] = (
        np.array(batch["perturbed"]) - np.array(batch["control"])
    ).astype(np.float32)
    return batch

dataset = dataset.map(
    add_response,
    batched=True,
    batch_size=256,   
)

print(dataset.column_names)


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
    example["cat_labels"] = type2num[example["celltype"]]
    return example

cols_to_remove = ["celltype", "organ_major"]
if "neighborhood" in dataset.column_names:
    cols_to_remove.append("neighborhood")

dataset = dataset.map(classes_to_ids, num_proc=1).remove_columns(cols_to_remove)
dataset_markers = dataset_markers.map(classes_to_ids, num_proc=1).remove_columns(["celltype", "organ_major"])
hard_classes_num = {
    type2num[key]: [type2num[sub] for sub in value]
    for key, value in hard_classes.items()
}


# ----------------------------
# Configs
# ----------------------------
cell_config = BertConfig.from_pretrained(
    args.base_ckpt,
    local_files_only=True,
)
cell_config.num_labels = num_classes
cell_config.output_hidden_states = True
cell_config.response_dim = 5636

# ----------------------------
# Load models
# ----------------------------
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

print("\n--- Loading Models ---")
model = CRLForPerturbationResponse.from_pretrained(
    args.ckpt_cells,
    config=cell_config,
    ignore_mismatched_sizes=True,
    torch_dtype=torch.float32,
)

model.bert = bert

heads = torch.load(
    f"{args.ckpt_cells}cell_encoder_heads.pt",
    map_location="cpu",
)

model.bert.embeddings.word_embeddings.load_state_dict(
    heads["embeddings"],
    strict=False,
)


model.gmm_latent.load_state_dict(
    heads["gmmv"],
    strict=False,
)


model.to(device)

#for param in model.parameters():
#    param.requires_grad = False

for param in model.bert.embeddings.word_embeddings.parameters():
    param.requires_grad = True

for param in model.response_head.parameters():
    param.requires_grad = True

for param in model.gmm_latent.parameters():
    param.requires_grad = True
    
for name, param in model.named_parameters():
    if param.requires_grad:
        print(name)


print(f"Model device: {next(model.parameters()).device}")

# ----------------------------
# Training
# ----------------------------
training_args = TrainingArguments(
    output_dir=args.output_path,
    evaluation_strategy="steps",
    eval_steps=50,
    save_strategy="no",
    load_best_model_at_end=False,  
    learning_rate=1e-5,
    deepspeed="ds_config.json",
    per_device_train_batch_size=args.train_batchsize,
    per_device_eval_batch_size=args.test_batchsize,
    num_train_epochs=args.epochs,
    weight_decay=0.01,
    logging_dir="./logs",
    logging_steps=50,
    report_to=["tensorboard"],
    metric_for_best_model="eval_cosine_sim",
    save_total_limit=2,
    bf16=True,
    bf16_full_eval=True
)

def compute_metrics(eval_pred):
    preds, targets = eval_pred
    print(preds.shape)
    print(targets.shape)

    preds = np.asarray(preds)
    targets = np.asarray(targets)

    # -------------------------
    # Cosine similarity (per cell)
    # -------------------------
    cos_sims = []
    for p, t in zip(preds, targets):
        if np.all(p == 0) or np.all(t == 0):
            cos_sims.append(np.nan)
        else:
            cos_sims.append(
                np.dot(p, t) / (np.linalg.norm(p) * np.linalg.norm(t) + 1e-8)
            )

    cos_sim_mean = np.nanmean(cos_sims)

    # -------------------------
    # Pearson correlation (per cell)
    # -------------------------
    pearsons = []
    for p, t in zip(preds, targets):
        if np.std(p) < 1e-8 or np.std(t) < 1e-8:
            pearsons.append(np.nan)
        else:
            pearsons.append(pearsonr(p, t)[0])

    pearson_mean = np.nanmean(pearsons)

    return {
        "cosine_sim": cos_sim_mean,
        "pearson": pearson_mean,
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
    
#--------------------
# Data split
#--------------------
held_out_label = args.held_out_label
hold_out_ratio = args.hold_out_ratio
rng = np.random.default_rng(args.seed)

labels = np.array(dataset["cat_labels"])
all_idx = np.arange(len(labels))
#held_out_label = -1 -> stratified split, held_out_label = 100 -> nshot
if held_out_label == -1:
    # Stratified split across all classes
    train_idx = []
    test_idx = []

    for cls in np.unique(labels):
        cls_idx = np.where(labels == cls)[0]
        rng.shuffle(cls_idx)

        n_test = int(round(args.test_size * len(cls_idx)))
        n_test = max(1, min(n_test, len(cls_idx)))  # safety

        test_idx.append(cls_idx[:n_test])
        train_idx.append(cls_idx[n_test:])

    train_idx = np.concatenate(train_idx)
    test_idx = np.concatenate(test_idx)
    
    train_dataset_raw = dataset.select(train_idx)
    test_dataset_raw = dataset.select(test_idx)

elif held_out_label == 100:
    train_dataset_raw, test_dataset_raw = few_shot_split(dataset, label_col="cat_labels", n_shot=args.n_shot, seed=args.seed)
    
else:
    if hold_out_ratio < 1:
        # Leave-one-class-out split
        train_idx = np.where(labels != held_out_label)[0]
    
        held_idx = np.where(labels == held_out_label)[0]
        rng.shuffle(held_idx)
    
        n_hold = int(round(len(held_idx) * hold_out_ratio))
        n_hold = max(1, min(n_hold, len(held_idx)))  # safety
    
        test_idx = held_idx[:n_hold]
        train_idx = np.concatenate([train_idx, held_idx[n_hold:]])
    else:
        train_idx = np.where(labels != held_out_label)[0]
        test_idx  = np.where(labels == held_out_label)[0]
    train_dataset_raw = dataset.select(train_idx)
    test_dataset_raw = dataset.select(test_idx)



# ----------------------------
# Split summary
# ----------------------------
train_classes = set(train_dataset_raw["cat_labels"])
test_classes  = set(test_dataset_raw["cat_labels"])

sample_counts = defaultdict(dict)
for lbl in set(labels):
    sample_counts[int(lbl)]["train_count"] = int(np.sum(labels[train_idx] == lbl))
    sample_counts[int(lbl)]["test_count"]  = int(np.sum(labels[test_idx] == lbl))

# ----------------------------
# Save split info
# ----------------------------
sample_counts_serializable = {
    int(k): {kk: int(vv) for kk, vv in v.items()}
    for k, v in sample_counts.items()
}

with open(f"{args.output_path}/class_splits_leave_one_out.json", "w") as f:
    json.dump(
        {
            "split_type": "leave_one_label_out",
            "held_out_label": int(held_out_label),
            "train_classes": list(map(int, train_classes)),
            "test_classes": list(map(int, test_classes)),
            "sample_counts": sample_counts_serializable,
            "type2num": {str(k): int(v) for k, v in type2num.items()},
        },
        f,
        indent=2,
    )

# ----------------------------
# Print summary
# ----------------------------
print("\n--- Leave-One-Label-Out Split Summary ---")
print(f"Held-out label: {held_out_label}")
print(f"Train samples: {len(train_dataset_raw)} | Train classes: {len(train_classes)}")
print(f"Test samples:  {len(test_dataset_raw)}  | Test classes: {len(test_classes)}")
print(f"Train class IDs (sample): {sorted(list(train_classes))[:10]}")
print(f"Test class IDs: {sorted(list(test_classes))}")
print("Split info saved to class_splits_leave_one_out.json\n")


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

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=traindataset,
    eval_dataset=testdataset,
    data_collator=DataCollatorForCRLPerturbation(),
    compute_metrics=compute_metrics,
    callbacks=[LossLogger()],
)


print("\n--- Starting Training ---")
trainer.train()


# ----------------------------
# Unwrap DeepSpeed wrapper
# ----------------------------
model = trainer.model
if hasattr(model, "module"):
    model = model.module     # unwrap DeepSpeed engine

cell_encoder_dir = f"{args.output_path}/cell_encoder"
os.makedirs(cell_encoder_dir, exist_ok=True)

model.bert.save_pretrained(cell_encoder_dir)

torch.save(
    {
        "response_head": model.response_head.state_dict(),
        "embeddings": model.bert.embeddings.word_embeddings.state_dict(),
        "gmmv": model.gmm_latent.state_dict(),
    },
    f"{cell_encoder_dir}/cell_encoder_heads.pt",
)

# ----------------------------
# Save logs for plotting convergence
# ----------------------------
log_file_json = f"{args.output_path}/training_logs.json"
with open(log_file_json, "w") as f:
    json.dump(trainer.state.log_history, f, indent=2)

log_file_csv = f"{args.output_path}/training_logs.csv"
pd.DataFrame(trainer.state.log_history).to_csv(log_file_csv, index=False)

print(f"Training logs saved to {log_file_json} and {log_file_csv}")

# ----------------------------
# Evaluation
# ----------------------------
print("\n--- Evaluation ---")

model.eval()

num_samples = len(testdataset)
num_genes = 5636

labels = []
preds = torch.zeros(num_samples, num_genes)

loader = DataLoader(
    testdataset,
    batch_size=args.test_batchsize,
    collate_fn=DataCollatorForCRLPerturbation(),
    shuffle=False,
)

with torch.no_grad():
    for i, d in tqdm(enumerate(loader), total=len(loader)):

        out = model(
            input_ids=d["input_ids"].to(device),
            attention_mask=d["attention_mask"].to(device),
            labels=d["labels"].to(device),
        )

        preds_response = out.logits  # [B, G]

        start = i * args.test_batchsize
        end = start + d["input_ids"].size(0)

        labels.append(d["labels"].cpu())
        preds[start:end, :] = preds_response.cpu()

labels = torch.cat(labels)

# ----------------------------
# Save predictions
# ----------------------------
torch.save(
    {
        "preds_response": preds,
        "true_response": labels,
    },
    f"{args.output_path}/result_path.pt",
)

# ----------------------------
# Class-wise cosine similarity & Pearson
# ----------------------------
preds_response = preds.numpy()
true_response = labels.numpy()
labels_array = np.array(testdataset.data["cat_labels"])

class_metrics = {}
for cls in test_classes:
    cls_indices = np.where(labels_array == cls)[0]
    if len(cls_indices) == 0:
        continue

    cls_preds = preds_response[cls_indices]
    cls_trues = true_response[cls_indices]

    # Cosine similarity
    cos_sims = []
    for p, t in zip(cls_preds, cls_trues):
        if np.all(p == 0) or np.all(t == 0):
            cos_sims.append(np.nan)
        else:
            cos_sims.append(
                np.dot(p, t) / (np.linalg.norm(p) * np.linalg.norm(t) + 1e-8)
            )

    # Pearson correlation
    pearsons = []
    for p, t in zip(cls_preds, cls_trues):
        if np.std(p) < 1e-8 or np.std(t) < 1e-8:
            pearsons.append(np.nan)
        else:
            pearsons.append(pearsonr(p, t)[0])

    class_metrics[int(cls)] = {
        "cosine_similarity": float(np.nanmean(cos_sims)),
        "pearson_correlation": float(np.nanmean(pearsons)),
        "num_samples": int(len(cls_indices)),
    }

with open(f"{args.output_path}/class_metrics_leave_one_out.json", "w") as f:
    json.dump(class_metrics, f, indent=2)

print("\n--- Class-wise Metrics ---")
for cls, metrics in class_metrics.items():
    print(
        f"Class {cls} | Samples: {metrics['num_samples']} | "
        f"Cosine Sim: {metrics['cosine_similarity']:.4f} | "
        f"Pearson: {metrics['pearson_correlation']:.4f}"
    )


