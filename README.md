# CellRefine: Prototype-Guided Post-Pretraining for Single-Cell Representation Learning

**Sachini Weerasekara, Natasha Darras, Sagar Kamarthi, Colles Price, Jacqueline Isaacs**

[![arXiv](https://img.shields.io/badge/arXiv-2605.07938-b31b1b.svg)](https://arxiv.org/abs/2605.07938)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-Apache%202.0-green.svg)](LICENSE)

Single-cell foundation models struggle with the long-tailed nature of cell-type distributions and covariate shifts across datasets. **CellRefine** is a post-pretraining method that refines a pretrained model's latent embedding manifold — using biologically grounded objectives — before task-specific fine-tuning. Across three tasks spanning 11 datasets, CellRefine yields gains of **up to 15%** over state-of-the-art baselines.

---

## Overview

<p align="center">
  <img src="figures/overview.png" width="90%" alt="CellRefine overview"/>
</p>

> CellRefine inserts a biologically informed post-pretraining stage between standard pretraining and downstream adaptation, addressing the long-tail distribution of cell types and covariate shifts that cause standard pretraining to produce noisy embeddings for minority classes.

<p align="center">
  <img src="figures/zheng68k_bar_bell.png" width="55%" alt="Long-tail cell distribution"/>
</p>

> Long-tail distribution of cell types in the Zheng68K dataset — a canonical example of the class imbalance that motivates this work.

See the [paper](https://arxiv.org/abs/2605.07938) for the full method, loss formulation, and benchmark results.

---

## Why CellRefine Works: Embedding Space Analysis

UMAP visualizations before and after CellRefine reveal the mechanism behind the gains. Rare tail populations that were previously overlapping become markedly more separated and compact.

<p align="center">
  <img src="figures/fig1b_2.png" width="47%" alt="UMAP before CellRefine"/>
  &nbsp;
  <img src="figures/fig1c_2.png" width="47%" alt="UMAP after CellRefine"/>
</p>

> Cell embeddings **before** (left) and **after** (right) CellRefine post-pretraining. Dashed outlines annotate cell-type clusters.

---

## Repository Structure

```
CellRefine/
├── tokenizer/
│   ├── tokenizer.py                     # TranscriptomeTokenizer (.h5ad / .loom → HF dataset)
│   ├── tokenizer_markers.py             # Marker-gene prototype tokenizer
│   ├── collator_for_crl.py              # Data collator — cell identity
│   ├── collator_for_crl_imputation.py   # Data collator — imputation
│   ├── collator_for_crl_perturbation.py # Data collator — perturbation response
│   ├── collator_for_markers.py          # Data collator — marker prototypes
│   ├── pretrainer.py                    # Masked-LM pretraining utilities
│   ├── gene_median_dict.pkl             # Per-gene median expression (Genecorpus-104M)
│   ├── token_dictionary.pkl             # Ensembl ID → token mapping
│   └── vocab.pkl                        # Gene vocabulary
├── utils/
│   ├── crl_evolve.py                    # Core models and custom Trainers
│   ├── bert.py                          # Ablation variants
│   └── gmmv_latent.py                   # GMM-VAE latent layer
├── train/
│   ├── cell_identity/
│   │   ├── run_cellrefine.py            # Full fine-tuning
│   │   └── run_cellrefine_lora.py       # LoRA fine-tuning
│   ├── imputation/
│   │   ├── run_cellrefine.py
│   │   └── run_cellrefine_lora.py
│   └── perturbation_response/
│       ├── run_cellrefine.py
│       └── run_cellrefine_lora.py
├── figures/                             # README figures
├── ds_config.json                       # DeepSpeed ZeRO Stage 2 config
├── setup.py
└── requirements.txt
```

---

## Installation

GPU resources are required. Tested on NVIDIA A100 80GB GPUs (bfloat16; Ampere or newer).

```bash
git clone https://github.com/sachininw/CellRefine.git
cd CellRefine

conda create -n cellrefine python=3.10 -y
conda activate cellrefine

# Install PyTorch with CUDA 12.4 — adjust cu124 to match your driver
pip install "torch>=2.1.0" --index-url https://download.pytorch.org/whl/cu124

pip install .
```

> **Note:** `deepspeed` requires a C++ compiler. On most HPC clusters: `module load gcc`. On Ubuntu: `sudo apt-get install build-essential`.

### Download the base model

CellRefine uses [Geneformer-V2-104M](https://huggingface.co/ctheodoris/Geneformer) as its backbone.

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="ctheodoris/Geneformer",
    local_dir="checkpoints/base_model/Geneformer_104M/geneformer_pretrained",
    ignore_patterns=["*.md", "fine_tuned_models/*"],
)
```

---

## Data Preparation

CellRefine operates on data tokenized as HuggingFace `datasets`. Start from raw count matrices in `.h5ad` or `.loom` format.

**Required attributes:**
- `var["ensembl_id"]` — Ensembl gene ID per feature
- `obs["n_counts"]` — total UMI count per cell
- `obs["cell_type"]` — cell type label
- `obs["organ_major"]` — tissue of origin

```python
from tokenizer import TranscriptomeTokenizer

tk = TranscriptomeTokenizer(
    {"cell_id": "cell_id", "cell_type": "cell_type", "organ_major": "organ_major"},
    nproc=4,
)
tk.tokenize_data(
    data_directory="path/to/h5ad_files/",
    output_directory="data/tokenized/",
    output_prefix="liver",
    file_format="h5ad",
)
# → saves data/tokenized/liver.dataset
```

For perturbation response tasks, add perturbation metadata:

```python
tk = TranscriptomeTokenizer(
    {
        "cell_id": "cell_id", "cell_type": "cell_type", "organ_major": "organ_major",
        "perturbed": "perturbed", "control": "control",
    },
    nproc=4,
)
tk.tokenize_data("path/to/h5ad_files/", "data/tokenized/", "pbmc_pert", file_format="h5ad")
```

Marker-gene prototypes are tokenized with `tokenizer/tokenizer_markers.py` — see the module docstring for usage.

---

## Training

All scripts are launched with `deepspeed`. `ds_config.json` at the repo root (ZeRO Stage 2, bfloat16) is referenced automatically.

### Cell Identity Annotation

```bash
deepspeed --num_gpus=4 train/cell_identity/run_cellrefine.py \
    --organ            liver \
    --data_path        data/tokenized/liver.dataset \
    --marker_path      data/tokenized/liver_markers.dataset \
    --ckpt_cells       checkpoints/base_model/Geneformer_104M/geneformer_pretrained \
    --ckpt_markers     checkpoints/base_model/Geneformer_104M/geneformer_pretrained \
    --output_path      outputs/liver_cell_identity \
    --epochs           10 \
    --train_batchsize  12 \
    --test_batchsize   64 \
    --n_shot           100 \
    --seed             2024
```

**LoRA variant** (requires a prior CellRefine post-pretraining checkpoint):

```bash
deepspeed --num_gpus=4 train/cell_identity/run_cellrefine_lora.py \
    --organ            liver \
    --data_path        data/tokenized/liver_train.dataset \
    --data_path_test   data/tokenized/liver_test.dataset \
    --marker_path      data/tokenized/liver_markers.dataset \
    --base_ckpt        checkpoints/base_model/Geneformer_104M/geneformer_pretrained \
    --ckpt_cells       outputs/cellrefine_postpretrain/ \
    --ckpt_markers     checkpoints/base_model/Geneformer_104M/geneformer_pretrained \
    --output_path      outputs/liver_cell_identity_lora \
    --epochs           10
```

### Spatial Transcriptomics Imputation

```bash
deepspeed --num_gpus=4 train/imputation/run_cellrefine.py \
    --organ            liverst \
    --data_path        data/tokenized/liverst.dataset \
    --marker_path      data/tokenized/liverst_markers.dataset \
    --ckpt_cells       checkpoints/base_model/Geneformer_104M/geneformer_pretrained \
    --ckpt_markers     checkpoints/base_model/Geneformer_104M/geneformer_pretrained \
    --output_path      outputs/liverst_imputation \
    --epochs           10
```

### Gene Perturbation Response Prediction

```bash
deepspeed --num_gpus=4 train/perturbation_response/run_cellrefine.py \
    --organ            pbmc_pert \
    --data_path        data/tokenized/pbmc_pert.dataset \
    --marker_path      data/tokenized/pbmc_markers.dataset \
    --ckpt_cells       checkpoints/base_model/Geneformer_104M/geneformer_pretrained \
    --ckpt_markers     checkpoints/base_model/Geneformer_104M/geneformer_pretrained \
    --output_path      outputs/pbmc_perturbation \
    --epochs           10
```

---

## Key Arguments

| Argument | Description | Default |
|---|---|---|
| `--organ` | Tissue identifier; controls organ-specific class definitions | required |
| `--data_path` | Path to tokenized cell HF dataset (`.dataset` directory) | required |
| `--marker_path` | Path to tokenized marker-gene HF dataset | required |
| `--ckpt_cells` | Cell encoder checkpoint (HF model directory) | required |
| `--ckpt_markers` | Marker encoder checkpoint | required |
| `--output_path` | Output directory for models, logs, and evaluation | required |
| `--epochs` | Number of training epochs | 5 |
| `--train_batchsize` | Per-device training batch size | 12 |
| `--test_batchsize` | Per-device evaluation batch size | 64 |
| `--n_shot` | Samples per class (`100` = 80/20 split; other values = few-shot) | 100 |
| `--seed` | Random seed | 2024 |

**Supported organs:** `liver`, `liverst`, `colon`, `blood`, `pancreas`, `pbmc10k`, `pbmc_pert`, `myeloid`

---

## Outputs

Each run produces the following under `--output_path`:

```
output_path/
├── cell_encoder/            # Fine-tuned cell encoder (HuggingFace format)
├── marker_encoder/          # Fine-tuned marker encoder
├── class_splits.json        # Train/test class assignments and label mapping
├── training_logs.json       # Step-level loss and metric history
├── training_logs.csv
├── evaluation_metrics.json  # Accuracy, macro-F1, macro-recall; per-class breakdown
└── result_path.pt           # Cell and marker embeddings, logits, predictions
```

---

## Citation

If you use CellRefine in your research, please cite:

```bibtex
@article{weerasekara2026cellrefine,
  title   = {Prototype Guided Post-pretraining for Single-Cell Representation Learning},
  author  = {Weerasekara, Sachini and Darras, Natasha and Kamarthi, Sagar
             and Price, Colles and Isaacs, Jacqueline},
  journal = {arXiv preprint arXiv:2605.07938},
  year    = {2026},
  url     = {https://arxiv.org/abs/2605.07938}
}
```

---

## License

Released under the [Apache 2.0 License](LICENSE).
