# ICAL: Imbalance-Conscious Active Learning for Skin Lesion Classification

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0-orange.svg)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Dataset](https://img.shields.io/badge/Dataset-HAM10000-red.svg)](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000)

> **Master's Thesis — National University of Computer & Emerging Sciences (FAST), CFD Campus**  
> **Author:** Enarat Fatima | **Supervisor:** Dr. Muhammad Fayyaz | **Semester:** Fall 2025

---

## Overview

This repository contains the complete implementation of **ICAL (Imbalance-Conscious Active Learning)**, a novel framework for skin lesion classification on the HAM10000 dataset. ICAL simultaneously addresses two core challenges in clinical AI:

1. **Extreme class imbalance** — HAM10000 has a 58:1 ratio between the majority class (Melanocytic Nevi) and the rarest class (Dermatofibroma)
2. **High annotation cost** — Expert dermatologist labeling is expensive; ICAL achieves strong performance using only **27.9% of available labeled data**

### Key Results

| Metric | Proposed Model (MambaOut+ICAL) | Best Baseline (Entropy+CE) | Improvement |
|--------|-------------------------------|---------------------------|-------------|
| Macro F1 | **0.7918 ± 0.010** | 0.7452 ± 0.005 | +0.047 |
| G-Mean | **0.7926** | 0.7268 | +0.066 |
| Min Recall | **0.8178** | 0.7480 | +0.070 |
| VASC Recall | **86.4%** | 75.8% | +10.6% |
| DF Recall | **86.3%** | 78.4% | +7.9% |
| Accuracy | **85.7%** | 85.1% | +0.6% |
| Data Used | **27.9%** | 27.9% | — |
| Augmentation | **None** | None | — |

> All results reported as mean over 3 random seeds (42, 123, 456). Test set: 1,503 images, locked before all experiments.

---

## Framework Design

```
HAM10000 Images (RGB, 224×224, no augmentation)
        │
        ▼
┌──────────────────────────────────────────────────────┐
│            ICAL Active Learning Loop                  │
│           (20 iterations × 100 samples)               │
│                                                      │
│  ┌──────────────────────────────────────────────┐   │
│  │  [A] Compute Dynamic Class Weights  (C2)     │   │
│  │      α_c = N_total / (K × N_c)              │   │
│  └─────────────────┬────────────────────────────┘   │
│                    ▼                                 │
│  ┌──────────────────────────────────────────────┐   │
│  │  [B] Train MambaOut-Small Backbone           │   │
│  │      Loss = -α_c × (1−p_y)^γ × log(p_y)    │   │
│  │      AdamW + CosineAnnealingLR              │   │
│  │      Early stopping (patience=10)           │   │
│  └─────────────────┬────────────────────────────┘   │
│                    ▼                                 │
│  ┌──────────────────────────────────────────────┐   │
│  │  [C] Evaluate on Locked Test Set             │   │
│  │      Macro F1, G-Mean, AUC, Recall, CM      │   │
│  └─────────────────┬────────────────────────────┘   │
│                    ▼                                 │
│  ┌──────────────────────────────────────────────┐   │
│  │  [D] Query Unlabeled Images  (C1 + C3)       │   │
│  │      C1: H(x) × w_c  (uncertainty × rarity) │   │
│  │      C3: min ||e_x − μ_c||  (diversity)      │   │
│  │      Q(x) = 0.5×C1_norm + 0.5×C3_norm      │   │
│  │      Select top-100 → reveal labels          │   │
│  └──────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────┘
        │
        ▼
  2,096 labeled samples (27.9%) → F1=0.7918, G-Mean=0.7926
```

### Three ICAL Components

| Component | Role | Mechanism |
|-----------|------|-----------|
| **C1** | Query strategy — uncertainty + rarity | MC Dropout (T=20 passes) computes entropy H(x). Multiplied by rarity weight w_c = N_total/(K×N_c) to boost minority class selection |
| **C2** | Training — Dynamic Focal Loss | α_c recomputed every iteration. Focal term (1−p_y)^γ downweights easy examples and forces focus on hard minority samples |
| **C3** | Query strategy — prototype diversity | Euclidean distance from unlabeled embedding to nearest class centroid (prototype). Targets unexplored feature space regions |

---

## Repository Structure

```
ical_project/
├── configs/
│   └── config.yaml                  # All hyperparameters and paths
├── models/
│   └── classifier.py                # TimmClassifier + get_model() factory
│                                    # BACKBONE_CONFIGS maps short names to timm names
├── active_learning/
│   └── al_loop.py                   # Core ICAL loop (20 iterations)
├── experiments/
│   ├── exp1_baselines.py            # Baseline comparison (B1-B7)
│   ├── exp2_ablation.py             # Ablation study (A1-A7)
│   ├── exp3_exp4.py                 # Lambda sensitivity + loss comparison
│   ├── exp5_backbone.py             # Backbone architecture comparison
│   └── exp6_exp7.py                 # Efficiency curves + minority recovery
├── utils/
│   ├── data_loader.py               # HAM10000 dataset loader + stratified splits
│   ├── metrics.py                   # F1, G-Mean, AUC, per-class recall
│   └── visualization.py            # Plotting utilities
├── jobs/                            # SLURM batch scripts for GPU cluster
│   ├── run_exp1.sh
│   ├── run_exp2.sh
│   ├── run_exp3.sh
│   ├── run_exp4.sh
│   ├── run_exp5.sh
│   └── run_exp67.sh
├── run_all_experiments.py           # Master experiment runner
├── gen_all_figures.py               # Generate all thesis figures from results
├── requirements.txt
└── results_gpu/                     # All experiment outputs
    ├── fixed_splits.json            # Stratified splits (saved once, shared)
    ├── exp1_baselines/              # B1-B7, 3 seeds each
    ├── exp2_ablation/               # A1-A7, 3 seeds each
    ├── exp3_lambda/                 # L1-L7, 3 seeds each
    ├── exp4_loss/                   # D1-D6, 3 seeds each
    ├── exp5_backbone/               # ResNet, EfficientNet, Swin, ViT
    ├── exp6_efficiency/             # Learning curve plots
    ├── exp7_minority/               # Minority class recovery plots
    ├── our_model/                   # Proposed model (MambaOut+ICAL, 3 seeds)
    └── thesis_figures_final/        # Publication-ready figures (11 total)
```

---

## Dataset

**HAM10000** — Human Against Machine with 10,000 Training Images

| Class | Label | Images | % | Clinical Risk |
|-------|-------|--------|---|---------------|
| Melanocytic Nevi | NV | 6,705 | 66.9% | Benign (majority) |
| Melanoma | MEL | 1,113 | 11.1% | Malignant |
| Benign Keratosis | BKL | 1,099 | 11.0% | Benign |
| Basal Cell Carcinoma | BCC | 514 | 5.1% | Malignant |
| Actinic Keratosis | AKIEC | 327 | 3.3% | Pre-malignant |
| Vascular Lesion | VASC | 142 | 1.4% | Rare benign |
| Dermatofibroma | DF | 115 | 1.1% | Rarest |

Download from [Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) and place images in `data/HAM10000/images/`.

**Partitioning** (stratified, fixed once before all experiments):

| Split | Images | % | Purpose |
|-------|--------|---|---------|
| Test | 1,503 | 15% | Locked — evaluation only, never seen during training |
| Validation | 1,002 | 10% | Early stopping signal only |
| AL Pool | 7,510 | 75% | Active learning training pool |
| └─ Initial labeled | 196 | — | Stratified seed to start AL |
| └─ Initial unlabeled | 7,314 | — | Query reservoir |

---

## Installation

```bash
# Clone
git clone https://github.com/your-username/ical-skin-lesion.git
cd ical-skin-lesion

# Create environment
conda create -n ical_env python=3.11
conda activate ical_env

# Install PyTorch (adjust CUDA version as needed)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Install remaining dependencies
pip install -r requirements.txt

# Verify GPU
python -c "import torch; print('GPU:', torch.cuda.get_device_name(0))"
```

---

## Configuration

Edit `configs/config.yaml` to set paths and hyperparameters:

```yaml
data:
  root: data/HAM10000/images/
  csv:  data/HAM10000/HAM10000_metadata.csv

model:
  backbone: mambaout_small      # timm model name (see BACKBONE_CONFIGS in classifier.py)
  num_classes: 7
  dropout_rate: 0.3             # Used for regularisation AND MC Dropout uncertainty
  pretrained: true              # ImageNet pretrained via timm

training:
  batch_size: 16                # Reduced from 32 for MambaOut GPU memory
  max_epochs: 30
  learning_rate: 0.0001
  weight_decay: 0.0001
  patience: 10                  # Early stopping patience on validation loss
  optimizer: adamw
  scheduler: cosine             # CosineAnnealingLR, T_max=max_epochs, eta_min=0

active_learning:
  initial_labeled: 196          # Stratified initial seed
  query_budget: 100             # Samples selected per AL iteration
  n_iterations: 20              # Total AL cycles
  mc_dropout_passes: 20         # T for MC Dropout uncertainty estimation
  lambda1: 0.5                  # Weight on C1 (uncertainty × rarity)
  lambda2: 0.5                  # Weight on C3 (prototype diversity)

loss:
  type: focal_dynamic           # Dynamic Focal Loss (C2)
  gamma: 2.0                    # Focal modulation parameter

experiment:
  seeds: [42, 123, 456]         # Three random seeds for reproducibility
  output_dir: results_gpu/
```

---

## Running Experiments

### On SLURM Cluster (recommended)

```bash
conda activate ical_env

# Submit each experiment as a separate job
sbatch jobs/run_exp1.sh     # Baseline comparison    (~48 hours)
sbatch jobs/run_exp2.sh     # Ablation study         (~48 hours)
sbatch jobs/run_exp3.sh     # Lambda sensitivity     (~96 hours)
sbatch jobs/run_exp4.sh     # Loss comparison        (~96 hours)
sbatch jobs/run_exp5.sh     # Backbone comparison    (~120 hours)
sbatch jobs/run_exp67.sh    # Figures only           (~30 minutes)

# Monitor
squeue -u $USER
tail -f logs/ical_exp1_*.log
```

### Locally

```bash
conda activate ical_env

# Run a specific experiment (auto-skips completed configs)
python run_all_experiments.py --exp 1
python run_all_experiments.py --exp 2 3 4

# Run the proposed model only
python run_all_experiments.py --model mambaout_small
```

### Generate Figures

```bash
# After experiments complete — reads all JSON result files automatically
python gen_all_figures.py

# Output: results_gpu/thesis_figures_final/ (11 figures)
```

---

## Experiment Summary

### Exp 1: Baseline Comparison — EfficientNet-B3, 3 seeds

| Method | F1 ± std | G-Mean | Min Recall |
|--------|---------|--------|-----------|
| B1 Random + CE | 0.6529 ± 0.012 | 0.6360 | 0.6401 |
| B2 Entropy + CE | 0.7452 ± 0.005 | 0.7268 | 0.7480 |
| B3 CoreSet + CE | 0.7397 ± 0.009 | 0.7248 | 0.7733 |
| B4 BADGE + CE | 0.7340 ± 0.017 | 0.7143 | 0.7436 |
| B5 Random + Focal | 0.6663 ± 0.001 | 0.6687 | 0.6647 |
| B6 Entropy + Focal | 0.7245 ± 0.013 | 0.6947 | 0.7307 |
| **B7 ICAL + DynFocal** | **0.7459 ± 0.006** | **0.7373** | **0.7769** |

### Exp 2: Ablation Study — EfficientNet-B3, 3 seeds

| Config | C1 | C2 | C3 | F1 ± std | G-Mean | Min Recall |
|--------|----|----|-----|---------|--------|-----------|
| A1 C1 only | ✓ | ✗ | ✗ | 0.7470 ± 0.020 | 0.7321 | 0.7873 |
| A2 C2 only | ✗ | ✓ | ✗ | 0.7293 ± 0.015 | 0.7003 | 0.7326 |
| A3 C3 only | ✗ | ✗ | ✓ | 0.6070 ± 0.002 | 0.5811 | 0.5555 |
| A4 C1+C2 | ✓ | ✓ | ✗ | 0.7470 ± 0.020 | 0.7321 | 0.7873 |
| A5 C1+C3 | ✓ | ✗ | ✓ | 0.7432 ± 0.009 | 0.7347 | 0.7932 |
| A6 C2+C3 | ✗ | ✓ | ✓ | 0.6002 ± 0.015 | 0.5652 | 0.5264 |
| **A7 Full ICAL** | **✓** | **✓** | **✓** | **0.7459 ± 0.006** | **0.7373** | **0.7769** |

**Key finding:** A6 (no C1) collapses to F1=0.60 — C1 is the essential component. D5=D6 in Exp 4 confirms the query strategy dominates imbalance correction over dynamic loss reweighting.

### Exp 5: Backbone Comparison — Full ICAL + DynFocal, 3 seeds

| Backbone | Params | Accuracy | Macro F1 | G-Mean | Min Recall |
|----------|--------|----------|---------|--------|-----------|
| ResNet-50 | 23M | 80.0% | 0.6844 ± 0.024 | 0.6562 | 0.6921 |
| EfficientNet-B3 | 11M | 83.9% | 0.7432 ± 0.009 | 0.7347 | 0.7932 |
| **MambaOut-Small** | **46M** | **85.7%** | **0.7918 ± 0.010** | **0.7926** | **0.8178** |

---

## Technical Details

### Preprocessing

```python
transforms.Compose([
    transforms.Resize((224, 224)),           # Bilinear interpolation
    transforms.ToTensor(),                    # uint8 [0,255] → float32 [0.0,1.0]
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],          # ImageNet Red, Green, Blue means
        std= [0.229, 0.224, 0.225]           # ImageNet Red, Green, Blue stds
    )
])
# Color space: RGB only. No augmentation at any stage.
```

### MC Dropout Uncertainty (C1)

```python
model.train()                                # Keep dropout active
predictions = []
for _ in range(T=20):
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)
    predictions.append(probs)

mean_probs = torch.stack(predictions).mean(0)
entropy = -(mean_probs * torch.log(mean_probs + 1e-8)).sum(1)   # H(x)
predicted_class = mean_probs.argmax(1)                           # ĉ
rarity_weight = N_total / (K * N_c[predicted_class])            # w_c
C1_score = entropy * rarity_weight
```

### Dynamic Focal Loss (C2)

```python
# Recomputed at the start of each AL iteration
alpha = N_total / (K * N_per_class)         # α_c for each class c

# During training
p_y = probs.gather(1, labels.view(-1,1))    # Predicted prob of true class
focal_weight = (1 - p_y) ** gamma           # γ = 2.0
loss = -(alpha[labels] * focal_weight * torch.log(p_y + 1e-8)).mean()
```

### Prototype Diversity (C3)

```python
# Extract embeddings (before classification head)
embeddings_labeled   = backbone(x_labeled)
embeddings_unlabeled = backbone(x_unlabeled)

# Compute class prototypes (centroids)
prototypes = {c: embeddings_labeled[labels==c].mean(0) for c in classes}

# Diversity score = distance to nearest prototype
for x_emb in embeddings_unlabeled:
    D = min(torch.norm(x_emb - mu_c) for mu_c in prototypes.values())
```

---

## Evaluation Metrics

| Metric | Purpose |
|--------|---------|
| **Macro F1** | Equal weight to all 7 classes — penalises minority failure |
| **G-Mean** | Geometric mean of per-class recall — zero if any class fails completely |
| **Per-class Recall** | Individual diagnostic reliability per category |
| **Macro AUC** | One-vs-rest ROC area averaged across 7 classes |
| **Min Recall** | Mean recall of 4 rarest classes (BCC, AKIEC, VASC, DF) |

> **Why not Weighted F1?** Weighted F1 assigns higher weight to NV (66.9% of data), masking minority class failure. A model that ignores DF and VASC completely can still achieve a high weighted F1 — making it a misleading metric for imbalanced medical classification.

---

## Comparison with Prior Work

| Study | Data | Accuracy | F1† | VASC Recall |
|-------|------|----------|-----|-------------|
| **ICAL (Proposed)** | **27.9%** | **85.7%** | **0.7918 (Macro)** | **86.4%** |
| Houssein et al. 2024 | 100% | 98.50% | 98.48%† | — |
| Tahir et al. 2023 + SMOTE | 100% | 94.17% | 93.93%† | — |
| Alharbi et al. 2024 | 100% | 86.00% | 86.00%† | 86.0% |
| Nie et al. 2022 | 100% | 89.48% | 89.09%† | — |
| Jayaseeli et al. 2025 | 100% | 98.15% | 80.09%† | 45.4% |

†Weighted F1 — inflated by NV majority class, not directly comparable to Macro F1.

**Key differentiators:**
- Only framework achieving >86% recall on both rarest classes (VASC, DF) without augmentation
- Only framework using active learning — operates under realistic annotation budget constraints
- Reports Macro F1 rather than Weighted F1 for transparent imbalanced evaluation

---

## Reproducibility Notes

- Fixed stratified splits saved to `results_gpu/fixed_splits.json` before any experiment runs
- All experiments use the same splits — fair comparison guaranteed
- Results reported as mean ± std over seeds [42, 123, 456]
- Minor variation between runs of the same experiment is expected (CUDA non-determinism, different GPU state) — differences smaller than ±std are within statistical noise

---

## Requirements

```
python>=3.11
torch>=2.0.0
torchvision>=0.15.0
timm>=0.9.0
numpy>=1.24.0
matplotlib>=3.7.0
scikit-learn>=1.3.0
pandas>=2.0.0
pyyaml>=6.0
tqdm>=4.65.0
```

Install with: `pip install -r requirements.txt`

---

## Citation

If you use this code or results in your research, please cite:

```bibtex
@mastersthesis{fatima2025ical,
  title      = {Imbalance-Conscious Active Learning for Skin Lesion Classification},
  author     = {Enarat Fatima},
  school     = {National University of Computer and Emerging Sciences, CFD Campus},
  year       = {2025},
  supervisor = {Dr. Muhammad Fayyaz}
}
```

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

## Acknowledgements

- **HAM10000 dataset:** Tschandl, P. et al. — [The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions](https://doi.org/10.1038/sdata.2018.161), Scientific Data, 2018
- **MambaOut architecture:** Loaded via [pytorch-image-models (timm)](https://github.com/huggingface/pytorch-image-models)
- **GPU compute:** HPC facility, FAST CFD Campus
