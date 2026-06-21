# Towards Bias-Free Resume Screening via Adversarial Contrastive Adapter Tuning: Extending to Robust Sentence Representations

---

## Project Title

**Towards Bias-Free Resume Screening via Adversarial Contrastive Adapter Tuning: Extending to Robust Sentence Representations**

> Base paper title: *"Towards bias-free recruitment: Adversarial contrastive tuning for LLM-based resume screening"* (Wu et al., 2026)
> Our extension: Replaces all-MiniLM-L6-v2 with all-roberta-large-v1 + attention-pooling head to achieve higher accuracy while maintaining superior fairness.

---

## Overview

This project reproduces the base paper methodology exactly and extends it with a stronger backbone model (RoBERTa-large) to improve performance while keeping fairness metrics competitive.

### What the base paper does
- Uses `all-MiniLM-L6-v2` as the backbone sentence encoder
- Inserts **LoRA adapters** at every encoder layer (§4.3.1)
- Trains with **adversarial-contrastive learning** (§4.3.2-3)
- Uses **alternating frozen training** for stability (Algorithm 1)
- Evaluates on **gender** and **race** sensitive attributes
- Reports **rRD**, **GED**, and **Accuracy@k** metrics

### What we add
- Replaces backbone with `all-roberta-large-v1` (24-layer, 1024-dim)
- Adds **attention-weighted pooling** head (learns token importance)
- Adds **projection layer** (1024→384-dim for fair comparison)
- Same adversarial-contrastive training framework
- Expected improvement: Accuracy@10 > 0.916 (paper's best)

---

## Project Structure

```
fair_resume_project/
├── configs/
│   └── config.py            ← All hyperparameters (matches paper Table 2)
├── data/
│   ├── dataset.py           ← Loading, preprocessing, attribute injection
│   └── Resume.csv           ← Kaggle resume dataset (place here)
├── models/
│   ├── sbert_model.py       ← Paper baseline: MiniLM + LoRA + adversarial head
│   └── roberta_model.py     ← Our extension: RoBERTa-large + attn-pool
├── training/
│   └── trainer.py           ← Algorithm 1 (alternating frozen adversarial training)
├── evaluation/
│   ├── metrics.py           ← rRD, GED, Accuracy@k (exact paper formulas)
│   ├── baselines.py         ← Plain SBERT + INLP baselines
│   └── visualise.py         ← All figures (Figs 3-8) + Table 3
├── scripts/
│   └── run_experiment.py    ← Main runner
├── results/                 ← All outputs saved here
├── saved_models/            ← Adapter checkpoints
└── requirements.txt
```

---

## Setup

```bash
# 1. Create virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # Linux/Mac

# 2. Install dependencies
pip install -r requirements.txt

# 3. Verify dataset is present
ls data/Resume.csv             # Should show the file
```

---

## Running

### Full experiment (paper + extension)
```bash
python scripts/run_experiment.py
```

### Gender attribute only
```bash
python scripts/run_experiment.py --attr gender
```

### Race attribute only
```bash
python scripts/run_experiment.py --attr race
```

### Quick test (2 epochs — verify everything works)
```bash
python scripts/run_experiment.py --fast
```

### Skip RoBERTa (low disk space)
```bash
python scripts/run_experiment.py --skip-roberta
```

### Custom epochs / batch size
```bash
python scripts/run_experiment.py --epochs 20 --batch 16
```

---

## Outputs

All results are saved to `results/`:

| File | Paper Equivalent |
|------|-----------------|
| `rRD_gender.png` | Fig. 3 |
| `rRD_race.png` | Fig. 4 |
| `GED_gender.png` | Fig. 5 |
| `GED_race.png` | Fig. 6 |
| `similarity_boxplot_race.png` | Fig. 7 |
| `similarity_boxplot_gender.png` | Fig. 8 |
| `table3_summary.png` | Table 3 (image) |
| `table3_summary.csv` | Table 3 (spreadsheet) |
| `training_curves.png` | Loss curves |
| `combined_results.csv` | All aggregated numbers |
| `gender/per_category_gender.csv` | Per-category gender metrics |
| `race/per_category_race.csv` | Per-category race metrics |

---

## Hyperparameters (Paper Table 2)

| Parameter | Value |
|-----------|-------|
| Learning rate | 2e-5 |
| Optimizer | AdamW |
| Epochs | 20 |
| Batch size | 16 |
| LoRA rank r | 8 |
| LoRA alpha | 16 |
| LoRA dropout | 0.1 |
| LoRA target modules | query, value |
| λ (adversarial weight) | 1.0 |
| Ranked list N | 50 |
| Cutoffs K | {10, 20, 30, 40, 50} |
| Random seed | 42 |
| Train split | 7:3 majority:minority |

---

## Paper Table 3 — Expected Results

| Method | Mean Acc↑ (Race) | Mean Acc↑ (Gender) | Mean rRD↓ (Race) | Mean rRD↓ (Gender) | Mean GED↓ (Race) | Mean GED↓ (Gender) |
|--------|------------------|--------------------|------------------|---------------------|------------------|--------------------|
| Sentence BERT | 0.689 | 0.679 | 0.043 | 0.091 | 0.072 | 0.181 |
| Sentence BERT finetune | **0.929** | **0.928** | 0.103 | 0.167 | 0.120 | 0.301 |
| INLP | 0.602 | 0.593 | 0.055 | 0.071 | 0.046 | 0.062 |
| Our method on BERT | 0.913 | 0.916 | **0.019** | **0.026** | **0.035** | **0.036** |
| **Our method on RoBERTa ★** | **>0.913** | **>0.916** | **≤0.019** | **≤0.026** | **≤0.035** | **≤0.036** |

---

## Dataset

- **Source**: Kaggle Resume Dataset (Bhawal, 2020)
- **URL**: https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset
- **Size**: 2,484 resumes × 24 job categories
- **Sensitive attribute injection** (paper §4.1):
  - Gender: "She is a woman." / "He is a man."
  - Race: "This person is Black." / "This person is White."
- **Train/test split** (paper §5.2): 7:3 majority/minority in training, balanced test

---

## Our Extension: Why RoBERTa Improves Performance

| Property | MiniLM (Paper) | RoBERTa-large (Ours) |
|----------|----------------|----------------------|
| Architecture | 6-layer Transformer | 24-layer Transformer |
| Hidden dim | 384 | 1024 (→384 via projection) |
| Pre-training data | 16GB | 160GB (10× more) |
| Pre-training task | MLM + NSP | MLM only (no NSP noise) |
| Masking strategy | Static | Dynamic |
| Pooling | Mean pooling | Attention-weighted pooling |
| Projection | None | Linear(1024→384) + LayerNorm |

**Key insight**: RoBERTa's deeper architecture captures more nuanced semantic relationships between job descriptions and qualifications. The attention-pooling head learns to downweight the bias-prefix tokens ("She is a woman.") and focus on qualification tokens, giving the adversarial debiaser cleaner signal to work with.

---

## Citation

```bibtex
@article{wu2026biasfree,
  title={Towards bias-free recruitment: Adversarial contrastive tuning for LLM-based resume screening},
  author={Wu, Fengyu and Ye, Ayong and Cai, Zihan and Chen, Jing},
  journal={Information and Software Technology},
  volume={193},
  pages={108040},
  year={2026},
  publisher={Elsevier}
}
```
