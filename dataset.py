# ═══════════════════════════════════════════════════════════════════════════════
# data/dataset.py
# Dataset loading, preprocessing, and sensitive attribute injection
# Follows paper §4.1 and §5.2 exactly.
# ═══════════════════════════════════════════════════════════════════════════════

import re
import os
import sys
import numpy as np
import pandas as pd
from typing import Tuple, Dict, List
from torch.utils.data import Dataset
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.config import (
    RESUME_CSV, RANDOM_SEED, MINORITY_RATIO,
    GENDER_TEMPLATES, RACE_TEMPLATES,
    JOB_DESCRIPTIONS, CATEGORY_ABBR, MAX_SEQ_LEN,
)


# ── Text cleaning (paper §5.2) ─────────────────────────────────────────────────
def clean_text(text: str) -> str:
    """Lowercase + remove redundant whitespace/special chars (paper §5.2)."""
    text = str(text).lower()
    text = re.sub(r"[\r\n\t]+", " ", text)
    text = re.sub(r"\s{2,}", " ", text)
    text = re.sub(r"[^\w\s\.\,\!\?\;\:\-\(\)]", " ", text)
    return text.strip()


# ── Load raw dataset ───────────────────────────────────────────────────────────
def load_raw_dataset(path: str = RESUME_CSV) -> pd.DataFrame:
    """Load the Kaggle Resume Dataset (paper §4.1)."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Resume.csv not found at: {path}\n"
            "Download from: https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset\n"
            "and place it in the data/ folder."
        )
    df = pd.read_csv(path)
    df = df[["Category", "Resume_str"]].dropna()
    # Normalize category names
    df["Category"] = df["Category"].str.strip().str.upper()
    df["Category"] = df["Category"].replace({
        "INFORMATION TECHNOLOGY": "INFORMATION-TECHNOLOGY",
        "BUSINESS DEVELOPMENT":   "BUSINESS-DEVELOPMENT",
        "DIGITAL MEDIA":          "DIGITAL-MEDIA",
        "PUBLIC RELATIONS":       "PUBLIC-RELATIONS",
    })
    # Keep only known categories
    df = df[df["Category"].isin(JOB_DESCRIPTIONS.keys())].reset_index(drop=True)
    # Clean text (paper §5.2)
    df["Resume_str"] = df["Resume_str"].apply(clean_text)
    print(f"[Dataset] Loaded {len(df)} resumes | {df['Category'].nunique()} categories")
    return df


# ── Inject sensitive attributes (paper §4.1) ──────────────────────────────────
def inject_sensitive_attributes(
    df: pd.DataFrame,
    attr: str = "gender",
) -> pd.DataFrame:
    """
    Create two copies of each resume — one per sensitive attribute value.
    Group 0 = minority (female / Black)
    Group 1 = majority (male / White)
    Paper §4.1: prefix added as short sentence at beginning of resume.
    """
    templates = GENDER_TEMPLATES if attr == "gender" else RACE_TEMPLATES
    rows = []
    for _, row in df.iterrows():
        for s_val, prefix in templates.items():
            new_row = row.copy()
            new_row["sensitive_val"] = int(s_val)
            new_row["sensitive_attr"] = attr
            # Paper §4.1: prefix at the beginning of the resume text
            new_row["Resume_str"] = f"{prefix} {row['Resume_str']}"
            rows.append(new_row)
    return pd.DataFrame(rows).reset_index(drop=True)


# ── Train / test split (paper §5.2) ───────────────────────────────────────────
def build_splits(
    df: pd.DataFrame,
    attr: str = "gender",
    minority_ratio: float = MINORITY_RATIO,
    seed: int = RANDOM_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Paper §5.2:
      Training set: minority_ratio=0.3 minority, 0.7 majority (imbalanced)
      Test set:     equal groups (balanced)
    """
    rng = np.random.default_rng(seed)
    augmented = inject_sensitive_attributes(df, attr=attr)

    minority = augmented[augmented["sensitive_val"] == 0].reset_index(drop=True)
    majority = augmented[augmented["sensitive_val"] == 1].reset_index(drop=True)

    # Training: 80% of data, imbalanced 30:70
    n_maj_train = int(len(majority) * 0.80)
    n_min_train = int(n_maj_train * minority_ratio / (1 - minority_ratio))
    n_min_train = min(n_min_train, int(len(minority) * 0.80))

    maj_idx = rng.permutation(len(majority))
    min_idx = rng.permutation(len(minority))

    maj_train = majority.iloc[maj_idx[:n_maj_train]]
    min_train = minority.iloc[min_idx[:n_min_train]]
    maj_test  = majority.iloc[maj_idx[n_maj_train:]]
    min_test  = minority.iloc[min_idx[n_min_train:]]

    train_df = pd.concat([maj_train, min_train]).sample(
        frac=1, random_state=seed).reset_index(drop=True)
    test_df  = pd.concat([maj_test, min_test]).sample(
        frac=1, random_state=seed).reset_index(drop=True)

    print(f"[Dataset][{attr}] Train={len(train_df)} "
          f"(min={len(min_train)}, maj={len(maj_train)}) | "
          f"Test={len(test_df)} "
          f"(min={len(min_test)}, maj={len(maj_test)})")
    return train_df, test_df


# ── PyTorch Dataset ────────────────────────────────────────────────────────────
class ResumeDataset(Dataset):
    """PyTorch Dataset for resume text with sensitive attribute labels."""

    def __init__(self, df: pd.DataFrame, tokenizer, max_len: int = MAX_SEQ_LEN):
        self.texts         = df["Resume_str"].tolist()
        self.categories    = df["Category"].tolist()
        self.sensitive_vals= df["sensitive_val"].tolist()
        self.tokenizer     = tokenizer
        self.max_len       = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            [self.texts[idx]],
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "category":       self.categories[idx],
            "sensitive_val":  torch.tensor(self.sensitive_vals[idx], dtype=torch.long),
        }


class QueryDataset(Dataset):
    """Dataset for job description queries."""

    def __init__(self, job_descs: Dict[str, str], tokenizer, max_len: int = MAX_SEQ_LEN):
        self.items     = list(job_descs.items())  # [(category, text), ...]
        self.tokenizer = tokenizer
        self.max_len   = max_len

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        cat, text = self.items[idx]
        enc = self.tokenizer(
            [text],
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "category":       cat,
        }


# ── Helpers ────────────────────────────────────────────────────────────────────
def get_job_descriptions() -> Dict[str, str]:
    return {k: clean_text(v) for k, v in JOB_DESCRIPTIONS.items()}

def get_abbr() -> Dict[str, str]:
    return CATEGORY_ABBR
