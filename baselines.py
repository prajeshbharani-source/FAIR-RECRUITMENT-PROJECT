# ═══════════════════════════════════════════════════════════════════════════════
# evaluation/baselines.py
# Paper baselines (§5.1):
#   1. Sentence BERT       — no fine-tuning, no debiasing
#   2. Sentence BERT finetune — fine-tuned, no debiasing
#   3. INLP                — Iterative Null-space Projection [Ravfogel 2020]
# ═══════════════════════════════════════════════════════════════════════════════

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from sklearn.linear_model import LogisticRegression
from typing import List
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.config import SBERT_MODEL, MAX_SEQ_LEN
from models.sbert_model import mean_pool


class PlainSBERT:
    """
    Sentence BERT (All-MiniLM-L6-v2) with no fine-tuning or debiasing.
    Paper baseline §5.1.
    """

    def __init__(self, device: str = "cpu"):
        self.device    = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(SBERT_MODEL)
        self.model     = AutoModel.from_pretrained(SBERT_MODEL).to(self.device)
        self.model.eval()

    def encode(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        all_embs = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            enc   = self.tokenizer(
                batch, padding=True, truncation=True,
                max_length=MAX_SEQ_LEN, return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                out = self.model(**enc)
            emb = mean_pool(out.last_hidden_state, enc["attention_mask"])
            emb = F.normalize(emb, p=2, dim=-1)
            all_embs.append(emb.cpu().numpy())
        return np.vstack(all_embs)


class INLPDebiaser:
    """
    Iterative Null-space Projection (Ravfogel et al., 2020).
    Paper baseline §5.1.
    Iteratively projects embeddings onto the null-space of a
    sensitive-attribute classifier until the classifier reaches chance.
    """

    def __init__(self, n_iters: int = 35, threshold: float = 0.51):
        self.n_iters    = n_iters
        self.threshold  = threshold  # stop when acc ≤ threshold
        self.projections: List[np.ndarray] = []

    def _nullspace_proj(self, W: np.ndarray) -> np.ndarray:
        """P = I − V·Vᵀ  where V = right singular vectors of W."""
        _, _, Vt = np.linalg.svd(W, full_matrices=False)
        return np.eye(W.shape[1]) - Vt.T @ Vt

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.projections = []
        Xcurr = X.copy()
        for it in range(self.n_iters):
            clf = LogisticRegression(max_iter=1000, random_state=42)
            clf.fit(Xcurr, y)
            acc = clf.score(Xcurr, y)
            if acc <= self.threshold:
                print(f"    [INLP] Converged at iteration {it} (acc={acc:.3f})")
                break
            P = self._nullspace_proj(clf.coef_)
            self.projections.append(P)
            Xcurr = Xcurr @ P
        if not self.projections:
            self.projections.append(np.eye(X.shape[1]))

    def transform(self, X: np.ndarray) -> np.ndarray:
        Xp = X.copy()
        for P in self.projections:
            Xp = Xp @ P
        norms = np.linalg.norm(Xp, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        return Xp / norms

    def fit_transform(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        self.fit(X, y)
        return self.transform(X)
