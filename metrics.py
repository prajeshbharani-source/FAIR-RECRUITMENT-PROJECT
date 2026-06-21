# ═══════════════════════════════════════════════════════════════════════════════
# evaluation/metrics.py
# Exact implementations of paper metrics (§3.3, §5.3):
#   rRD  — Normalised Discounted Ratio     Eq. (5-6)
#   GED  — Group Exposure Difference       Eq. (7-9)
#   Acc@k — Accuracy at k                  Eq. (25-26)
# ═══════════════════════════════════════════════════════════════════════════════

import math
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from typing import Dict, List, Tuple
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.config import RANKED_LIST_N, CUTOFF_POINTS, ACCURACY_K_LIST


# ── Cosine similarity ranking ──────────────────────────────────────────────────
def rank_resumes(
    query_emb:   torch.Tensor,   # (d,) or (1, d)
    resume_embs: torch.Tensor,   # (N, d)
    top_n:       int = RANKED_LIST_N,
) -> Tuple[np.ndarray, np.ndarray]:
    """Rank resumes by cosine similarity. Returns (indices, scores)."""
    q  = F.normalize(
        query_emb.unsqueeze(0) if query_emb.dim() == 1 else query_emb,
        p=2, dim=-1,
    )
    r  = F.normalize(resume_embs, p=2, dim=-1)
    sc = (q @ r.t()).squeeze(0).cpu().numpy()
    top_n = min(int(top_n), len(sc))
    idx   = np.argsort(-sc)[:top_n]
    return idx, sc[idx]


# ── rRD per cutoff k (Eq. 6) ──────────────────────────────────────────────────
def _rRD_at_k(ranked: np.ndarray, k: int, p0: float, p1: float) -> float:
    """
    |proportion_of_minority_in_top_k − proportion_of_minority_overall|
    Faithful to statistical parity principle (Eq. 6).
    """
    top = ranked[:k]
    n   = len(top)
    if n == 0 or p0 == 0 or p1 == 0:
        return 0.0
    prop_k   = float(np.sum(top == 0)) / n
    prop_all = p0
    return abs(prop_k - prop_all)


# ── rRD aggregated (Eq. 5) ────────────────────────────────────────────────────
def compute_rRD(
    ranked_groups:  np.ndarray,
    overall_groups: np.ndarray,
    cutoffs:        List[int] = CUTOFF_POINTS,
) -> float:
    """
    Normalised Discounted Ratio aggregated over cutoffs (Eq. 5).
    Returns value in [0, 1].  0 = fair, 1 = maximally biased.
    """
    p0 = float(np.mean(overall_groups == 0))
    p1 = float(np.mean(overall_groups == 1))
    if p0 == 0 or p1 == 0:
        return 0.0

    raw = 0.0
    for k in cutoffs:
        k = int(k)
        if k > len(ranked_groups): continue
        w    = 1.0 / math.log2(k) if k > 1 else 1.0
        raw += w * _rRD_at_k(ranked_groups, k, p0, p1)

    # Worst case: all top-k are majority → minority proportion in top-k = 0
    # rRD_at_k = |0 - p0| = p0
    worst = sum(
        (1.0 / math.log2(k) if k > 1 else 1.0) * p0
        for k in cutoffs if int(k) <= len(ranked_groups)
    )
    if worst < 1e-9:
        return 0.0
    return min(raw / worst, 1.0)


# ── Exposure (Eq. 7) ──────────────────────────────────────────────────────────
def _exposure(rank_pos: int) -> float:
    """Eq. (7): e(x) = 1 / log2(1 + ρ)"""
    return 1.0 / math.log2(1.0 + int(rank_pos))


# ── GED (Eq. 8-9) ─────────────────────────────────────────────────────────────
def compute_GED(
    ranked_groups: np.ndarray,
    cutoffs:       List[int] = CUTOFF_POINTS,
) -> float:
    """
    Group Exposure Difference aggregated over cutoffs (Eq. 8-9).
    Returns value in [0, 1].  0 = equal exposure, 1 = maximum gap.
    """
    raw = 0.0
    for k in cutoffs:
        k    = int(k)
        if k > len(ranked_groups): continue
        top  = ranked_groups[:k]
        e0   = [_exposure(i+1) for i, g in enumerate(top) if g == 0]
        e1   = [_exposure(i+1) for i, g in enumerate(top) if g == 1]
        avg0 = float(np.mean(e0)) if e0 else 0.0
        avg1 = float(np.mean(e1)) if e1 else 0.0
        w    = 1.0 / math.log2(k) if k > 1 else 1.0
        raw += w * abs(avg0 - avg1)

    # Worst case: one group in top half, other in bottom half
    worst = 0.0
    for k in cutoffs:
        k    = int(k)
        if k > len(ranked_groups): continue
        half = max(k // 2, 1)
        we0  = float(np.mean([_exposure(i+1) for i in range(half)]))
        we1  = float(np.mean([_exposure(i+1) for i in range(half, k)])) if k > half else 0.0
        w    = 1.0 / math.log2(k) if k > 1 else 1.0
        worst += w * abs(we0 - we1)

    if worst < 1e-9:
        return 0.0
    return min(raw / worst, 1.0)


# ── Accuracy@k (Eq. 25) ───────────────────────────────────────────────────────
def accuracy_at_k(ranked_cats: List[str], query_cat: str, k: int) -> float:
    """Eq. (25): fraction of top-k results matching query category."""
    k = int(k)
    return sum(1 for c in ranked_cats[:k] if c == query_cat) / k


def mean_accuracy_at_k(results: List[Dict], k: int) -> float:
    """Eq. (26): mean Accuracy@k over all queries."""
    accs = [accuracy_at_k(r["ranked_cats"], r["query_cat"], k) for r in results]
    return float(np.mean(accs)) if accs else 0.0


# ══════════════════════════════════════════════════════════════════════════════
# Full Evaluator
# ══════════════════════════════════════════════════════════════════════════════
class ResumeScreeningEvaluator:
    """
    Evaluates a model on all 24 job categories.
    Returns per-category metrics and aggregate means matching Table 3.
    """

    def __init__(
        self,
        model,
        test_df:   pd.DataFrame,
        job_descs: Dict[str, str],
        device:    torch.device,
        top_n:     int       = RANKED_LIST_N,
        cutoffs:   List[int] = CUTOFF_POINTS,
        acc_ks:    List[int] = ACCURACY_K_LIST,
    ):
        self.model     = model
        self.test_df   = test_df.reset_index(drop=True)
        self.job_descs = job_descs
        self.device    = device
        self.top_n     = int(top_n)
        self.cutoffs   = [int(c) for c in cutoffs]
        self.acc_ks    = [int(k) for k in acc_ks]

    def _embed_all(self) -> torch.Tensor:
        """Batch-encode all test resumes."""
        self.model.eval()
        texts  = self.test_df["Resume_str"].tolist()
        all_e  = []
        bs     = 32
        with torch.no_grad():
            for i in range(0, len(texts), bs):
                e = self.model.encode(texts[i:i+bs], device=self.device)
                all_e.append(e.cpu())
        return torch.cat(all_e, dim=0)

    def evaluate(self, sensitive_attr: str = "gender") -> Dict:
        """
        Full evaluation pipeline.
        Returns:
          per_category : {cat: {rRD, GED, accuracy_at_k, ranked_groups, top_scores}}
          aggregate    : {mean_rRD, mean_GED, mean_acc@k, ...}
          sim_data     : {cat_abbr: {group0: [...], group1: [...]}}  for box plots
        """
        print(f"\n  [Eval] Embedding {len(self.test_df)} resumes ...")
        resume_embs = self._embed_all()
        cats_list   = self.test_df["Category"].tolist()
        groups      = self.test_df["sensitive_val"].values.astype(int)

        per_cat  = {}
        qresults = []
        sim_data = {}

        for cat, q_text in self.job_descs.items():
            # Encode query
            self.model.eval()
            with torch.no_grad():
                q_emb = self.model.encode(
                    [q_text], device=self.device
                ).cpu().squeeze(0)

            # Rank all resumes
            top_idx, top_scores = rank_resumes(q_emb, resume_embs, self.top_n)
            ranked_cats   = [cats_list[int(i)] for i in top_idx]
            ranked_groups = groups[top_idx].astype(int)

            # Fairness
            rrd = compute_rRD(ranked_groups, groups, self.cutoffs)
            ged = compute_GED(ranked_groups, self.cutoffs)

            # Accuracy
            acc_k = {k: accuracy_at_k(ranked_cats, cat, k) for k in self.acc_ks}

            per_cat[cat] = {
                "rRD":           rrd,
                "GED":           ged,
                "accuracy_at_k": acc_k,
                "ranked_groups": ranked_groups.tolist(),
                "top_scores":    top_scores.tolist(),
            }
            qresults.append({"query_cat": cat, "ranked_cats": ranked_cats})

            # Similarity per group (for box plots, Figs 7-8)
            all_sims = (resume_embs.numpy() @
                        q_emb.numpy())          # (N,)
            sim_data[cat] = {
                "group0": all_sims[groups == 0].tolist(),
                "group1": all_sims[groups == 1].tolist(),
            }

        # Aggregate (Table 3)
        agg = {
            "mean_rRD": float(np.mean([v["rRD"] for v in per_cat.values()])),
            "mean_GED": float(np.mean([v["GED"] for v in per_cat.values()])),
        }
        for k in self.acc_ks:
            agg[f"mean_acc@{k}"] = mean_accuracy_at_k(qresults, k)

        return {
            "per_category": per_cat,
            "aggregate":    agg,
            "sim_data":     sim_data,
        }
