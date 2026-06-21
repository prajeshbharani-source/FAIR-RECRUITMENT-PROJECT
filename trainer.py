# ═══════════════════════════════════════════════════════════════════════════════
# training/trainer.py
# Implements Algorithm 1 (paper §4.3.3): Adversarial training with
# alternating frozen training for stable optimization.
# ═══════════════════════════════════════════════════════════════════════════════

import os
import sys
import time
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from torch.optim import AdamW
from tqdm import tqdm
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.config import (
    LEARNING_RATE, NUM_EPOCHS, BATCH_SIZE, LAMBDA_ADV,
    ADV_PRETRAIN_EPOCHS, RANDOM_SEED, MAX_SEQ_LEN, RESULTS_DIR,
)
from data.dataset import ResumeDataset, QueryDataset


class AdversarialContrastiveTrainer:
    """
    Implements Algorithm 1 from the paper exactly:

    Phase 1: Pre-train adapter (main contrastive task, adversary frozen)
    Phase 2: Pre-train adversary (adapter frozen)
    Phase 3: Joint adversarial training with alternating freeze each batch
             Step A: freeze adapter → update adversary on L_adv
             Step B: freeze adversary → update adapter on L_main − λ·L_adv
    """

    def __init__(
        self,
        model,
        train_df:   pd.DataFrame,
        job_descs:  Dict[str, str],
        device:     torch.device,
        model_tag:  str  = "model",
        save_dir:   str  = RESULTS_DIR,
        lr:         float = LEARNING_RATE,
        batch_size: int   = BATCH_SIZE,
        num_epochs: int   = NUM_EPOCHS,
        adv_pretrain_epochs: int = ADV_PRETRAIN_EPOCHS,
        lambda_adv: float = LAMBDA_ADV,
    ):
        self.model               = model.to(device)
        self.device              = device
        self.job_descs           = job_descs
        self.model_tag           = model_tag
        self.save_dir            = save_dir
        self.num_epochs          = num_epochs
        self.adv_pretrain_epochs = adv_pretrain_epochs
        self.lambda_adv          = lambda_adv
        self.history: List[Dict] = []
        os.makedirs(save_dir, exist_ok=True)

        # ── DataLoader ─────────────────────────────────────────────────────────
        resume_ds = ResumeDataset(train_df, model.tokenizer)
        self.resume_loader = DataLoader(
            resume_ds, batch_size=batch_size,
            shuffle=True, drop_last=True, num_workers=0,
        )

        # ── Optimisers ─────────────────────────────────────────────────────────
        self.opt_adapter = AdamW(
            model.adapter_parameters(), lr=lr, weight_decay=1e-2
        )
        self.opt_adv = AdamW(
            model.adversary_parameters(), lr=lr, weight_decay=1e-2
        )

    # ── Query embedding cache ──────────────────────────────────────────────────
    def _get_query_embeddings(self) -> Dict[str, torch.Tensor]:
        self.model.eval()
        qembs = {}
        with torch.no_grad():
            for cat, text in self.job_descs.items():
                qembs[cat] = self.model.encode([text], device=self.device).squeeze(0)
        return qembs

    # ── Contrastive loss over a batch ──────────────────────────────────────────
    def _contrastive_loss(
        self,
        resume_embs: torch.Tensor,
        cats:        List[str],
        qembs:       Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """In-batch negatives NLL (paper Eq. 17-19)."""
        valid = [i for i, c in enumerate(cats) if c in qembs]
        if len(valid) < 2:
            return torch.tensor(0.0, device=self.device)
        r = resume_embs[valid]
        q = torch.stack([qembs[cats[i]] for i in valid])
        scores = torch.mm(r, q.t())
        labels = torch.arange(scores.size(0), device=self.device)
        return torch.nn.functional.cross_entropy(scores, labels)

    # ── Phase 1: Pre-train adapter ─────────────────────────────────────────────
    def _phase1_pretrain_adapter(self):
        print(f"  [Phase 1] Pre-training adapter ({self.adv_pretrain_epochs} epochs) ...")
        self.model.freeze_adversary()
        self.model.unfreeze_adapter()
        qembs = self._get_query_embeddings()

        for ep in range(self.adv_pretrain_epochs):
            self.model.train(); total = 0.0
            for batch in self.resume_loader:
                ids  = batch["input_ids"].to(self.device)
                mask = batch["attention_mask"].to(self.device)
                cats = batch["category"]
                embs = self.model(ids, mask)
                loss = self._contrastive_loss(embs, cats, qembs)
                self.opt_adapter.zero_grad(); loss.backward()
                self.opt_adapter.step()
                total += loss.item()
            avg = total / max(len(self.resume_loader), 1)
            print(f"    Epoch {ep+1}/{self.adv_pretrain_epochs}  L_main={avg:.4f}")

    # ── Phase 2: Pre-train adversary ───────────────────────────────────────────
    def _phase2_pretrain_adversary(self):
        print(f"  [Phase 2] Pre-training adversary ({self.adv_pretrain_epochs} epochs) ...")
        self.model.freeze_adapter()
        self.model.unfreeze_adversary()

        for ep in range(self.adv_pretrain_epochs):
            self.model.train(); total = 0.0
            for batch in self.resume_loader:
                ids    = batch["input_ids"].to(self.device)
                mask   = batch["attention_mask"].to(self.device)
                svals  = batch["sensitive_val"].to(self.device)
                with torch.no_grad():
                    embs = self.model(ids, mask)
                pred = self.model.predict_sensitive(embs.detach())
                loss = self.model.adversarial_loss(pred, svals)
                self.opt_adv.zero_grad(); loss.backward()
                self.opt_adv.step()
                total += loss.item()
            avg = total / max(len(self.resume_loader), 1)
            print(f"    Epoch {ep+1}/{self.adv_pretrain_epochs}  L_adv={avg:.4f}")

    # ── Phase 3: Joint adversarial training (Algorithm 1 lines 4-11) ──────────
    def _phase3_joint_training(self):
        print(f"  [Phase 3] Joint adversarial training ({self.num_epochs} epochs) ...")
        qembs = self._get_query_embeddings()

        for ep in range(self.num_epochs):
            self.model.train()
            sum_main = sum_adv = sum_joint = 0.0; n = 0

            for batch in self.resume_loader:
                ids   = batch["input_ids"].to(self.device)
                mask  = batch["attention_mask"].to(self.device)
                svals = batch["sensitive_val"].to(self.device)
                cats  = batch["category"]

                # ── Step A: update adversary (Algorithm 1, line 9) ────────────
                self.model.freeze_adapter()
                self.model.unfreeze_adversary()
                embs  = self.model(ids, mask)
                pred  = self.model.predict_sensitive(embs.detach())
                l_adv = self.model.adversarial_loss(pred, svals)
                self.opt_adv.zero_grad(); l_adv.backward()
                self.opt_adv.step()

                # ── Step B: update adapter (Algorithm 1, line 10) ─────────────
                # Objective: L_main − λ·L_adv  (Eq. 21)
                self.model.unfreeze_adapter()
                self.model.freeze_adversary()
                embs2  = self.model(ids, mask)
                l_main = self._contrastive_loss(embs2, cats, qembs)
                pred2  = self.model.predict_sensitive(embs2)
                l_adv2 = self.model.adversarial_loss(pred2, svals)
                l_joint = l_main - self.lambda_adv * l_adv2
                self.opt_adapter.zero_grad(); l_joint.backward()
                self.opt_adapter.step()

                sum_main  += l_main.item()
                sum_adv   += l_adv.item()
                sum_joint += l_joint.item()
                n += 1

            avg_main  = sum_main  / max(n, 1)
            avg_adv   = sum_adv   / max(n, 1)
            avg_joint = sum_joint / max(n, 1)
            self.history.append({
                "epoch":      ep + 1,
                "loss_main":  avg_main,
                "loss_adv":   avg_adv,
                "loss_joint": avg_joint,
            })
            print(f"    Epoch {ep+1:02d}/{self.num_epochs}  "
                  f"L_main={avg_main:.4f}  "
                  f"L_adv={avg_adv:.4f}  "
                  f"L_joint={avg_joint:.4f}")

    # ── Public API ─────────────────────────────────────────────────────────────
    def train(self) -> List[Dict]:
        """Full Algorithm 1 training."""
        print(f"\n{'='*65}")
        print(f"  Training: {self.model_tag}")
        print(f"  Device:   {self.device}")
        print(f"{'='*65}")
        t0 = time.time()
        self._phase1_pretrain_adapter()
        self._phase2_pretrain_adversary()
        self._phase3_joint_training()
        elapsed = time.time() - t0
        print(f"\n  ✓ Training complete in {elapsed/60:.1f} min")

        # Save adapter weights only (paper §4.3.1 — adapter is independent)
        ckpt = os.path.join(self.save_dir, f"{self.model_tag}_adapter.pt")
        adapter_state = {
            k: v for k, v in self.model.state_dict().items()
            if "lora" in k.lower() or "adv_head" in k or
               "attn_pool" in k or "proj" in k
        }
        torch.save(adapter_state, ckpt)
        print(f"  Adapter saved → {ckpt}")
        return self.history
