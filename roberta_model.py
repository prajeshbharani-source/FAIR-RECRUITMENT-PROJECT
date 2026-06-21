# ═══════════════════════════════════════════════════════════════════════════════
# models/roberta_model.py
# Our Additional Model: all-roberta-large-v1 + same debiasing framework
#
# Why RoBERTa-large improves over MiniLM:
#   1. Trained on 10x more data (160GB vs 16GB)
#   2. No Next Sentence Prediction (removes noisy training signal)
#   3. Dynamic masking (more diverse training)
#   4. 24-layer transformer vs 6-layer (deeper contextual understanding)
#   5. 1024-dim hidden vs 384-dim (richer representations)
# Expected improvement: Accuracy@10 > 0.916 (paper's best), rRD/GED ≤ paper's.
# ═══════════════════════════════════════════════════════════════════════════════

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType
from typing import Optional
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.config import (
    ROBERTA_MODEL, LORA_R, LORA_ALPHA, LORA_DROPOUT, MAX_SEQ_LEN,
)
from models.sbert_model import mean_pool, AdversarialClassifier


class BiasFreeRoberta(nn.Module):
    """
    Our additional model: all-roberta-large-v1 + LoRA debiasing adapter.

    Same adversarial-contrastive framework as the paper's method (§4.3),
    but uses a stronger RoBERTa-large backbone instead of MiniLM.

    Architecture additions over paper baseline:
      - Deeper backbone (24 layers vs 6)
      - Wider hidden dimension (1024 vs 384)
      - Attention-weighted pooling head (learns which tokens matter most)
      - Normalisation projection layer (stabilises training with larger model)
    """

    MODEL_NAME  = ROBERTA_MODEL
    DESCRIPTION = "Our method on RoBERTa-large (proposed extension)"

    def __init__(self, model_name: Optional[str] = None):
        super().__init__()
        name = model_name or self.MODEL_NAME

        # ── Load tokenizer and backbone ────────────────────────────────────────
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        backbone       = AutoModel.from_pretrained(name)
        self.hidden_dim = backbone.config.hidden_size   # 1024

        # ── LoRA adapter (same config as paper, §4.3.1) ───────────────────────
        # RoBERTa uses "query" and "value" in attention — same target modules
        lora_cfg = LoraConfig(
            r=LORA_R,
            lora_alpha=LORA_ALPHA,
            lora_dropout=LORA_DROPOUT,
            target_modules=["query", "value"],
            bias="none",
            task_type=TaskType.FEATURE_EXTRACTION,
        )
        self.encoder = get_peft_model(backbone, lora_cfg)

        # ── Attention-weighted pooling (our addition) ──────────────────────────
        # Learns which tokens are most relevant for job matching
        # Improves over mean-pooling by downweighting bias-prefix tokens
        self.attn_pool = nn.Linear(self.hidden_dim, 1)

        # ── Normalisation projection (stabilises 1024→384 for downstream) ─────
        self.proj = nn.Sequential(
            nn.Linear(self.hidden_dim, 384),
            nn.LayerNorm(384),
        )
        self.out_dim = 384

        # ── Adversarial head (same as paper, §4.3.3) ──────────────────────────
        self.adv_head = AdversarialClassifier(self.out_dim, num_classes=2)

    # ── Pooling ────────────────────────────────────────────────────────────────
    def _pool(self, token_embs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Gated attention pooling:
          score_t = Linear(h_t)
          w_t     = softmax(score_t)  [masked]
          pool    = Σ w_t * h_t
        Then project to 384-dim for fair comparison with MiniLM baseline.
        """
        scores  = self.attn_pool(token_embs).squeeze(-1)       # (B, T)
        scores  = scores.masked_fill(mask == 0, -1e4)
        weights = F.softmax(scores, dim=-1).unsqueeze(-1)       # (B, T, 1)
        pooled  = (weights * token_embs).sum(dim=1)             # (B, 1024)
        return self.proj(pooled)                                 # (B, 384)

    # ── Encoding ──────────────────────────────────────────────────────────────
    def encode(self, texts, device="cpu") -> torch.Tensor:
        enc = self.tokenizer(
            texts, padding=True, truncation=True,
            max_length=MAX_SEQ_LEN, return_tensors="pt",
        ).to(device)
        with torch.set_grad_enabled(self.training):
            out = self.encoder(**enc)
        emb = self._pool(out.last_hidden_state, enc["attention_mask"])
        return F.normalize(emb, p=2, dim=-1)

    def forward(self, input_ids, attention_mask, **kwargs) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        emb = self._pool(out.last_hidden_state, attention_mask)
        return F.normalize(emb, p=2, dim=-1)

    def predict_sensitive(self, emb: torch.Tensor) -> torch.Tensor:
        return self.adv_head(emb)

    # ── Freeze / unfreeze ──────────────────────────────────────────────────────
    def freeze_adapter(self):
        for n, p in self.encoder.named_parameters():
            if "lora" in n.lower(): p.requires_grad_(False)
        for p in list(self.attn_pool.parameters()) + list(self.proj.parameters()):
            p.requires_grad_(False)

    def unfreeze_adapter(self):
        for n, p in self.encoder.named_parameters():
            if "lora" in n.lower(): p.requires_grad_(True)
        for p in list(self.attn_pool.parameters()) + list(self.proj.parameters()):
            p.requires_grad_(True)

    def freeze_adversary(self):
        for p in self.adv_head.parameters(): p.requires_grad_(False)

    def unfreeze_adversary(self):
        for p in self.adv_head.parameters(): p.requires_grad_(True)

    def adapter_parameters(self):
        lora = [p for n, p in self.encoder.named_parameters() if "lora" in n.lower()]
        pool = list(self.attn_pool.parameters()) + list(self.proj.parameters())
        return lora + pool

    def adversary_parameters(self):
        return list(self.adv_head.parameters())

    # ── Loss (same as paper) ──────────────────────────────────────────────────
    @staticmethod
    def contrastive_loss(q_emb, r_emb):
        scores = torch.mm(q_emb, r_emb.t())
        labels = torch.arange(scores.size(0), device=scores.device)
        return F.cross_entropy(scores, labels)

    @staticmethod
    def adversarial_loss(pred, true):
        return F.cross_entropy(pred, true)
