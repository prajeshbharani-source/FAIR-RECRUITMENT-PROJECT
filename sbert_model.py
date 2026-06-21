# ═══════════════════════════════════════════════════════════════════════════════
# models/sbert_model.py
# Paper's base model: all-MiniLM-L6-v2 + LoRA adapter + Adversarial head
# Implements §4.3.1 (LoRA adapter) and §4.3.3 (adversarial classifier)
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
    SBERT_MODEL, LORA_R, LORA_ALPHA, LORA_DROPOUT,
    LORA_TARGET_MODULES, MAX_SEQ_LEN,
)


def mean_pool(token_embs: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Sentence-BERT mean pooling (paper §4.2)."""
    mask = attention_mask.unsqueeze(-1).expand(token_embs.size()).float()
    return torch.sum(token_embs * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)


class AdversarialClassifier(nn.Module):
    """
    Adversarial classifier: predicts sensitive attribute from embedding.
    Paper §4.3.3, Eq. (20): ŝ = adv(x_e; θ_adv)
    """
    def __init__(self, hidden_dim: int, num_classes: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BiasFreeMinilm(nn.Module):
    """
    Paper's method: all-MiniLM-L6-v2 + LoRA debiasing adapter.
    Architecture: §4.3.1 (LoRA) + §4.3.3 (adversarial head).
    """

    MODEL_NAME  = SBERT_MODEL
    DESCRIPTION = "Our method on BERT (paper baseline)"

    def __init__(self, model_name: Optional[str] = None):
        super().__init__()
        name = model_name or self.MODEL_NAME

        # ── Load tokenizer and backbone ────────────────────────────────────────
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        backbone       = AutoModel.from_pretrained(name)

        # ── Insert LoRA adapter at every encoder layer (paper §4.3.1) ─────────
        lora_cfg = LoraConfig(
            r=LORA_R,
            lora_alpha=LORA_ALPHA,
            lora_dropout=LORA_DROPOUT,
            target_modules=LORA_TARGET_MODULES,
            bias="none",
            task_type=TaskType.FEATURE_EXTRACTION,
        )
        self.encoder   = get_peft_model(backbone, lora_cfg)
        self.hidden_dim = self.encoder.config.hidden_size

        # ── Adversarial head (paper §4.3.3) ───────────────────────────────────
        self.adv_head  = AdversarialClassifier(self.hidden_dim, num_classes=2)

    # ── Encoding ──────────────────────────────────────────────────────────────
    def encode(self, texts, device="cpu") -> torch.Tensor:
        """Encode list of texts → L2-normalised sentence embeddings."""
        enc = self.tokenizer(
            texts, padding=True, truncation=True,
            max_length=MAX_SEQ_LEN, return_tensors="pt",
        ).to(device)
        with torch.set_grad_enabled(self.training):
            out = self.encoder(**enc)
        emb = mean_pool(out.last_hidden_state, enc["attention_mask"])
        return F.normalize(emb, p=2, dim=-1)

    def forward(self, input_ids, attention_mask, **kwargs) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        emb = mean_pool(out.last_hidden_state, attention_mask)
        return F.normalize(emb, p=2, dim=-1)

    def predict_sensitive(self, emb: torch.Tensor) -> torch.Tensor:
        """Adversarial prediction: ŝ = adv(x_e)   Eq. (20)."""
        return self.adv_head(emb)

    # ── Freeze / unfreeze helpers (Algorithm 1) ────────────────────────────────
    def freeze_adapter(self):
        for n, p in self.encoder.named_parameters():
            if "lora" in n.lower(): p.requires_grad_(False)

    def unfreeze_adapter(self):
        for n, p in self.encoder.named_parameters():
            if "lora" in n.lower(): p.requires_grad_(True)

    def freeze_adversary(self):
        for p in self.adv_head.parameters(): p.requires_grad_(False)

    def unfreeze_adversary(self):
        for p in self.adv_head.parameters(): p.requires_grad_(True)

    def adapter_parameters(self):
        return [p for n, p in self.encoder.named_parameters() if "lora" in n.lower()]

    def adversary_parameters(self):
        return list(self.adv_head.parameters())

    # ── Loss functions ─────────────────────────────────────────────────────────
    @staticmethod
    def contrastive_loss(q_emb: torch.Tensor, r_emb: torch.Tensor) -> torch.Tensor:
        """
        In-batch negative NLL loss (paper §4.3.2, Eq. 17-19).
        Dot-product similarity matrix, cross-entropy over diagonal.
        """
        scores = torch.mm(q_emb, r_emb.t())          # (B, B)
        labels = torch.arange(scores.size(0), device=scores.device)
        return F.cross_entropy(scores, labels)

    @staticmethod
    def adversarial_loss(pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
        """CE loss for sensitive attribute prediction  Eq. (22)."""
        return F.cross_entropy(pred, true)
