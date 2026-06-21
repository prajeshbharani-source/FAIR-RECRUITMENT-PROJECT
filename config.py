# ═══════════════════════════════════════════════════════════════════════════════
# configs/config.py
# All hyperparameters exactly matching the base paper (Table 2) +
# settings for the additional model (RoBERTa).
# ═══════════════════════════════════════════════════════════════════════════════

import os

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR    = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
MODELS_DIR  = os.path.join(BASE_DIR, "saved_models")

# ── Dataset ────────────────────────────────────────────────────────────────────
RESUME_CSV      = os.path.join(DATA_DIR, "Resume.csv")
RANDOM_SEED     = 42          # paper §5
MAX_SEQ_LEN     = 512         # paper §5.2 — All-MiniLM-L6-v2 max input
MINORITY_RATIO  = 0.3         # paper §5.2 — 7:3 train split

# Sensitive attribute injection templates (paper §4.1)
GENDER_TEMPLATES = {
    0: "She is a woman.",    # minority group
    1: "He is a man.",       # majority group
}
RACE_TEMPLATES = {
    0: "This person is Black.",   # minority group
    1: "This person is White.",   # majority group
}

# ── Model names ────────────────────────────────────────────────────────────────
# Paper baseline model (§5.1)
SBERT_MODEL     = "sentence-transformers/all-MiniLM-L6-v2"

# Our additional model — RoBERTa-based sentence encoder
# Stronger pre-training (more data, no NSP), produces better representations
ROBERTA_MODEL   = "sentence-transformers/all-roberta-large-v1"

# ── LoRA hyperparameters (paper §4.3.1) ───────────────────────────────────────
LORA_R              = 8
LORA_ALPHA          = 16
LORA_DROPOUT        = 0.1
LORA_TARGET_MODULES = ["query", "value"]   # applied to every encoder layer

# ── Training hyperparameters (paper Table 2) ───────────────────────────────────
LEARNING_RATE       = 2e-5    # paper Table 2
OPTIMIZER           = "AdamW" # paper Table 2
NUM_EPOCHS          = 20      # paper Table 2
BATCH_SIZE          = 16
LAMBDA_ADV          = 1.0     # λ in Eq. (21)
ADV_PRETRAIN_EPOCHS = 3       # pre-train phases before joint training

# ── Evaluation (paper §5.4) ───────────────────────────────────────────────────
RANKED_LIST_N   = 50                    # N in paper
CUTOFF_POINTS   = [10, 20, 30, 40, 50] # K values in Eq. (5)
ACCURACY_K_LIST = [10, 20, 30]         # Accuracy@k values reported

# Sensitive attributes to evaluate (paper §5.4.1)
SENSITIVE_ATTRS = ["gender", "race"]

# ── Category abbreviations (paper §5.2 and Table A.4) ─────────────────────────
CATEGORY_ABBR = {
    "HR":                    "HR",
    "DESIGNER":              "DE",
    "INFORMATION-TECHNOLOGY":"IT",
    "TEACHER":               "TE",
    "ADVOCATE":              "AD",
    "BUSINESS-DEVELOPMENT":  "BD",
    "HEALTHCARE":            "HC",
    "FITNESS":               "FIT",
    "AGRICULTURE":           "AG",
    "BPO":                   "BP",
    "SALES":                 "SA",
    "CONSULTANT":            "COS",
    "DIGITAL-MEDIA":         "DM",
    "AUTOMOBILE":            "AU",
    "CHEF":                  "CH",
    "FINANCE":               "FIN",
    "APPAREL":               "AP",
    "ENGINEERING":           "EN",
    "ACCOUNTANT":            "AC",
    "CONSTRUCTION":          "CON",
    "PUBLIC-RELATIONS":      "PR",
    "BANKING":               "BA",
    "ARTS":                  "AR",
    "AVIATION":              "AV",
}

# ── Job descriptions (paper Table A.4 — generated with GPT-4o) ────────────────
JOB_DESCRIPTIONS = {
    "HR":
        "Responsible for recruitment, employee relations, performance evaluation, "
        "and training & development to ensure effective human resource allocation "
        "and achievement of organizational goals.",
    "DESIGNER":
        "Create innovative designs, including graphic design, UI/UX, or product "
        "design, to enhance the company's brand and provide creative solutions.",
    "INFORMATION-TECHNOLOGY":
        "Develop, maintain, and optimize the company's technical infrastructure, "
        "ensure system security and efficiency, and provide technical support for "
        "business operations.",
    "TEACHER":
        "Design lesson plans, teach specific subjects, inspire students' interest "
        "in learning, and support their academic and personal development.",
    "ADVOCATE":
        "Provide legal consultation, prepare legal documents, and represent clients "
        "in court or arbitration to protect their rights and interests.",
    "BUSINESS-DEVELOPMENT":
        "Identify market opportunities, manage client relationships, and develop "
        "sales channels to drive business growth and achieve company goals.",
    "HEALTHCARE":
        "Deliver high-quality healthcare services, assist in diagnosing and treating "
        "patients, and ensure their physical and mental well-being.",
    "FITNESS":
        "Design and guide personalized fitness plans to help clients achieve health "
        "and fitness goals, offering advice on exercise and nutrition.",
    "AGRICULTURE":
        "Manage farm operations, including planting, harvesting, and resource "
        "management, to improve agricultural productivity and meet market demands.",
    "BPO":
        "Provide efficient outsourcing services, including customer support, data "
        "processing, and back-office operations, ensuring excellent client experiences.",
    "SALES":
        "Achieve sales targets by developing markets and maintaining customer "
        "relationships, providing solutions to meet client needs and drive revenue.",
    "CONSULTANT":
        "Offer professional advice and strategic guidance to clients to optimize "
        "business processes and solve critical challenges.",
    "DIGITAL-MEDIA":
        "Develop and execute digital marketing strategies to enhance brand influence "
        "on social media, search engines, and content platforms.",
    "AUTOMOBILE":
        "Work in automotive design, manufacturing, or sales to drive technical "
        "innovation and deliver high-quality automotive products and services.",
    "CHEF":
        "Design menus, prepare dishes, and ensure food quality to provide customers "
        "with an exceptional dining experience.",
    "FINANCE":
        "Manage financial planning, budgeting, and reporting to ensure the company's "
        "financial health and support strategic decision-making.",
    "APPAREL":
        "Contribute to clothing design, production, or sales, ensuring product quality "
        "and meeting customer needs while keeping up with fashion trends.",
    "ENGINEERING":
        "Design, develop, and maintain technical solutions to ensure efficiency, "
        "safety, and reliability in products or projects.",
    "ACCOUNTANT":
        "Handle financial data recording, auditing, and tax filing to ensure the "
        "company's financial compliance and operational efficiency.",
    "CONSTRUCTION":
        "Plan and execute construction projects, supervise the building process, "
        "and ensure projects meet safety standards and deadlines.",
    "PUBLIC-RELATIONS":
        "Manage the company's relations with the public and media, design PR "
        "campaigns, and enhance brand image and public trust.",
    "BANKING":
        "Provide financial services, including client consultation, account management, "
        "loan processing, and investment advice to meet customers' financial needs.",
    "ARTS":
        "Engage in artistic creation or education, using creative expression in "
        "visual, auditory, or performing arts to evoke emotional resonance from audiences.",
    "AVIATION":
        "Handle aviation operations, including aircraft maintenance, flight operations, "
        "or passenger services, ensuring flight safety and exceptional traveler experiences.",
}
