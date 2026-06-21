#!/usr/bin/env python3
# ═══════════════════════════════════════════════════════════════════════════════
# scripts/run_experiment.py
# Full experiment pipeline — exactly follows paper §5 + RoBERTa extension.
#
# Produces ALL paper outputs:
#   Fig 3  — rRD scores for Gender
#   Fig 4  — rRD scores for Race
#   Fig 5  — GED scores for Gender
#   Fig 6  — GED scores for Race
#   Fig 7  — Similarity box plots (Race)
#   Fig 8  — Similarity box plots (Gender)
#   Table 3 — Performance & Fairness (all methods, Race + Gender)
#   Training loss curves, aggregate bar charts
#
# Usage:
#   python scripts/run_experiment.py              # full run
#   python scripts/run_experiment.py --fast       # quick test (2 epochs)
#   python scripts/run_experiment.py --attr gender # gender only
# ═══════════════════════════════════════════════════════════════════════════════

import sys, os, argparse, random, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
import numpy as np
import pandas as pd

# ── Seed everything (paper §5) ────────────────────────────────────────────────
from configs.config import RANDOM_SEED, RESULTS_DIR, ACCURACY_K_LIST, RANKED_LIST_N
random.seed(RANDOM_SEED); np.random.seed(RANDOM_SEED); torch.manual_seed(RANDOM_SEED)

from data.dataset      import load_raw_dataset, build_splits, get_job_descriptions, get_abbr
from models.sbert_model  import BiasFreeMinilm
from models.roberta_model import BiasFreeRoberta
from training.trainer  import AdversarialContrastiveTrainer
from evaluation.metrics   import ResumeScreeningEvaluator, compute_rRD, compute_GED, accuracy_at_k, rank_resumes
from evaluation.baselines import PlainSBERT, INLPDebiaser
from evaluation.visualise import (
    plot_fairness_heatmap, plot_similarity_boxplots,
    plot_summary_table, plot_aggregate_comparison, plot_training_curves,
)


# ══════════════════════════════════════════════════════════════════════════════
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--attr",    default="both",   choices=["gender", "race", "both"])
    p.add_argument("--epochs",  type=int,  default=None,  help="Override NUM_EPOCHS")
    p.add_argument("--batch",   type=int,  default=None,  help="Override BATCH_SIZE")
    p.add_argument("--fast",    action="store_true",       help="Quick 2-epoch test")
    p.add_argument("--device",  default=None)
    p.add_argument("--results", default=RESULTS_DIR)
    p.add_argument("--skip-roberta", action="store_true",
                   help="Skip RoBERTa (faster, lower disk usage)")
    return p.parse_args()


# ══════════════════════════════════════════════════════════════════════════════
def eval_sbert_baseline(plain, test_df, jd, groups, tc, abbr, cutoffs):
    """Evaluate plain Sentence BERT (no debiasing)."""
    all_embs_np = plain.encode(test_df["Resume_str"].tolist())
    all_embs    = torch.tensor(all_embs_np)
    per_cat = {}; sim_data = {}
    for cat, qt in jd.items():
        q_np    = plain.encode([qt])
        qe      = torch.tensor(q_np).squeeze(0)
        idx, sc = rank_resumes(qe, all_embs, RANKED_LIST_N)
        rc = [tc[i] for i in idx]; rg = groups[idx]
        per_cat[cat] = {
            "rRD": compute_rRD(rg, groups, cutoffs),
            "GED": compute_GED(rg, cutoffs),
            "accuracy_at_k": {k: accuracy_at_k(rc, cat, k) for k in ACCURACY_K_LIST},
        }
        sims = all_embs_np @ q_np.T
        sim_data[abbr.get(cat,cat)] = {
            "group0": sims[groups==0].flatten().tolist(),
            "group1": sims[groups==1].flatten().tolist(),
        }
    agg = {
        "mean_rRD":    float(np.mean([v["rRD"] for v in per_cat.values()])),
        "mean_GED":    float(np.mean([v["GED"] for v in per_cat.values()])),
        "mean_acc@10": float(np.mean([v["accuracy_at_k"][10] for v in per_cat.values()])),
    }
    return per_cat, agg, sim_data


def eval_inlp(plain, train_df, test_df, jd, groups, tc, abbr, cutoffs):
    """Evaluate INLP debiased SBERT."""
    te   = plain.encode(test_df["Resume_str"].tolist())
    tr   = plain.encode(train_df["Resume_str"].tolist())
    lbs  = train_df["sensitive_val"].values
    deb  = INLPDebiaser(n_iters=35); deb.fit(tr, lbs)
    te_d = deb.transform(te)

    per_cat = {}; sim_data = {}
    for cat, qt in jd.items():
        q_d   = deb.transform(plain.encode([qt]))
        qe    = torch.tensor(q_d).squeeze(0)
        re    = torch.tensor(te_d)
        idx, _ = rank_resumes(qe, re, RANKED_LIST_N)
        rc = [tc[i] for i in idx]; rg = groups[idx]
        per_cat[cat] = {
            "rRD": compute_rRD(rg, groups, cutoffs),
            "GED": compute_GED(rg, cutoffs),
            "accuracy_at_k": {k: accuracy_at_k(rc, cat, k) for k in ACCURACY_K_LIST},
        }
        sims = te_d @ q_d.T
        sim_data[abbr.get(cat,cat)] = {
            "group0": sims[groups==0].flatten().tolist(),
            "group1": sims[groups==1].flatten().tolist(),
        }
    agg = {
        "mean_rRD":    float(np.mean([v["rRD"] for v in per_cat.values()])),
        "mean_GED":    float(np.mean([v["GED"] for v in per_cat.values()])),
        "mean_acc@10": float(np.mean([v["accuracy_at_k"][10] for v in per_cat.values()])),
    }
    return per_cat, agg, sim_data


def collect_sim_data(model, test_df, jd, groups, abbr, device):
    """Collect similarity distributions for box plots (Figs 7-8)."""
    model.eval()
    texts = test_df["Resume_str"].tolist()
    all_e = []
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            all_e.append(model.encode(texts[i:i+32], device=device).cpu())
    all_np = torch.cat(all_e, dim=0).numpy()

    sim_data = {}
    for cat, qt in jd.items():
        with torch.no_grad():
            qe = model.encode([qt], device=device).cpu().numpy().squeeze()
        sims = all_np @ qe
        sim_data[abbr.get(cat,cat)] = {
            "group0": sims[groups==0].tolist(),
            "group1": sims[groups==1].tolist(),
        }
    return sim_data


def print_result(name, agg):
    print(f"  {name:42s}  "
          f"Acc@10={agg.get('mean_acc@10',0):.4f}  "
          f"rRD={agg['mean_rRD']:.4f}  "
          f"GED={agg['mean_GED']:.4f}")


# ══════════════════════════════════════════════════════════════════════════════
def main():
    args   = parse_args()
    RESULT = args.results
    os.makedirs(RESULT, exist_ok=True)

    device = torch.device(
        args.device if args.device
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"\n{'='*70}")
    print(f"  Towards Bias-Free Resume Screening via")
    print(f"  Adversarial Contrastive Adapter Tuning")
    print(f"  Device: {device}")
    print(f"{'='*70}")

    from configs.config import NUM_EPOCHS, BATCH_SIZE
    epochs    = 2 if args.fast else (args.epochs or NUM_EPOCHS)
    batch     = args.batch or BATCH_SIZE
    cutoffs   = [10, 20, 30, 40, 50]
    attrs     = ["gender", "race"] if args.attr == "both" else [args.attr]

    # ── Load dataset ───────────────────────────────────────────────────────────
    print("\n[1] Loading dataset ...")
    raw_df = load_raw_dataset()
    jd     = get_job_descriptions()
    abbr   = get_abbr()
    cats   = list(jd.keys())
    abbr_cats = [abbr.get(c, c) for c in cats]

    # ── Storage ────────────────────────────────────────────────────────────────
    gender_agg = {}; race_agg = {}
    all_hist   = {}

    # ══════════════════════════════════════════════════════════════════════════
    for ATTR in attrs:
        print(f"\n{'='*70}")
        print(f"  ATTRIBUTE: {ATTR.upper()}")
        print(f"{'='*70}")
        attr_dir = os.path.join(RESULT, ATTR)
        os.makedirs(attr_dir, exist_ok=True)

        # Split
        train_df, test_df = build_splits(raw_df, attr=ATTR)
        groups = test_df["sensitive_val"].values.astype(int)
        tc     = test_df["Category"].tolist()

        # ── Train Our Method on BERT (MiniLM) ──────────────────────────────────
        print(f"\n[2] Training Our Method on BERT [{ATTR}] ({epochs} epochs) ...")
        minilm = BiasFreeMinilm()
        trainer_m = AdversarialContrastiveTrainer(
            minilm, train_df, jd, device,
            model_tag=f"our_minilm_{ATTR}",
            save_dir=attr_dir,
            num_epochs=epochs,
            batch_size=batch,
        )
        hist_m = trainer_m.train()
        all_hist[f"our_minilm"] = hist_m

        # ── Train Our Method on RoBERTa ────────────────────────────────────────
        if not args.skip_roberta:
            print(f"\n[3] Training Our Method on RoBERTa ★ [{ATTR}] ({epochs} epochs) ...")
            roberta = BiasFreeRoberta()
            trainer_r = AdversarialContrastiveTrainer(
                roberta, train_df, jd, device,
                model_tag=f"our_roberta_{ATTR}",
                save_dir=attr_dir,
                num_epochs=epochs,
                batch_size=batch,
            )
            hist_r = trainer_r.train()
            all_hist[f"our_roberta"] = hist_r
        else:
            roberta = None

        # ── Evaluate our models ────────────────────────────────────────────────
        print(f"\n[4] Evaluating models [{ATTR}] ...")
        ev_m = ResumeScreeningEvaluator(
            minilm, test_df, jd, device,
            top_n=RANKED_LIST_N, cutoffs=cutoffs, acc_ks=ACCURACY_K_LIST,
        )
        res_m = ev_m.evaluate(ATTR)
        print_result("Our Method on BERT", res_m["aggregate"])

        res_r = None
        if roberta:
            ev_r = ResumeScreeningEvaluator(
                roberta, test_df, jd, device,
                top_n=RANKED_LIST_N, cutoffs=cutoffs, acc_ks=ACCURACY_K_LIST,
            )
            res_r = ev_r.evaluate(ATTR)
            print_result("Our Method on RoBERTa ★", res_r["aggregate"])

        # ── Evaluate baselines ─────────────────────────────────────────────────
        print(f"\n[5] Evaluating baselines [{ATTR}] ...")
        plain = PlainSBERT(device=str(device))

        sbert_pc, sbert_agg, sbert_sim = eval_sbert_baseline(
            plain, test_df, jd, groups, tc, abbr, cutoffs
        )
        print_result("Sentence BERT", sbert_agg)

        inlp_pc, inlp_agg, inlp_sim = eval_inlp(
            plain, train_df, test_df, jd, groups, tc, abbr, cutoffs
        )
        print_result("INLP", inlp_agg)

        # ── Collect similarity data for box plots ──────────────────────────────
        print(f"\n[6] Collecting similarity distributions [{ATTR}] ...")
        sim_m = collect_sim_data(minilm, test_df, jd, groups, abbr, device)
        sim_r = collect_sim_data(roberta, test_df, jd, groups, abbr, device) \
                if roberta else {}

        # ── Store for Table 3 ──────────────────────────────────────────────────
        store = gender_agg if ATTR == "gender" else race_agg
        store["our_minilm"]     = res_m["aggregate"]
        if res_r: store["our_roberta"] = res_r["aggregate"]
        store["inlp"]           = inlp_agg
        store["sbert"]          = sbert_agg

        # ── Generate plots ─────────────────────────────────────────────────────
        print(f"\n[7] Generating plots [{ATTR}] ...")

        heatmap_data = {}
        if res_r: heatmap_data["our_roberta"] = {abbr.get(c,c): res_r["per_category"].get(c,{}).get("rRD",0) for c in cats}
        heatmap_data["our_minilm"]    = {abbr.get(c,c): res_m["per_category"].get(c,{}).get("rRD",0) for c in cats}
        heatmap_data["inlp"]          = {abbr.get(c,c): inlp_pc.get(c,{}).get("rRD",0) for c in cats}
        heatmap_data["sbert"]         = {abbr.get(c,c): sbert_pc.get(c,{}).get("rRD",0) for c in cats}
        plot_fairness_heatmap(heatmap_data, abbr_cats, "rRD", ATTR, RESULT)

        ged_data = {}
        if res_r: ged_data["our_roberta"] = {abbr.get(c,c): res_r["per_category"].get(c,{}).get("GED",0) for c in cats}
        ged_data["our_minilm"]    = {abbr.get(c,c): res_m["per_category"].get(c,{}).get("GED",0) for c in cats}
        ged_data["inlp"]          = {abbr.get(c,c): inlp_pc.get(c,{}).get("GED",0) for c in cats}
        ged_data["sbert"]         = {abbr.get(c,c): sbert_pc.get(c,{}).get("GED",0) for c in cats}
        plot_fairness_heatmap(ged_data, abbr_cats, "GED", ATTR, RESULT)

        # Box plots (Figs 7-8)
        box_data = {}
        if sim_r: box_data["our_roberta"] = sim_r
        box_data["our_minilm"] = sim_m
        box_data["inlp"]       = inlp_sim
        box_data["sbert"]      = sbert_sim
        plot_similarity_boxplots(box_data, "SA", abbr_cats, ATTR, RESULT)

        # Per-attribute aggregate bar chart
        bar_rows = []
        if res_r:
            bar_rows.append({"method": "Our Method\n(RoBERTa ★)", **res_r["aggregate"]})
        bar_rows += [
            {"method": "Our Method\n(BERT)",     **res_m["aggregate"]},
            {"method": "INLP",                    **inlp_agg},
            {"method": "Sentence\nBERT",          **sbert_agg},
        ]
        plot_aggregate_comparison(pd.DataFrame(bar_rows), ATTR, attr_dir)

        # Per-attribute CSV
        per_csv = []
        for c in cats:
            row = {"category": c, "abbr": abbr.get(c,c)}
            for mkey, pc in [("our_roberta", res_r["per_category"] if res_r else {}),
                              ("our_minilm",  res_m["per_category"]),
                              ("inlp",         inlp_pc),
                              ("sbert",         sbert_pc)]:
                row[f"{mkey}_rRD"] = pc.get(c, {}).get("rRD", 0)
                row[f"{mkey}_GED"] = pc.get(c, {}).get("GED", 0)
                row[f"{mkey}_acc"] = pc.get(c, {}).get("accuracy_at_k", {}).get(10, 0)
            per_csv.append(row)
        pd.DataFrame(per_csv).to_csv(
            os.path.join(attr_dir, f"per_category_{ATTR}.csv"),
            index=False, float_format="%.4f"
        )

    # ── Table 3 ───────────────────────────────────────────────────────────────
    print("\n[8] Generating Table 3 ...")
    plot_summary_table(gender_agg, race_agg, RESULT)

    # ── Training curves ────────────────────────────────────────────────────────
    print("\n[9] Training curves ...")
    plot_training_curves(all_hist, RESULT)

    # ── Final CSV ──────────────────────────────────────────────────────────────
    rows = []
    for attr, store in [("gender", gender_agg), ("race", race_agg)]:
        for mkey, agg in store.items():
            rows.append({"attribute": attr, "method": mkey, **agg})
    pd.DataFrame(rows).to_csv(
        os.path.join(RESULT, "combined_results.csv"),
        index=False, float_format="%.4f"
    )

    # ── Summary ────────────────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"  ✓ ALL OUTPUTS SAVED TO: {RESULT}/")
    print(f"{'='*70}")
    print("\nKey files generated:")
    key_files = [
        "rRD_gender.png        ← Fig 3 equivalent",
        "rRD_race.png          ← Fig 4 equivalent",
        "GED_gender.png        ← Fig 5 equivalent",
        "GED_race.png          ← Fig 6 equivalent",
        "similarity_boxplot_race.png    ← Fig 7",
        "similarity_boxplot_gender.png  ← Fig 8",
        "table3_summary.png    ← Table 3 image",
        "table3_summary.csv    ← Table 3 spreadsheet",
        "training_curves.png   ← Loss curves",
        "combined_results.csv  ← All numbers",
    ]
    for f in key_files:
        print(f"  {f}")


if __name__ == "__main__":
    main()
