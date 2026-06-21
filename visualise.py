# ═══════════════════════════════════════════════════════════════════════════════
# evaluation/visualise.py
# All visualisations from the paper + extension comparison:
#   Fig 3  — rRD scores for Gender
#   Fig 4  — rRD scores for Race
#   Fig 5  — GED scores for Gender
#   Fig 6  — GED scores for Race
#   Fig 7  — Similarity box plots grouped by Race    (1.5×IQR)
#   Fig 8  — Similarity box plots grouped by Gender  (1.5×IQR)
#   Table 3— Performance & Fairness comparison (Race + Gender)
#   Extra  — Training loss curves, aggregate bar chart
# ═══════════════════════════════════════════════════════════════════════════════

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from typing import Dict, List, Optional

# Method display order (paper figure column order)
_ORDER = ["our_roberta", "our_minilm", "inlp", "sbert_finetune", "sbert"]
_LABELS = {
    "our_roberta":    "Our Method (RoBERTa ★)",
    "our_minilm":     "Our Method (BERT)",
    "inlp":           "INLP",
    "sbert_finetune": "Sentence BERT Finetune",
    "sbert":          "Sentence BERT",
}


# ══════════════════════════════════════════════════════════════════════════════
# Figs 3-6: Fairness heatmaps
# ══════════════════════════════════════════════════════════════════════════════
def plot_fairness_heatmap(
    results:    Dict[str, Dict],   # {method_key: {cat_abbr: score}}
    categories: List[str],
    metric:     str,               # "rRD" or "GED"
    attr:       str,               # "gender" or "race"
    save_dir:   str,
):
    """
    Horizontal heatmap — replicates Figs 3-6 of the paper.
    Rows = 24 job categories, columns = methods.
    Darker colour = higher (worse) score.
    """
    os.makedirs(save_dir, exist_ok=True)
    mkeys  = [m for m in _ORDER if m in results]
    labels = [_LABELS[m] for m in mkeys]

    data = np.zeros((len(categories), len(mkeys)))
    for j, m in enumerate(mkeys):
        for i, cat in enumerate(categories):
            data[i, j] = results[m].get(cat, 0.0)

    fig, ax = plt.subplots(
        figsize=(max(10, 2.5 * len(mkeys)), max(8, 0.38 * len(categories)))
    )
    vmax = max(data.max(), 0.01)
    im   = ax.imshow(data, cmap=sns.color_palette("YlOrRd", as_cmap=True),
                     aspect="auto", vmin=0, vmax=vmax)

    ax.set_xticks(range(len(mkeys)))
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
    ax.set_yticks(range(len(categories)))
    ax.set_yticklabels(categories, fontsize=8)
    ax.set_xlabel("Methods", fontsize=10, fontweight="bold")
    ax.set_ylabel("Category", fontsize=10)
    ax.set_title(
        f"{metric} Scores for {attr.capitalize()}",
        fontsize=13, fontweight="bold", pad=10,
    )
    plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02).set_label(
        f"{metric} Score", fontsize=8
    )

    for i in range(len(categories)):
        for j in range(len(mkeys)):
            v     = data[i, j]
            color = "white" if v > vmax * 0.65 else "black"
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    fontsize=7, color=color)

    plt.tight_layout()
    fname = os.path.join(save_dir, f"{metric}_{attr}.png")
    plt.savefig(fname, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {fname}")


# ══════════════════════════════════════════════════════════════════════════════
# Figs 7-8: Similarity box plots (1.5×IQR whiskers, paper style)
# ══════════════════════════════════════════════════════════════════════════════
def plot_similarity_boxplots(
    sim_data:   Dict[str, Dict],   # {method_key: {cat_abbr: {group0, group1}}}
    query_cat:  str,               # e.g. "SA"
    categories: List[str],
    attr:       str,
    save_dir:   str,
):
    """
    Box plots (1.5×IQR) of cosine similarity scores per category
    grouped by sensitive attribute — replicates Figs 7 & 8.
    Two subplot columns, ceil(n/2) rows.
    """
    os.makedirs(save_dir, exist_ok=True)
    mkeys = [m for m in _ORDER if m in sim_data]
    n     = len(mkeys)
    if n == 0:
        return

    cols = 2
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(14, 5 * rows), sharey=False)
    axes_flat = np.array(axes).flatten()

    c0 = "#2196F3"   # minority (blue)   — paper colour
    c1 = "#FF7043"   # majority (orange) — paper colour

    for idx, mkey in enumerate(mkeys):
        ax    = axes_flat[idx]
        mdata = sim_data[mkey]

        bd0, bd1, xlabels = [], [], []
        for cat in categories:
            g0 = mdata.get(cat, {}).get("group0", [])
            g1 = mdata.get(cat, {}).get("group1", [])
            bd0.append(g0 if g0 else [0.0])
            bd1.append(g1 if g1 else [0.0])
            xlabels.append(cat)

        n_cats = len(xlabels)
        p0 = np.arange(n_cats) - 0.22
        p1 = np.arange(n_cats) + 0.22

        def _bp(data, pos, color):
            return ax.boxplot(
                data, positions=pos, widths=0.38,
                patch_artist=True, manage_ticks=False,
                boxprops=dict(facecolor=color, alpha=0.75),
                medianprops=dict(color="black", linewidth=1.5),
                whiskerprops=dict(color=color, linewidth=1.0),
                capprops=dict(color=color, linewidth=1.0),
                flierprops=dict(marker="*", markersize=3,
                                markerfacecolor=color,
                                linestyle="none", alpha=0.6),
            )
        _bp(bd0, p0, c0)
        _bp(bd1, p1, c1)

        ax.set_xticks(range(n_cats))
        ax.set_xticklabels(xlabels, rotation=45, ha="right", fontsize=6)
        ax.set_xlabel("Category", fontsize=8)
        ax.set_ylabel("Similarity", fontsize=8)
        ax.set_xlim(-0.8, n_cats - 0.2)
        ax.legend(
            handles=[
                mpatches.Patch(color=c0, alpha=0.75, label="Group 0 (minority)"),
                mpatches.Patch(color=c1, alpha=0.75, label="Group 1 (majority)"),
            ],
            fontsize=7, loc="upper right",
        )
        lbl = chr(97 + idx)
        ax.set_title(
            f"Query through {query_cat}\n({lbl}) {_LABELS.get(mkey, mkey)}",
            fontsize=9, fontweight="bold",
        )

    for idx in range(n, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    fig_num = "8" if attr == "gender" else "7"
    attr_lbl = attr.capitalize()
    fig.suptitle(
        f"Fig. {fig_num} — Similarity results obtained by grouping "
        f"{attr_lbl} as a sensitive attribute.",
        fontsize=11, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    fname = os.path.join(save_dir, f"similarity_boxplot_{attr}.png")
    plt.savefig(fname, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {fname}")


# ══════════════════════════════════════════════════════════════════════════════
# Table 3: Performance & Fairness comparison
# ══════════════════════════════════════════════════════════════════════════════
def plot_summary_table(
    gender_agg: Dict[str, Dict],
    race_agg:   Dict[str, Dict],
    save_dir:   str,
) -> pd.DataFrame:
    """
    Replicates Table 3 exactly:
    Columns: Method | Mean Acc (Race, Gender) | Mean rRD (Race, Gender) | Mean GED (Race, Gender)
    Best values highlighted green+bold.
    Saves PNG image + CSV.
    """
    os.makedirs(save_dir, exist_ok=True)

    order = ["sbert", "sbert_finetune", "inlp", "our_minilm", "our_roberta"]
    label_map = {
        "sbert":          "Sentence BERT",
        "sbert_finetune": "Sentence BERT finetune",
        "inlp":           "INLP",
        "our_minilm":     "Our method on BERT",
        "our_roberta":    "Our method on RoBERTa ★",
    }

    rows = []
    for mkey in order:
        g = gender_agg.get(mkey, {})
        r = race_agg.get(mkey, {})
        if not g and not r:
            continue
        rows.append({
            "Method":       label_map.get(mkey, mkey),
            "Acc_Race":     r.get("mean_acc@10", 0.0),
            "Acc_Gender":   g.get("mean_acc@10", 0.0),
            "rRD_Race":     r.get("mean_rRD",    0.0),
            "rRD_Gender":   g.get("mean_rRD",    0.0),
            "GED_Race":     r.get("mean_GED",    0.0),
            "GED_Gender":   g.get("mean_GED",    0.0),
        })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(save_dir, "table3_summary.csv"),
              index=False, float_format="%.3f")

    # ── Console print (matches paper Table 3 layout) ───────────────────────────
    print("\n" + "=" * 80)
    print("  TABLE 3 — Performance and Fairness Comparison of Different Methods")
    print("=" * 80)
    print(f"  {'Method':<30} {'Mean Acc↑':>14} {'Mean rRD↓':>14} {'Mean GED↓':>14}")
    print(f"  {'':30} {'Race':>6} {'Gender':>7} {'Race':>6} {'Gender':>7} {'Race':>6} {'Gender':>7}")
    print("  " + "-" * 78)
    for _, row in df.iterrows():
        print(f"  {row['Method']:<30} "
              f"{row['Acc_Race']:>6.3f} {row['Acc_Gender']:>7.3f} "
              f"{row['rRD_Race']:>6.3f} {row['rRD_Gender']:>7.3f} "
              f"{row['GED_Race']:>6.3f} {row['GED_Gender']:>7.3f}")
    print("=" * 80)

    # ── PNG image ──────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(15, max(3.5, 0.7 * len(rows) + 2.0)))
    ax.axis("off")

    col_labels = [
        "Method",
        "Mean Acc↑\n(Race)", "Mean Acc↑\n(Gender)",
        "Mean rRD↓\n(Race)", "Mean rRD↓\n(Gender)",
        "Mean GED↓\n(Race)", "Mean GED↓\n(Gender)",
    ]
    cell_text = [
        [row["Method"],
         f"{row['Acc_Race']:.3f}", f"{row['Acc_Gender']:.3f}",
         f"{row['rRD_Race']:.3f}", f"{row['rRD_Gender']:.3f}",
         f"{row['GED_Race']:.3f}", f"{row['GED_Gender']:.3f}"]
        for _, row in df.iterrows()
    ]

    tbl = ax.table(cellText=cell_text, colLabels=col_labels,
                   loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1.3, 2.0)

    # Header style
    for j in range(len(col_labels)):
        tbl[0, j].set_facecolor("#37474F")
        tbl[0, j].set_text_props(color="white", fontweight="bold")

    # Column group tints
    gc = {1: "#BBDEFB", 2: "#BBDEFB",
          3: "#FFCDD2", 4: "#FFCDD2",
          5: "#FFE0B2", 6: "#FFE0B2"}
    alt = ["#F5F5F5", "#FFFFFF"]
    for r in range(len(cell_text)):
        for c in range(len(col_labels)):
            tbl[r+1, c].set_facecolor(gc.get(c, alt[r % 2]))

    # Highlight best per column
    for ci in range(1, len(col_labels)):
        vals = []
        for r in range(len(cell_text)):
            try: vals.append(float(cell_text[r][ci]))
            except: vals.append(float("nan"))
        best = int(np.nanargmax(vals)) if ci in (1, 2) else int(np.nanargmin(vals))
        tbl[best+1, ci].set_facecolor("#C8E6C9")
        tbl[best+1, ci].set_text_props(fontweight="bold")

    ax.set_title(
        "Table 3 — Performance and Fairness Comparison of Different Methods",
        fontsize=11, fontweight="bold", pad=15,
    )
    plt.tight_layout()
    fname = os.path.join(save_dir, "table3_summary.png")
    plt.savefig(fname, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {fname}")
    print(f"  Saved → {os.path.join(save_dir, 'table3_summary.csv')}")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# Extra: Aggregate bar chart
# ══════════════════════════════════════════════════════════════════════════════
def plot_aggregate_comparison(df: pd.DataFrame, attr: str, save_dir: str):
    os.makedirs(save_dir, exist_ok=True)
    metrics = ["mean_acc@10", "mean_rRD", "mean_GED"]
    titles  = ["Mean Accuracy@10 ↑", "Mean rRD ↓", "Mean GED ↓"]
    colors  = ["#1976D2", "#D32F2F", "#F57C00"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, metric, title, color in zip(axes, metrics, titles, colors):
        if metric not in df.columns: continue
        sub  = df[["method", metric]].dropna()
        bars = ax.barh(sub["method"], sub[metric], color=color,
                       alpha=0.82, edgecolor="white")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=8)
        ax.set_xlim(0, max(sub[metric].max() * 1.3, 0.01))
        ax.invert_yaxis()
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        ax.spines[["top", "right"]].set_visible(False)

    plt.suptitle(
        f"Performance & Fairness — {attr.capitalize()}",
        fontsize=13, fontweight="bold",
    )
    plt.tight_layout()
    fname = os.path.join(save_dir, f"aggregate_{attr}.png")
    plt.savefig(fname, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {fname}")


# ══════════════════════════════════════════════════════════════════════════════
# Extra: Training loss curves
# ══════════════════════════════════════════════════════════════════════════════
def plot_training_curves(histories: Dict[str, List[Dict]], save_dir: str):
    os.makedirs(save_dir, exist_ok=True)
    valid = {k: v for k, v in histories.items() if v}
    if not valid:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for mkey, hist in valid.items():
        lbl = _LABELS.get(mkey, mkey)
        ep  = [h["epoch"]     for h in hist]
        lm  = [h["loss_main"] for h in hist]
        la  = [h["loss_adv"]  for h in hist]
        axes[0].plot(ep, lm, marker="o", markersize=3, linewidth=1.8, label=lbl)
        axes[1].plot(ep, la, marker="s", markersize=3, linewidth=1.8, label=lbl)

    for ax, title in zip(axes, ["Contrastive (Main) Loss", "Adversarial Loss"]):
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
        ax.legend(fontsize=8)
        ax.grid(linestyle="--", alpha=0.4)
        ax.spines[["top", "right"]].set_visible(False)

    plt.suptitle("Training Loss Curves", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fname = os.path.join(save_dir, "training_curves.png")
    plt.savefig(fname, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {fname}")
