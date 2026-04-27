"""
Publication-quality figure generation for the PE-prior paper.
Reads CSV results from results/ and writes PDF figures to figures/.

Usage:
    python analysis/plot_paper.py
    python analysis/plot_paper.py --results_dir results --figures_dir figures
"""
import argparse
import json
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# AAAI column widths (inches): single = 3.3, double = 6.9
# ---------------------------------------------------------------------------
SINGLE = 3.3
DOUBLE = 6.9
DPI = 300

# AAAI-compatible style
plt.rcParams.update({
    "font.family":      "serif",
    "font.size":        8,
    "axes.titlesize":   9,
    "axes.labelsize":   8,
    "xtick.labelsize":  7,
    "ytick.labelsize":  7,
    "legend.fontsize":  7,
    "figure.dpi":       DPI,
    "axes.spines.top":  False,
    "axes.spines.right":False,
    "axes.grid":        True,
    "grid.alpha":       0.3,
})

PALETTE = {
    "normal":   "#2166ac",
    "no_pe":    "#d73027",
    "random":   "#f46d43",
    "roll_dy3": "#74add1",
    "roll_dy7": "#abd9e9",
    "flipPE":   "#4dac26",
}
MODEL_ORDER = ["vit-b16", "vit-l16", "deit-s", "deit-b", "beit-b"]
PE_ORDER    = ["normal", "no_pe", "random", "roll_dy3", "roll_dy7", "flipPE"]


def save(fig, path):
    fig.savefig(path, bbox_inches="tight", dpi=DPI)
    plt.close(fig)
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Figure 1 — Top-20 preferred classes on blank image (main result)
# ---------------------------------------------------------------------------
def fig1_pe_prior_bar(results_dir, figures_dir):
    path = os.path.join(results_dir, "exp1_vit-b16.csv")
    if not os.path.exists(path):
        print(f"[skip Fig 1] {path} not found")
        return

    df = pd.read_csv(path)
    row_n = df[(df.image_type == "blank") & (df.pe_config == "normal")].iloc[0]
    row_nope = df[(df.image_type == "blank") & (df.pe_config == "no_pe")].iloc[0]

    ids_n    = json.loads(row_n["top20_class_ids"])
    probs_n  = json.loads(row_n["top20_probs"])
    ids_nope = json.loads(row_nope["top20_class_ids"])
    probs_nope = {i: p for i, p in zip(ids_nope, json.loads(row_nope["top20_probs"]))}

    fig, ax = plt.subplots(figsize=(DOUBLE, 2.2))
    x = np.arange(20)
    w = 0.38
    bars1 = ax.bar(x - w/2, probs_n,  w, label="Normal PE",   color=PALETTE["normal"],  alpha=0.9)
    bars2 = ax.bar(x + w/2, [probs_nope.get(i, 0) for i in ids_n], w,
                   label="No PE", color=PALETTE["no_pe"], alpha=0.9)

    ax.set_xticks(x)
    ax.set_xticklabels([str(i) for i in ids_n], rotation=60, ha="right", fontsize=6)
    ax.set_xlabel("ImageNet class index (top-20 under normal PE)")
    ax.set_ylabel("Mean probability")
    ax.set_title("PE-induced class priors on blank images (ViT-B/16)")
    ax.legend(framealpha=0.7)

    # Annotate KL values
    kl_n = row_n["kl_to_uniform"]
    kl_nope = row_nope["kl_to_uniform"]
    ax.text(0.99, 0.95, f"KL normal={kl_n:.3f}  KL no-PE={kl_nope:.3f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=6,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.7))

    save(fig, os.path.join(figures_dir, "fig1_pe_prior_bar.pdf"))


# ---------------------------------------------------------------------------
# Figure 2 — 14×14 patch semantic preference grid
# ---------------------------------------------------------------------------
def fig2_patch_grid(results_dir, figures_dir):
    path = os.path.join(results_dir, "exp2_grid_vit-b16.csv")
    if not os.path.exists(path):
        print(f"[skip Fig 2] {path} not found")
        return

    df = pd.read_csv(path)
    side = int(np.sqrt(len(df)))
    grid = df.sort_values(["row", "col"])["top1_class"].values.reshape(side, side)
    prob_grid = df.sort_values(["row", "col"])["top1_prob"].values.reshape(side, side)

    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.5))

    im0 = axes[0].imshow(grid, cmap="tab20", aspect="equal", interpolation="nearest")
    axes[0].set_title("Top-1 preferred class per patch position")
    axes[0].set_xlabel("Column"); axes[0].set_ylabel("Row")
    plt.colorbar(im0, ax=axes[0], fraction=0.046, label="class index")

    im1 = axes[1].imshow(prob_grid, cmap="YlOrRd", aspect="equal",
                         interpolation="nearest", vmin=0)
    axes[1].set_title("Top-1 probability per patch position")
    axes[1].set_xlabel("Column"); axes[1].set_ylabel("Row")
    plt.colorbar(im1, ax=axes[1], fraction=0.046, label="probability")

    fig.suptitle("PE-induced spatial preference map (ViT-B/16, blank input)", fontsize=9)
    plt.tight_layout()
    save(fig, os.path.join(figures_dir, "fig2_patch_grid.pdf"))


# ---------------------------------------------------------------------------
# Figure 3 — Cross-model comparison grouped bar chart
# ---------------------------------------------------------------------------
def fig3_cross_model(results_dir, figures_dir):
    path = os.path.join(results_dir, "exp3_cross_model.csv")
    if not os.path.exists(path):
        print(f"[skip Fig 3] {path} not found")
        return

    df = pd.read_csv(path)
    df = df[df.image_type == "blank"] if "image_type" in df.columns else df

    models = [m for m in MODEL_ORDER if m in df.model.unique()]
    configs = [c for c in PE_ORDER if c in df.pe_config.unique()]

    x = np.arange(len(models))
    n_cfg = len(configs)
    w = 0.8 / n_cfg
    fig, ax = plt.subplots(figsize=(DOUBLE, 2.5))

    for i, cfg in enumerate(configs):
        sub = df[df.pe_config == cfg].set_index("model")
        vals = [sub.loc[m, "kl_to_uniform"] if m in sub.index else 0.0 for m in models]
        ci_lo = [sub.loc[m, "kl_ci_low"]  if m in sub.index else 0.0 for m in models]
        ci_hi = [sub.loc[m, "kl_ci_high"] if m in sub.index else 0.0 for m in models]
        errs  = [[v - lo for v, lo in zip(vals, ci_lo)],
                 [hi - v for v, hi in zip(vals, ci_hi)]]
        offset = (i - n_cfg / 2 + 0.5) * w
        ax.bar(x + offset, vals, w, label=cfg,
               color=PALETTE.get(cfg, "#888"), alpha=0.9, yerr=errs,
               error_kw=dict(elinewidth=0.8, capsize=2))

    ax.set_xticks(x); ax.set_xticklabels(models)
    ax.set_ylabel("KL to uniform (blank input, normal PE)")
    ax.set_title("PE-prior strength across architectures")
    ax.legend(ncol=2, framealpha=0.7)
    save(fig, os.path.join(figures_dir, "fig3_cross_model.pdf"))


# ---------------------------------------------------------------------------
# Figure 4 — Layer-wise prior emergence
# ---------------------------------------------------------------------------
def fig4_layerwise(results_dir, figures_dir):
    files = [f for f in os.listdir(results_dir) if f.startswith("exp4_layerwise_")]
    if not files:
        print("[skip Fig 4] no exp4_layerwise_*.csv found")
        return

    fig, ax = plt.subplots(figsize=(SINGLE * 1.5, 2.0))
    colors = plt.cm.tab10(np.linspace(0, 1, len(files)))

    for color, fname in zip(colors, sorted(files)):
        df = pd.read_csv(os.path.join(results_dir, fname))
        model = df["model"].iloc[0]
        ax.plot(df["layer"], df["kl_to_uniform"], marker="o", markersize=3,
                linewidth=1, label=model, color=color)

    ax.set_xlabel("Transformer layer")
    ax.set_ylabel("KL to uniform")
    ax.set_title("Layer-wise PE prior emergence (blank input)")
    ax.legend(fontsize=6, framealpha=0.7)
    ax.set_xticks(df["layer"].values)
    save(fig, os.path.join(figures_dir, "fig4_layerwise.pdf"))


# ---------------------------------------------------------------------------
# Table 1 — Ablation accuracy LaTeX table
# ---------------------------------------------------------------------------
def table1_ablation(results_dir, figures_dir):
    files = [f for f in os.listdir(results_dir) if f.startswith("exp5_ablation_")]
    if not files:
        print("[skip Table 1] no exp5_ablation_*.csv found")
        return

    dfs = [pd.read_csv(os.path.join(results_dir, f)) for f in files]
    df = pd.concat(dfs)

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Classification accuracy (Top-1) under PE ablations (mean±std over 5 seeds).}",
        r"\label{tab:ablation}",
        r"\begin{tabular}{llcc}",
        r"\toprule",
        r"Model & PE config & Top-1 & Cohen's $d$ vs normal \\",
        r"\midrule",
    ]
    for model in MODEL_ORDER:
        sub = df[df.model == model]
        if sub.empty:
            continue
        for _, row in sub.iterrows():
            d_str = f"{row.cohen_d_vs_normal:+.2f}" if row.pe_config != "normal" else "---"
            lines.append(
                f"{model} & {row.pe_config} & "
                f"{row.top1_mean:.3f}$\\pm${row.top1_std:.3f} & {d_str} \\\\"
            )
        lines.append(r"\midrule")

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    out_path = os.path.join(figures_dir, "table1_ablation.tex")
    with open(out_path, "w") as f:
        f.write("\n".join(lines))
    print(f"  Saved: {out_path}")


# ---------------------------------------------------------------------------
# Table 2 — Cross-model prior metrics
# ---------------------------------------------------------------------------
def table2_cross_model(results_dir, figures_dir):
    path = os.path.join(results_dir, "exp3_cross_model.csv")
    if not os.path.exists(path):
        print(f"[skip Table 2] {path} not found")
        return

    df = pd.read_csv(path)
    df_n = df[df.pe_config == "normal"].set_index("model")

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{PE-induced prior strength (KL to uniform) across architectures (blank input, normal PE, 95\% CI).}",
        r"\label{tab:cross_model}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Model & KL & 95\% CI & $\bar{H}$ & Top-1 prob \\",
        r"\midrule",
    ]
    for model in MODEL_ORDER:
        if model not in df_n.index:
            continue
        r = df_n.loc[model]
        lines.append(
            f"{model} & {r.kl_to_uniform:.4f} & "
            f"[{r.kl_ci_low:.4f}, {r.kl_ci_high:.4f}] & "
            f"{r.mean_entropy:.4f} & {r.mean_top1:.4f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    out_path = os.path.join(figures_dir, "table2_cross_model.tex")
    with open(out_path, "w") as f:
        f.write("\n".join(lines))
    print(f"  Saved: {out_path}")


# ---------------------------------------------------------------------------
# Figure 5 — Exp D: Pre-training objective scatter
# x = absolute position MAE (from exp_a)
# y = relational probe accuracy "above" on blank images (from exp7)
# Size = KL to uniform (from exp1, normal PE, blank)
# Color = training objective category
# ---------------------------------------------------------------------------

TRAINING_OBJECTIVE = {
    "vit-b16": ("supervised",    "#2166ac"),
    "vit-l16": ("supervised",    "#2166ac"),
    "deit-s":  ("distillation",  "#f46d43"),
    "deit-b":  ("distillation",  "#f46d43"),
    "beit-b":  ("masked-image",  "#1a9641"),
}


def fig5_pretraining_scatter(results_dir, figures_dir):
    # Load Exp A results
    exp_a_files = [f for f in os.listdir(results_dir) if f.startswith("exp_a_")]
    if not exp_a_files:
        print("[skip Fig 5] no exp_a_*.csv found")
        return

    # Load Exp 7 results
    exp7_files = [f for f in os.listdir(results_dir) if f.startswith("exp7_relational_")]
    if not exp7_files:
        print("[skip Fig 5] no exp7_relational_*.csv found")
        return

    # Load Exp 1 results (for KL bubble size)
    exp1_files = [f for f in os.listdir(results_dir) if f.startswith("exp1_")]

    df_a = pd.concat([pd.read_csv(os.path.join(results_dir, f)) for f in exp_a_files])
    df_a = df_a[df_a.pe_type == "learned"].set_index("model")

    df7 = pd.concat([pd.read_csv(os.path.join(results_dir, f)) for f in exp7_files])
    df7_blank_normal = (df7[(df7.image_type == "blank") & (df7.pe_config == "normal")]
                          .set_index("model"))

    kl_map = {}
    if exp1_files:
        df1 = pd.concat([pd.read_csv(os.path.join(results_dir, f)) for f in exp1_files])
        df1_n = df1[(df1.image_type == "blank") & (df1.pe_config == "normal")].set_index("model")
        kl_map = df1_n["kl_to_uniform"].to_dict()

    models = [m for m in MODEL_ORDER
              if m in df_a.index and m in df7_blank_normal.index]
    if not models:
        print("[skip Fig 5] no models present in both exp_a and exp7 results")
        return

    fig, ax = plt.subplots(figsize=(SINGLE * 1.8, SINGLE * 1.5))

    seen_labels = set()
    for m in models:
        mae = df_a.loc[m, "mae_combined"]
        acc = df7_blank_normal.loc[m, "above_mean"]
        kl  = kl_map.get(m, 0.05)
        obj_label, color = TRAINING_OBJECTIVE.get(m, ("unknown", "#888"))

        size = 80 + kl * 600  # bubble size proportional to PE-prior strength

        label = obj_label if obj_label not in seen_labels else None
        seen_labels.add(obj_label)

        ax.scatter(mae, acc, s=size, color=color, alpha=0.85,
                   edgecolors="white", linewidths=0.8, label=label, zorder=3)
        ax.annotate(m, (mae, acc), textcoords="offset points",
                    xytext=(5, 4), fontsize=6, color=color)

    # Reference lines
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.6,
               label="chance (50%)")

    ax.set_xlabel("Absolute position MAE (lower = PE encodes position)")
    ax.set_ylabel("Relational probe accuracy (blank, above)")
    ax.set_title("PE encoding vs. semantic priors by training objective")
    ax.legend(fontsize=6, framealpha=0.7, title="Training obj.", title_fontsize=6)

    # Annotation quadrants
    ax.text(0.02, 0.97, "position\nencoded", transform=ax.transAxes,
            fontsize=5.5, color="gray", va="top", style="italic")
    ax.text(0.70, 0.97, "position\nnot encoded", transform=ax.transAxes,
            fontsize=5.5, color="gray", va="top", style="italic")

    plt.tight_layout()
    save(fig, os.path.join(figures_dir, "fig5_pretraining_scatter.pdf"))


# ---------------------------------------------------------------------------
# Figure 6 — Exp C: Skip-position attack across models
# ---------------------------------------------------------------------------

def fig6_skip_attack(results_dir, figures_dir):
    files = [f for f in os.listdir(results_dir) if f.startswith("exp_c_skip_")]
    if not files:
        print("[skip Fig 6] no exp_c_skip_*.csv found")
        return

    df = pd.concat([pd.read_csv(os.path.join(results_dir, f)) for f in files])
    models = [m for m in MODEL_ORDER if m in df.model.unique()]

    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.2))
    colors = plt.cm.tab10(np.linspace(0, 1, len(models)))

    for ax, metric, ylabel, title in [
        (axes[0], "acc_drop",  "Accuracy drop vs k=1",        "Classification accuracy drop"),
        (axes[1], "kl_drop",   "KL-to-uniform drop vs k=1",   "PE-prior collapse (KL drop)"),
    ]:
        for color, m in zip(colors, models):
            sub = df[df.model == m].sort_values("skip_k")
            ax.plot(sub["skip_k"], sub[metric], marker="o", markersize=4,
                    linewidth=1.2, label=m, color=color)
        ax.set_xlabel("Skip factor k")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xticks([1, 2, 3, 4])
        ax.legend(fontsize=6, framealpha=0.7)

    fig.suptitle("2D skip-position attack: effect on accuracy and PE-induced prior",
                 fontsize=9)
    plt.tight_layout()
    save(fig, os.path.join(figures_dir, "fig6_skip_attack.pdf"))


# ---------------------------------------------------------------------------
# Table 3 — Exp A: Absolute position regression MAE
# ---------------------------------------------------------------------------

def table3_position_regression(results_dir, figures_dir):
    files = [f for f in os.listdir(results_dir) if f.startswith("exp_a_")]
    if not files:
        print("[skip Table 3] no exp_a_*.csv found")
        return

    df = pd.concat([pd.read_csv(os.path.join(results_dir, f)) for f in files])

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Absolute position regression MAE (lower = PE encodes position "
        r"more directly) and relative ordering accuracy on raw PE vectors. "
        r"Sinusoidal is a constructed analytic baseline.}",
        r"\label{tab:position_regression}",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"Model & PE & MAE row & MAE col & MAE combined & Above acc. \\",
        r"\midrule",
    ]
    for model in MODEL_ORDER:
        sub = df[df.model == model]
        if sub.empty:
            continue
        for pe_type in ["learned", "sinusoidal"]:
            row = sub[sub.pe_type == pe_type]
            if row.empty:
                continue
            r = row.iloc[0]
            lines.append(
                f"{model if pe_type == 'learned' else ''} & {pe_type} & "
                f"{r.mae_row:.3f} & {r.mae_col:.3f} & "
                f"{r.mae_combined:.3f} & {r.rel_acc_above:.3f} \\\\"
            )
        lines.append(r"\midrule")

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    out_path = os.path.join(figures_dir, "table3_position_regression.tex")
    with open(out_path, "w") as f:
        f.write("\n".join(lines))
    print(f"  Saved: {out_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--figures_dir", default="figures")
    args = parser.parse_args()

    os.makedirs(args.figures_dir, exist_ok=True)

    print("Generating figures...")
    fig1_pe_prior_bar(args.results_dir, args.figures_dir)
    fig2_patch_grid(args.results_dir, args.figures_dir)
    fig3_cross_model(args.results_dir, args.figures_dir)
    fig4_layerwise(args.results_dir, args.figures_dir)
    fig5_pretraining_scatter(args.results_dir, args.figures_dir)
    fig6_skip_attack(args.results_dir, args.figures_dir)
    table1_ablation(args.results_dir, args.figures_dir)
    table2_cross_model(args.results_dir, args.figures_dir)
    table3_position_regression(args.results_dir, args.figures_dir)
    print("Done.")


if __name__ == "__main__":
    main()
