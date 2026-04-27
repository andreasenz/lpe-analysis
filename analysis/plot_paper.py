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
MODEL_ORDER = ["vit-b16", "vit-l16", "deit-s", "deit-b", "mae-b"]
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
    "mae-b":   ("masked-image",  "#1a9641"),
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
# Figure 7 — Exp B: PE vector geometry (t-SNE + similarity + spatial/embed)
#
# Reads:
#   exp_b_patches_{tag}.csv   — per-patch: row, col, dist_from_center,
#                               patch_type, tsne1, tsne2
#   exp_b_pairwise_{tag}.csv  — per-pair: spatial_dist, embed_dist, group_pair
# ---------------------------------------------------------------------------

_TYPE_COLORS = {"corner": "#d73027", "edge": "#1a9641", "center": "#2166ac"}

_GROUP_COLORS = {
    "Corner_within": "#d73027",
    "Edge_within":   "#1a9641",
    "Center_within": "#2166ac",
    "Corner-Edge":   "#f46d43",
    "Corner-Center": "#762a83",
    "Edge-Center":   "#00bcd4",
}

# Canonical display order for the 6 similarity bars
_SIM_ORDER = ["Corner_within", "Edge_within", "Center_within",
              "Corner-Edge", "Corner-Center", "Edge-Center"]


def fig7_pe_geometry(results_dir, figures_dir, tag="vit-b16_learned"):
    """4-panel t-SNE + similarity bar + spatial/embed scatter and line."""
    patches_path  = os.path.join(results_dir, f"exp_b_patches_{tag}.csv")
    pairwise_path = os.path.join(results_dir, f"exp_b_pairwise_{tag}.csv")
    if not os.path.exists(patches_path) or not os.path.exists(pairwise_path):
        print(f"[skip Fig 7 ({tag})] CSV not found")
        return

    dfp  = pd.read_csv(patches_path)
    dfpw = pd.read_csv(pairwise_path)

    # ── Layout: 2×3 grid ─────────────────────────────────────────────────
    fig = plt.figure(figsize=(DOUBLE * 1.4, DOUBLE))
    gs  = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.35)
    ax_x    = fig.add_subplot(gs[0, 0])   # t-SNE coloured by X (col)
    ax_y    = fig.add_subplot(gs[0, 1])   # t-SNE coloured by Y (row)
    ax_dist = fig.add_subplot(gs[0, 2])   # t-SNE coloured by dist from centre
    ax_type = fig.add_subplot(gs[1, 0])   # t-SNE coloured by patch type
    ax_sim  = fig.add_subplot(gs[1, 1])   # similarity bar chart
    ax_scat = fig.add_subplot(gs[1, 2])   # spatial vs embed scatter + line

    tsne1, tsne2 = dfp["tsne1"].values, dfp["tsne2"].values
    sc_kw = dict(s=28, linewidths=0, alpha=0.85)

    # X-position (col)
    sc = ax_x.scatter(tsne1, tsne2, c=dfp["col"], cmap="viridis", **sc_kw)
    plt.colorbar(sc, ax=ax_x, fraction=0.046, label="X Coordinate")
    ax_x.set_title("t-SNE: Colored by X Position")
    ax_x.set_xlabel("t-SNE Component 1"); ax_x.set_ylabel("t-SNE Component 2")

    # Y-position (row)
    sc = ax_y.scatter(tsne1, tsne2, c=dfp["row"], cmap="plasma", **sc_kw)
    plt.colorbar(sc, ax=ax_y, fraction=0.046, label="Y Coordinate")
    ax_y.set_title("t-SNE: Colored by Y Position")
    ax_y.set_xlabel("t-SNE Component 1"); ax_y.set_ylabel("t-SNE Component 2")

    # Distance from centre
    sc = ax_dist.scatter(tsne1, tsne2, c=dfp["dist_from_center"],
                         cmap="RdBu_r", **sc_kw)
    plt.colorbar(sc, ax=ax_dist, fraction=0.046, label="Distance")
    ax_dist.set_title("t-SNE: Colored by Distance from Center")
    ax_dist.set_xlabel("t-SNE Component 1"); ax_dist.set_ylabel("t-SNE Component 2")

    # Patch type
    for ptype, color in _TYPE_COLORS.items():
        mask = dfp["patch_type"] == ptype
        ax_type.scatter(tsne1[mask], tsne2[mask], c=color,
                        label=ptype.capitalize(), **sc_kw)
    ax_type.set_title("t-SNE: Colored by Patch Type")
    ax_type.set_xlabel("t-SNE Component 1"); ax_type.set_ylabel("t-SNE Component 2")
    ax_type.legend(fontsize=6, framealpha=0.7)

    # ── Similarity bar chart ─────────────────────────────────────────────
    group_means = dfpw.groupby("group_pair")["embed_dist"].mean()
    # Convert embed_dist (1 - cos_sim) back to cosine_sim
    cos_sim = {g: 1.0 - group_means.get(g, 0.0) for g in _SIM_ORDER}
    overall_mean = float(np.mean(list(cos_sim.values())))

    x = np.arange(len(_SIM_ORDER))
    bars = [cos_sim[g] for g in _SIM_ORDER]
    colors_bar = [_GROUP_COLORS[g] for g in _SIM_ORDER]
    ax_sim.bar(x, bars, color=colors_bar, alpha=0.9)
    ax_sim.axhline(overall_mean, color="black", linestyle="--", linewidth=1,
                   label=f"Mean: {overall_mean:.4f}")
    ax_sim.set_xticks(x)
    labels_sim = [g.replace("_", "\n") for g in _SIM_ORDER]
    ax_sim.set_xticklabels(labels_sim, fontsize=6)
    ax_sim.set_ylabel("Cosine Similarity")
    ax_sim.set_title("Similarity Analysis by Patch Type")
    ax_sim.legend(fontsize=6, framealpha=0.7)

    # ── Spatial vs embedding distance scatter + line ──────────────────────
    sd = dfpw["spatial_dist"].values
    ed = dfpw["embed_dist"].values
    corr = float(np.corrcoef(sd, ed)[0, 1])

    ax_scat.scatter(sd, ed, s=8, alpha=0.25, color="#2166ac")
    ax_scat.text(0.05, 0.95, f"Correlation: {corr:.4f}",
                 transform=ax_scat.transAxes, fontsize=7,
                 bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow", alpha=0.8),
                 va="top")
    ax_scat.set_xlabel("Spatial Distance (patches)")
    ax_scat.set_ylabel("Embedding Distance (1 − cos sim)")
    ax_scat.set_title("Spatial vs Embedding Distance")

    # Overlay mean-by-bin line
    bins = np.arange(0.5, sd.max() + 1.5, 1.0)
    bin_ids = np.digitize(sd, bins)
    bin_centres, bin_means = [], []
    for b in range(1, len(bins) + 1):
        mask = bin_ids == b
        if mask.sum() >= 3:
            bin_centres.append(float(bins[b - 1] + 0.5))
            bin_means.append(float(ed[mask].mean()))
    if bin_centres:
        ax_scat.plot(bin_centres, bin_means, color="#d73027",
                     marker="o", markersize=4, linewidth=1.5)

    model_label = tag.replace("_", " / ")
    fig.suptitle(f"PE Vector Geometry — {model_label}", fontsize=10, y=1.01)
    plt.tight_layout()
    out = os.path.join(figures_dir, f"fig7_pe_geometry_{tag}.pdf")
    save(fig, out)


# ---------------------------------------------------------------------------
# Figure 8 — Exp B: Multi-variant t-SNE comparison
#
# One compact t-SNE panel per model variant (patch-type colouring).
# Reads all exp_b_patches_*.csv files found in results_dir.
# ---------------------------------------------------------------------------

_VARIANT_DISPLAY = {
    "vit-b16_learned":    "ViT-B/16\n(ImageNet)",
    "vit-b16_sinusoidal": "ViT-B/16\n(Sinusoidal PE)",
    "vit-b16_constant":   "ViT-B/16\n(Constant PE)",
    "vit-b16-random_learned":    "ViT-B/16\n(Random weights)",
    "vit-b16-cifar100_learned":  "ViT-B/16\n(CIFAR-100)",
    "vit-b16-places365_learned": "ViT-B/16\n(Places365)",
}


def fig8_pe_geometry_comparison(results_dir, figures_dir):
    """Side-by-side t-SNE panels for all available exp_b variants."""
    patch_files = sorted(
        f for f in os.listdir(results_dir) if f.startswith("exp_b_patches_")
    )
    if not patch_files:
        print("[skip Fig 8] no exp_b_patches_*.csv found")
        return

    tags = [f[len("exp_b_patches_"):-len(".csv")] for f in patch_files]
    n = len(tags)
    ncols = min(n, 3)
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(SINGLE * ncols * 1.1, SINGLE * nrows * 1.2),
                             squeeze=False)

    sc_kw = dict(s=20, linewidths=0, alpha=0.85)
    for ax_row in axes:
        for ax in ax_row:
            ax.set_visible(False)

    for k, tag in enumerate(tags):
        r, c = divmod(k, ncols)
        ax = axes[r][c]
        ax.set_visible(True)

        dfp = pd.read_csv(os.path.join(results_dir, f"exp_b_patches_{tag}.csv"))
        for ptype, color in _TYPE_COLORS.items():
            mask = dfp["patch_type"] == ptype
            ax.scatter(dfp.loc[mask, "tsne1"], dfp.loc[mask, "tsne2"],
                       c=color, label=ptype.capitalize(), **sc_kw)

        ax.set_title(_VARIANT_DISPLAY.get(tag, tag), fontsize=7)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel("t-SNE 1", fontsize=6); ax.set_ylabel("t-SNE 2", fontsize=6)

    # Shared legend
    handles = [mpatches.Patch(color=c, label=t.capitalize())
               for t, c in _TYPE_COLORS.items()]
    fig.legend(handles=handles, loc="lower center", ncol=3,
               fontsize=7, framealpha=0.7, bbox_to_anchor=(0.5, -0.02))

    fig.suptitle("PE Geometry: t-SNE by Patch Type across Training Distributions",
                 fontsize=9)
    plt.tight_layout()
    save(fig, os.path.join(figures_dir, "fig8_pe_geometry_comparison.pdf"))


# ---------------------------------------------------------------------------
# Figure 9 — Exp D: KL-prior robustness across training distributions
#
# Reads results/exp_d_robustness.csv
# Grouped bar: x = PE config, bars grouped by variant.
# ---------------------------------------------------------------------------

def fig9_kl_robustness(results_dir, figures_dir):
    path = os.path.join(results_dir, "exp_d_robustness.csv")
    if not os.path.exists(path):
        print(f"[skip Fig 9] {path} not found")
        return

    df = pd.read_csv(path)
    df = df[df.image_type == "blank"]

    variants  = list(df["variant"].unique())
    pe_cfgs   = [c for c in PE_ORDER if c in df["pe_config"].unique()]

    x = np.arange(len(pe_cfgs))
    n_v = len(variants)
    w   = 0.8 / n_v
    palette_v = plt.cm.tab10(np.linspace(0, 1, n_v))

    fig, ax = plt.subplots(figsize=(DOUBLE, 2.8))
    for i, var in enumerate(variants):
        sub = df[df.variant == var].set_index("pe_config")
        vals   = [sub.loc[c, "kl_to_uniform"] if c in sub.index else 0.0 for c in pe_cfgs]
        ci_lo  = [sub.loc[c, "kl_ci_low"]  if c in sub.index else 0.0 for c in pe_cfgs]
        ci_hi  = [sub.loc[c, "kl_ci_high"] if c in sub.index else 0.0 for c in pe_cfgs]
        errs   = [[v - lo for v, lo in zip(vals, ci_lo)],
                  [hi - v for v, hi in zip(vals, ci_hi)]]
        offset = (i - n_v / 2 + 0.5) * w
        ax.bar(x + offset, vals, w, label=var.replace("/", "\n"),
               color=palette_v[i], alpha=0.85, yerr=errs,
               error_kw=dict(elinewidth=0.7, capsize=1.5))

    ax.set_xticks(x); ax.set_xticklabels(pe_cfgs, fontsize=7)
    ax.set_ylabel("KL to uniform (blank input)")
    ax.set_title("PE-prior strength across training distributions (ViT-B/16 variants)")
    ax.legend(ncol=2, fontsize=6, framealpha=0.7)
    plt.tight_layout()
    save(fig, os.path.join(figures_dir, "fig9_kl_robustness.pdf"))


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

    # New: PE geometry and robustness figures
    for tag in ["vit-b16_learned", "vit-b16_sinusoidal", "vit-b16_constant",
                "vit-b16-random_learned", "vit-b16-cifar100_learned",
                "vit-b16-places365_learned"]:
        fig7_pe_geometry(args.results_dir, args.figures_dir, tag=tag)
    fig8_pe_geometry_comparison(args.results_dir, args.figures_dir)
    fig9_kl_robustness(args.results_dir, args.figures_dir)
    print("Done.")


if __name__ == "__main__":
    main()
