"""
Exp B — PE Vector Geometry Analysis

Analyses the intrinsic geometry of position-embedding vectors without any
image input.  For each model/PE-variant combination it produces:

  1. Per-patch CSV  (exp_b_patches_{tag}.csv)
       patch_idx, row, col, dist_from_center, patch_type, tsne1, tsne2

  2. Pairwise CSV   (exp_b_pairwise_{tag}.csv)
       i, j, spatial_dist, embed_dist, group_pair
       — one row per unordered patch pair (196*195/2 = 19 110 rows)
       — used by plot_paper for scatter plot, line plot, and bar chart

Usage (HPC):
    # Pretrained model, learned PE
    python -m src.experiments.exp_b_pe_geometry \\
        --model vit-b16 --pe_variant learned \\
        --out_patches  results/exp_b_patches_vit-b16_learned.csv \\
        --out_pairwise results/exp_b_pairwise_vit-b16_learned.csv

    # Same backbone, sinusoidal PE injected
    python -m src.experiments.exp_b_pe_geometry \\
        --model vit-b16 --pe_variant sinusoidal \\
        --out_patches  results/exp_b_patches_vit-b16_sinusoidal.csv \\
        --out_pairwise results/exp_b_pairwise_vit-b16_sinusoidal.csv

    # Random-weight model (no pretraining)
    python -m src.experiments.exp_b_pe_geometry \\
        --model vit-b16-random --pe_variant learned \\
        --out_patches  results/exp_b_patches_vit-b16-random_learned.csv \\
        --out_pairwise results/exp_b_pairwise_vit-b16-random_learned.csv
"""
import argparse
import csv
import math

import numpy as np
import torch
from sklearn.manifold import TSNE

from src.models import (
    MODEL_REGISTRY, VARIANT_REGISTRY,
    get_device, get_pe_tensor, load_model, load_model_variant, setup_sdpa,
)
from src.pe_ops import pe_grid_side
from src.pe_variants import inject_pe, make_constant_pe, make_sinusoidal_pe


# ── Patch-type helpers ────────────────────────────────────────────────────────

def _patch_type(r: int, c: int, side: int) -> str:
    on_row_edge = r == 0 or r == side - 1
    on_col_edge = c == 0 or c == side - 1
    if on_row_edge and on_col_edge:
        return "corner"
    if on_row_edge or on_col_edge:
        return "edge"
    return "center"


def _group_pair_label(t1: str, t2: str) -> str:
    """Canonical label for a cosine-similarity group (within or cross)."""
    if t1 == t2:
        return f"{t1.capitalize()}_within"
    types = tuple(sorted([t1, t2]))
    return f"{types[0].capitalize()}-{types[1].capitalize()}"


# ── Core geometry computation ─────────────────────────────────────────────────

def compute_geometry(pe_vectors: np.ndarray, side: int):
    """
    pe_vectors: [N, D] where N = side*side, already stripped of CLS.

    Returns:
      patch_rows — list of dicts for per-patch CSV
      pair_rows  — list of dicts for pairwise CSV
    """
    N = side * side
    assert pe_vectors.shape[0] == N, f"Expected {N} patch vectors, got {pe_vectors.shape[0]}"

    center = (side - 1) / 2.0  # 6.5 for side=14

    # Build per-patch metadata
    types = []
    rows_idx = []
    cols_idx = []
    dists = []
    for idx in range(N):
        r, c = divmod(idx, side)
        rows_idx.append(r)
        cols_idx.append(c)
        dists.append(math.hypot(r - center, c - center))
        types.append(_patch_type(r, c, side))

    # t-SNE on PE vectors
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, n_iter=1000)
    coords = tsne.fit_transform(pe_vectors)   # [N, 2]

    patch_rows = []
    for idx in range(N):
        patch_rows.append({
            "patch_idx":        idx,
            "row":              rows_idx[idx],
            "col":              cols_idx[idx],
            "dist_from_center": round(dists[idx], 4),
            "patch_type":       types[idx],
            "tsne1":            round(float(coords[idx, 0]), 4),
            "tsne2":            round(float(coords[idx, 1]), 4),
        })

    # Normalise PE vectors for cosine similarity
    norms = np.linalg.norm(pe_vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    pe_norm = pe_vectors / norms   # [N, D]

    # Pairwise computation
    pair_rows = []
    for i in range(N):
        for j in range(i + 1, N):
            ri, ci_ = rows_idx[i], cols_idx[i]
            rj, cj_ = rows_idx[j], cols_idx[j]
            spatial_dist = math.hypot(ri - rj, ci_ - cj_)
            cos_sim = float(np.dot(pe_norm[i], pe_norm[j]))
            embed_dist = 1.0 - cos_sim
            pair_rows.append({
                "i":            i,
                "j":            j,
                "spatial_dist": round(spatial_dist, 4),
                "embed_dist":   round(embed_dist, 6),
                "group_pair":   _group_pair_label(types[i], types[j]),
            })

    return patch_rows, pair_rows


# ── Run ───────────────────────────────────────────────────────────────────────

def run(model_name: str, pe_variant: str, out_patches: str, out_pairwise: str):
    setup_sdpa()
    device = get_device()

    # Load model (pretrained, variant, or finetuned)
    if model_name in MODEL_REGISTRY:
        model, _, _ = load_model(model_name, device)
    elif model_name in VARIANT_REGISTRY:
        model, _, _ = load_model_variant(model_name, device)
    else:
        raise ValueError(
            f"Unknown model '{model_name}'. "
            f"Available: {list(MODEL_REGISTRY) + list(VARIANT_REGISTRY)}"
        )

    side = pe_grid_side(model)
    dim = get_pe_tensor(model).shape[-1]

    # Optionally inject a PE variant
    original_pe = get_pe_tensor(model).data.clone()
    try:
        if pe_variant == "sinusoidal":
            inject_pe(model, make_sinusoidal_pe(side, dim).to(device))
        elif pe_variant == "constant":
            inject_pe(model, make_constant_pe(side, dim).to(device))
        elif pe_variant != "learned":
            raise ValueError(f"Unknown pe_variant '{pe_variant}'. Choose: learned|sinusoidal|constant")

        # Extract patch PE vectors (skip CLS at index 0)
        pe_tensor = get_pe_tensor(model).data  # [1, 1+N, D]
        pe_np = pe_tensor[0, 1:, :].cpu().float().numpy()   # [N, D]
    finally:
        inject_pe(model, original_pe)   # always restore

    tag = f"{model_name}_{pe_variant}"
    print(f"[{tag}] side={side}, dim={dim}, patches={pe_np.shape[0]}")

    patch_rows, pair_rows = compute_geometry(pe_np, side)

    # Inject model/variant columns
    for r in patch_rows:
        r["model"] = model_name
        r["pe_variant"] = pe_variant
    for r in pair_rows:
        r["model"] = model_name
        r["pe_variant"] = pe_variant

    # Write per-patch CSV
    fieldnames_p = ["model", "pe_variant", "patch_idx", "row", "col",
                    "dist_from_center", "patch_type", "tsne1", "tsne2"]
    with open(out_patches, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames_p)
        w.writeheader()
        w.writerows(patch_rows)
    print(f"  Saved {len(patch_rows)} patch rows -> {out_patches}")

    # Write pairwise CSV
    fieldnames_pw = ["model", "pe_variant", "i", "j",
                     "spatial_dist", "embed_dist", "group_pair"]
    with open(out_pairwise, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames_pw)
        w.writeheader()
        w.writerows(pair_rows)
    print(f"  Saved {len(pair_rows)} pair rows -> {out_pairwise}")


def main():
    all_models = list(MODEL_REGISTRY) + list(VARIANT_REGISTRY)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",       required=True, choices=all_models)
    parser.add_argument("--pe_variant",  default="learned",
                        choices=["learned", "sinusoidal", "constant"])
    parser.add_argument("--out_patches",  required=True)
    parser.add_argument("--out_pairwise", required=True)
    args = parser.parse_args()
    run(args.model, args.pe_variant, args.out_patches, args.out_pairwise)


if __name__ == "__main__":
    main()
