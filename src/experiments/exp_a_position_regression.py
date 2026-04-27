"""
Exp A — Absolute Position Regression on Raw PE Vectors
(vision analogue of Wang & Chen §4.1.1–4.1.2)

Operates *only* on the learned PE weight matrix [196, 768] — no images,
no forward pass.  Asks: can a linear model recover (row, col) from the PE
vectors themselves?

Two tasks:
  1. Absolute regression: predict continuous (row, col) ∈ [0..13]; report MAE.
  2. Relative ordering probe: given (PE_i, PE_j), predict "i is above j"
     and "i is left of j" (binary); report accuracy.
     This is run on the raw PE matrix, *not* on patch embeddings after
     transformer layers — that is already covered by Exp 7.

A sinusoidal baseline is constructed analytically for direct comparison.

Usage:
    python -m src.experiments.exp_a_position_regression \
        --model vit-b16 \
        --out results/exp_a_vit-b16.csv
"""
import argparse
import csv
import math
import numpy as np
import torch
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.model_selection import KFold, train_test_split
from sklearn.metrics import accuracy_score

from src.models import (load_model, load_pe_only_model, get_pe_tensor,
                        setup_sdpa, get_device, MODEL_REGISTRY, PE_ONLY_REGISTRY)
from src.pe_ops import pe_grid_side
from analysis.stats import bootstrap_ci

ALL_MODELS = {**MODEL_REGISTRY, **PE_ONLY_REGISTRY}

N_FOLDS = 5
PAIRS_PER_TRIAL = 5000


# ---------------------------------------------------------------------------
# Sinusoidal PE baseline (Vaswani et al. 2017, 2D row-col variant)
# ---------------------------------------------------------------------------

def make_sinusoidal_pe(side: int, d_model: int = 768) -> np.ndarray:
    """
    Construct a 2D sinusoidal PE of shape [side*side, d_model].
    Each patch at (r, c) gets: PE_row(r, d//2) + PE_col(c, d//2)
    using alternating sin/cos at each half-dimension block.
    """
    half = d_model // 2
    pe = np.zeros((side * side, d_model))
    for p in range(side * side):
        r, c = p // side, p % side
        for i in range(half // 2):
            freq = 1.0 / (10000 ** (2 * i / half))
            pe[p, 2 * i]           = math.sin(r * freq)   # row sin
            pe[p, 2 * i + 1]       = math.cos(r * freq)   # row cos
            pe[p, half + 2 * i]    = math.sin(c * freq)   # col sin
            pe[p, half + 2 * i + 1] = math.cos(c * freq)  # col cos
    return pe


# ---------------------------------------------------------------------------
# Task 1: absolute position regression (linear, 5-fold CV)
# ---------------------------------------------------------------------------

def absolute_position_mae(pe_matrix: np.ndarray, side: int) -> dict:
    """
    Fit Ridge regression from PE vectors to (row, col) with 5-fold CV.
    Returns mean MAE across folds for row, col, and combined.
    """
    P = side * side
    rows_gt = np.array([p // side for p in range(P)], dtype=float)
    cols_gt = np.array([p %  side for p in range(P)], dtype=float)

    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    mae_row, mae_col = [], []

    for train_idx, test_idx in kf.split(pe_matrix):
        X_tr, X_te = pe_matrix[train_idx], pe_matrix[test_idx]

        reg_r = Ridge(alpha=1.0).fit(X_tr, rows_gt[train_idx])
        reg_c = Ridge(alpha=1.0).fit(X_tr, cols_gt[train_idx])

        mae_row.append(np.abs(reg_r.predict(X_te) - rows_gt[test_idx]).mean())
        mae_col.append(np.abs(reg_c.predict(X_te) - cols_gt[test_idx]).mean())

    return {
        "mae_row":      float(np.mean(mae_row)),
        "mae_col":      float(np.mean(mae_col)),
        "mae_combined": float((np.mean(mae_row) + np.mean(mae_col)) / 2),
        "mae_row_std":  float(np.std(mae_row)),
        "mae_col_std":  float(np.std(mae_col)),
    }


# ---------------------------------------------------------------------------
# Task 2: relative ordering probe on raw PE vectors
# ---------------------------------------------------------------------------

def relative_ordering_accuracy(pe_matrix: np.ndarray, side: int,
                                n_pairs: int = PAIRS_PER_TRIAL,
                                seed: int = 42) -> dict:
    """
    Build (PE_i, PE_j) pair features and train logistic regression to predict
    "patch i is above patch j" and "patch i is left of patch j".
    Features: concat(z_i, z_j, z_i - z_j, z_i * z_j).
    """
    rng = np.random.default_rng(seed)
    P = side * side
    ii = rng.integers(0, P, n_pairs)
    jj = rng.integers(0, P, n_pairs)

    zi, zj = pe_matrix[ii], pe_matrix[jj]
    X = np.concatenate([zi, zj, zi - zj, zi * zj], axis=1)

    ri, ci = ii // side, ii % side
    rj, cj = jj // side, jj % side

    y_above = (ri < rj).astype(int)
    y_left  = (ci < cj).astype(int)

    results = {}
    for label, y in [("above", y_above), ("left", y_left)]:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3,
                                               random_state=seed, stratify=y)
        clf = LogisticRegression(max_iter=1000, random_state=seed)
        clf.fit(Xtr, ytr)
        results[f"rel_acc_{label}"] = float(accuracy_score(yte, clf.predict(Xte)))

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(model_name: str, out_path: str):
    setup_sdpa()
    device = get_device()

    if model_name in PE_ONLY_REGISTRY:
        model, _, hf_id = load_pe_only_model(model_name, device)
    else:
        model, _, hf_id = load_model(model_name, device)

    side = pe_grid_side(model)

    # Extract raw PE matrix (no CLS token) — works for both ViT and MAE
    pe_raw = get_pe_tensor(model).data[0, 1:, :]  # [196, 768]
    pe_np  = pe_raw.cpu().numpy()
    d_model = pe_np.shape[1]

    print(f"\n=== {model_name} | PE shape: {pe_np.shape} ===")

    rows = []
    for name, matrix in [("learned", pe_np),
                          ("sinusoidal", make_sinusoidal_pe(side, d_model))]:
        abs_res = absolute_position_mae(matrix, side)
        rel_res = relative_ordering_accuracy(matrix, side)

        row = {"model": model_name, "hf_id": hf_id, "pe_type": name,
               **abs_res, **rel_res}
        rows.append(row)
        print(f"  [{name}] MAE_combined={abs_res['mae_combined']:.4f}  "
              f"above={rel_res['rel_acc_above']:.4f}  "
              f"left={rel_res['rel_acc_left']:.4f}")

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved -> {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(ALL_MODELS))
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    run(args.model, args.out)


if __name__ == "__main__":
    main()
