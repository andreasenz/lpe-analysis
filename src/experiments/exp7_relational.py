"""
Exp 7 — Relational Probe (Blank / Noise Images)

Trains logistic regressors on pair-wise patch features to predict "patch A is
above/left-of patch B".  Runs over all 5 models × {blank, noise} × PE modes
with 5 seeds and bootstrap CIs.

Usage:
    python -m src.experiments.exp7_relational \
        --model vit-b16 --n_seeds 5 \
        --out results/exp7_relational_vit-b16.csv
"""
import argparse
import csv
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from src.models import load_model, setup_sdpa, get_device, MODEL_REGISTRY
from src.pe_ops import make_pe_roll_indices, pe_grid_side
from src.data import make_blank_images, make_noise_images
from src.features import extract_features_with_pe
from analysis.stats import bootstrap_ci

PE_CONFIGS = [
    ("normal",   "normal",  None),
    ("no_pe",    "no_pe",   None),
    ("random",   "random",  None),
    ("roll_dy3", "permute", lambda s: make_pe_roll_indices(s, dy=3, dx=0)),
]
PAIRS_PER_IMAGE = 3000
N_IMAGES = 10


def build_pair_dataset(patch_emb: np.ndarray, seed: int):
    """patch_emb: [B, P, D]; returns (X [K,4D], y_above, y_left)."""
    rng = np.random.default_rng(seed)
    B, P, D = patch_emb.shape
    side = int(np.sqrt(P))
    xs = np.arange(P) % side
    ys = np.arange(P) // side
    X_l, ya_l, yl_l = [], [], []

    for b in range(B):
        ii = rng.integers(0, P, PAIRS_PER_IMAGE)
        jj = rng.integers(0, P, PAIRS_PER_IMAGE)
        zi, zj = patch_emb[b, ii], patch_emb[b, jj]
        X_l.append(np.concatenate([zi, zj, zi - zj, zi * zj], axis=1))
        ya_l.append((ys[ii] < ys[jj]).astype(np.int32))
        yl_l.append((xs[ii] < xs[jj]).astype(np.int32))

    return (np.concatenate(X_l), np.concatenate(ya_l), np.concatenate(yl_l))


def probe_one(X, y, seed):
    print("    Probing with logistic regression...")
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
    clf = LogisticRegression(max_iter=2000, random_state=seed)
    clf.fit(Xtr, ytr)
    return accuracy_score(yte, clf.predict(Xte))


def run(model_name, n_seeds, out_path):
    setup_sdpa()
    device = get_device()
    print(f"Running Exp 7 (Relational Probe) on {model_name} with {n_seeds} seeds...")
    model, processor, hf_id = load_model(model_name, device)
    side = pe_grid_side(model)

    rows = []
    for img_type in ["blank", "noise"]:
        for cfg_name, pe_mode, perm_fn in PE_CONFIGS:
            perm = perm_fn(side) if callable(perm_fn) else None
            above_seeds, left_seeds = [], []

            for seed in range(n_seeds):
                if img_type == "blank":
                    images = make_blank_images(N_IMAGES)
                else:
                    images = make_noise_images(N_IMAGES, seed=seed)
                print(f"  Seed {seed}: Extracting features with PE mode '{pe_mode}'...")
                _, pf, _ = extract_features_with_pe(model, processor, images,
                                                     pe_mode=pe_mode,
                                                     permute_indices=perm,
                                                     device=device)
                pf_np = pf.detach().cpu().numpy()
                X, ya, yl = build_pair_dataset(pf_np, seed)
                above_seeds.append(probe_one(X, ya, seed))
                left_seeds.append(probe_one(X, yl, seed))

            def _above_stat(idx):
                return np.array(above_seeds)[idx % n_seeds].mean()
            def _left_stat(idx):
                return np.array(left_seeds)[idx % n_seeds].mean()

            ci_a = bootstrap_ci(_above_stat, n_seeds, 1000)
            ci_l = bootstrap_ci(_left_stat,  n_seeds, 1000)

            row = {
                "model": model_name,
                "image_type": img_type,
                "pe_config": cfg_name,
                "above_mean": float(np.mean(above_seeds)),
                "above_std":  float(np.std(above_seeds)),
                "above_ci_low": ci_a[0],
                "above_ci_high": ci_a[1],
                "left_mean": float(np.mean(left_seeds)),
                "left_std":  float(np.std(left_seeds)),
                "left_ci_low": ci_l[0],
                "left_ci_high": ci_l[1],
            }
            rows.append(row)
            print(f"  [{model_name}] {img_type:5s} {cfg_name:10s}: "
                  f"above={row['above_mean']:.4f}  left={row['left_mean']:.4f}")

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader(); writer.writerows(rows)
    print(f"\nSaved -> {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(MODEL_REGISTRY))
    parser.add_argument("--n_seeds", type=int, default=5)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    run(args.model, args.n_seeds, args.out)


if __name__ == "__main__":
    main()
