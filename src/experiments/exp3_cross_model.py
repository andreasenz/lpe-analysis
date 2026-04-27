"""
Exp 3 — Cross-Model Comparison

Runs the same blank-image PE-prior protocol as Exp 1 across all registered models.
Produces a single CSV suitable for the grouped bar chart in the paper.

Usage:
    python -m src.experiments.exp3_cross_model \
        --n_images 1000 --n_bootstrap 1000 \
        --out results/exp3_cross_model.csv
"""
import argparse
import csv
import json
import torch

from src.models import load_model, setup_sdpa, get_device, MODEL_REGISTRY
from src.pe_ops import make_pe_flip_vertical_indices, make_pe_roll_indices, pe_grid_side
from src.data import make_blank_images
from src.features import logits_from_images
from src.metrics import prior_metrics_from_logits
from analysis.stats import bootstrap_ci

BATCH_SIZE = 50

PE_CONFIGS = [
    ("normal",   "normal",  None),
    ("no_pe",    "no_pe",   None),
    ("random",   "random",  None),
    ("roll_dy3", "permute", lambda s: make_pe_roll_indices(s, dy=3, dx=0)),
    ("flipPE",   "permute", lambda s: make_pe_flip_vertical_indices(s)),
]


def run_one_model(model_name, n_images, n_bootstrap, device):
    model, processor, hf_id = load_model(model_name, device)
    side = pe_grid_side(model)
    images = make_blank_images(n_images)
    rows = []

    for cfg_name, pe_mode, perm_fn in PE_CONFIGS:
        perm = perm_fn(side) if callable(perm_fn) else None
        all_logits = []
        for i in range(0, n_images, BATCH_SIZE):
            l = logits_from_images(model, processor, images[i:i+BATCH_SIZE],
                                   pe_mode=pe_mode, permute_indices=perm, device=device)
            all_logits.append(l.cpu())
        logits = torch.cat(all_logits)
        m = prior_metrics_from_logits(logits)

        def _kl(idx):
            return prior_metrics_from_logits(logits[idx])["kl_to_uniform"]
        ci = bootstrap_ci(_kl, n_images, n_bootstrap)

        rows.append({
            "model": model_name,
            "hf_id": hf_id,
            "pe_config": cfg_name,
            **m,
            "kl_ci_low": ci[0],
            "kl_ci_high": ci[1],
        })
        print(f"  [{model_name}] {cfg_name:10s}: KL={m['kl_to_uniform']:.4f} "
              f"[{ci[0]:.4f},{ci[1]:.4f}]")

    # Unload model to free GPU memory before next model
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return rows


def run(n_images, n_bootstrap, out_path):
    setup_sdpa()
    device = get_device()
    all_rows = []

    for model_name in MODEL_REGISTRY:
        print(f"\n=== {model_name} ===")
        try:
            rows = run_one_model(model_name, n_images, n_bootstrap, device)
            all_rows.extend(rows)
        except Exception as e:
            print(f"  FAILED: {e}")

    if all_rows:
        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader(); writer.writerows(all_rows)
        print(f"\nSaved {len(all_rows)} rows -> {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_images", type=int, default=1000)
    parser.add_argument("--n_bootstrap", type=int, default=1000)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    run(args.n_images, args.n_bootstrap, args.out)


if __name__ == "__main__":
    main()
