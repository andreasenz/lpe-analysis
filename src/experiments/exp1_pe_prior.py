"""
Exp 1 — PE-Prior Characterization (Main Result)

Feeds blank gray images through each model under each PE mode and records
distribution metrics. This is the central evidence for the paper's thesis.

Usage (HPC):
    python -m src.experiments.exp1_pe_prior \
        --model vit-b16 --n_images 1000 --n_bootstrap 1000 \
        --out results/exp1_vit-b16.csv
"""
import argparse
import json
import csv
import numpy as np
import torch

from src.models import load_model, setup_sdpa, get_device, MODEL_REGISTRY
from src.pe_ops import make_pe_flip_vertical_indices, make_pe_roll_indices, pe_grid_side
from src.data import make_blank_images, make_noise_images
from src.features import logits_from_images
from src.metrics import prior_metrics_from_logits, top_k_classes
from analysis.stats import bootstrap_ci


PE_CONFIGS = [
    ("normal",    "normal",  None),
    ("no_pe",     "no_pe",   None),
    ("random",    "random",  None),
    ("roll_dy3",  "permute", lambda side: make_pe_roll_indices(side, dy=3,  dx=0)),
    ("roll_dy7",  "permute", lambda side: make_pe_roll_indices(side, dy=7,  dx=0)),
    ("flipPE",    "permute", lambda side: make_pe_flip_vertical_indices(side)),
]

BATCH_SIZE = 50


def run(model_name: str, n_images: int, n_bootstrap: int, out_path: str):
    setup_sdpa()
    device = get_device()
    model, processor, hf_id = load_model(model_name, device)
    side = pe_grid_side(model)

    blank_images = make_blank_images(n_images)
    noise_images = make_noise_images(n_images)

    rows = []
    for img_type, images in [("blank", blank_images), ("noise", noise_images)]:
        for config_name, pe_mode, perm_fn in PE_CONFIGS:
            perm = perm_fn(side) if callable(perm_fn) else None

            all_logits = []
            for i in range(0, n_images, BATCH_SIZE):
                batch = images[i:i + BATCH_SIZE]
                logits = logits_from_images(
                    model, processor, batch,
                    pe_mode=pe_mode, permute_indices=perm, device=device,
                )
                all_logits.append(logits.cpu())
            all_logits = torch.cat(all_logits, dim=0)

            metrics = prior_metrics_from_logits(all_logits)
            top_idx, top_probs = top_k_classes(all_logits, k=20)

            # Bootstrap CIs for kl_to_uniform and mean_entropy
            def _kl(idx):
                return prior_metrics_from_logits(all_logits[idx])["kl_to_uniform"]
            def _ent(idx):
                return prior_metrics_from_logits(all_logits[idx])["mean_entropy"]

            ci_kl  = bootstrap_ci(_kl,  n_images, n_bootstrap)
            ci_ent = bootstrap_ci(_ent, n_images, n_bootstrap)

            row = {
                "model": model_name,
                "hf_id": hf_id,
                "image_type": img_type,
                "pe_config": config_name,
                **metrics,
                "kl_ci_low":  ci_kl[0],
                "kl_ci_high": ci_kl[1],
                "ent_ci_low":  ci_ent[0],
                "ent_ci_high": ci_ent[1],
                "top20_class_ids": json.dumps(top_idx.tolist()),
                "top20_probs":     json.dumps([round(float(p), 6) for p in top_probs]),
            }
            rows.append(row)
            print(f"[{model_name}] {img_type:5s} | {config_name:10s} | "
                  f"KL={metrics['kl_to_uniform']:.4f} [{ci_kl[0]:.4f},{ci_kl[1]:.4f}] | "
                  f"H={metrics['mean_entropy']:.4f}")

    fieldnames = list(rows[0].keys())
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {len(rows)} rows -> {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(MODEL_REGISTRY))
    parser.add_argument("--n_images", type=int, default=1000)
    parser.add_argument("--n_bootstrap", type=int, default=1000)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    run(args.model, args.n_images, args.n_bootstrap, args.out)


if __name__ == "__main__":
    main()
