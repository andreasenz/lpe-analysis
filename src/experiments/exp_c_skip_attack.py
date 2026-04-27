"""
Exp C — 2D Skip-Position Attack
(vision analogue of Wang & Chen §5.2 "skip position attack")

Original (text): z_i = WE(x_i) + PE(i * k)
                 Consecutive tokens i and i+1 now receive PE vectors that are
                 k steps apart, destroying local-neighbourhood structure.

2D extension: patch at grid position (r, c) receives the PE vector from
              ((r * k) % side, (c * k) % side).
              Neighbouring patches still receive different PE vectors, but
              their PE 'distance' is multiplied by k, disrupting any
              proximity-based encoding.

Two measurements:
  1. PE-prior strength on blank images (KL to uniform):
     Does the skip attack destroy the semantic prior?
     - Models whose PE encodes local neighbourhood (BEiT / BERT-like) should
       lose their prior structure under skip.
     - Models with absolute position encoding (ViT-supervised / GPT-2-like)
       should lose it differently (PE vectors no longer map to the expected
       spatial positions).
  2. Classification accuracy on real images:
     How much does classification degrade under each skip level?

Run for k ∈ {1 (baseline), 2, 3, 4} and all registered models.

Usage:
    python -m src.experiments.exp_c_skip_attack \
        --model vit-b16 --n_images 500 \
        --out results/exp_c_skip_vit-b16.csv
"""
import argparse
import csv
import torch
import numpy as np

from src.models import load_model, setup_sdpa, get_device, MODEL_REGISTRY
from src.pe_ops import pe_grid_side, make_pe_skip_indices
from src.data import (make_blank_images, load_imagenette,
                      build_imagenette_to_imagenet_mapping,
                      dataset_images_and_labels, sample_dataset)
from src.features import logits_from_images
from src.metrics import prior_metrics_from_logits, imagenette_accuracy
from analysis.stats import bootstrap_ci

BATCH_SIZE = 50
SKIP_FACTORS = [1, 2, 3, 4]


def run(model_name: str, n_images: int, out_path: str):
    setup_sdpa()
    device = get_device()
    model, processor, hf_id = load_model(model_name, device)
    side = pe_grid_side(model)

    # --- Real images for accuracy ---
    dataset = load_imagenette(num_samples=n_images, seed=42)
    mapping = build_imagenette_to_imagenet_mapping(model, dataset)
    idx = sample_dataset(dataset, n_images, seed=42)
    real_images, labels = dataset_images_and_labels(dataset, idx)

    # --- Blank images for prior analysis ---
    blank_images = make_blank_images(1000)

    rows = []
    for k in SKIP_FACTORS:
        perm = make_pe_skip_indices(side, k) if k > 1 else None
        pe_mode = "permute" if k > 1 else "normal"

        # Prior on blank images
        all_logits = []
        for i in range(0, 1000, BATCH_SIZE):
            l = logits_from_images(model, processor, blank_images[i:i+BATCH_SIZE],
                                   pe_mode=pe_mode, permute_indices=perm, device=device)
            all_logits.append(l.cpu())
        blank_logits = torch.cat(all_logits)
        prior = prior_metrics_from_logits(blank_logits)

        def _kl(idx_):
            return prior_metrics_from_logits(blank_logits[idx_])["kl_to_uniform"]
        ci_kl = bootstrap_ci(_kl, 1000, 500)

        # Accuracy on real images
        real_logits = []
        for i in range(0, len(real_images), BATCH_SIZE):
            l = logits_from_images(model, processor, real_images[i:i+BATCH_SIZE],
                                   pe_mode=pe_mode, permute_indices=perm, device=device)
            real_logits.append(l.cpu())
        real_logits = torch.cat(real_logits)
        acc = imagenette_accuracy(real_logits, labels, mapping)

        row = {
            "model": model_name,
            "hf_id": hf_id,
            "skip_k": k,
            "accuracy": acc,
            **prior,
            "kl_ci_low":  ci_kl[0],
            "kl_ci_high": ci_kl[1],
        }
        rows.append(row)
        print(f"  [{model_name}] k={k}: acc={acc:.4f}  "
              f"KL={prior['kl_to_uniform']:.4f} [{ci_kl[0]:.4f},{ci_kl[1]:.4f}]")

    # Compute drops relative to k=1 baseline
    baseline_acc = rows[0]["accuracy"]
    baseline_kl  = rows[0]["kl_to_uniform"]
    for row in rows:
        row["acc_drop"]  = round(baseline_acc - row["accuracy"],        6)
        row["kl_drop"]   = round(baseline_kl  - row["kl_to_uniform"],   6)

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved -> {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(MODEL_REGISTRY))
    parser.add_argument("--n_images", type=int, default=500)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    run(args.model, args.n_images, args.out)


if __name__ == "__main__":
    main()
