"""
Exp 6 — OOD Spatial Bias

Tests whether PE-induced priors hurt accuracy when objects appear at
atypical positions.  Uses content-controlled relocation (relocate_object_patch)
to place the same object at three vertical positions and measures accuracy.

Usage:
    python -m src.experiments.exp6_ood_bias \
        --model vit-b16 --n_images 200 \
        --out results/exp6_ood_bias_vit-b16.csv
"""
import argparse
import csv
import numpy as np
import torch

from src.models import load_model, setup_sdpa, get_device, MODEL_REGISTRY
from src.pe_ops import make_pe_roll_indices, pe_grid_side
from src.data import (load_imagenette, build_imagenette_to_imagenet_mapping,
                      dataset_images_and_labels, sample_dataset, relocate_object_patch)
from src.features import logits_from_images
from src.metrics import imagenette_accuracy
from analysis.stats import cohen_d, wilcoxon_test

BATCH_SIZE = 50

# (label, dy_pixels): 0 = centered, positive = down, negative = up
POSITIONS = [
    ("center",    0),
    ("up_56",   -56),
    ("up_112", -112),
    ("down_56",  56),
    ("down_112", 112),
]


def run(model_name, n_images, out_path):
    setup_sdpa()
    device = get_device()
    model, processor, hf_id = load_model(model_name, device)
    side = pe_grid_side(model)
    dataset = load_imagenette(num_samples=n_images, seed=42)
    mapping = build_imagenette_to_imagenet_mapping(model, dataset)
    idx = sample_dataset(dataset, n_images, seed=42)
    orig_images, labels = dataset_images_and_labels(dataset, idx)

    rows = []
    center_acc = None

    for pos_name, dy in POSITIONS:
        if dy == 0:
            images = orig_images
        else:
            images = [relocate_object_patch(img, dy_pixels=dy, dx_pixels=0) for img in orig_images]

        all_logits = []
        for i in range(0, len(images), BATCH_SIZE):
            l = logits_from_images(model, processor, images[i:i+BATCH_SIZE],
                                   pe_mode="normal", device=device)
            all_logits.append(l.cpu())
        logits = torch.cat(all_logits)
        acc = imagenette_accuracy(logits, labels, mapping)

        if pos_name == "center":
            center_acc = acc

        print(f"  [{model_name}] {pos_name:12s}: acc={acc:.4f}")
        rows.append({
            "model": model_name,
            "position": pos_name,
            "dy_pixels": dy,
            "accuracy": acc,
            "drop_vs_center": round(center_acc - acc, 6) if center_acc is not None else None,
        })

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader(); writer.writerows(rows)
    print(f"\nSaved -> {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(MODEL_REGISTRY))
    parser.add_argument("--n_images", type=int, default=200)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    run(args.model, args.n_images, args.out)


if __name__ == "__main__":
    main()
