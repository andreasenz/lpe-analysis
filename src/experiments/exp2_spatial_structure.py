"""
Exp 2 — Spatial Structure of the PE-Induced Prior

For every (dy, dx) roll of PE, records which top-1 class the model predicts
on blank images, and how concentrated (KL) the prior is.
Also builds a per-patch "preferred class" grid by isolating each patch's PE.

Usage:
    python -m src.experiments.exp2_spatial_structure \
        --model vit-b16 --n_images 200 \
        --out_roll results/exp2_roll_vit-b16.csv \
        --out_grid results/exp2_grid_vit-b16.csv
"""
import argparse
import csv
import json
import numpy as np
import torch

from src.models import load_model, setup_sdpa, get_device, MODEL_REGISTRY
from src.pe_ops import make_pe_roll_indices, pe_grid_side
from src.data import make_blank_images
from src.features import logits_from_images
from src.metrics import prior_metrics_from_logits

BATCH_SIZE = 50


def roll_sweep(model, processor, side, n_images, device):
    """Record prior metrics for all (dy, dx) roll offsets in [-6..6]."""
    images = make_blank_images(n_images)
    offsets = range(-6, 7)
    rows = []
    for dy in offsets:
        for dx in offsets:
            perm = make_pe_roll_indices(side, dy=dy, dx=dx)
            all_logits = []
            for i in range(0, n_images, BATCH_SIZE):
                l = logits_from_images(model, processor, images[i:i+BATCH_SIZE],
                                       pe_mode="permute", permute_indices=perm, device=device)
                all_logits.append(l.cpu())
            logits = torch.cat(all_logits)
            m = prior_metrics_from_logits(logits)
            top1 = int(torch.argmax(torch.softmax(logits, -1).mean(0)).item())
            rows.append({"dy": dy, "dx": dx, "top1_class": top1, **m})
    return rows


def patch_preference_grid(model, processor, side, device):
    """
    For each of the 196 patch positions, zero out all PE except that position's,
    run a blank image, record the top-1 predicted class.
    Returns a list of 196 dicts {patch_idx, row, col, top1_class, top1_prob}.
    """
    original_pe = model.vit.embeddings.position_embeddings.data.clone()
    images = make_blank_images(1)
    rows = []

    for p in range(side * side):
        token = p + 1
        masked_pe = torch.zeros_like(original_pe)
        masked_pe[:, token, :] = original_pe[:, token, :]
        model.vit.embeddings.position_embeddings.data = masked_pe

        with torch.no_grad():
            inputs = processor(images=images, return_tensors="pt")
            pv = inputs["pixel_values"].to(device)
            out = model.vit(pixel_values=pv, return_dict=True)
            normed = model.vit.layernorm(out.last_hidden_state)
            cls = normed[:, 0, :]
            logits = model.classifier(cls)
        probs = torch.softmax(logits, -1)[0]
        top1 = int(probs.argmax().item())
        rows.append({
            "patch_idx": p,
            "row": p // side,
            "col": p % side,
            "top1_class": top1,
            "top1_prob": float(probs[top1].item()),
        })

    model.vit.embeddings.position_embeddings.data = original_pe
    return rows


def run(model_name, n_images, out_roll, out_grid):
    setup_sdpa()
    device = get_device()
    model, processor, _ = load_model(model_name, device)
    side = pe_grid_side(model)

    print("Running roll sweep...")
    roll_rows = roll_sweep(model, processor, side, n_images, device)
    with open(out_roll, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(roll_rows[0].keys()))
        writer.writeheader(); writer.writerows(roll_rows)

    print("Building patch preference grid...")
    grid_rows = patch_preference_grid(model, processor, side, device)
    with open(out_grid, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(grid_rows[0].keys()))
        writer.writeheader(); writer.writerows(grid_rows)

    print(f"Saved {len(roll_rows)} roll rows -> {out_roll}")
    print(f"Saved {len(grid_rows)} grid rows -> {out_grid}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(MODEL_REGISTRY))
    parser.add_argument("--n_images", type=int, default=200)
    parser.add_argument("--out_roll", required=True)
    parser.add_argument("--out_grid", required=True)
    args = parser.parse_args()
    run(args.model, args.n_images, args.out_roll, args.out_grid)


if __name__ == "__main__":
    main()
