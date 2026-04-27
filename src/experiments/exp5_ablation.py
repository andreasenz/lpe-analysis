"""
Exp 5 — Ablation: Classification Accuracy Impact

Measures Top-1 and Top-5 accuracy on real images (ImageNet validation subset
via Imagenette) under different PE conditions.  Runs multiple seeds to produce
paired statistics and effect sizes.

Usage:
    python -m src.experiments.exp5_ablation \
        --model vit-b16 --n_images 500 --n_seeds 5 \
        --out results/exp5_ablation_vit-b16.csv
"""
import argparse
import csv
import numpy as np
import torch

from src.models import load_model, setup_sdpa, get_device, MODEL_REGISTRY
from src.pe_ops import make_pe_flip_vertical_indices, pe_grid_side
from src.data import load_imagenette, build_imagenette_to_imagenet_mapping, \
                     dataset_images_and_labels, sample_dataset
from src.features import logits_from_images
from src.metrics import imagenette_accuracy
from analysis.stats import cohen_d, wilcoxon_test, bootstrap_ci

BATCH_SIZE = 50

PE_CONFIGS = [
    ("normal",  "normal",  None),
    ("no_pe",   "no_pe",   None),
    ("random",  "random",  None),
    ("flipPE",  "permute", lambda s: make_pe_flip_vertical_indices(s)),
]


def accuracy_for_config(model, processor, images, labels, mapping, pe_mode, perm, device):
    all_logits = []
    for i in range(0, len(images), BATCH_SIZE):
        l = logits_from_images(model, processor, images[i:i+BATCH_SIZE],
                               pe_mode=pe_mode, permute_indices=perm, device=device)
        all_logits.append(l.cpu())
    logits = torch.cat(all_logits)

    top1 = imagenette_accuracy(logits, labels, mapping)
    probs = torch.softmax(logits, -1)
    mapped = torch.tensor([mapping[int(y)] for y in labels])
    top5 = probs.topk(5, dim=-1).indices.cpu()
    top5_acc = (top5 == mapped.unsqueeze(1)).any(dim=1).float().mean().item()
    return top1, top5_acc, logits


def run(model_name, n_images, n_seeds, out_path):
    setup_sdpa()
    device = get_device()
    model, processor, hf_id = load_model(model_name, device)
    side = pe_grid_side(model)
    full_dataset = load_imagenette(num_samples=5000, seed=0)
    mapping = build_imagenette_to_imagenet_mapping(model, full_dataset)

    # Collect per-seed per-config accuracies for statistics
    seed_results = {cfg: {"top1": [], "top5": []} for cfg, _, _ in PE_CONFIGS}

    for seed in range(n_seeds):
        idx = sample_dataset(full_dataset, n_images, seed=seed * 13)
        images, labels = dataset_images_and_labels(full_dataset, idx)

        for cfg_name, pe_mode, perm_fn in PE_CONFIGS:
            perm = perm_fn(side) if callable(perm_fn) else None
            t1, t5, _ = accuracy_for_config(model, processor, images, labels,
                                             mapping, pe_mode, perm, device)
            seed_results[cfg_name]["top1"].append(t1)
            seed_results[cfg_name]["top5"].append(t5)
            print(f"  seed={seed} [{cfg_name}]: top1={t1:.4f}  top5={t5:.4f}")

    rows = []
    normal_top1 = seed_results["normal"]["top1"]
    for cfg_name, _, _ in PE_CONFIGS:
        t1_vals = seed_results[cfg_name]["top1"]
        t5_vals = seed_results[cfg_name]["top5"]
        d = cohen_d(normal_top1, t1_vals)
        p = wilcoxon_test(normal_top1, t1_vals) if cfg_name != "normal" else 1.0
        ci1 = bootstrap_ci(lambda idx: np.array(t1_vals)[idx % n_seeds].mean(),
                           n_seeds, 1000)
        rows.append({
            "model": model_name,
            "pe_config": cfg_name,
            "top1_mean": np.mean(t1_vals),
            "top1_std":  np.std(t1_vals),
            "top1_ci_low": ci1[0],
            "top1_ci_high": ci1[1],
            "top5_mean": np.mean(t5_vals),
            "top5_std":  np.std(t5_vals),
            "cohen_d_vs_normal": d,
            "wilcoxon_p_vs_normal": p,
        })

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader(); writer.writerows(rows)
    print(f"\nSaved -> {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(MODEL_REGISTRY))
    parser.add_argument("--n_images", type=int, default=500)
    parser.add_argument("--n_seeds", type=int, default=5)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    run(args.model, args.n_images, args.n_seeds, args.out)


if __name__ == "__main__":
    main()
