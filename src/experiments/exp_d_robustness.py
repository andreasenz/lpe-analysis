"""
Exp D — PE-Prior Robustness Across Training Distributions

Replicates the Exp 1 KL-vs-PE protocol on all model variants to test
whether PE-induced class priors are an artifact of ImageNet pretraining
or a general learned behaviour.

Model variants evaluated:
  vit-b16              — ImageNet pretrained (original claim)
  vit-b16-random       — random (untrained) weights
  vit-b16-cifar100     — full finetune on CIFAR-100 (skipped if checkpoint missing)
  vit-b16-places365    — full finetune on Places365  (skipped if checkpoint missing)
  vit-b16 + sinusoidal — PE replaced with fixed 2D sinusoidal
  vit-b16 + constant   — PE replaced with all-zeros (null baseline)

Usage (HPC):
    python -m src.experiments.exp_d_robustness \\
        --n_images 500 --n_bootstrap 500 \\
        --out results/exp_d_robustness.csv

    # Smoke-test
    python -m src.experiments.exp_d_robustness \\
        --n_images 50 --n_bootstrap 100 \\
        --out results/exp_d_robustness_smoke.csv
"""
import argparse
import csv
import json

import torch

from src.data import make_blank_images, make_noise_images
from src.features import logits_from_images
from src.metrics import prior_metrics_from_logits, top_k_classes
from src.models import (
    VARIANT_REGISTRY, get_device, get_pe_tensor,
    load_model, load_model_variant, setup_sdpa,
)
from src.pe_ops import make_pe_flip_vertical_indices, make_pe_roll_indices, pe_grid_side
from src.pe_variants import inject_pe, make_constant_pe, make_sinusoidal_pe
from analysis.stats import bootstrap_ci


PE_CONFIGS = [
    ("normal",   "normal",  None),
    ("no_pe",    "no_pe",   None),
    ("random",   "random",  None),
    ("roll_dy3", "permute", lambda side: make_pe_roll_indices(side, dy=3, dx=0)),
    ("flipPE",   "permute", lambda side: make_pe_flip_vertical_indices(side)),
]

BATCH_SIZE = 50

# Variants to evaluate.  Each entry: (display_name, base_model, pe_injection)
# pe_injection: None | "sinusoidal" | "constant"
_VARIANTS = [
    ("vit-b16/learned",    "vit-b16",          None),
    ("vit-b16/sinusoidal", "vit-b16",          "sinusoidal"),
    ("vit-b16/constant",   "vit-b16",          "constant"),
    ("vit-b16-random",     "vit-b16-random",   None),
    ("vit-b16-cifar100",   "vit-b16-cifar100", None),
    ("vit-b16-places365",  "vit-b16-places365", None),
]


def _load_variant(variant_name: str, base_model: str, device):
    """Load the model for a given variant (handles both registries)."""
    if base_model == "vit-b16":
        return load_model("vit-b16", device)
    # All others are in VARIANT_REGISTRY
    return load_model_variant(base_model, device)


def run_one_variant(display_name: str, base_model: str, pe_injection,
                    n_images: int, n_bootstrap: int, device):
    print(f"\n=== {display_name} ===")

    try:
        model, processor, hf_id = _load_variant(display_name, base_model, device)
    except FileNotFoundError as e:
        print(f"  SKIP: {e}")
        return []

    side = pe_grid_side(model)
    dim  = get_pe_tensor(model).shape[-1]

    # Inject PE variant if requested (save + restore around the run)
    original_pe = get_pe_tensor(model).data.clone()
    if pe_injection == "sinusoidal":
        inject_pe(model, make_sinusoidal_pe(side, dim).to(device))
        print(f"  PE injected: sinusoidal")
    elif pe_injection == "constant":
        inject_pe(model, make_constant_pe(side, dim).to(device))
        print(f"  PE injected: constant (zeros)")

    blank_images = make_blank_images(n_images)
    noise_images = make_noise_images(n_images)

    rows = []
    try:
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

                def _kl(idx):
                    return prior_metrics_from_logits(all_logits[idx])["kl_to_uniform"]
                def _ent(idx):
                    return prior_metrics_from_logits(all_logits[idx])["mean_entropy"]

                ci_kl  = bootstrap_ci(_kl,  n_images, n_bootstrap)
                ci_ent = bootstrap_ci(_ent, n_images, n_bootstrap)

                row = {
                    "variant":     display_name,
                    "base_model":  base_model,
                    "pe_injection": pe_injection or "learned",
                    "image_type":  img_type,
                    "pe_config":   config_name,
                    **metrics,
                    "kl_ci_low":   ci_kl[0],
                    "kl_ci_high":  ci_kl[1],
                    "ent_ci_low":  ci_ent[0],
                    "ent_ci_high": ci_ent[1],
                    "top20_class_ids": json.dumps(top_idx.tolist()),
                    "top20_probs":     json.dumps([round(float(p), 6) for p in top_probs]),
                }
                rows.append(row)
                print(f"  {img_type:5s} | {config_name:10s} | "
                      f"KL={metrics['kl_to_uniform']:.4f} "
                      f"[{ci_kl[0]:.4f},{ci_kl[1]:.4f}]")
    finally:
        inject_pe(model, original_pe)   # always restore original PE

    return rows


def run(n_images: int, n_bootstrap: int, out_path: str):
    setup_sdpa()
    device = get_device()

    all_rows = []
    for display_name, base_model, pe_injection in _VARIANTS:
        rows = run_one_variant(
            display_name, base_model, pe_injection,
            n_images, n_bootstrap, device,
        )
        all_rows.extend(rows)

    if not all_rows:
        print("No results to write.")
        return

    fieldnames = list(all_rows[0].keys())
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\nSaved {len(all_rows)} rows -> {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_images",   type=int, default=500)
    parser.add_argument("--n_bootstrap", type=int, default=500)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    run(args.n_images, args.n_bootstrap, args.out)


if __name__ == "__main__":
    main()
