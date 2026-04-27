"""
Exp 4 — Layer-wise Prior Emergence

For each transformer layer, applies the frozen classifier head to the CLS
token at that layer (extracted via forward hooks on blank images) and measures
how concentrated (KL to uniform) the resulting distribution is.

Usage:
    python -m src.experiments.exp4_layerwise \
        --model vit-b16 --n_images 200 \
        --out results/exp4_layerwise_vit-b16.csv
"""
import argparse
import csv
import math
import torch

from src.models import load_model, setup_sdpa, get_device, MODEL_REGISTRY
from src.data import make_blank_images
from src.features import extract_cls_at_each_layer
from src.metrics import prior_metrics_from_logits

BATCH_SIZE = 50


def run(model_name, n_images, out_path):
    setup_sdpa()
    device = get_device()
    model, processor, hf_id = load_model(model_name, device)

    images = make_blank_images(n_images)

    # Collect CLS at each layer: list of [L, B, D] tensors
    all_layer_cls = []
    for i in range(0, n_images, BATCH_SIZE):
        batch = images[i:i + BATCH_SIZE]
        layer_cls = extract_cls_at_each_layer(model, processor, batch, device)
        all_layer_cls.append(layer_cls.cpu())

    # [L, N, D]
    layer_cls_all = torch.cat(all_layer_cls, dim=1)
    num_layers = layer_cls_all.shape[0]

    rows = []
    for l in range(num_layers):
        cls_l = layer_cls_all[l].to(device)  # [N, D]
        with torch.no_grad():
            logits = model.classifier(cls_l)  # [N, 1000]
        m = prior_metrics_from_logits(logits.cpu())
        rows.append({"model": model_name, "layer": l + 1, **m})
        print(f"  Layer {l+1:2d}: KL={m['kl_to_uniform']:.4f}  H={m['mean_entropy']:.4f}")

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
