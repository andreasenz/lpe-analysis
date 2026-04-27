"""
Full finetune of ViT-B/16 on Places365.

Places365 is a scene-recognition dataset (365 categories) very different
from ImageNet's object-centric distribution.  Full finetune (including PE)
on Places365 gives a checkpoint where the PE has adapted to scene structure,
testing whether spatial PE geometry persists across training distributions.

The dataset is loaded via torchvision (requires the Places365 standard
split to be downloaded, ~25 GB).  Alternatively, set --hf_dataset to use
a HuggingFace dataset instead (smaller mirror datasets are available).

Usage:
    # Full run (all 1.8M images — use on HPC with large storage)
    python scripts/finetune_places365.py \\
        --data_root /data/places365 \\
        --epochs 3 --batch_size 64 --lr 2e-5 \\
        --out_dir checkpoints/vit-b16-places365

    # Capped run (100k images — good default for ablation)
    python scripts/finetune_places365.py \\
        --data_root /data/places365 \\
        --n_samples 100000 --epochs 3 --batch_size 64 \\
        --out_dir checkpoints/vit-b16-places365

    # Smoke-test (HuggingFace mirror, no local data needed)
    python scripts/finetune_places365.py \\
        --hf_dataset leonardPKU/places365_standard \\
        --n_samples 2000 --epochs 1 \\
        --out_dir checkpoints/vit-b16-places365-smoke
"""
import argparse
import os
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
import torchvision.transforms as T
import torchvision.datasets as tvd
from transformers import (
    ViTForImageClassification,
    ViTImageProcessor,
    get_cosine_schedule_with_warmup,
)

BASE_HF_ID = "google/vit-base-patch16-224"
NUM_LABELS = 365


def build_transforms(processor: ViTImageProcessor, train: bool):
    size = processor.size.get("height", 224)
    if train:
        return T.Compose([
            T.RandomResizedCrop(size, scale=(0.8, 1.0)),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(mean=processor.image_mean, std=processor.image_std),
        ])
    return T.Compose([
        T.Resize(size + 32),
        T.CenterCrop(size),
        T.ToTensor(),
        T.Normalize(mean=processor.image_mean, std=processor.image_std),
    ])


def load_hf_dataset(hf_name: str, processor, n_samples, seed):
    """Fallback: load a HuggingFace Places365 mirror dataset."""
    from datasets import load_dataset
    from PIL import Image

    class HFPlaces365Dataset(torch.utils.data.Dataset):
        def __init__(self, hf_split, transform):
            self.data = hf_split
            self.transform = transform

        def __len__(self):
            return len(self.data)

        def __getitem__(self, idx):
            item = self.data[idx]
            img = item.get("image") or item.get("img")
            if not isinstance(img, Image.Image):
                img = Image.fromarray(img)
            img = img.convert("RGB")
            label = item.get("label") or item.get("fine_label") or item.get("class")
            return self.transform(img), int(label)

    raw = load_dataset(hf_name)
    train_split = raw.get("train") or raw.get("train_256")
    val_split   = raw.get("validation") or raw.get("val") or raw.get("test")

    if n_samples is not None and n_samples < len(train_split):
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(train_split), n_samples, replace=False).tolist()
        train_split = train_split.select(idx)

    train_ds = HFPlaces365Dataset(train_split, build_transforms(processor, train=True))
    val_ds   = HFPlaces365Dataset(val_split,   build_transforms(processor, train=False))
    return train_ds, val_ds


def load_torchvision_dataset(data_root: str, processor, n_samples, seed):
    """Primary path: torchvision Places365 from local download."""
    train_tf = build_transforms(processor, train=True)
    val_tf   = build_transforms(processor, train=False)

    train_ds = tvd.Places365(data_root, split="train-standard",
                             small=True, transform=train_tf, download=False)
    val_ds   = tvd.Places365(data_root, split="val",
                             small=True, transform=val_tf, download=False)

    if n_samples is not None and n_samples < len(train_ds):
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(train_ds), n_samples, replace=False).tolist()
        train_ds = Subset(train_ds, idx)

    return train_ds, val_ds


def run(data_root, hf_dataset, epochs, batch_size, lr, out_dir, n_samples, seed):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    processor = ViTImageProcessor.from_pretrained(BASE_HF_ID)

    print("Loading Places365 ...")
    if hf_dataset:
        train_ds, val_ds = load_hf_dataset(hf_dataset, processor, n_samples, seed)
    else:
        if data_root is None:
            raise ValueError("Provide --data_root (local Places365) or --hf_dataset (HF mirror).")
        train_ds, val_ds = load_torchvision_dataset(data_root, processor, n_samples, seed)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=4, pin_memory=True)

    # Number of actual training samples (Subset doesn't expose len easily)
    n_train = len(train_ds)
    print(f"  Training samples: {n_train} | Val samples: {len(val_ds)}")

    print("Loading ViT-B/16 ...")
    model = ViTForImageClassification.from_pretrained(
        BASE_HF_ID,
        num_labels=NUM_LABELS,
        ignore_mismatched_sizes=True,
    )
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=total_steps // 10, num_training_steps=total_steps
    )
    criterion = torch.nn.CrossEntropyLoss()

    best_val_acc = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for pixel_values, labels in train_loader:
            pixel_values = pixel_values.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            outputs = model(pixel_values=pixel_values)
            loss = criterion(outputs.logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item() * labels.size(0)
            correct += (outputs.logits.argmax(1) == labels).sum().item()
            total += labels.size(0)

        train_acc = correct / total
        train_loss = total_loss / total

        model.eval()
        v_correct, v_total = 0, 0
        with torch.no_grad():
            for pixel_values, labels in val_loader:
                pixel_values = pixel_values.to(device)
                labels = labels.to(device)
                outputs = model(pixel_values=pixel_values)
                v_correct += (outputs.logits.argmax(1) == labels).sum().item()
                v_total += labels.size(0)
        val_acc = v_correct / v_total

        print(f"Epoch {epoch}/{epochs}  "
              f"loss={train_loss:.4f}  train_acc={train_acc:.4f}  val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            os.makedirs(out_dir, exist_ok=True)
            model.save_pretrained(out_dir)
            processor.save_pretrained(out_dir)
            print(f"  ✓ Best checkpoint saved (val_acc={val_acc:.4f})")

    print(f"\nDone. Best val_acc={best_val_acc:.4f}  Checkpoint: {out_dir}")


def main():
    parser = argparse.ArgumentParser()
    # Dataset source (exactly one required at runtime)
    parser.add_argument("--data_root",   default=None,
                        help="Path to local Places365 download (torchvision format)")
    parser.add_argument("--hf_dataset",  default=None,
                        help="HuggingFace dataset name (e.g. leonardPKU/places365_standard)")
    # Training hyperparameters
    parser.add_argument("--epochs",      type=int,   default=3)
    parser.add_argument("--batch_size",  type=int,   default=64)
    parser.add_argument("--lr",          type=float, default=2e-5)
    parser.add_argument("--out_dir",     default="checkpoints/vit-b16-places365")
    parser.add_argument("--n_samples",   type=int,   default=100_000,
                        help="Cap training set size (None = use all)")
    parser.add_argument("--seed",        type=int,   default=42)
    args = parser.parse_args()
    run(args.data_root, args.hf_dataset, args.epochs, args.batch_size,
        args.lr, args.out_dir, args.n_samples, args.seed)


if __name__ == "__main__":
    main()
