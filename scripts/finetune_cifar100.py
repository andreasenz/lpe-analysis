"""
Full finetune of ViT-B/16 on CIFAR-100.

Trains ALL parameters (including the positional embeddings) so that the
resulting checkpoint provides a genuine alternative-distribution baseline
for the PE geometry experiments.

Usage:
    python scripts/finetune_cifar100.py \\
        --epochs 5 --batch_size 64 --lr 2e-5 \\
        --out_dir checkpoints/vit-b16-cifar100

    # Quick smoke-test (1 epoch, 1k samples):
    python scripts/finetune_cifar100.py \\
        --epochs 1 --n_samples 1000 --out_dir checkpoints/vit-b16-cifar100-smoke
"""
import argparse
import os
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
import torchvision.transforms as T
from datasets import load_dataset
from PIL import Image
from transformers import (
    ViTForImageClassification,
    ViTImageProcessor,
    get_cosine_schedule_with_warmup,
)

BASE_HF_ID = "google/vit-base-patch16-224"
NUM_LABELS = 100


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
        T.Resize(size),
        T.CenterCrop(size),
        T.ToTensor(),
        T.Normalize(mean=processor.image_mean, std=processor.image_std),
    ])


class CIFAR100HFDataset(torch.utils.data.Dataset):
    def __init__(self, hf_split, transform):
        self.data = hf_split
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        img = item["img"]
        if not isinstance(img, Image.Image):
            img = Image.fromarray(img)
        img = img.convert("RGB")
        return self.transform(img), item["fine_label"]


def run(epochs: int, batch_size: int, lr: float, out_dir: str,
        n_samples: int | None, seed: int):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    processor = ViTImageProcessor.from_pretrained(BASE_HF_ID)

    print("Loading CIFAR-100 ...")
    raw = load_dataset("cifar100")
    train_hf = raw["train"]
    val_hf   = raw["test"]

    if n_samples is not None and n_samples < len(train_hf):
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(train_hf), n_samples, replace=False).tolist()
        train_hf = train_hf.select(idx)
        print(f"  Using {n_samples} training samples (of {len(raw['train'])})")

    train_ds = CIFAR100HFDataset(train_hf, build_transforms(processor, train=True))
    val_ds   = CIFAR100HFDataset(val_hf,   build_transforms(processor, train=False))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=4, pin_memory=True)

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
    parser.add_argument("--epochs",     type=int,   default=5)
    parser.add_argument("--batch_size", type=int,   default=64)
    parser.add_argument("--lr",         type=float, default=2e-5)
    parser.add_argument("--out_dir",    default="checkpoints/vit-b16-cifar100")
    parser.add_argument("--n_samples",  type=int,   default=None,
                        help="Cap training set size (None = use all 50k)")
    parser.add_argument("--seed",       type=int,   default=42)
    args = parser.parse_args()
    run(args.epochs, args.batch_size, args.lr, args.out_dir, args.n_samples, args.seed)


if __name__ == "__main__":
    main()
