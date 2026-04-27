"""Dataset loading and image generation utilities."""
import numpy as np
import torch
from PIL import Image
from datasets import load_dataset


# ---------------------------------------------------------------------------
# ImageNet / Imagenette helpers
# ---------------------------------------------------------------------------

def load_imagenette(num_samples: int = 200, seed: int = 42):
    """Load a random subset of the Imagenette validation split."""
    np.random.seed(seed)
    dataset = load_dataset("frgfm/imagenette", "320px", split="validation")
    n = min(num_samples, len(dataset))
    idx = np.random.choice(len(dataset), n, replace=False)
    return dataset.select(idx)


def build_imagenette_to_imagenet_mapping(model, dataset) -> dict:
    """Map Imagenette 0-9 labels to their ImageNet-1k class indices."""
    id2label = {k: v.lower() for k, v in model.config.id2label.items()}
    imagenette_names = dataset.features["label"].names

    hints = {
        "english springer": ["english springer spaniel", "springer spaniel", "english springer"],
        "cassette player": ["cassette player"],
        "chain saw": ["chain saw", "chainsaw"],
        "church": ["church"],
        "french horn": ["french horn"],
        "garbage truck": ["garbage truck", "dustcart", "refuse truck"],
        "gas pump": ["gas pump", "gasoline pump", "petrol pump"],
        "golf ball": ["golf ball"],
        "parachute": ["parachute"],
        "tench": ["tench"],
    }

    mapping = {}
    for i, name in enumerate(imagenette_names):
        key = name.lower().replace("_", " ").strip()
        candidates = [key] + [c.lower().replace("_", " ").strip() for c in hints.get(key, [])]
        hits = []
        for cand in candidates:
            hits = [k for k, v in id2label.items() if cand in v]
            if hits:
                break
        if not hits:
            raise ValueError(f"Cannot map Imagenette class '{name}' to ImageNet id2label.")
        mapping[i] = sorted(hits, key=lambda k: len(id2label[k]))[0]
    return mapping


def dataset_images_and_labels(dataset, indices=None):
    """Return (images, labels_tensor) from dataset rows."""
    if indices is None:
        indices = range(len(dataset))
    images = [dataset[int(i)]["image"].convert("RGB") for i in indices]
    labels = torch.tensor([dataset[int(i)]["label"] for i in indices])
    return images, labels


def sample_dataset(dataset, n: int, seed: int = 42):
    """Random subset indices."""
    np.random.seed(seed)
    return np.random.choice(len(dataset), min(n, len(dataset)), replace=False)


# ---------------------------------------------------------------------------
# Synthetic image generators
# ---------------------------------------------------------------------------

def make_blank_images(n: int, size: tuple = (224, 224), value: int = 128) -> list:
    arr = np.full((size[1], size[0], 3), value, dtype=np.uint8)
    return [Image.fromarray(arr) for _ in range(n)]


def make_noise_images(n: int, seed: int = 0) -> list:
    rng = np.random.default_rng(seed)
    return [Image.fromarray(rng.integers(0, 256, (224, 224, 3), dtype=np.uint8))
            for _ in range(n)]


# ---------------------------------------------------------------------------
# Image transformation utilities
# ---------------------------------------------------------------------------

def relocate_object_patch(
    img: Image.Image,
    dy_pixels: int = 64,
    dx_pixels: int = 0,
    canvas_size: int = 224,
    crop_frac: float = 0.60,
    background_value: int = 128,
) -> Image.Image:
    """
    Crop the central crop_frac of the image and paste it shifted by
    (dx_pixels, dy_pixels) on a blank canvas — content-controlled relocation.
    """
    img = img.convert("RGB").resize((canvas_size, canvas_size), resample=Image.BILINEAR)
    crop_size = max(16, min(int(canvas_size * crop_frac), canvas_size))
    margin = (canvas_size - crop_size) // 2
    crop = img.crop((margin, margin, margin + crop_size, margin + crop_size))

    bg = Image.fromarray(np.full((canvas_size, canvas_size, 3), background_value, np.uint8))

    dst_left = margin + dx_pixels
    dst_top  = margin + dy_pixels
    src_l, src_t, src_r, src_b = 0, 0, crop_size, crop_size

    if dst_left < 0:
        src_l = -dst_left; dst_left = 0
    if dst_top < 0:
        src_t = -dst_top;  dst_top  = 0
    if dst_left + crop_size > canvas_size:
        src_r = canvas_size - dst_left
    if dst_top + crop_size > canvas_size:
        src_b = canvas_size - dst_top

    if src_r > src_l and src_b > src_t:
        bg.paste(crop.crop((src_l, src_t, src_r, src_b)), (dst_left, dst_top))
    return bg


def shift_image_by_patches(
    img: Image.Image,
    dy_patches: int = 0,
    dx_patches: int = 0,
    patch_size: int = 16,
    fill_value: int = 128,
    mode: str = "constant",
) -> Image.Image:
    """Shift image by exact multiples of patch_size pixels."""
    img = img.convert("RGB").resize((224, 224), resample=Image.BILINEAR)
    arr = np.array(img, dtype=np.uint8)
    dy, dx = dy_patches * patch_size, dx_patches * patch_size

    if mode == "wrap":
        return Image.fromarray(np.roll(np.roll(arr, dy, axis=0), dx, axis=1))

    out = np.full_like(arr, fill_value)
    H, W = arr.shape[:2]

    y0s, y1s = max(0, -dy), min(H, H - dy)
    x0s, x1s = max(0, -dx), min(W, W - dx)
    y0d, y1d = max(0,  dy), min(H, H + dy)
    x0d, x1d = max(0,  dx), min(W, W + dx)

    out[y0d:y1d, x0d:x1d] = arr[y0s:y1s, x0s:x1s]
    return Image.fromarray(out)
