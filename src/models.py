import warnings
import torch
from transformers import ViTForImageClassification, ViTImageProcessor

warnings.filterwarnings("ignore")

# Model registry: name -> (hf_id, patch_size, grid_side)
MODEL_REGISTRY = {
    "vit-b16": ("google/vit-base-patch16-224",  16, 14),
    "vit-l16": ("google/vit-large-patch16-224", 16, 14),
    "deit-s":  ("facebook/deit-small-patch16-224", 16, 14),
    "deit-b":  ("facebook/deit-base-patch16-224",  16, 14),
    "beit-b":  ("microsoft/beit-base-patch16-224", 16, 14),
}


def setup_sdpa():
    """Disable Flash/mem-efficient SDPA so attention weights are always materialized."""
    if torch.cuda.is_available():
        try:
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)
        except Exception:
            pass


def load_model(name: str, device: torch.device | None = None):
    """
    Load a ViT-style classification model by registry key.
    Returns (model, processor, hf_id).
    """
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Available: {list(MODEL_REGISTRY)}")

    hf_id, _, _ = MODEL_REGISTRY[name]
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    try:
        model = ViTForImageClassification.from_pretrained(hf_id, attn_implementation="eager")
    except TypeError:
        model = ViTForImageClassification.from_pretrained(hf_id)
        for cfg in (model.config, getattr(model, "vit", model).config):
            for attr in ("attn_implementation", "_attn_implementation"):
                if hasattr(cfg, attr):
                    setattr(cfg, attr, "eager")

    processor = ViTImageProcessor.from_pretrained(hf_id)
    model.to(device).eval()
    return model, processor, hf_id


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
