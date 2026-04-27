import os
import warnings
import torch
from transformers import ViTForImageClassification, ViTImageProcessor, ViTMAEModel, AutoConfig

warnings.filterwarnings("ignore")

# Models with a classification head — used by all experiments that need logits.
# BEiT is excluded: it uses relative position bias (not absolute PE) and a
# different class (BeitForImageClassification), making it incompatible with
# the PE manipulation code.  See PE_ONLY_REGISTRY for MAE.
MODEL_REGISTRY = {
    "vit-b16": ("google/vit-base-patch16-224",       16, 14),
    "vit-l16": ("google/vit-large-patch16-224",      16, 14),
    "deit-s":  ("facebook/deit-small-patch16-224",   16, 14),
    "deit-b":  ("facebook/deit-base-patch16-224",    16, 14),
}

# Models without a classification head — usable only for PE-structure analysis
# (Exp A: position regression).  MAE uses the identical ViT architecture but
# was pretrained with masked image modelling (the BERT/BEiT analogue that uses
# absolute PE).
PE_ONLY_REGISTRY = {
    "mae-b": ("facebook/vit-mae-base", 16, 14),
}

# Robustness-check variants (exp_d / exp_b).
# "random" — ViT-B/16 architecture with random (untrained) weights.
# "local"  — checkpoint saved by finetune_cifar100.py / finetune_places365.py.
# The processor is always loaded from the HF base model so image pre-processing
# stays identical across all variants.
_BASE_HF_ID = "google/vit-base-patch16-224"
VARIANT_REGISTRY = {
    "vit-b16-random":    (_BASE_HF_ID, 16, 14, "random"),
    "vit-b16-cifar100":  ("checkpoints/vit-b16-cifar100",  16, 14, "local"),
    "vit-b16-places365": ("checkpoints/vit-b16-places365", 16, 14, "local"),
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
    Load a classification ViT by registry key.
    Returns (model, processor, hf_id).
    """
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Available: {list(MODEL_REGISTRY)}")

    hf_id, _, _ = MODEL_REGISTRY[name]
    if device is None:
        device = get_device()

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


def load_pe_only_model(name: str, device: torch.device | None = None):
    """
    Load a model from PE_ONLY_REGISTRY (no classifier head).
    Returns (model, processor, hf_id).
    The PE is at model.embeddings.position_embeddings.
    """
    if name not in PE_ONLY_REGISTRY:
        raise ValueError(f"Unknown PE-only model '{name}'. Available: {list(PE_ONLY_REGISTRY)}")

    hf_id, _, _ = PE_ONLY_REGISTRY[name]
    if device is None:
        device = get_device()

    model = ViTMAEModel.from_pretrained(hf_id)
    processor = ViTImageProcessor.from_pretrained(hf_id)
    model.to(device).eval()
    return model, processor, hf_id


def load_model_variant(name: str, device: torch.device | None = None):
    """
    Load a model from VARIANT_REGISTRY.

    "random" mode: ViT-B/16 architecture with random (untrained) weights.
    "local"  mode: fine-tuned checkpoint saved under checkpoints/.

    Returns (model, processor, display_name) — same shape as load_model().
    Raises FileNotFoundError for "local" variants whose checkpoint does not
    exist yet (run the finetune script first).
    """
    if name not in VARIANT_REGISTRY:
        raise ValueError(f"Unknown variant '{name}'. Available: {list(VARIANT_REGISTRY)}")

    hf_or_path, _, _, mode = VARIANT_REGISTRY[name]
    if device is None:
        device = get_device()

    processor = ViTImageProcessor.from_pretrained(_BASE_HF_ID)

    if mode == "random":
        config = AutoConfig.from_pretrained(hf_or_path)
        model = ViTForImageClassification(config)
    elif mode == "local":
        if not os.path.isdir(hf_or_path):
            raise FileNotFoundError(
                f"Checkpoint for '{name}' not found at '{hf_or_path}'. "
                "Run the corresponding finetune script first."
            )
        try:
            model = ViTForImageClassification.from_pretrained(
                hf_or_path, attn_implementation="eager"
            )
        except TypeError:
            model = ViTForImageClassification.from_pretrained(hf_or_path)
    else:
        raise ValueError(f"Unknown mode '{mode}' in VARIANT_REGISTRY['{name}']")

    model.to(device).eval()
    return model, processor, name


def get_pe_tensor(model) -> torch.Tensor:
    """
    Return the position_embeddings tensor regardless of model family.
    Works for both ViTForImageClassification (model.vit.embeddings)
    and ViTMAEModel (model.embeddings).
    """
    if hasattr(model, "vit"):
        return model.vit.embeddings.position_embeddings
    return model.embeddings.position_embeddings


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
