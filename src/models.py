import warnings
import torch
from transformers import ViTForImageClassification, ViTImageProcessor, ViTMAEModel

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
