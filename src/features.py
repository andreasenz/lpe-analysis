"""Feature extraction from ViT models under various PE manipulation modes."""
import torch
import torch.nn.functional as F
from src.models import get_device


def extract_features_with_pe(
    model,
    processor,
    images: list,
    pe_mode: str = "normal",
    swap_indices=None,
    permute_indices=None,
    device: torch.device | None = None,
):
    """
    Run a forward pass under the requested PE modification.

    pe_mode options:
      "normal"  — unmodified PE
      "no_pe"   — zero out all PE vectors
      "random"  — replace PE with iid Gaussian noise
      "swap"    — swap top/bottom halves; requires swap_indices=(top_idx, bottom_idx)
      "permute" — arbitrary permutation; requires permute_indices=(src_tokens, dst_tokens)

    Returns:
      cls_features:    [B, D]   CLS token after final LayerNorm (matches classifier head)
      patch_features:  [B, P, D] patch tokens from last_hidden_state (pre-norm)
      attentions_last: [B, H, T, T] last-layer attention weights
    """
    if device is None:
        device = get_device()

    model.eval()
    original_pe = model.vit.embeddings.position_embeddings.data.clone()

    try:
        if pe_mode == "no_pe":
            model.vit.embeddings.position_embeddings.data.zero_()

        elif pe_mode == "random":
            model.vit.embeddings.position_embeddings.data = torch.randn_like(original_pe)

        elif pe_mode == "swap":
            if swap_indices is None:
                raise ValueError("swap_indices required for pe_mode='swap'")
            top_idx, bottom_idx = swap_indices
            new_pe = original_pe.clone()
            new_pe[:, top_idx, :] = original_pe[:, bottom_idx, :]
            new_pe[:, bottom_idx, :] = original_pe[:, top_idx, :]
            model.vit.embeddings.position_embeddings.data = new_pe

        elif pe_mode == "permute":
            if permute_indices is None:
                raise ValueError("permute_indices required for pe_mode='permute'")
            src_tokens, dst_tokens = permute_indices
            new_pe = original_pe.clone()
            new_pe[:, dst_tokens, :] = original_pe[:, src_tokens, :]
            model.vit.embeddings.position_embeddings.data = new_pe

        with torch.no_grad():
            inputs = processor(images=images, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(device)

            outputs = model.vit(
                pixel_values=pixel_values,
                output_hidden_states=True,
                output_attentions=True,
                return_dict=True,
            )

            if outputs.attentions is None:
                raise RuntimeError(
                    "outputs.attentions is None — SDPA/Flash path still active. "
                    "Call setup_sdpa() before loading models and ensure "
                    "attn_implementation='eager' is set."
                )

            last_hidden = outputs.last_hidden_state          # [B, T, D]
            patch_features = last_hidden[:, 1:, :]           # [B, P, D]
            normed = model.vit.layernorm(last_hidden)
            cls_features = normed[:, 0, :]                   # [B, D]
            attentions_last = outputs.attentions[-1]         # [B, H, T, T]

            return cls_features, patch_features, attentions_last

    finally:
        model.vit.embeddings.position_embeddings.data = original_pe


def logits_from_images(model, processor, images, pe_mode="normal",
                       swap_indices=None, permute_indices=None,
                       device=None) -> torch.Tensor:
    """Convenience wrapper: returns ImageNet logits [B, 1000]."""
    cls_f, _, _ = extract_features_with_pe(
        model, processor, images,
        pe_mode=pe_mode, swap_indices=swap_indices,
        permute_indices=permute_indices, device=device,
    )
    with torch.no_grad():
        return model.classifier(cls_f)


def extract_cls_at_each_layer(model, processor, images, device=None) -> torch.Tensor:
    """
    Register forward hooks on every transformer encoder block and collect the
    CLS token representation (pre LayerNorm) after each layer.

    Returns: [num_layers, B, D]
    """
    if device is None:
        device = get_device()

    layer_cls = []
    hooks = []

    for block in model.vit.encoder.layer:
        def hook_fn(module, input, output, _store=layer_cls):
            hidden = output[0] if isinstance(output, tuple) else output
            _store.append(hidden[:, 0, :].detach().cpu())
        hooks.append(block.register_forward_hook(hook_fn))

    try:
        with torch.no_grad():
            inputs = processor(images=images, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(device)
            model.vit(pixel_values=pixel_values, return_dict=True)
    finally:
        for h in hooks:
            h.remove()

    return torch.stack(layer_cls, dim=0)  # [L, B, D]
