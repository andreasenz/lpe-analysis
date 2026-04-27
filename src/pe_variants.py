"""
PE variant constructors and injection helper.

Used by exp_b (PE geometry analysis) and exp_d (robustness across training
distributions) to test sinusoidal and constant PE as controlled baselines.
"""
import math

import torch


def make_sinusoidal_pe(side: int, dim: int) -> torch.Tensor:
    """
    2D sinusoidal PE, shape [1, 1+side*side, dim].

    CLS slot (index 0) is the zero vector.  For each patch at grid position
    (r, c), the first dim//2 dimensions encode the row index and the last
    dim//2 dimensions encode the column index, both via the standard
    sin/cos formula from Vaswani et al. (2017).

    This is a *fixed* (non-learned) encoding; it is deterministic and
    purely geometric — a natural geometry baseline.
    """
    half = dim // 2        # dimensions per axis
    n_freq = half // 2     # sin/cos pairs per axis

    positions = torch.arange(side, dtype=torch.float32)
    div_term = torch.exp(
        torch.arange(n_freq, dtype=torch.float32) * -(math.log(10000.0) / n_freq)
    )  # [n_freq]

    # [side, n_freq]
    sin_enc = torch.sin(positions[:, None] * div_term[None, :])
    cos_enc = torch.cos(positions[:, None] * div_term[None, :])

    pe = torch.zeros(1 + side * side, dim)
    for r in range(side):
        for c in range(side):
            idx = r * side + c + 1      # +1 for CLS at index 0
            pe[idx, 0:half:2]   = sin_enc[r]   # row sin
            pe[idx, 1:half:2]   = cos_enc[r]   # row cos
            pe[idx, half::2]    = sin_enc[c]   # col sin
            pe[idx, half + 1::2] = cos_enc[c]  # col cos

    return pe.unsqueeze(0)  # [1, 1+side*side, dim]


def make_constant_pe(side: int, dim: int) -> torch.Tensor:
    """
    Constant PE: every patch position gets the zero vector.

    All spatial information is removed.  This is the strictest null
    baseline: if the model still produces structured outputs it must
    come from the image content alone, not PE geometry.
    Shape [1, 1+side*side, dim].
    """
    return torch.zeros(1, 1 + side * side, dim)


def inject_pe(model, pe_tensor: torch.Tensor) -> None:
    """
    Replace the model's position_embeddings in-place with pe_tensor.

    Works for ViTForImageClassification (model.vit.embeddings) and
    ViTMAEModel (model.embeddings).  The caller is responsible for
    saving the original PE if they need to restore it afterwards:

        original = get_pe_tensor(model).clone()
        inject_pe(model, new_pe)
        ...
        inject_pe(model, original)
    """
    if hasattr(model, "vit"):
        model.vit.embeddings.position_embeddings.data.copy_(pe_tensor)
    else:
        model.embeddings.position_embeddings.data.copy_(pe_tensor)
