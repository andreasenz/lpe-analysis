"""Metrics shared across all experiments."""
import math
import numpy as np
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Logit-level similarity
# ---------------------------------------------------------------------------

def cosine_sim_batch(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Per-sample cosine similarity between two logit tensors [B, C]."""
    return (F.normalize(a, dim=-1) * F.normalize(b, dim=-1)).sum(dim=-1)


def kl_div_batch(p_logits: torch.Tensor, q_logits: torch.Tensor) -> torch.Tensor:
    """Per-sample KL(softmax(p) || softmax(q)) [B]."""
    p = torch.softmax(p_logits, dim=-1)
    q = torch.softmax(q_logits, dim=-1)
    return (p * (torch.log(p + 1e-12) - torch.log(q + 1e-12))).sum(dim=-1)


# ---------------------------------------------------------------------------
# Prior / entropy metrics (for PE-prior analysis)
# ---------------------------------------------------------------------------

def prior_metrics_from_logits(logits: torch.Tensor) -> dict:
    """
    Compute aggregate distribution metrics over a batch of logits [N, C].

    Returns:
      mean_entropy     — average per-sample entropy H(softmax(logit))
      entropy_of_mean  — entropy of the mean class distribution
      kl_to_uniform    — KL(mean_distribution || uniform)
      mean_top1        — average max probability
      mean_top5        — average sum of top-5 probabilities
    """
    probs = torch.softmax(logits, dim=-1)  # [N, C]
    C = probs.shape[-1]

    mean_entropy = -(probs * torch.log(probs + 1e-12)).sum(dim=-1).mean().item()
    mean_prob = probs.mean(dim=0)
    entropy_of_mean = -(mean_prob * torch.log(mean_prob + 1e-12)).sum().item()
    kl_to_uniform = math.log(C) - entropy_of_mean
    mean_top1 = probs.max(dim=-1).values.mean().item()
    mean_top5 = probs.topk(k=5, dim=-1).values.sum(dim=-1).mean().item()

    return {
        "mean_entropy": mean_entropy,
        "entropy_of_mean": entropy_of_mean,
        "kl_to_uniform": kl_to_uniform,
        "mean_top1": mean_top1,
        "mean_top5": mean_top5,
    }


def top_k_classes(logits: torch.Tensor, k: int = 20) -> tuple:
    """
    Return the top-k class indices and their mean probabilities over the batch.
    """
    probs = torch.softmax(logits, dim=-1).mean(dim=0)
    top = torch.topk(probs, k=k)
    return top.indices.cpu().numpy(), top.values.cpu().numpy()


# ---------------------------------------------------------------------------
# Accuracy helpers (Imagenette -> ImageNet mapping)
# ---------------------------------------------------------------------------

def imagenette_accuracy(logits: torch.Tensor, labels: torch.Tensor, mapping: dict) -> float:
    """Accuracy when logits are ImageNet-1k but labels are Imagenette 0-9."""
    preds = torch.argmax(logits, dim=-1).cpu()
    mapped = torch.tensor([mapping[int(y)] for y in labels], dtype=torch.long)
    return (preds == mapped).float().mean().item()


# ---------------------------------------------------------------------------
# Position label helpers (for probing)
# ---------------------------------------------------------------------------

def create_position_labels(num_patches: int = 196, patches_per_side: int = 14) -> dict:
    x = np.arange(num_patches) % patches_per_side
    y = np.arange(num_patches) // patches_per_side
    cx, cy = patches_per_side // 2, patches_per_side // 2

    vpos = np.zeros(num_patches, dtype=int)
    vpos[y <= 4] = 0; vpos[(y > 4) & (y < 9)] = 1; vpos[y >= 9] = 2

    hpos = np.zeros(num_patches, dtype=int)
    hpos[x <= 4] = 0; hpos[(x > 4) & (x < 9)] = 1; hpos[x >= 9] = 2

    dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    dist_bin = (dist > 5).astype(int)

    corner = ((x == 0) | (x == patches_per_side - 1)) & ((y == 0) | (y == patches_per_side - 1))
    edge   = ((x == 0) | (x == patches_per_side - 1) | (y == 0) | (y == patches_per_side - 1)) & ~corner
    ptype  = np.zeros(num_patches, dtype=int)
    ptype[edge] = 1; ptype[corner] = 2

    return {
        "vertical_position": vpos,
        "horizontal_position": hpos,
        "distance_from_center": dist_bin,
        "patch_type": ptype,
    }
