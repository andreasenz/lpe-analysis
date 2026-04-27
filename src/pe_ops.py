"""PE permutation utilities: flip, roll, arbitrary grid permutations."""
import numpy as np
from src.models import get_pe_tensor


def pe_grid_side(model) -> int:
    T = get_pe_tensor(model).shape[1]  # CLS + patches
    P = T - 1
    side = int(np.sqrt(P))
    assert side * side == P, f"Non-square patch grid: P={P}"
    return side


def make_perm_indices_from_dst(dst_grid: np.ndarray):
    """
    dst_grid: [side, side] where entry (r,c) holds the *source* patch index
              that will be placed at destination position (r,c).
    Returns (src_tokens, dst_tokens) such that:
        new_pe[:, dst_tokens, :] = old_pe[:, src_tokens, :]
    Token indices include the +1 CLS offset.
    """
    side = dst_grid.shape[0]
    P = side * side
    dst = dst_grid.reshape(-1)
    src_tokens = dst + 1   # +1 to skip CLS
    dst_tokens = np.arange(P) + 1
    return src_tokens, dst_tokens


def make_pe_flip_vertical_indices(side: int):
    """Permutation that flips PE top↔bottom."""
    grid = np.arange(side * side).reshape(side, side)
    return make_perm_indices_from_dst(np.flipud(grid))


def make_pe_flip_horizontal_indices(side: int):
    """Permutation that flips PE left↔right."""
    grid = np.arange(side * side).reshape(side, side)
    return make_perm_indices_from_dst(np.fliplr(grid))


def make_pe_roll_indices(side: int, dy: int = 0, dx: int = 0):
    """Permutation that rolls PE by (dy rows, dx cols) — toroidal wrap."""
    grid = np.arange(side * side).reshape(side, side)
    rolled = np.roll(np.roll(grid, dy, axis=0), dx, axis=1)
    return make_perm_indices_from_dst(rolled)


def make_pe_skip_indices(side: int, k: int):
    """
    2D skip-position attack (vision analogue of Wang & Chen §5.2).

    Patch at grid position (r, c) receives the PE vector that originally
    belonged to position ((r*k) % side, (c*k) % side).  This multiplies
    the effective 'distance' between neighbouring patches in PE space by k,
    disrupting any local-neighbourhood structure in the PE matrix while
    keeping every PE vector in use (no zeroing, no noise).

    Returns (src_tokens, dst_tokens) for use with pe_mode='permute'.
    """
    src_grid = np.zeros((side, side), dtype=int)
    for r in range(side):
        for c in range(side):
            src_r = (r * k) % side
            src_c = (c * k) % side
            src_grid[r, c] = src_r * side + src_c
    return make_perm_indices_from_dst(src_grid)


def make_top_bottom_swap_indices(side: int):
    """Returns (top_token_indices, bottom_token_indices) for explicit top↔bottom swap."""
    P = side * side
    top, bottom = [], []
    for p in range(P):
        y = p // side
        token = p + 1
        if y < side // 2:
            top.append(token)
        else:
            bottom.append(token)
    return np.array(top), np.array(bottom)
