"""Non-deep baselines: persistence, Lagrangian advection, NWP blend, rule-based flood."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import shift as nd_shift


def persistence(last: np.ndarray, steps: int) -> np.ndarray:
    return np.repeat(last[None], steps, 0)


def estimate_motion(prev: np.ndarray, curr: np.ndarray, max_shift: int = 3) -> tuple[int, int]:
    """Global integer (dy, dx) per step that best maps prev -> curr (brute-force MSE)."""
    best, arg = np.inf, (0, 0)
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            err = np.mean((nd_shift(prev, (dy, dx), order=0, mode="constant") - curr) ** 2)
            if err < best:
                best, arg = err, (dy, dx)
    return arg


def advection(fused_seq: np.ndarray, steps: int, decay: float = 0.97) -> np.ndarray:
    dy, dx = estimate_motion(fused_seq[-2], fused_seq[-1])
    cur, out = fused_seq[-1], []
    for _ in range(steps):
        cur = nd_shift(cur, (dy, dx), order=1, mode="constant") * decay
        out.append(cur)
    return np.stack(out)


def blend(fused_seq: np.ndarray, nwp_future: np.ndarray, w_adv_start: float = 0.9) -> np.ndarray:
    """Advection dominates early lead times, NWP later (linear weight ramp)."""
    steps = nwp_future.shape[0]
    adv = advection(fused_seq, steps)
    w = np.linspace(w_adv_start, 0.2, steps)[:, None, None]
    return (w * adv + (1 - w) * nwp_future).astype(np.float32)


def rule_flood(total_accum_mm: np.ndarray, static: np.ndarray) -> np.ndarray:
    """Crude flood depth (m): excess rainfall over 20 mm scaled by low-lying terrain."""
    dem = static[0]
    return np.clip(0.004 * np.maximum(total_accum_mm - 20.0, 0) * (1.2 - dem), 0, 3.0).astype(np.float32)
