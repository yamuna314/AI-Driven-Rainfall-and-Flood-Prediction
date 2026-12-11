from __future__ import annotations

import numpy as np


def device():
    import torch  # lazy so that torch-free tools (evaluate.py) can import this module
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def split_indices(n: int, val_fraction: float, seed: int):
    idx = np.random.default_rng(seed).permutation(n)
    k = max(1, int(n * val_fraction))
    return idx[k:], idx[:k]


def batches(n: int, batch_size: int, shuffle: bool, seed: int = 0):
    order = np.random.default_rng(seed).permutation(n) if shuffle else np.arange(n)
    for i in range(0, n, batch_size):
        yield order[i : i + batch_size]
