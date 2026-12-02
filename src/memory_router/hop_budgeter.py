from __future__ import annotations
import numpy as np


def allocate_hop_budgets(
    hop_complexities: list[float],
    total_trajectory_tokens: int,
    min_tokens_per_hop: int = 256,
) -> list[int]:
    """Distributes a multi-hop agent token budget proportionally across reasoning steps."""
    n_hops = len(hop_complexities)
    if total_trajectory_tokens < n_hops * min_tokens_per_hop:
        raise ValueError("total_trajectory_tokens below minimum hop floor")

    weights = np.asarray(hop_complexities, dtype=np.float64)
    weights = np.maximum(weights, 1e-6)
    weights /= np.sum(weights)

    pool = total_trajectory_tokens - n_hops * min_tokens_per_hop
    raw = np.floor(weights * pool).astype(int) + min_tokens_per_hop
    remainder = total_trajectory_tokens - int(np.sum(raw))
    for idx in np.argsort(-weights)[:remainder]:
        raw[idx] += 1
    return [int(x) for x in raw]
