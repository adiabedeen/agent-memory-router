from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class MemoryBlock:
    block_id: str
    token_count: int
    embedding: np.ndarray
    recency_step: int


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12
    return float(np.dot(a, b) / denom)


def select_context_blocks(
    query_embedding: np.ndarray,
    blocks: list[MemoryBlock],
    token_budget: int,
    lambda_relevance: float = 0.72,
    recency_decay: float = 0.03,
) -> list[MemoryBlock]:
    """
    Greedy Maximal Marginal Relevance (MMR) selection with recency weighting
    subject to a hard token-window capacity constraint.
    """
    if not blocks or token_budget <= 0:
        return []

    max_step = max(b.recency_step for b in blocks)
    selected: list[MemoryBlock] = []
    remaining = list(blocks)
    used_tokens = 0

    while remaining:
        feasible = [b for b in remaining if used_tokens + b.token_count <= token_budget]
        if not feasible:
            break

        best_block: MemoryBlock | None = None
        best_score = -float("inf")

        for cand in feasible:
            rel = _cosine_sim(query_embedding, cand.embedding)
            age = max(0, max_step - cand.recency_step)
            recency_bonus = float(np.exp(-recency_decay * age))
            redundancy = (
                max(_cosine_sim(cand.embedding, s.embedding) for s in selected)
                if selected
                else 0.0
            )
            mmr_score = lambda_relevance * (0.8 * rel + 0.2 * recency_bonus) - (
                1.0 - lambda_relevance
            ) * redundancy

            if mmr_score > best_score:
                best_score = mmr_score
                best_block = cand

        if best_block is None:
            break

        selected.append(best_block)
        used_tokens += best_block.token_count
        remaining.remove(best_block)

    return selected
