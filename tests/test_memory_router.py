import numpy as np
from memory_router import MemoryBlock, allocate_hop_budgets, select_context_blocks


def test_mmr_respects_token_budget() -> None:
    q = np.array([1.0, 0.0, 0.0])
    blocks = [
        MemoryBlock("b1", 300, np.array([0.9, 0.1, 0.0]), 1),
        MemoryBlock("b2", 300, np.array([0.88, 0.12, 0.0]), 2),
        MemoryBlock("b3", 250, np.array([0.1, 0.9, 0.0]), 3),
    ]
    chosen = select_context_blocks(q, blocks, token_budget=550)
    assert sum(b.token_count for b in chosen) <= 550
    assert {b.block_id for b in chosen} == {"b1", "b3"}


def test_hop_budget_sum() -> None:
    res = allocate_hop_budgets([0.2, 0.5, 0.3], total_trajectory_tokens=1500, min_tokens_per_hop=200)
    assert sum(res) == 1500
