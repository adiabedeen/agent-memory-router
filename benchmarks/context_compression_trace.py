from __future__ import annotations
import numpy as np
from memory_router.hop_budgeter import allocate_hop_budgets
from memory_router.submodular_selector import MemoryBlock, select_context_blocks


def main() -> None:
    rng = np.random.default_rng(11)
    dim = 32
    query = rng.normal(size=dim)

    blocks: list[MemoryBlock] = []
    for i in range(25):
        emb = query + rng.normal(scale=0.65, size=dim) if i % 4 == 0 else rng.normal(size=dim)
        blocks.append(
            MemoryBlock(
                block_id=f"mem_{i}",
                token_count=int(rng.integers(120, 320)),
                embedding=emb,
                recency_step=i,
            )
        )

    budgets = allocate_hop_budgets([0.3, 0.8, 0.5], total_trajectory_tokens=2400)
    chosen = select_context_blocks(query, blocks, token_budget=budgets[1])
    total_avail = sum(b.token_count for b in blocks)
    used = sum(b.token_count for b in chosen)
    print(f"Hop budgets: {budgets}")
    print(f"Selected {len(chosen)}/{len(blocks)} blocks ({used}/{total_avail} tokens)")


if __name__ == "__main__":
    main()
