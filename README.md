# agent-memory-router

Token-budgeted context and memory routing for multi-agent LLM workflows. Selects non-redundant, task-relevant memory blocks via recency-weighted Maximal Marginal Relevance (MMR) while allocating per-hop token budgets across multi-step trajectories.

## Quickstart
```bash
pip install -e ".[dev]"
pytest -v
python benchmarks/context_compression_trace.py
```
