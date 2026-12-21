# MAS HW6: Optimal Stopping in a Bear/Bull Market

Code for the VU Multi-Agent Systems homework 6. An agent sells an asset within
`H = 10` waiting opportunities; offers are geometric with a regime-dependent mean
(bear 3.8, bull 7.2), the regime follows a two-state Markov chain, and every wait
costs `k = 0.3`.

## Layout

| Path | Contents |
|---|---|
| `stopping/config.py` | Problem constants, seeds and action labels |
| `stopping/env.py` | Scalar simulator (adapted from the course starter notebook) |
| `stopping/evaluation.py` | Common-random-number evaluation paths and `evaluate_policy` |
| `stopping/dp.py` | Exact backward induction, optimal thresholds, DP-optimal policy |
| `scripts/q1_optimum.py` | Question 1: thresholds table, CSV, figure, Monte Carlo check |
| `tests/` | Simulator, evaluation and DP tests |
| `results/`, `figures/` | Generated outputs |

Validation paths use seed 2026 (4,000 episodes) and test paths seed 2027
(10,000 episodes).

## Running

Requires [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run pytest
uv run python scripts/q1_optimum.py
```

`scripts/q1_optimum.py` writes `results/q1_thresholds.csv` and
`figures/q1_thresholds.{pdf,png}`.
