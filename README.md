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
| `stopping/policies.py` | Handcrafted time-independent threshold rules and the grid search |
| `scripts/q1_optimum.py` | Question 1: thresholds table, CSV, figure, Monte Carlo check |
| `scripts/q2_handcrafted.py` | Question 2: tune regime thresholds, compare rules with the optimum |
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
uv run python scripts/q2_handcrafted.py
```

`scripts/q1_optimum.py` writes `results/q1_thresholds.csv` and
`figures/q1_thresholds.{pdf,png}`; `scripts/q2_handcrafted.py` writes
`results/q2_policies.csv` and `figures/q2_grid.{pdf,png}`.
