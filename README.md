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
| `stopping/tabular.py` | Tabular Q-learning and SARSA with an offer cutoff, exploration schedules, replay |
| `stopping/dqn.py` | DQN in PyTorch: network, replay buffer, targets, training loop |
| `scripts/q1_optimum.py` | Question 1: thresholds table, CSV, figure, Monte Carlo check |
| `scripts/q2_handcrafted.py` | Question 2: tune regime thresholds, compare rules with the optimum |
| `scripts/q3_q_learning.py` | Question 3: step size, exploration, optimistic initialisation, cutoff |
| `scripts/q4_sarsa.py` | Question 4: SARSA against Q-learning, greedy and exploring deployment |
| `scripts/q5_dqn.py` | Question 5: DQN against the tabular learners, network sizes |
| `notebooks/hw6.ipynb` | All questions in one notebook: short live runs plus the saved results |
| `tests/` | Simulator, evaluation, DP, policy, tabular and DQN tests |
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
uv run python scripts/q3_q_learning.py  # about 35 s, trains in parallel
uv run python scripts/q4_sarsa.py  # 1 to 2 min, trains in parallel
uv run python scripts/q5_dqn.py  # about 5 min, trains in parallel
uv run jupyter lab notebooks/hw6.ipynb  # about 1 min to run all cells
```

`scripts/q1_optimum.py` writes `results/q1_thresholds.csv` and
`figures/q1_thresholds.{pdf,png}`; `scripts/q2_handcrafted.py` writes
`results/q2_policies.csv` and `figures/q2_grid.{pdf,png}`;
`scripts/q3_q_learning.py` writes `results/q3_{alpha,main,cutoff}.csv` and
`figures/q3_{learning_curves,policy}.{pdf,png}`; `scripts/q4_sarsa.py` writes
`results/q4_{main,waiting}.csv` and `figures/q4_{learning_curves,waiting_values}.{pdf,png}`;
`scripts/q5_dqn.py` writes `results/q5_{main,levels,sizes}.csv` and
`figures/q5_{learning_curves,q_values}.{pdf,png}`.
