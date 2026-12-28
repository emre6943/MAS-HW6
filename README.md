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
| `scripts/q2_simulator_check.py` | Question 2: measured market switches and mean offers |
| `scripts/q2_handcrafted.py` | Question 2: tune regime thresholds, compare rules with the optimum |
| `scripts/q3_q_learning.py` | Question 3: step size, exploration, optimistic initialisation, cutoff |
| `scripts/q4_sarsa.py` | Question 4: SARSA against Q-learning, greedy and exploring deployment |
| `scripts/q4_step_size.py` | Question 4: long runs with a decaying step size |
| `scripts/q5_dqn.py` | Question 5: DQN against the tabular learners, network sizes |
| `scripts/report_tables.py` | The report's LaTeX tables, from the saved results |
| `scripts/summary_figure.py` | The report's summary figure, from the saved results |
| `notebooks/hw6.ipynb` | All questions in one notebook: short live runs plus the saved results |
| `tests/` | Simulator, evaluation, DP, policy, tabular and DQN tests |
| `results/`, `figures/`, `tables/` | Generated outputs |

Validation paths use seed 2026 (4,000 episodes) and test paths seed 2027
(10,000 episodes).

## Running

Requires [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run pytest
uv run python scripts/q1_optimum.py
uv run python scripts/q2_simulator_check.py
uv run python scripts/q2_handcrafted.py
uv run python scripts/q3_q_learning.py  # about 35 s, trains in parallel
uv run python scripts/q4_sarsa.py  # 1 to 2 min, trains in parallel
uv run python scripts/q4_step_size.py  # about 30 s, trains in parallel
uv run python scripts/q5_dqn.py  # about 5 min, trains in parallel
uv run python scripts/report_tables.py
uv run python scripts/summary_figure.py
uv run jupyter lab notebooks/hw6.ipynb  # about 1 min to run all cells
```

Where each figure and table of the report comes from:

| In the report | Script | Files |
|---|---|---|
| Figure 1 | `q1_optimum.py` | `figures/q1_thresholds`, `results/q1_thresholds.csv` |
| Simulator check | `q2_simulator_check.py` | `results/q2_simulator_check.csv` |
| Figure 2, Table 1 | `q2_handcrafted.py` | `figures/q2_grid`, `results/q2_policies.csv` |
| Figure 3, Tables 2 and 3 | `q3_q_learning.py` | `figures/q3_learning_curves`, `results/q3_{alpha,cutoff,main}.csv` |
| Figure 4, Table 4 | `q4_sarsa.py` | `figures/q4_waiting_values`, `results/q4_{main,waiting}.csv` |
| Step-size check | `q4_step_size.py` | `results/q4_step_size.csv` |
| Figures 5 and 6, Table 5 | `q5_dqn.py` | `figures/q5_{learning_curves,q_values}`, `results/q5_{main,levels,sizes}.csv` |
| Figure 7 | `summary_figure.py` | `figures/summary` |

`report_tables.py` turns the CSV files into the LaTeX tables in `tables/`. The scripts also
save `figures/q3_policy` and `figures/q4_learning_curves`, which the report does not use.
