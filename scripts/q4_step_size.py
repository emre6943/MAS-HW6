"""Question 4, extra check: does the constant step size hold SARSA back?

Repeats the long runs with constant exploration (epsilon = 0.2) while alpha decays from
0.1 to 0.005, next to the constant alpha = 0.1. The reference is the greedy policy that
belongs to the exact epsilon = 0.2 values: what SARSA would score without any noise.
Writes results/q4_step_size.csv.
"""

import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from stopping.dp import exact_table_value, exact_threshold_value, solve
from stopping.tabular import (
    Algorithm,
    Schedule,
    constant_epsilon,
    linear_alpha,
    train,
)

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
EPSILON = 0.2
INITIAL_VALUE = 20.0
N_TRANSITIONS = 500_000
SEEDS = range(5)  # The long-run seeds of scripts/q4_sarsa.py.
ALGORITHMS: tuple[Algorithm, ...] = ("q_learning", "sarsa")
STEP_SIZES: dict[str, float | Schedule] = {
    "constant 0.1": 0.1,
    "linear 0.1 to 0.005": linear_alpha(),
}
MAX_WORKERS = min(6, os.cpu_count() or 1)


def run(job: tuple[Algorithm, str, int]) -> float:
    """Exact J of the final greedy policy."""
    algorithm, step_size, seed = job
    result = train(
        seed,
        algorithm=algorithm,
        alpha=STEP_SIZES[step_size],
        epsilon=constant_epsilon(EPSILON),
        initial_value=INITIAL_VALUE,
        n_transitions=N_TRANSITIONS,
        checkpoint_every=N_TRANSITIONS,
    )
    return exact_table_value(result.accept_tables[-1])


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    configs = [(a, s) for a in ALGORITHMS for s in STEP_SIZES]
    with ProcessPoolExecutor(MAX_WORKERS) as pool:
        values = list(pool.map(run, [(a, s, i) for a, s in configs for i in SEEDS]))
    by_config = np.array(values).reshape(len(configs), len(SEEDS))

    rows = [
        (a, s, len(SEEDS), f"{v.mean():.4f}", f"{v.std(ddof=1):.4f}")
        for (a, s), v in zip(configs, by_config, strict=True)
    ]
    noiseless = exact_threshold_value(solve(epsilon=EPSILON).thresholds)
    rows.append(("exact epsilon = 0.2 values", "none", 0, f"{noiseless:.4f}", ""))
    with (RESULTS_DIR / "q4_step_size.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ("algorithm", "alpha", "n_seeds", "greedy_exact_J", "greedy_exact_J_sd")
        )
        writer.writerows(rows)
    for row in rows:
        print(*row, sep=" | ")


if __name__ == "__main__":
    main()
