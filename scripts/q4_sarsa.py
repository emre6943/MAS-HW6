"""Question 4: SARSA against Q-learning.

Compares both algorithms under constant and decaying exploration, deploying the learned
policy greedily and with epsilon = 0.2. A longer run under constant exploration checks
which value of waiting each algorithm approaches. Writes results/q4_{main,waiting}.csv,
figures/q4_learning_curves.{pdf,png} and figures/q4_waiting_values.{pdf,png}.
"""

import csv
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
from numpy.typing import NDArray

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from stopping.config import J_OPT, N_TEST, REGIME_NAMES, TEST_SEED, WAIT, H
from stopping.dp import exact_table_value, solve
from stopping.evaluation import evaluate_policy, make_evaluation_paths
from stopping.tabular import (
    Algorithm,
    TrainingResult,
    constant_epsilon,
    exploratory_table,
    linear_epsilon,
    tabular_policy,
    train,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

EPSILON = 0.2
CONSTANT, DECAYING = "constant 0.2", "linear 0.2 to 0.01"
SCHEDULES = {
    CONSTANT: constant_epsilon(EPSILON),
    DECAYING: linear_epsilon(EPSILON, 0.01),
}
ALGORITHMS: tuple[Algorithm, ...] = ("q_learning", "sarsa")
LABELS = {"q_learning": "Q-learning", "sarsa": "SARSA"}
COLORS = {"q_learning": "tab:blue", "sarsa": "tab:orange"}
INITIAL_VALUE = 20.0  # Optimistic start, the best setting of Question 3.
N_MAIN, N_LONG = 100_000, 500_000
MAIN_SEEDS, LONG_SEEDS = range(10), range(5)
MAX_WORKERS = min(6, os.cpu_count() or 1)


@dataclass(frozen=True)
class Job:
    algorithm: Algorithm
    schedule: str
    n_transitions: int
    seed: int


@dataclass(frozen=True)
class RunSummary:
    checkpoints: NDArray[np.int64]
    greedy_curve: NDArray[np.float64]  # Exact J per checkpoint, greedy deployment.
    exploring: float  # Exact J of the final policy deployed with epsilon = 0.2.
    test_mean: float  # Greedy deployment on the common test paths.
    waiting: NDArray[np.float64]  # Learned value of waiting, indexed [t, z].


def waiting_values(result: TrainingResult) -> NDArray[np.float64]:
    """Visit-weighted mean of Q(t, x, z, wait) over x.

    The exact value of waiting does not depend on the rejected offer x.
    """
    visits = result.visits[1:, 1:, :, WAIT]
    total = (visits * result.q[1:, 1:, :, WAIT]).sum(axis=1)
    values = np.full((H + 1, 2), np.nan)
    values[1:] = total / np.maximum(visits.sum(axis=1), 1)
    return values


def run(job: Job) -> RunSummary:
    result = train(
        job.seed,
        algorithm=job.algorithm,
        epsilon=SCHEDULES[job.schedule],
        initial_value=INITIAL_VALUE,
        n_transitions=job.n_transitions,
        checkpoint_every=job.n_transitions // 50,
    )
    accept = result.accept_tables[-1]
    test_paths = make_evaluation_paths(N_TEST, seed=TEST_SEED)
    return RunSummary(
        checkpoints=result.checkpoints,
        greedy_curve=np.array([exact_table_value(a) for a in result.accept_tables]),
        exploring=exact_table_value(exploratory_table(accept, EPSILON)),
        test_mean=evaluate_policy(tabular_policy(accept), test_paths, batched=True)[
            "mean"
        ],
        waiting=waiting_values(result),
    )


Results = dict[tuple[Algorithm, str, int], list[RunSummary]]


def write_main_table(results: Results) -> None:
    """Means and standard deviations over seeds, for both ways of deploying."""
    with (RESULTS_DIR / "q4_main.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            (
                "algorithm",
                "schedule",
                "n_transitions",
                "n_seeds",
                "greedy_test_mean",
                "greedy_test_sd",
                "greedy_exact_J",
                "greedy_exact_J_sd",
                "exploring_exact_J",
                "exploring_exact_J_sd",
            )
        )
        for (algorithm, schedule, n), runs in results.items():
            test = np.array([r.test_mean for r in runs])
            greedy = np.array([r.greedy_curve[-1] for r in runs])
            exploring = np.array([r.exploring for r in runs])
            stats = [f(v) for v in (test, greedy, exploring) for f in (np.mean, sd)]
            writer.writerow(
                (algorithm, schedule, n, len(runs), *(f"{s:.4f}" for s in stats))
            )
            print(
                f"{LABELS[algorithm]:<10} eps {schedule:<18} n={n:<6} | greedy: "
                f"test {stats[0]:.3f}, exact {stats[2]:.3f} (sd {stats[3]:.3f}) | "
                f"eps=0.2: exact {stats[4]:.3f} (sd {stats[5]:.3f})"
            )


def sd(values: NDArray[np.float64]) -> float:
    return float(values.std(ddof=1))


def write_waiting_table(results: Results) -> None:
    """Learned values of waiting (long runs) next to the two exact references."""
    optimal, soft = solve(), solve(epsilon=EPSILON)
    with (RESULTS_DIR / "q4_waiting.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ("regime", "t", "exact_optimal", "exact_epsilon_soft", *ALGORITHMS)
        )
        for z, regime in enumerate(REGIME_NAMES):
            for t in range(1, H + 1):
                learned = [
                    np.mean([r.waiting[t, z] for r in results[a, CONSTANT, N_LONG]])
                    for a in ALGORITHMS
                ]
                row = (optimal.continuation[t, z], soft.continuation[t, z], *learned)
                writer.writerow((regime, t, *(f"{v:.4f}" for v in row)))


def save(fig: plt.Figure, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES_DIR / f"{name}.{ext}", dpi=300)
    plt.close(fig)


def plot_learning_curves(results: Results) -> None:
    """Exact J of the greedy policy during training, mean +/- sd over seeds."""
    fig, ax = plt.subplots(figsize=(3.4, 2.8), constrained_layout=True)
    for algorithm in ALGORITHMS:
        for schedule, style in ((CONSTANT, "-"), (DECAYING, "--")):
            runs = results[algorithm, schedule, N_MAIN]
            curves = np.array([r.greedy_curve for r in runs])
            mean, spread = curves.mean(axis=0), curves.std(axis=0, ddof=1)
            steps = runs[0].checkpoints / 1000
            suffix = (
                r"$\epsilon=0.2$" if schedule == CONSTANT else r"$\epsilon$ decaying"
            )
            color = COLORS[algorithm]
            ax.plot(
                steps,
                mean,
                style,
                color=color,
                lw=1.3,
                label=f"{LABELS[algorithm]}, {suffix}",
            )
            ax.fill_between(
                steps, mean - spread, mean + spread, color=color, alpha=0.15, lw=0
            )
    ax.axhline(J_OPT, color="black", linewidth=0.9, label=r"$J^*$")
    ax.set_ylim(7.5, 11.6)
    ax.set_xlabel("Training transitions (thousands)")
    ax.set_ylabel(r"$J$ of the greedy policy")
    ax.legend(fontsize=6, loc="lower right")
    save(fig, "q4_learning_curves")


def plot_waiting_values(results: Results) -> None:
    """Value of waiting after the long runs, against the two exact references."""
    t = np.arange(1, H + 1)
    references = (
        (solve(), "black", "-", r"Exact, optimal"),
        (solve(epsilon=EPSILON), "gray", "--", r"Exact, $\epsilon=0.2$"),
    )
    fig, axes = plt.subplots(
        1, 2, figsize=(3.4, 2.7), sharey=True, constrained_layout=True
    )
    for z, ax in enumerate(axes):
        for solution, color, style, label in references:
            ax.plot(
                t, solution.continuation[1:, z], style, color=color, lw=1.1, label=label
            )
        for algorithm, marker in zip(ALGORITHMS, ("o", "s"), strict=True):
            runs = results[algorithm, CONSTANT, N_LONG]
            values = np.array([r.waiting[1:, z] for r in runs])
            ax.errorbar(
                t,
                values.mean(axis=0),
                yerr=values.std(axis=0, ddof=1),
                fmt=marker,
                markersize=3,
                elinewidth=0.8,
                color=COLORS[algorithm],
                label=LABELS[algorithm],
            )
        ax.set_title(REGIME_NAMES[z].capitalize(), fontsize=9)
        ax.set_xlabel("Waits left $t$")
    axes[0].set_ylabel("Value of waiting")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=6, ncols=2, loc="outside upper center")
    save(fig, "q4_waiting_values")


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)
    jobs = [Job(a, CONSTANT, N_LONG, seed) for a in ALGORITHMS for seed in LONG_SEEDS]
    jobs += [
        Job(a, s, N_MAIN, seed)
        for s in SCHEDULES
        for a in ALGORITHMS
        for seed in MAIN_SEEDS
    ]
    results: Results = {}
    with ProcessPoolExecutor(MAX_WORKERS) as pool:
        for job, summary in zip(jobs, pool.map(run, jobs), strict=True):
            key = (job.algorithm, job.schedule, job.n_transitions)
            results.setdefault(key, []).append(summary)

    write_main_table(results)
    write_waiting_table(results)
    soft = solve(epsilon=EPSILON)
    optimal_exploring = exact_table_value(
        exploratory_table(
            np.arange(22)[None, :, None] >= solve().thresholds[:, None, :], EPSILON
        )
    )
    print(f"Best possible with epsilon = 0.2 slips: J = {soft.j_star:.4f}")
    print(f"Optimal policy deployed with those slips: J = {optimal_exploring:.4f}")
    plot_learning_curves(results)
    plot_waiting_values(results)


if __name__ == "__main__":
    main()
