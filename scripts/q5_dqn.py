"""Question 5: a deep Q-network against the tabular learners.

Trains DQN, Q-learning, SARSA and Q-learning with the DQN's replay on the same transition
budget and seeds, then varies the network size. Writes results/q5_{main,levels,sizes}.csv,
figures/q5_learning_curves.{pdf,png} and figures/q5_q_values.{pdf,png}.
"""

import csv
import os
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import matplotlib
import numpy as np
import torch
from numpy.typing import NDArray

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from stopping.config import ACCEPT, J_OPT, N_TEST, REGIME_NAMES, TEST_SEED, WAIT
from stopping.dp import exact_table_value, solve
from stopping.dqn import (
    DQNConfig,
    dqn_policy,
    make_network,
    n_parameters,
    q_values,
    train_dqn,
)
from stopping.evaluation import evaluate_policy, make_evaluation_paths
from stopping.tabular import (
    TrainingResult,
    constant_epsilon,
    linear_epsilon,
    make_q_table,
    n_states,
    tabular_policy,
    train,
    train_with_replay,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

CONSTANT, DECAYING = "constant 0.2", "linear 0.2 to 0.01"
SCHEDULES = {
    CONSTANT: constant_epsilon(0.2),
    DECAYING: linear_epsilon(0.2, 0.01),
}
METHODS = ("dqn", "q_learning_replay", "q_learning", "sarsa")
LABELS = {
    "dqn": "DQN",
    "q_learning_replay": "Q-learning + replay",
    "q_learning": "Q-learning",
    "sarsa": "SARSA",
}
COLORS = {
    "dqn": "tab:green",
    "q_learning_replay": "tab:purple",
    "q_learning": "tab:blue",
    "sarsa": "tab:orange",
}
CUTOFF = 20
INITIAL_VALUE = 20.0  # Tabular methods only: the best setting of Question 3.
HIDDEN = (32, 32)
OTHER_SIZES = ((8, 8), (16, 16), (64, 64))
MAIN_SEEDS, SIZE_SEEDS = range(10), range(5)
CHECKPOINT_EVERY = 1_000
J_HANDCRAFTED = 11.0573  # Exact J of the tuned rule (iii), results/q2_policies.csv.
LEVELS = (J_HANDCRAFTED, 11.2, 11.29)
PLOT_T, PLOT_OFFERS = 5, 30
MAX_WORKERS = min(6, os.cpu_count() or 1)


@dataclass(frozen=True)
class Job:
    method: str
    schedule: str
    seed: int
    hidden: tuple[int, ...] = HIDDEN


@dataclass(frozen=True)
class RunSummary:
    checkpoints: NDArray[np.int64]
    exact_curve: NDArray[np.float64]  # Exact J of the greedy policy per checkpoint.
    test_mean: float  # Final greedy policy on the common test paths.
    cpu_seconds: float  # Training only, on one thread.
    q_slice: NDArray[np.float64]  # Final q[PLOT_T, x, z, action].


def run(job: Job) -> RunSummary:
    torch.set_num_threads(1)
    epsilon = SCHEDULES[job.schedule]
    start = time.process_time()
    if job.method == "dqn":
        dqn = train_dqn(
            job.seed,
            epsilon=epsilon,
            config=DQNConfig(hidden=job.hidden),
            checkpoint_every=CHECKPOINT_EVERY,
        )
        cpu_seconds = time.process_time() - start
        checkpoints, accept_tables = dqn.checkpoints, dqn.accept_tables
        policy, q = dqn_policy(dqn.network), q_values(dqn.network)
    else:
        learners: dict[str, Callable[..., TrainingResult]] = {
            "q_learning_replay": train_with_replay,
            "q_learning": partial(train, algorithm="q_learning"),
            "sarsa": partial(train, algorithm="sarsa"),
        }
        tabular = learners[job.method](
            job.seed,
            cutoff=CUTOFF,
            epsilon=epsilon,
            initial_value=INITIAL_VALUE,
            checkpoint_every=CHECKPOINT_EVERY,
        )
        cpu_seconds = time.process_time() - start
        checkpoints, accept_tables = tabular.checkpoints, tabular.accept_tables
        policy, q = tabular_policy(accept_tables[-1]), tabular.q
    test_paths = make_evaluation_paths(N_TEST, seed=TEST_SEED)
    return RunSummary(
        checkpoints=checkpoints,
        exact_curve=np.array([exact_table_value(a) for a in accept_tables]),
        test_mean=evaluate_policy(policy, test_paths, batched=True)["mean"],
        cpu_seconds=cpu_seconds,
        q_slice=q[PLOT_T, : PLOT_OFFERS + 1],
    )


Results = dict[tuple[str, str, tuple[int, ...]], list[RunSummary]]


def mean_sd(values: list[float]) -> tuple[float, float]:
    return float(np.mean(values)), float(np.std(values, ddof=1))


def table_entries() -> int:
    """Feasible state-action values in the Q-table."""
    return int(np.isfinite(make_q_table(CUTOFF, 0.0)[:, 1:]).sum())


def write_main_table(results: Results) -> None:
    with (RESULTS_DIR / "q5_main.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            (
                "method",
                "schedule",
                "n_seeds",
                "learned_values",
                "test_mean",
                "test_sd",
                "exact_J",
                "exact_J_sd",
                "exact_gap",
                "cpu_seconds",
            )
        )
        for schedule in (DECAYING, CONSTANT):
            for method in METHODS:
                runs = results[method, schedule, HIDDEN]
                size = (
                    n_parameters(make_network(HIDDEN))
                    if method == "dqn"
                    else table_entries()
                )
                test, test_sd = mean_sd([r.test_mean for r in runs])
                exact, exact_sd = mean_sd([r.exact_curve[-1] for r in runs])
                cpu = float(np.mean([r.cpu_seconds for r in runs]))
                numbers = (test, test_sd, exact, exact_sd, J_OPT - exact)
                writer.writerow(
                    (
                        method,
                        schedule,
                        len(runs),
                        size,
                        *(f"{v:.4f}" for v in numbers),
                        f"{cpu:.1f}",
                    )
                )
                print(
                    f"{LABELS[method]:<20} eps {schedule:<18} values={size:<5} "
                    f"test {test:.3f} (sd {test_sd:.3f}) | exact {exact:.3f} "
                    f"(sd {exact_sd:.3f}) | CPU {cpu:.1f} s"
                )


def write_level_table(results: Results) -> None:
    """Transitions and CPU time after which the seed-mean J stays above each level."""
    with (RESULTS_DIR / "q5_levels.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("method", "schedule", "level", "transitions", "cpu_seconds"))
        for (method, schedule, hidden), runs in results.items():
            if hidden != HIDDEN:
                continue
            curve = np.mean([r.exact_curve for r in runs], axis=0)
            cpu = float(np.mean([r.cpu_seconds for r in runs]))
            checkpoints = runs[0].checkpoints
            for level in LEVELS:
                below = np.flatnonzero(curve < level)
                first = 0 if not len(below) else int(below[-1]) + 1
                if first == len(curve):
                    writer.writerow((method, schedule, level, "never", ""))
                    continue
                n = int(checkpoints[first])
                seconds = cpu * n / checkpoints[-1]
                writer.writerow((method, schedule, level, n, f"{seconds:.1f}"))


def write_size_table(results: Results) -> None:
    with (RESULTS_DIR / "q5_sizes.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            (
                "hidden",
                "n_parameters",
                "n_seeds",
                "exact_J",
                "exact_J_sd",
                "exact_J_10k",
            )
        )
        for hidden in sorted((HIDDEN, *OTHER_SIZES)):
            # The same seeds for every size.
            runs = results["dqn", DECAYING, hidden][: len(SIZE_SEEDS)]
            exact, exact_sd = mean_sd([r.exact_curve[-1] for r in runs])
            early = np.mean(
                [r.exact_curve[r.checkpoints == 10_000][0] for r in runs], dtype=float
            )
            size = n_parameters(make_network(hidden))
            name = "x".join(map(str, hidden))
            writer.writerow(
                (
                    name,
                    size,
                    len(runs),
                    f"{exact:.4f}",
                    f"{exact_sd:.4f}",
                    f"{early:.4f}",
                )
            )
            print(
                f"DQN {name:<6} {size:>5} parameters | exact {exact:.3f} "
                f"(sd {exact_sd:.3f}), at 10k transitions {early:.3f}"
            )


def save(fig: plt.Figure, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES_DIR / f"{name}.{ext}", dpi=300)
    plt.close(fig)


def plot_learning_curves(results: Results) -> None:
    """Exact J of the greedy policy during training, mean +/- sd over seeds."""
    fig, ax = plt.subplots(figsize=(3.4, 2.8), constrained_layout=True)
    for method in METHODS:
        runs = results[method, DECAYING, HIDDEN]
        curves = np.array([r.exact_curve for r in runs])
        mean, spread = curves.mean(axis=0), curves.std(axis=0, ddof=1)
        steps = runs[0].checkpoints / 1000
        color = COLORS[method]
        ax.plot(steps, mean, color=color, lw=1.3, label=LABELS[method])
        ax.fill_between(
            steps, mean - spread, mean + spread, color=color, alpha=0.15, lw=0
        )
    ax.axhline(J_OPT, color="black", lw=0.9, label=r"$J^*$")
    ax.axhline(J_HANDCRAFTED, color="gray", lw=0.9, ls="--", label="Rule (iii)")
    ax.set_ylim(8.5, 11.5)
    ax.set_xlabel("Training transitions (thousands)")
    ax.set_ylabel(r"$J$ of the greedy policy")
    ax.legend(fontsize=6, loc="lower right")
    save(fig, "q5_learning_curves")


def plot_q_values(results: Results) -> None:
    """Learned Q-values at t = PLOT_T as a function of the offer."""
    continuation = solve().continuation[PLOT_T]
    offers = np.arange(1, PLOT_OFFERS + 1)
    fig, axes = plt.subplots(
        1, 2, figsize=(3.4, 2.8), sharey=True, constrained_layout=True
    )
    for z, ax in enumerate(axes):
        ax.plot(offers, offers, color="black", lw=0.9, label="Exact")
        ax.axhline(continuation[z], color="black", lw=0.9)
        for method in ("q_learning", "dqn"):
            runs = results[method, DECAYING, HIDDEN]
            # The table's last row pools every offer above the cutoff.
            n = PLOT_OFFERS if method == "dqn" else CUTOFF
            for action, marker in ((ACCEPT, "o"), (WAIT, "s")):
                values = np.array([r.q_slice[1 : n + 1, z, action] for r in runs])
                name = "accept" if action == ACCEPT else "wait"
                ax.errorbar(
                    offers[:n],
                    values.mean(axis=0),
                    yerr=values.std(axis=0, ddof=1),
                    fmt=marker,
                    markersize=2,
                    elinewidth=0.6,
                    color=COLORS[method],
                    mfc=COLORS[method] if action == ACCEPT else "white",
                    mew=0.6,
                    label=f"{LABELS[method]}, {name}",
                )
        ax.set_title(f"{REGIME_NAMES[z].capitalize()}, $t={PLOT_T}$", fontsize=9)
        ax.set_xlabel("Offer $x$")
    axes[0].set_ylabel("Learned $Q$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=6, ncols=2, loc="outside upper center")
    save(fig, "q5_q_values")


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)
    jobs = [Job(m, s, seed) for m in METHODS for s in SCHEDULES for seed in MAIN_SEEDS]
    jobs += [Job("dqn", DECAYING, seed, h) for h in OTHER_SIZES for seed in SIZE_SEEDS]
    results: Results = {}
    with ProcessPoolExecutor(MAX_WORKERS) as pool:
        for job, summary in zip(jobs, pool.map(run, jobs), strict=True):
            key = (job.method, job.schedule, job.hidden)
            results.setdefault(key, []).append(summary)

    print(
        f"Q-table: {n_states(CUTOFF)} rows, {table_entries()} feasible values | "
        f"DQN {HIDDEN}: {n_parameters(make_network(HIDDEN))} parameters"
    )
    write_main_table(results)
    write_level_table(results)
    write_size_table(results)
    plot_learning_curves(results)
    plot_q_values(results)


if __name__ == "__main__":
    main()
