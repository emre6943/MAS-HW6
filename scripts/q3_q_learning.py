"""Question 3: tabular Q-learning with an offer cutoff.

Checks the step size on the validation paths, then compares exploration schedules and
initial values, and finally varies the cutoff C. Writes results/q3_{alpha,main,cutoff}.csv,
figures/q3_learning_curves.{pdf,png} and figures/q3_policy.{pdf,png}.
"""

import csv
import os
from collections.abc import Sequence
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
    constant_epsilon,
    linear_epsilon,
    n_states,
    tabular_policy,
    train_q_learning,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

SCHEDULES = {
    "constant 0.2": constant_epsilon(0.2),
    "linear 0.2 to 0.01": linear_epsilon(0.2, 0.01),
}
MAIN_SEEDS = range(10)
PILOT_SEEDS = range(100, 105)  # Kept apart from the seeds of the main comparison.
ALPHAS = (0.02, 0.05, 0.1, 0.2)
CUTOFFS = (5, 8, 12, 20, 40)
J_HANDCRAFTED = 11.0573  # Exact J of the tuned rule (iii), results/q2_policies.csv.
MAX_WORKERS = min(6, os.cpu_count() or 1)


@dataclass(frozen=True)
class Config:
    schedule: str = "constant 0.2"
    initial_value: float = 20.0
    alpha: float = 0.1
    cutoff: int = 20


@dataclass(frozen=True)
class RunSummary:
    checkpoints: NDArray[np.int64]
    exact_curve: NDArray[np.float64]  # Exact J of the greedy policy per checkpoint.
    accept: NDArray[np.bool_]  # Final greedy policy.
    validation_mean: float
    test_mean: float
    wait_share: float  # Fraction of training transitions that were waits.


def run(job: tuple[Config, int]) -> RunSummary:
    config, seed = job
    result = train_q_learning(
        seed,
        cutoff=config.cutoff,
        alpha=config.alpha,
        epsilon=SCHEDULES[config.schedule],
        initial_value=config.initial_value,
    )
    accept = result.accept_tables[-1]
    policy = tabular_policy(accept)
    validation = evaluate_policy(policy, make_evaluation_paths(), batched=True)
    test_paths = make_evaluation_paths(N_TEST, seed=TEST_SEED)
    return RunSummary(
        checkpoints=result.checkpoints,
        exact_curve=np.array([exact_table_value(a) for a in result.accept_tables]),
        accept=accept,
        validation_mean=validation["mean"],
        test_mean=evaluate_policy(policy, test_paths, batched=True)["mean"],
        wait_share=float(result.visits[..., WAIT].sum() / result.visits.sum()),
    )


def run_all(
    configs: Sequence[Config], seeds: Sequence[int], pool: ProcessPoolExecutor
) -> dict[Config, list[RunSummary]]:
    jobs = [(config, seed) for config in configs for seed in seeds]
    summaries = iter(pool.map(run, jobs))
    return {config: [next(summaries) for _ in seeds] for config in configs}


def write_table(name: str, results: dict[Config, list[RunSummary]]) -> None:
    """One row per configuration: means and standard deviations over seeds."""
    header = (
        "schedule",
        "initial_value",
        "alpha",
        "cutoff",
        "n_states",
        "n_seeds",
        "validation_mean",
        "test_mean",
        "test_sd",
        "exact_J",
        "exact_J_sd",
        "exact_gap",
        "wait_share",
    )
    with (RESULTS_DIR / f"{name}.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        print(f"\n{name}")
        for config, runs in results.items():
            exact = np.array([r.exact_curve[-1] for r in runs])
            test = np.array([r.test_mean for r in runs])
            validation = np.mean([r.validation_mean for r in runs])
            wait_share = np.mean([r.wait_share for r in runs])
            writer.writerow(
                (
                    config.schedule,
                    config.initial_value,
                    config.alpha,
                    config.cutoff,
                    n_states(config.cutoff),
                    len(runs),
                    f"{validation:.4f}",
                    f"{test.mean():.4f}",
                    f"{test.std(ddof=1):.4f}",
                    f"{exact.mean():.4f}",
                    f"{exact.std(ddof=1):.4f}",
                    f"{J_OPT - exact.mean():.4f}",
                    f"{wait_share:.3f}",
                )
            )
            print(
                f"eps {config.schedule:<18} Q0={config.initial_value:<4g} "
                f"alpha={config.alpha:<4g} C={config.cutoff:<2} | "
                f"validation {validation:.3f} | test {test.mean():.3f} "
                f"(sd {test.std(ddof=1):.3f}) | exact {exact.mean():.3f} "
                f"(sd {exact.std(ddof=1):.3f}) | waits {wait_share:.0%}"
            )


def save(fig: plt.Figure, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES_DIR / f"{name}.{ext}", dpi=300)
    plt.close(fig)


def plot_learning_curves(results: dict[Config, list[RunSummary]]) -> None:
    """Exact J of the greedy policy during training, mean +/- sd over seeds."""
    fig, ax = plt.subplots(figsize=(3.4, 2.8), constrained_layout=True)
    for config, runs in results.items():
        curves = np.array([r.exact_curve for r in runs])
        mean, sd = curves.mean(axis=0), curves.std(axis=0, ddof=1)
        steps = runs[0].checkpoints / 1000
        constant = config.schedule.startswith("constant")
        (line,) = ax.plot(
            steps,
            mean,
            color="tab:blue" if config.initial_value > 0 else "tab:orange",
            linestyle="-" if constant else "--",
            linewidth=1.3,
            label=rf"$Q_0={config.initial_value:g}$, "
            + (r"$\epsilon=0.2$" if constant else r"$\epsilon$ decaying"),
        )
        ax.fill_between(
            steps, mean - sd, mean + sd, color=line.get_color(), alpha=0.15, lw=0
        )
    ax.axhline(J_OPT, color="black", linewidth=0.9, label=r"$J^*$")
    ax.axhline(
        J_HANDCRAFTED, color="gray", linewidth=0.9, linestyle=":", label="Rule (iii)"
    )
    ax.set_xlabel("Training transitions (thousands)")
    ax.set_ylabel(r"$J$ of the greedy policy")
    ax.legend(fontsize=6, loc="lower right", ncols=2)
    save(fig, "q3_learning_curves")


def plot_policy(runs: Sequence[RunSummary]) -> None:
    """Share of seeds accepting in each cell, with the optimal thresholds on top."""
    share = np.mean([r.accept for r in runs], axis=0)[1:, 1:]
    thresholds = solve().thresholds
    fig, axes = plt.subplots(
        1, 2, figsize=(3.4, 2.4), sharey=True, constrained_layout=True
    )
    for z, ax in enumerate(axes):
        image = ax.imshow(
            share[:, :, z].T,
            origin="lower",
            aspect="auto",
            cmap="Blues",
            vmin=0,
            vmax=1,
            extent=(0.5, H + 0.5, 0.5, share.shape[1] + 0.5),
        )
        edges = np.arange(H + 1) + 0.5
        ax.stairs(
            thresholds[1:, z] - 0.5, edges, baseline=None, color="red", linewidth=1.2
        )
        ax.set_title(REGIME_NAMES[z].capitalize(), fontsize=9)
        ax.set_xlabel("Waits left $t$")
    axes[0].set_ylabel(r"Represented offer $\tilde{x}$")
    fig.colorbar(image, ax=axes, label="Share of seeds accepting")
    save(fig, "q3_policy")


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)
    pilot = [Config(initial_value=q0, alpha=a) for q0 in (0.0, 20.0) for a in ALPHAS]
    grid = [
        Config(schedule=s, initial_value=q0) for q0 in (0.0, 20.0) for s in SCHEDULES
    ]
    with ProcessPoolExecutor(MAX_WORKERS) as pool:
        write_table("q3_alpha", run_all(pilot, PILOT_SEEDS, pool))
        main_results = run_all(grid, MAIN_SEEDS, pool)
        write_table("q3_main", main_results)
        cutoffs = [Config(cutoff=c) for c in CUTOFFS]
        write_table("q3_cutoff", run_all(cutoffs, MAIN_SEEDS, pool))
    plot_learning_curves(main_results)
    plot_policy(main_results[Config()])


if __name__ == "__main__":
    main()
