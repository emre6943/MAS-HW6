"""Question 2: handcrafted time-independent policies against the optimum.

Tunes the regime thresholds of rule (iii) on the validation paths, evaluates all
rules on the separate test paths, and writes results/q2_policies.csv and
figures/q2_grid.{pdf,png}.
"""

import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from stopping.config import H, N_TEST, N_VALIDATION, TEST_SEED, VALIDATION_SEED
from stopping.dp import batched_optimal_policy, exact_threshold_value, solve
from stopping.evaluation import (
    BatchedPolicy,
    evaluate_policy,
    format_result,
    make_evaluation_paths,
)
from stopping.policies import (
    GridSearchResult,
    accept_first,
    fixed_threshold,
    threshold_policy,
    tune_regime_thresholds,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
BEAR_GRID = range(1, 21)
BULL_GRID = range(1, 26)


def constant_thresholds(theta_bear: int, theta_bull: int) -> np.ndarray:
    return np.tile(np.array([theta_bear, theta_bull], dtype=np.int64), (H + 1, 1))


def plot_grid(search: GridSearchResult, stem: Path) -> None:
    """Validation mean return over (theta_bear, theta_bull), sized for one column."""
    fig, ax = plt.subplots(figsize=(3.4, 2.6), constrained_layout=True)
    image = ax.imshow(
        search.scores,
        origin="lower",
        aspect="auto",
        cmap="viridis",
        vmin=max(search.scores.min(), search.scores.max() - 3.0),
        extent=(0.5, len(BULL_GRID) + 0.5, 0.5, len(BEAR_GRID) + 0.5),
    )
    ax.plot(search.theta_bull, search.theta_bear, "w*", markersize=9)
    ax.set_xlabel(r"$\theta_{\mathrm{bull}}$")
    ax.set_ylabel(r"$\theta_{\mathrm{bear}}$")
    fig.colorbar(image, ax=ax, label=r"Validation $\hat J$")
    for ext in ("pdf", "png"):
        fig.savefig(stem.with_suffix(f".{ext}"), dpi=300)
    plt.close(fig)


def main() -> None:
    validation = make_evaluation_paths(N_VALIDATION, seed=VALIDATION_SEED)
    test = make_evaluation_paths(N_TEST, seed=TEST_SEED)
    solution = solve()

    search = tune_regime_thresholds(validation, BEAR_GRID, BULL_GRID)
    exact = {
        (b, u): exact_threshold_value(constant_thresholds(b, u))
        for b in BEAR_GRID
        for u in BULL_GRID
    }
    best_exact = max(exact, key=exact.__getitem__)
    print(
        f"Tuned on validation: theta = ({search.theta_bear}, {search.theta_bull}); "
        f"exact best over the grid: theta = {best_exact} "
        f"with J = {exact[best_exact]:.4f}"
    )

    policies: list[tuple[str, BatchedPolicy, float]] = [
        (
            "(i) accept first",
            accept_first(),
            exact_threshold_value(constant_thresholds(1, 1)),
        ),
        (
            "(ii) x >= 8",
            fixed_threshold(8),
            exact_threshold_value(constant_thresholds(8, 8)),
        ),
        (
            f"(iii) x >= theta_z = ({search.theta_bear}, {search.theta_bull})",
            threshold_policy(search.theta_bear, search.theta_bull),
            exact[(search.theta_bear, search.theta_bull)],
        ),
        ("DP optimum", batched_optimal_policy(solution), solution.j_star),
    ]

    optimum_returns = evaluate_policy(policies[-1][1], test, batched=True)["returns"]
    rows = []
    for name, policy, exact_j in policies:
        result = evaluate_policy(policy, test, batched=True)
        gap = optimum_returns - result["returns"]  # Paired: same test paths.
        gap_se = float(gap.std(ddof=1) / np.sqrt(len(gap)))
        print(format_result(name, result), f"| exact J={exact_j:.4f}", end=" ")
        print(f"| gap to optimum {gap.mean():.4f} +/- {1.96 * gap_se:.4f}")
        rows.append(
            (
                name,
                f"{result['mean']:.4f}",
                f"{result['se']:.4f}",
                f"{exact_j:.4f}",
                f"{solution.j_star - exact_j:.4f}",
                f"{gap.mean():.4f}",
                f"{gap_se:.4f}",
                f"{result['mean_waits']:.2f}",
            )
        )

    RESULTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)
    with (RESULTS_DIR / "q2_policies.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            (
                "policy",
                "test_mean",
                "test_se",
                "exact_J",
                "exact_gap",
                "paired_test_gap",
                "paired_test_gap_se",
                "mean_waits",
            )
        )
        writer.writerows(rows)
    plot_grid(search, FIGURES_DIR / "q2_grid")


if __name__ == "__main__":
    main()
