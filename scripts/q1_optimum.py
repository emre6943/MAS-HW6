"""Question 1: exact optimum by backward induction, with a Monte Carlo check.

Writes results/q1_thresholds.csv and figures/q1_thresholds.{pdf,png}.
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from stopping.config import BEAR, BULL, H, J_OPT, N_TEST, REGIME_NAMES, TEST_SEED
from stopping.dp import DPSolution, batched_optimal_policy, solve
from stopping.evaluation import evaluate_policy, format_result, make_evaluation_paths

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
CSV_HEADER = ("t", "c_bear", "c_bull", "threshold_bear", "threshold_bull")


def table_rows(solution: DPSolution) -> list[tuple[int, float, float, int, int]]:
    return [
        (
            t,
            float(solution.continuation[t, BEAR]),
            float(solution.continuation[t, BULL]),
            int(solution.thresholds[t, BEAR]),
            int(solution.thresholds[t, BULL]),
        )
        for t in range(1, H + 1)
    ]


def print_table(rows: list[tuple[int, float, float, int, int]]) -> None:
    print(
        f"{'t':>3} {'c_t(bear)':>10} {'c_t(bull)':>10} {'thr bear':>9} {'thr bull':>9}"
    )
    for t, c_bear, c_bull, thr_bear, thr_bull in rows:
        print(f"{t:>3} {c_bear:>10.4f} {c_bull:>10.4f} {thr_bear:>9} {thr_bull:>9}")


def write_csv(rows: list[tuple[int, float, float, int, int]], path: Path) -> None:
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_HEADER)
        for t, c_bear, c_bull, thr_bear, thr_bull in rows:
            writer.writerow((t, f"{c_bear:.6f}", f"{c_bull:.6f}", thr_bear, thr_bull))


def plot_thresholds(solution: DPSolution, stem: Path) -> None:
    """Step plot of the acceptance threshold against remaining waits, sized for one column."""
    t = list(range(1, H + 1))
    fig, ax = plt.subplots(figsize=(3.4, 2.3), constrained_layout=True)
    for z, (color, marker) in zip((BEAR, BULL), (("tab:red", "v"), ("tab:green", "^"))):
        ax.step(
            t,
            solution.thresholds[1:, z],
            where="mid",
            color=color,
            marker=marker,
            markersize=4,
            linewidth=1.4,
            label=REGIME_NAMES[z],
        )
    ax.set_xlabel("Remaining waits $t$")
    ax.set_ylabel(r"Threshold $\lceil c_t(z) \rceil$")
    ax.set_xticks(t)
    ax.grid(alpha=0.3, linewidth=0.5)
    ax.legend(title="Regime", frameon=False, fontsize=8, title_fontsize=8)
    for ext in ("pdf", "png"):
        fig.savefig(stem.with_suffix(f".{ext}"), dpi=300)
    plt.close(fig)


def monte_carlo_check(solution: DPSolution) -> None:
    paths = make_evaluation_paths(N_TEST, seed=TEST_SEED)
    result = evaluate_policy(batched_optimal_policy(solution), paths, batched=True)
    half_width = 1.96 * result["se"]
    inside = abs(result["mean"] - solution.j_star) <= half_width
    print(format_result(f"DP-optimal policy on {N_TEST} test paths", result))
    print(
        f"J* = {solution.j_star:.6f} lies "
        f"{'inside' if inside else 'OUTSIDE'} the 95% interval "
        f"[{result['mean'] - half_width:.4f}, {result['mean'] + half_width:.4f}]"
    )


def main() -> None:
    solution = solve()
    rows = table_rows(solution)
    print_table(rows)
    print(
        f"E[V_H | z] = ({solution.expected_value[H, BEAR]:.4f}, "
        f"{solution.expected_value[H, BULL]:.4f})"
    )
    print(
        f"J* = {solution.j_star:.15f} (handout: {J_OPT:.15f}, "
        f"diff {solution.j_star - J_OPT:.1e})"
    )
    RESULTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)
    write_csv(rows, RESULTS_DIR / "q1_thresholds.csv")
    plot_thresholds(solution, FIGURES_DIR / "q1_thresholds")
    monte_carlo_check(solution)


if __name__ == "__main__":
    main()
