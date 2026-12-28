"""Conclusion figure: every method of the report against the exact optimum J*.

Reads results/*.csv, without retraining, and writes figures/summary.{pdf,png}.
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from stopping.config import J_OPT

ROOT = Path(__file__).resolve().parents[1]
CONSTANT, DECAYING = "constant 0.2", "linear 0.2 to 0.01"
GRAY, BLUE, ORANGE = "dimgray", "tab:blue", "tab:orange"
PURPLE, GREEN = "tab:purple", "tab:green"
ZOOM = (10.2, 11.4)


def read(name: str) -> list[dict[str, str]]:
    with (ROOT / "results" / f"{name}.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def collect() -> list[tuple[str, float, float, str]]:
    """(label, exact J, sd over seeds, colour), sorted from worst to best."""
    rule_i, rule_ii, rule_iii = (float(r["exact_J"]) for r in read("q2_policies")[:3])
    zero_start = next(
        r
        for r in read("q3_main")
        if float(r["initial_value"]) == 0 and r["schedule"] == CONSTANT
    )
    learned = {(r["method"], r["schedule"]): r for r in read("q5_main")}

    def entry(label: str, row: dict[str, str], color: str):
        return label, float(row["exact_J"]), float(row["exact_J_sd"]), color

    decaying = r"$\epsilon$ decaying"
    entries = [
        ("Rule (i): first offer", rule_i, 0.0, GRAY),
        ("Rule (ii): $x\\geq 8$", rule_ii, 0.0, GRAY),
        ("Rule (iii): (8, 11)", rule_iii, 0.0, GRAY),
        entry(r"Q-learning, $Q_0=0$", zero_start, BLUE),
        entry(r"SARSA, $\epsilon=0.2$", learned["sarsa", CONSTANT], ORANGE),
        entry(f"SARSA, {decaying}", learned["sarsa", DECAYING], ORANGE),
        entry(f"Q-learning, {decaying}", learned["q_learning", DECAYING], BLUE),
        entry("Q-learning + replay", learned["q_learning_replay", DECAYING], PURPLE),
        entry("DQN", learned["dqn", DECAYING], GREEN),
    ]
    return sorted(entries, key=lambda e: e[1])


def main() -> None:
    entries = collect()
    fig, (full, zoom) = plt.subplots(
        1, 2, figsize=(7.0, 2.7), sharey=True, constrained_layout=True
    )
    for y, (_, value, sd, color) in enumerate(entries):
        full.barh(y, value, height=0.62, color=color)
        full.text(value - 0.15, y, f"{value:.2f}", va="center", ha="right", color="w")
        if value >= ZOOM[0]:
            zoom.errorbar(
                value, y, xerr=sd or None, fmt="o", color=color, ms=5, elinewidth=1.2
            )
            zoom.annotate(
                f"{J_OPT - value:.3f} below",
                (value - sd, y),
                xytext=(-7, 0),
                textcoords="offset points",
                va="center",
                ha="right",
                fontsize=7,
            )
        else:
            zoom.text(
                ZOOM[0] + 0.01,
                y,
                f"$\\leftarrow$ {J_OPT - value:.3f} below",
                va="center",
                fontsize=7,
            )
    for ax in (full, zoom):
        ax.axvline(J_OPT, color="black", lw=1)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Exact $J$", fontsize=8)
    for text in full.texts:
        text.set_fontsize(7)
    full.set_yticks(range(len(entries)), [e[0] for e in entries])
    full.set_xlim(0, 11.9)
    full.set_title("Full scale", fontsize=9)
    zoom.set_xlim(*ZOOM)
    zoom.set_title(f"Close to the optimum ($J^*={J_OPT:.3f}$)", fontsize=9)
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "figures" / f"summary.{ext}", dpi=300)
    plt.close(fig)
    for label, value, sd, _ in entries:
        print(f"{label:<32} J={value:.4f} sd={sd:.4f} gap={J_OPT - value:.4f}")


if __name__ == "__main__":
    main()
