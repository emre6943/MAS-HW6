"""Write the report's five LaTeX tables from the saved results, without retraining.

Reads results/*.csv and writes tables/{q2_policies,q3_cutoff,q3_main,q4_main,q5_main}.tex,
which the report includes with \\input. Run the question scripts first.
"""

import csv
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from stopping.config import J_OPT

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR, TABLES_DIR = ROOT / "results", ROOT / "tables"
CONSTANT, DECAYING = "constant 0.2", "linear 0.2 to 0.01"
EPSILON = {CONSTANT: "0.2", DECAYING: "decaying"}
J_HAT = r"$\widehat{J}$"
Row = dict[str, str]


def read(name: str) -> list[Row]:
    with (RESULTS_DIR / f"{name}.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def rounded(value: str, digits: int, scale: str = "1") -> str:
    """Round half up in decimal, so 11.1550 becomes 11.16 and not 11.15."""
    step = Decimal(1).scaleb(-digits)
    return str((Decimal(value) * Decimal(scale)).quantize(step, ROUND_HALF_UP))


def pm(mean: str, spread: str, digits: int = 2, scale: str = "1") -> str:
    return rf"${rounded(mean, digits)}\pm{rounded(spread, digits, scale)}$"


def write(name: str, columns: str, head: list[str], body: list[list[str]]) -> None:
    lines = [rf"\begin{{tabular}}{{@{{}}{columns}@{{}}}}\toprule", *head]
    lines[-1] += r"\midrule"
    lines += [" & ".join(cells) + r"\\" for cells in body]
    lines[-1] += r"\bottomrule"
    text = "\n".join([*lines, r"\end{tabular}", ""])
    (TABLES_DIR / f"{name}.tex").write_text(text)
    print(f"tables/{name}.tex\n{text}")


def handcrafted() -> None:
    names = ("(i) first offer", r"(ii) $x\ge8$", "(iii) $(8,11)$", "Optimum")
    body = []
    for name, r in zip(names, read("q2_policies"), strict=True):
        gap = pm(r["paired_test_gap"], r["paired_test_gap_se"], scale="1.96")
        body.append(
            [
                name,
                pm(r["test_mean"], r["test_se"], scale="1.96"),
                rounded(r["exact_J"], 3),
                "--" if name == "Optimum" else gap,
            ]
        )
    write(
        "q2_policies", "lccc", [rf"Policy & {J_HAT} & Exact $J$ & Paired gap\\"], body
    )


def cutoff() -> None:
    rows = read("q3_cutoff")
    head = " & ".join(["$C$", *(r["cutoff"] for r in rows)]) + r"\\"
    body = [
        ["Rows", *(r["n_states"] for r in rows)],
        ["Exact $J$", *(rounded(r["exact_J"], 2) for r in rows)],
        [r"Std.\ dev.", *(rounded(r["exact_J_sd"], 2) for r in rows)],
    ]
    write("q3_cutoff", "l" + "c" * len(rows), [head], body)


def initialisation() -> None:
    body = [
        [
            rounded(r["initial_value"], 0),
            EPSILON[r["schedule"]],
            pm(r["exact_J"], r["exact_J_sd"]),
            rounded(r["test_mean"], 2),
            rounded(r["wait_share"], 0, "100") + r"\%",
        ]
        for r in read("q3_main")
    ]
    head = rf"$Q_0$ & $\epsilon$ & Exact $J$ & {J_HAT} & Waits\\"
    write("q3_main", "llccc", [head], body)


def sarsa() -> None:
    labels = {"q_learning": "QL", "sarsa": "SARSA"}
    body = [
        [
            EPSILON[r["schedule"]],
            labels[r["algorithm"]],
            pm(r["greedy_exact_J"], r["greedy_exact_J_sd"]),
            rounded(r["greedy_test_mean"], 2),
            pm(r["exploring_exact_J"], r["exploring_exact_J_sd"]),
        ]
        for r in read("q4_main")
        if r["n_transitions"] == "100000"
    ]
    head = [
        r"Training & & \multicolumn{2}{c}{Greedy} & $\epsilon=0.2$\\",
        rf"$\epsilon$ & & Exact $J$ & {J_HAT} & Exact $J$\\",
    ]
    write("q4_main", "llccc", head, body)


def all_methods() -> None:
    names = {
        "dqn": "DQN",
        "q_learning_replay": "Q-learning + replay",
        "q_learning": "Q-learning",
        "sarsa": "SARSA",
    }
    rules = {r["policy"].split()[0]: r for r in read("q2_policies")}
    handmade = rules["(iii)"]
    passes = {
        r["method"]: f"{int(r['transitions']):,}".replace(",", "{,}")
        for r in read("q5_levels")
        if r["schedule"] == DECAYING and r["level"] == handmade["exact_J"]
    }
    body = [
        [
            "Optimum $J^*$",
            f"{J_OPT:.3f}",
            rounded(rules["DP"]["test_mean"], 2),
            "0",
            "--",
            "--",
        ]
    ]
    for r in read("q5_main"):
        if r["schedule"] != DECAYING:
            continue
        cpu = float(r["cpu_seconds"])
        body.append(
            [
                names[r["method"]],
                pm(r["exact_J"], r["exact_J_sd"], digits=3),
                rounded(r["test_mean"], 2),
                rounded(r["exact_gap"], 3),
                passes[r["method"]],
                f"{cpu:.0f} s" if cpu >= 1 else f"{cpu:.1f} s",
            ]
        )
    body.append(
        [
            "Handcrafted rule (iii)",
            rounded(handmade["exact_J"], 3),
            rounded(handmade["test_mean"], 2),
            rounded(handmade["exact_gap"], 3),
            "--",
            "--",
        ]
    )
    head = rf"Method & Exact $J$ & {J_HAT} & Gap to $J^*$ & Above (iii) from & CPU per run\\"
    write("q5_main", "lccccc", [head], body)


def main() -> None:
    TABLES_DIR.mkdir(exist_ok=True)
    handcrafted()
    cutoff()
    initialisation()
    sarsa()
    all_methods()


if __name__ == "__main__":
    main()
