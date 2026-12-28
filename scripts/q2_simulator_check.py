"""Question 2(a): measure the simulator's market switches and mean offers.

Plays 10,000 episodes that wait until the deadline (100,000 waits) and writes
results/q2_simulator_check.csv.
"""

import csv
from pathlib import Path

import numpy as np

from stopping.config import ACCEPT, BEAR, BULL, MEANS, P_Z, WAIT
from stopping.env import OptimalStoppingEnv

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
N_EPISODES = 10_000
SEED = 12345


def main() -> None:
    env = OptimalStoppingEnv(seed=SEED)
    waits = []  # One (z, z', x') per wait.
    for _ in range(N_EPISODES):
        state = env.reset()
        while state[0] > 0:
            next_state, _, _ = env.step(WAIT)
            assert next_state is not None
            waits.append((state[2], next_state[2], next_state[1]))
            state = next_state
        env.step(ACCEPT)
    z, z_next, offer = np.array(waits).T
    rows = [
        ("waits", len(waits), N_EPISODES * 10),
        ("Pr(bear to bull)", np.mean(z_next[z == BEAR] == BULL), P_Z[BEAR, BULL]),
        ("Pr(bull to bear)", np.mean(z_next[z == BULL] == BEAR), P_Z[BULL, BEAR]),
        ("mean offer bear", offer[z_next == BEAR].mean(), MEANS[BEAR]),
        ("mean offer bull", offer[z_next == BULL].mean(), MEANS[BULL]),
    ]
    RESULTS_DIR.mkdir(exist_ok=True)
    with (RESULTS_DIR / "q2_simulator_check.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("quantity", "simulated", "expected"))
        for name, simulated, expected in rows:
            writer.writerow((name, f"{simulated:.4f}", f"{expected:.4f}"))
            print(f"{name:<18} {simulated:.4f} (expected {expected:.4f})")


if __name__ == "__main__":
    main()
