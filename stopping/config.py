"""Problem constants shared by the simulator, the exact solver and the learners."""

import numpy as np

H = 10  # Number of waiting opportunities at the start of an episode.
K = 0.3  # Cost of one wait.
GAMMA = 1.0

BEAR, BULL = 0, 1
REGIME_NAMES = ("bear", "bull")
MEANS = np.array([3.8, 7.2])  # Mean offer per regime.
P_OFFER = 1 / MEANS  # Geometric success probability per regime, support 1, 2, ...
P_Z = np.array([[0.90, 0.10], [0.15, 0.85]])  # Regime transition matrix.
INITIAL_Z = np.array([0.6, 0.4])  # Stationary distribution of P_Z.

J_OPT = 11.308001019991432  # Reference optimum supplied in the handout.

ACCEPT, WAIT = 0, 1

VALIDATION_SEED = 2026
TEST_SEED = 2027
N_VALIDATION = 4_000
N_TEST = 10_000

State = tuple[int, int, int]  # (remaining waits t, offer x, regime z)
