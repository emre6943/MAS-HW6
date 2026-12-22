"""Exact finite-horizon backward induction for the bear/bull stopping problem.

With t waits left, V_0(x, z) = x and, for t >= 1,

    c_t(z) = -k + sum_z' P[z, z'] E[V_{t-1}(X', z') | z'],
    V_t(x, z) = max(x, c_t(z)),

so the optimal policy accepts iff x >= c_t(z), i.e. iff x >= ceil(c_t(z)).
"""

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from stopping.config import ACCEPT, H, INITIAL_Z, K, P_OFFER, P_Z, WAIT, State


@dataclass(frozen=True)
class DPSolution:
    """Arrays are indexed [t, z] for t = 0..H; row t = 0 means "must accept"."""

    continuation: NDArray[np.float64]  # c_t(z); -inf at t = 0.
    thresholds: NDArray[np.int64]  # Smallest accepted offer; 1 at t = 0.
    expected_value: NDArray[np.float64]  # E[V_t(X, z) | z].
    j_star: float  # mu . E[V_H | z].


def expected_max_geometric(p: float, c: float) -> float:
    """E[max(X, c)] for X ~ Geometric(p) on {1, 2, ...}, in closed form.

    With n = max(1, ceil(c)) and q = 1 - p, X <= n - 1 has probability
    1 - q^(n-1) and contributes c; given X >= n, X - (n - 1) is again
    Geometric(p), so E[X | X >= n] = n - 1 + 1/p.
    """
    if not 0.0 < p <= 1.0:
        raise ValueError(f"Geometric parameter must lie in (0, 1], got {p}.")
    n = max(1, math.ceil(c))
    tail = (1.0 - p) ** (n - 1)
    return c * (1.0 - tail) + tail * (n - 1 + 1.0 / p)


def solve(
    horizon: int = H,
    k: float = K,
    transition: NDArray[np.float64] = P_Z,
    p_offer: NDArray[np.float64] = P_OFFER,
    initial_z: NDArray[np.float64] = INITIAL_Z,
    epsilon: float = 0.0,
) -> DPSolution:
    """Backward induction from the deadline t = 0 up to t = horizon.

    With epsilon > 0 this is the best epsilon-greedy policy: for t >= 1 the worse action
    is taken with probability epsilon / 2, and the values include those slips.
    """
    if horizon < 0:
        raise ValueError(f"Horizon must be non-negative, got {horizon}.")
    if not 0.0 <= epsilon <= 1.0:
        raise ValueError(f"Epsilon must lie in [0, 1], got {epsilon}.")
    n_regimes = len(p_offer)
    continuation = np.full((horizon + 1, n_regimes), -np.inf)
    thresholds = np.ones((horizon + 1, n_regimes), dtype=np.int64)
    expected_value = np.empty((horizon + 1, n_regimes))
    expected_value[0] = 1.0 / p_offer
    for t in range(1, horizon + 1):
        continuation[t] = -k + transition @ expected_value[t - 1]
        for z in range(n_regimes):
            c = float(continuation[t, z])
            thresholds[t, z] = max(1, math.ceil(c))
            best = expected_max_geometric(float(p_offer[z]), c)
            worst = 1.0 / p_offer[z] + c - best  # min(x, c) = x + c - max(x, c).
            expected_value[t, z] = (1.0 - epsilon / 2) * best + epsilon / 2 * worst
    j_star = float(initial_z @ expected_value[horizon])
    return DPSolution(continuation, thresholds, expected_value, j_star)


def exact_threshold_value(
    thresholds: NDArray[np.int64],
    k: float = K,
    transition: NDArray[np.float64] = P_Z,
    p_offer: NDArray[np.float64] = P_OFFER,
    initial_z: NDArray[np.float64] = INITIAL_Z,
) -> float:
    """Exact J of the rule "accept iff x >= thresholds[t, z]", always accepting at t = 0.

    Same backward pass as `solve`, with the policy fixed instead of maximised:
    E[V_t | z] = E[X; X >= theta] + Pr(X < theta) * c_t(z), where for a geometric X
    Pr(X >= theta) = q^(theta-1) and E[X; X >= theta] = q^(theta-1) (theta - 1 + 1/p).
    """
    if thresholds.ndim != 2 or thresholds.shape[1] != len(p_offer):
        raise ValueError(
            f"Thresholds must have shape (H+1, 2), got {thresholds.shape}."
        )
    if np.any(thresholds < 1):
        raise ValueError("Thresholds must be positive integers.")
    expected_value = 1.0 / p_offer
    for t in range(1, len(thresholds)):
        continuation = -k + transition @ expected_value
        tail = (1.0 - p_offer) ** (thresholds[t] - 1)
        expected_value = (
            tail * (thresholds[t] - 1 + 1.0 / p_offer) + (1.0 - tail) * continuation
        )
    return float(initial_z @ expected_value)


def exact_table_value(
    accept: NDArray[np.bool_] | NDArray[np.float64],
    k: float = K,
    transition: NDArray[np.float64] = P_Z,
    p_offer: NDArray[np.float64] = P_OFFER,
    initial_z: NDArray[np.float64] = INITIAL_Z,
) -> float:
    """Exact J of a policy table accept[t, min(x, C + 1), z], which need not be a threshold.

    Entries may also be acceptance probabilities, for a randomised policy.

    Offers 1..C have probability p q^(x-1). The overflow cell has probability q^C and,
    because the geometric is memoryless, mean offer C + 1/p.
    """
    if accept.ndim != 3 or accept.shape[2] != len(p_offer):
        raise ValueError(f"Table must have shape (H+1, C+2, 2), got {accept.shape}.")
    if np.any(accept[0, 1:] != 1):
        raise ValueError("The policy must accept at the deadline.")
    cutoff = accept.shape[1] - 2
    x = np.arange(1, cutoff + 1)[:, None]
    overflow = (1.0 - p_offer) ** cutoff
    prob = np.vstack((p_offer * (1.0 - p_offer) ** (x - 1), overflow))
    offer = np.vstack((np.repeat(x, len(p_offer), axis=1), cutoff + 1.0 / p_offer))
    expected_value = 1.0 / p_offer
    for t in range(1, len(accept)):
        continuation = -k + transition @ expected_value
        value = accept[t, 1:] * offer + (1 - accept[t, 1:]) * continuation
        expected_value = (prob * value).sum(axis=0)
    return float(initial_z @ expected_value)


def optimal_policy(solution: DPSolution) -> Callable[[State], int]:
    """Scalar policy(state) -> action accepting iff x reaches the threshold."""

    def policy(state: State) -> int:
        t, x, z = state
        return ACCEPT if x >= solution.thresholds[t, z] else WAIT

    return policy


def batched_optimal_policy(
    solution: DPSolution,
) -> Callable[[NDArray[np.int64]], NDArray[np.int64]]:
    """Batched policy(states[B, 3]) -> actions[B] for evaluate_policy(batched=True)."""

    def policy(states: NDArray[np.int64]) -> NDArray[np.int64]:
        t, x, z = states[:, 0], states[:, 1], states[:, 2]
        return np.where(x >= solution.thresholds[t, z], ACCEPT, WAIT)

    return policy
