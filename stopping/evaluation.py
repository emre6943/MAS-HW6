"""Policy evaluation on common random-number paths.

Adapted from the course starter notebook (HW6_2_starter_short_2.ipynb). Market
and offer dynamics do not depend on the policy, so complete offer sequences are
drawn up front and every policy sees the same sequence until it accepts.
"""

from collections.abc import Callable
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

from stopping.config import (
    ACCEPT,
    H,
    INITIAL_Z,
    K,
    N_VALIDATION,
    P_OFFER,
    P_Z,
    VALIDATION_SEED,
    WAIT,
    State,
)

Paths = tuple[NDArray[np.int64], NDArray[np.int64]]
Policy = Callable[[State], int]
BatchedPolicy = Callable[[NDArray[np.int64]], NDArray[np.int64]]


class EvaluationResult(TypedDict):
    mean: float
    se: float  # Monte Carlo standard error of the mean.
    mean_waits: float
    returns: NDArray[np.float64]


def make_evaluation_paths(
    n_episodes: int = N_VALIDATION, seed: int = VALIDATION_SEED
) -> Paths:
    """Offers x[i, j] and regimes z[i, j] observed after j waits in episode i."""
    rng = np.random.default_rng(seed)
    z = np.empty((n_episodes, H + 1), dtype=np.int64)
    x = np.empty_like(z)
    z[:, 0] = rng.choice(2, size=n_episodes, p=INITIAL_Z)
    x[:, 0] = rng.geometric(P_OFFER[z[:, 0]])
    for j in range(1, H + 1):
        z[:, j] = (rng.random(n_episodes) >= P_Z[z[:, j - 1], 0]).astype(int)
        x[:, j] = rng.geometric(P_OFFER[z[:, j]])
    return x, z


def _actions(
    policy: Policy | BatchedPolicy, states: NDArray[np.int64], batched: bool
) -> NDArray[np.int64]:
    if batched:
        return np.asarray(policy(states))
    return np.array([policy((int(t), int(x), int(z))) for t, x, z in states])


def evaluate_policy(
    policy: Policy | BatchedPolicy, paths: Paths, *, batched: bool = False
) -> EvaluationResult:
    """Run `policy` from t = H on every path; `batched` maps states[B, 3] to actions[B]."""
    x, z = paths
    m = len(x)
    returns = np.zeros(m)
    waits = np.zeros(m, dtype=int)
    active = np.ones(m, dtype=bool)
    for j in range(H + 1):
        ids = np.flatnonzero(active)
        if not len(ids):
            break
        t = H - j
        states = np.column_stack((np.full(len(ids), t), x[ids, j], z[ids, j]))
        a = _actions(policy, states, batched)
        if a.shape != (len(ids),) or not np.isin(a, [ACCEPT, WAIT]).all():
            raise ValueError("Policy must return one valid action per state.")
        if t == 0 and np.any(a == WAIT):
            raise ValueError("Policy attempted to wait at the deadline.")
        accepted = ids[a == ACCEPT]
        returns[accepted] = x[accepted, j] - K * j
        waits[accepted] = j
        active[accepted] = False
    return {
        "mean": float(returns.mean()),
        "se": float(returns.std(ddof=1) / np.sqrt(m)) if m > 1 else np.nan,
        "mean_waits": float(waits.mean()),
        "returns": returns,
    }


def format_result(name: str, result: EvaluationResult) -> str:
    """One line with the mean, an approximate 95% Monte Carlo interval and mean waits."""
    return (
        f"{name}: J={result['mean']:.4f} +/- {1.96 * result['se']:.4f} "
        f"(approx. 95% MC CI), waits={result['mean_waits']:.2f}"
    )
