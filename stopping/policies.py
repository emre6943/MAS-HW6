"""Time-independent handcrafted stopping rules (Question 2).

Every rule is a batched policy mapping states[B, 3] = (t, x, z) to actions[B] and
accepts at the deadline t = 0, as the handout requires.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from stopping.config import ACCEPT, WAIT
from stopping.evaluation import BatchedPolicy, Paths, evaluate_policy


def threshold_policy(theta_bear: int, theta_bull: int) -> BatchedPolicy:
    """Accept iff x >= theta_z, or the deadline is reached."""
    if theta_bear < 1 or theta_bull < 1:
        raise ValueError(
            f"Thresholds must be positive integers, got ({theta_bear}, {theta_bull})."
        )
    theta = np.array([theta_bear, theta_bull])

    def policy(states: NDArray[np.int64]) -> NDArray[np.int64]:
        t, x, z = states[:, 0], states[:, 1], states[:, 2]
        accept = (x >= theta[z]) | (t == 0)
        return np.where(accept, ACCEPT, WAIT)

    return policy


def accept_first() -> BatchedPolicy:
    """Rule (i): accept the first offer (every offer is at least 1)."""
    return threshold_policy(1, 1)


def fixed_threshold(theta: int = 8) -> BatchedPolicy:
    """Rule (ii): accept iff x >= theta, regardless of the regime."""
    return threshold_policy(theta, theta)


@dataclass(frozen=True)
class GridSearchResult:
    theta_bear: int
    theta_bull: int
    scores: NDArray[
        np.float64
    ]  # Mean return, indexed [theta_bear - 1, theta_bull - 1].


def tune_regime_thresholds(
    paths: Paths, bear_grid: Sequence[int], bull_grid: Sequence[int]
) -> GridSearchResult:
    """Rule (iii): grid search over (theta_bear, theta_bull) on `paths`.

    Grids must be contiguous ranges starting at 1 so `scores` can be indexed by
    threshold value.
    """
    for name, grid in (("bear", bear_grid), ("bull", bull_grid)):
        if list(grid) != list(range(1, len(grid) + 1)):
            raise ValueError(f"The {name} grid must be 1, 2, ..., n.")
    scores = np.empty((len(bear_grid), len(bull_grid)))
    for i, theta_bear in enumerate(bear_grid):
        for j, theta_bull in enumerate(bull_grid):
            policy = threshold_policy(theta_bear, theta_bull)
            scores[i, j] = evaluate_policy(policy, paths, batched=True)["mean"]
    i_best, j_best = np.unravel_index(int(np.argmax(scores)), scores.shape)
    return GridSearchResult(
        theta_bear=int(bear_grid[i_best]),
        theta_bull=int(bull_grid[j_best]),
        scores=scores,
    )
