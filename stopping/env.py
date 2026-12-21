"""Scalar simulator of the optimal stopping problem.

Adapted from the course starter notebook (HW6_2_starter_short_2.ipynb); the
interface and the random-number usage are unchanged.
"""

import numpy as np

from stopping.config import ACCEPT, H, INITIAL_Z, K, P_OFFER, P_Z, WAIT, State


class OptimalStoppingEnv:
    """Sell an asset before the deadline; offers are geometric given the regime."""

    def __init__(self, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(seed)
        self.state: State | None = None

    def reset(self, random_horizon: bool = False) -> State:
        """Start an episode; the horizon is H unless `random_horizon` is set."""
        t = int(self.rng.integers(H + 1)) if random_horizon else H
        z = int(self.rng.choice(2, p=INITIAL_Z))
        x = int(self.rng.geometric(P_OFFER[z]))
        self.state = (t, x, z)
        return self.state

    @staticmethod
    def feasible_actions(state: State | None) -> tuple[int, ...]:
        """Accept is always feasible; waiting only while t > 0."""
        if state is None:
            return ()
        return (ACCEPT,) if state[0] == 0 else (ACCEPT, WAIT)

    def step(self, action: int) -> tuple[State | None, float, bool]:
        """Apply `action`; the next state is None once the offer is accepted."""
        if self.state is None or action not in self.feasible_actions(self.state):
            raise ValueError("Infeasible action or episode already ended.")
        t, x, z = self.state
        if action == ACCEPT:
            self.state = None
            return None, float(x), True
        z_next = int(self.rng.choice(2, p=P_Z[z]))
        x_next = int(self.rng.geometric(P_OFFER[z_next]))
        self.state = (t - 1, x_next, z_next)
        return self.state, -K, False
