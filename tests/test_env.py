import numpy as np
import pytest

from stopping.config import ACCEPT, BEAR, BULL, H, K, MEANS, P_Z, WAIT
from stopping.env import OptimalStoppingEnv
from stopping.evaluation import make_evaluation_paths

N_EPISODES = 10_000


@pytest.fixture(scope="module")
def waiting_transitions() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(z, z', x') for every wait in episodes that wait until the deadline."""
    env = OptimalStoppingEnv(seed=0)
    z_from, z_to, offers = [], [], []
    for _ in range(N_EPISODES):
        state = env.reset()
        while state[0] > 0:
            next_state, _, _ = env.step(WAIT)
            z_from.append(state[2])
            z_to.append(next_state[2])
            offers.append(next_state[1])
            state = next_state
    return np.array(z_from), np.array(z_to), np.array(offers)


def test_reset_starts_at_horizon() -> None:
    t, x, z = OptimalStoppingEnv(seed=1).reset()
    assert t == H and x >= 1 and z in (BEAR, BULL)


def test_cannot_wait_at_deadline() -> None:
    env = OptimalStoppingEnv(seed=2)
    env.state = (0, 5, BULL)
    assert env.feasible_actions(env.state) == (ACCEPT,)
    with pytest.raises(ValueError):
        env.step(WAIT)


def test_cannot_act_after_episode_ends() -> None:
    env = OptimalStoppingEnv(seed=3)
    env.reset()
    env.step(ACCEPT)
    assert env.feasible_actions(env.state) == ()
    with pytest.raises(ValueError):
        env.step(ACCEPT)


def test_waiting_costs_k_and_decrements_t() -> None:
    env = OptimalStoppingEnv(seed=4)
    state = env.reset()
    for t in range(H, 0, -1):
        state, reward, done = env.step(WAIT)
        assert state is not None
        assert state[0] == t - 1 and state[1] >= 1
        assert reward == -K and not done
    assert env.step(ACCEPT)[2]


def test_accepted_reward_is_uncapped() -> None:
    env = OptimalStoppingEnv(seed=5)
    env.state = (3, 1000, BEAR)
    assert env.step(ACCEPT) == (None, 1000.0, True)


def test_regime_transitions_match_matrix(waiting_transitions) -> None:
    z_from, z_to, _ = waiting_transitions
    for z in (BEAR, BULL):
        stay = np.mean(z_to[z_from == z] == z)
        assert stay == pytest.approx(P_Z[z, z], abs=0.01)


def test_offer_means_per_regime(waiting_transitions) -> None:
    _, z_to, offers = waiting_transitions
    for z in (BEAR, BULL):
        assert offers[z_to == z].mean() == pytest.approx(MEANS[z], abs=0.1)


def test_evaluation_paths_match_dynamics() -> None:
    x, z = make_evaluation_paths(N_EPISODES, seed=6)
    z_from, z_to = z[:, :-1].ravel(), z[:, 1:].ravel()
    for regime in (BEAR, BULL):
        stay = np.mean(z_to[z_from == regime] == regime)
        assert stay == pytest.approx(P_Z[regime, regime], abs=0.01)
        assert x[z == regime].mean() == pytest.approx(MEANS[regime], abs=0.1)
