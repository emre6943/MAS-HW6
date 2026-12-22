import numpy as np
import pytest

from stopping.config import ACCEPT, BEAR, BULL, J_OPT, WAIT, H, K
from stopping.dp import exact_table_value, exact_threshold_value, solve
from stopping.env import OptimalStoppingEnv
from stopping.evaluation import evaluate_policy, make_evaluation_paths
from stopping.tabular import (
    constant_epsilon,
    epsilon_greedy,
    linear_epsilon,
    make_q_table,
    n_states,
    tabular_policy,
    train_q_learning,
)


def threshold_table(thresholds: np.ndarray, cutoff: int) -> np.ndarray:
    offers = np.arange(cutoff + 2)[None, :, None]
    return offers >= thresholds[:, None, :]


def test_state_count_and_infeasible_wait() -> None:
    q = make_q_table(20, 20.0)
    assert n_states(20) == 462
    assert q[:, 1:].size == 2 * n_states(20)
    assert np.all(q[0, :, :, WAIT] == -np.inf)
    assert np.all(q[1:] == 20.0)


def test_schedules() -> None:
    assert constant_epsilon(0.2)(0.7) == 0.2
    assert linear_epsilon(0.2, 0.01)(0.0) == pytest.approx(0.2)
    assert linear_epsilon(0.2, 0.01)(1.0) == pytest.approx(0.01)


def test_epsilon_greedy_frequencies_and_deadline() -> None:
    q = make_q_table(20, 0.0)
    q[5, 21, BULL, ACCEPT] = 1.0  # Offers above the cutoff share this cell.
    rng = np.random.default_rng(0)
    actions = [epsilon_greedy(q, (5, 99, BULL), 0.2, rng) for _ in range(20_000)]
    assert np.mean(np.array(actions) == WAIT) == pytest.approx(0.1, abs=0.01)
    assert all(epsilon_greedy(q, (0, 1, BEAR), 1.0, rng) == ACCEPT for _ in range(50))


def test_exact_table_value_matches_dp() -> None:
    thresholds = solve().thresholds
    assert exact_table_value(threshold_table(thresholds, 20)) == pytest.approx(J_OPT)
    # 13 is the largest optimal threshold, so C = 12 is the smallest lossless cutoff.
    assert exact_table_value(threshold_table(thresholds, 12)) == pytest.approx(J_OPT)
    constant = np.tile([8, 11], (H + 1, 1))
    constant[0] = 1
    assert exact_table_value(threshold_table(constant, 20)) == pytest.approx(
        exact_threshold_value(constant)
    )


def test_exact_table_value_matches_simulation_for_irregular_policy() -> None:
    accept = np.random.default_rng(3).random((H + 1, 22, 2)) < 0.4
    accept[0] = True
    result = evaluate_policy(
        tabular_policy(accept), make_evaluation_paths(40_000, seed=5), batched=True
    )
    assert abs(result["mean"] - exact_table_value(accept)) < 4 * result["se"]


def test_updates_use_uncapped_reward_and_bootstrap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One wait followed by accepting x = 50, with C = 20 and alpha = 0.5."""
    script = iter([((9, 50, BULL), -K, False), (None, 50.0, True)])
    actions = iter([WAIT, ACCEPT])
    monkeypatch.setattr(OptimalStoppingEnv, "reset", lambda self: (H, 3, BEAR))
    monkeypatch.setattr(OptimalStoppingEnv, "step", lambda self, action: next(script))
    monkeypatch.setattr("stopping.tabular.epsilon_greedy", lambda *args: next(actions))
    result = train_q_learning(
        0,
        alpha=0.5,
        epsilon=constant_epsilon(),
        initial_value=4.0,
        n_transitions=2,
    )
    assert result.q[H, 3, BEAR, WAIT] == pytest.approx(4 + 0.5 * (-K + 4 - 4))
    assert result.q[9, 21, BULL, ACCEPT] == pytest.approx(4 + 0.5 * (50 - 4))
    assert result.visits.sum() == 2


def test_training_is_reproducible_and_beats_accepting_first() -> None:
    runs = [
        train_q_learning(1, epsilon=constant_epsilon(), n_transitions=20_000)
        for _ in range(2)
    ]
    assert np.array_equal(runs[0].q, runs[1].q)
    assert runs[0].checkpoints[-1] == 20_000
    assert (
        exact_table_value(runs[0].accept_tables[-1]) > 6.0
    )  # Accepting first gives 5.16.
    assert np.all(runs[0].q[0, :, :, WAIT] == -np.inf)
