import numpy as np
import pytest

from stopping.config import ACCEPT, H, INITIAL_Z, MEANS, WAIT
from stopping.dp import exact_threshold_value, solve
from stopping.evaluation import evaluate_policy, make_evaluation_paths
from stopping.policies import (
    accept_first,
    fixed_threshold,
    threshold_policy,
    tune_regime_thresholds,
)


def constant(theta_bear: int, theta_bull: int) -> np.ndarray:
    return np.tile(np.array([theta_bear, theta_bull], dtype=np.int64), (H + 1, 1))


def test_threshold_policy_uses_the_regime_and_accepts_at_the_deadline() -> None:
    policy = threshold_policy(5, 9)
    states = np.array([[3, 5, 0], [3, 8, 1], [3, 9, 1], [0, 1, 1]])
    assert policy(states).tolist() == [ACCEPT, WAIT, ACCEPT, ACCEPT]


def test_threshold_policy_rejects_non_positive_thresholds() -> None:
    with pytest.raises(ValueError):
        threshold_policy(0, 5)


def test_accept_first_is_worth_the_stationary_mean_offer() -> None:
    assert exact_threshold_value(constant(1, 1)) == pytest.approx(
        float(INITIAL_Z @ MEANS)
    )
    paths = make_evaluation_paths(10_000, seed=7)
    result = evaluate_policy(accept_first(), paths, batched=True)
    assert result["mean_waits"] == 0
    assert abs(result["mean"] - 5.16) < 3 * result["se"]


def test_exact_value_of_the_optimal_thresholds_is_j_star() -> None:
    solution = solve()
    assert exact_threshold_value(solution.thresholds) == pytest.approx(
        solution.j_star, abs=1e-12
    )


def test_exact_value_matches_monte_carlo_for_a_fixed_rule() -> None:
    paths = make_evaluation_paths(20_000, seed=11)
    result = evaluate_policy(fixed_threshold(8), paths, batched=True)
    assert (
        abs(result["mean"] - exact_threshold_value(constant(8, 8))) < 3 * result["se"]
    )


def test_no_time_independent_rule_beats_the_optimum() -> None:
    j_star = solve().j_star
    best = max(
        exact_threshold_value(constant(b, u))
        for b in range(1, 21)
        for u in range(1, 26)
    )
    assert best < j_star


def test_grid_search_returns_the_argmax_of_its_scores() -> None:
    paths = make_evaluation_paths(500, seed=3)
    search = tune_regime_thresholds(paths, range(1, 6), range(1, 8))
    assert search.scores.shape == (5, 7)
    assert search.scores[search.theta_bear - 1, search.theta_bull - 1] == (
        search.scores.max()
    )


def test_grid_search_requires_grids_starting_at_one() -> None:
    paths = make_evaluation_paths(10, seed=3)
    with pytest.raises(ValueError):
        tune_regime_thresholds(paths, range(2, 5), range(1, 5))
