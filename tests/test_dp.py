import numpy as np
import pytest

from stopping.config import ACCEPT, BEAR, BULL, H, J_OPT, N_TEST, TEST_SEED
from stopping.dp import (
    batched_optimal_policy,
    expected_max_geometric,
    optimal_policy,
    solve,
)
from stopping.evaluation import evaluate_policy, make_evaluation_paths

THRESHOLDS_BEAR = [4, 6, 7, 7, 8, 8, 9, 9, 10, 10]
THRESHOLDS_BULL = [7, 9, 10, 11, 11, 12, 12, 12, 13, 13]


def brute_force_expected_max(p: float, c: float, support: int = 5_000) -> float:
    x = np.arange(1, support + 1)
    pmf = p * (1 - p) ** (x - 1)
    return float(np.sum(np.maximum(x, c) * pmf))


@pytest.mark.parametrize("p", [1 / 3.8, 1 / 7.2, 0.5, 1.0])
@pytest.mark.parametrize("c", [-2.0, 0.0, 0.7, 1.0, 3.84, 6.0, 6.39, 12.5])
def test_closed_form_matches_brute_force(p: float, c: float) -> None:
    assert expected_max_geometric(p, c) == pytest.approx(
        brute_force_expected_max(p, c), abs=1e-10
    )


def test_closed_form_rejects_invalid_parameter() -> None:
    with pytest.raises(ValueError):
        expected_max_geometric(0.0, 3.0)


def test_dp_reproduces_handout_optimum() -> None:
    assert solve().j_star == pytest.approx(J_OPT, abs=1e-6)


def test_dp_reference_values() -> None:
    solution = solve()
    np.testing.assert_allclose(solution.continuation[1], [3.84, 6.39], atol=1e-12)
    np.testing.assert_allclose(solution.expected_value[H], [9.7526, 13.6411], atol=5e-5)
    assert solution.thresholds[1:, BEAR].tolist() == THRESHOLDS_BEAR
    assert solution.thresholds[1:, BULL].tolist() == THRESHOLDS_BULL


def test_policy_accepts_at_deadline_and_at_threshold() -> None:
    solution = solve()
    policy = optimal_policy(solution)
    assert policy((0, 1, BEAR)) == ACCEPT
    assert policy((1, 4, BEAR)) == ACCEPT
    assert policy((1, 3, BEAR)) != ACCEPT


def test_scalar_and_batched_policies_agree() -> None:
    solution = solve()
    paths = make_evaluation_paths(500, seed=0)
    scalar = evaluate_policy(optimal_policy(solution), paths)
    batched = evaluate_policy(batched_optimal_policy(solution), paths, batched=True)
    np.testing.assert_array_equal(scalar["returns"], batched["returns"])


def test_monte_carlo_estimate_within_three_se() -> None:
    solution = solve()
    paths = make_evaluation_paths(N_TEST, seed=TEST_SEED)
    result = evaluate_policy(batched_optimal_policy(solution), paths, batched=True)
    assert abs(result["mean"] - solution.j_star) <= 3 * result["se"]
