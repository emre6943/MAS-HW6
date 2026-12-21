import numpy as np
import pytest

from stopping.config import ACCEPT, H, K, WAIT
from stopping.evaluation import evaluate_policy, make_evaluation_paths


@pytest.fixture(scope="module")
def paths() -> tuple[np.ndarray, np.ndarray]:
    return make_evaluation_paths(200, seed=0)


def test_paths_are_reproducible() -> None:
    a, b = make_evaluation_paths(50, seed=1), make_evaluation_paths(50, seed=1)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])


def test_accept_first_offer(paths) -> None:
    result = evaluate_policy(lambda s: ACCEPT, paths)
    assert result["mean_waits"] == 0
    np.testing.assert_array_equal(result["returns"], paths[0][:, 0])


def test_wait_until_deadline_pays_all_costs(paths) -> None:
    result = evaluate_policy(lambda s: WAIT if s[0] > 0 else ACCEPT, paths)
    assert result["mean_waits"] == H
    np.testing.assert_allclose(result["returns"], paths[0][:, H] - K * H)


def test_waiting_at_deadline_is_rejected(paths) -> None:
    with pytest.raises(ValueError):
        evaluate_policy(lambda s: WAIT, paths)


def test_invalid_action_is_rejected(paths) -> None:
    with pytest.raises(ValueError):
        evaluate_policy(lambda s: 2, paths)
