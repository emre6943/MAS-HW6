import numpy as np
import pytest
import torch
from torch import nn

from stopping.config import ACCEPT, BEAR, BULL, WAIT, H, K
from stopping.dp import exact_table_value, solve
from stopping.dqn import (
    Batch,
    DQNConfig,
    ReplayBuffer,
    dqn_policy,
    encode,
    make_network,
    n_parameters,
    q_values,
    select_action,
    td_targets,
    train_dqn,
)
from stopping.evaluation import evaluate_policy, make_evaluation_paths
from stopping.tabular import (
    constant_epsilon,
    greedy_accept_table,
    linear_epsilon,
    make_q_table,
    replay_update,
    train_with_replay,
)


class FixedQ(nn.Module):
    """Returns the same (accept, wait) values for every state."""

    def __init__(self, accept: float, wait: float) -> None:
        super().__init__()
        self.values = torch.tensor([accept, wait])

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.values.expand(*features.shape[:-1], 2).clone()


def test_encoding_keeps_the_uncapped_offer() -> None:
    encoded = encode(np.array([[10, 57, BEAR], [0, 5, BULL]]))
    assert encoded.dtype == np.float32
    np.testing.assert_allclose(encoded, [[1.0, 5.7, 1, 0], [0.0, 0.5, 0, 1]])


def test_parameter_count() -> None:
    # (4 + 1) * 32 + (32 + 1) * 32 + (32 + 1) * 2
    assert n_parameters(make_network((32, 32))) == 1282


def test_buffer_overwrites_the_oldest_transition() -> None:
    buffer = ReplayBuffer(3)
    for i in range(5):
        buffer.add(torch.full((4,), float(i)), ACCEPT, float(i), None, False)
    batch = buffer.sample(500, np.random.default_rng(0))
    assert len(buffer) == 3
    assert set(batch.rewards.tolist()) == {2.0, 3.0, 4.0}
    assert torch.equal(batch.states[:, 0], batch.rewards)
    assert batch.terminal.all()


def test_buffer_samples_only_filled_slots() -> None:
    buffer = ReplayBuffer(100)
    buffer.add(torch.ones(4), WAIT, -K, torch.ones(4), True)
    batch = buffer.sample(50, np.random.default_rng(0))
    assert torch.all(batch.states == 1.0)
    assert batch.next_can_wait.all() and not batch.terminal.any()


def test_targets_mask_terminal_states_and_the_deadline() -> None:
    """Terminal, wait still possible, and next state at t = 0 (waiting infeasible)."""
    batch = Batch(
        states=torch.zeros((3, 4)),
        actions=torch.tensor([ACCEPT, WAIT, WAIT]),
        rewards=torch.tensor([12.0, -K, -K]),
        next_states=torch.zeros((3, 4)),
        terminal=torch.tensor([True, False, False]),
        next_can_wait=torch.tensor([False, True, False]),
    )
    targets = td_targets(FixedQ(accept=4.0, wait=9.0), batch)
    np.testing.assert_allclose(targets, [12.0, 9.0 - K, 4.0 - K], rtol=1e-6)


def test_never_waits_at_the_deadline() -> None:
    rng = np.random.default_rng(0)
    network = FixedQ(accept=0.0, wait=100.0)
    features = torch.zeros(4)
    for _ in range(50):
        assert select_action(network, (0, 3, BEAR), features, 1.0, rng) == ACCEPT
    assert select_action(network, (1, 3, BEAR), features, 0.0, rng) == WAIT
    assert np.all(dqn_policy(network)(np.array([[0, 1, BULL], [2, 1, BULL]])) == [0, 1])


def test_exploration_rate() -> None:
    rng = np.random.default_rng(0)
    network = FixedQ(accept=1.0, wait=0.0)
    actions = [
        select_action(network, (5, 3, BEAR), torch.zeros(4), 0.2, rng)
        for _ in range(20_000)
    ]
    assert np.mean(np.array(actions) == WAIT) == pytest.approx(0.1, abs=0.01)


def test_q_values_match_the_network_and_the_batched_policy() -> None:
    torch.manual_seed(0)
    network = make_network()
    q = q_values(network, max_offer=30)
    assert q.shape == (H + 1, 32, 2, 2)
    with torch.no_grad():
        direct = network(torch.from_numpy(encode(np.array([[7, 23, BULL]]))))
    np.testing.assert_allclose(q[7, 23, BULL], direct[0], rtol=1e-5)
    accept = greedy_accept_table(q)
    states = np.array(
        [(t, x, z) for t in range(H + 1) for x in (1, 9, 30) for z in (0, 1)]
    )
    expected = np.where(accept[tuple(states.T)], ACCEPT, WAIT)
    assert np.array_equal(dqn_policy(network)(states), expected)


def test_target_network_is_only_copied_on_schedule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The target parameters change exactly after every 20 transitions."""
    seen: list[torch.Tensor] = []

    def spy(target_network: nn.Module, batch: Batch) -> torch.Tensor:
        seen.append(nn.utils.parameters_to_vector(target_network.parameters()).clone())
        return td_targets(target_network, batch)

    monkeypatch.setattr("stopping.dqn.td_targets", spy)
    config = DQNConfig(n_transitions=60, target_update_every=20, learning_starts=1)
    train_dqn(0, epsilon=constant_epsilon(), config=config)
    changes = [i for i in range(1, 60) if not torch.equal(seen[i], seen[i - 1])]
    assert changes == [20, 40]


def test_learning_rate_decays_to_its_final_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rates: list[float] = []
    original = torch.optim.Adam.step

    def step(self: torch.optim.Adam, *args: object, **kwargs: object) -> object:
        rates.append(self.param_groups[0]["lr"])
        return original(self, *args, **kwargs)

    monkeypatch.setattr(torch.optim.Adam, "step", step)
    config = DQNConfig(n_transitions=300, learning_starts=100)
    train_dqn(0, epsilon=constant_epsilon(), config=config)
    assert len(rates) == 201  # One update per transition once 100 are stored.
    assert rates[0] == pytest.approx(1e-3)
    assert rates[-1] == pytest.approx(1e-4)


def test_dqn_is_reproducible_and_learns_quickly() -> None:
    config = DQNConfig(n_transitions=6_000)
    runs = [train_dqn(1, epsilon=linear_epsilon(), config=config) for _ in range(2)]
    assert np.array_equal(runs[0].accept_tables, runs[1].accept_tables)
    accept = runs[0].accept_tables[-1]
    exact = exact_table_value(accept)
    assert 10.0 < exact <= solve().j_star + 1e-9
    result = evaluate_policy(
        dqn_policy(runs[0].network), make_evaluation_paths(20_000, seed=8), batched=True
    )
    assert abs(result["mean"] - exact) < 4 * result["se"]


def test_replay_update_averages_targets_per_cell() -> None:
    q = make_q_table(20, 4.0)
    index = (
        np.array([5, 5, 1]),
        np.array([3, 3, 2]),
        np.zeros(3, int),
        np.array([0, 0, 1]),
    )
    next_index = (np.array([0, 0, 0]), np.array([1, 1, 7]), np.zeros(3, int))
    rewards, terminal = np.array([3.0, 5.0, -K]), np.array([True, True, False])
    q[5, 3, 0, ACCEPT] = 0.0
    replay_update(q, index, rewards, next_index, terminal, 0.5)
    assert q[5, 3, 0, ACCEPT] == pytest.approx(2.0)  # Half-way to the mean target 4.
    assert q[1, 2, 0, WAIT] == pytest.approx(4.0 + 0.5 * (-K))
    assert np.sum(q[1:] != 4.0) == 2


def test_tabular_replay_is_reproducible() -> None:
    runs = [
        train_with_replay(
            1, epsilon=linear_epsilon(), initial_value=20.0, n_transitions=10_000
        )
        for _ in range(2)
    ]
    assert np.array_equal(runs[0].q, runs[1].q)
    assert runs[0].visits.sum() == 10_000
    assert np.all(runs[0].q[0, :, :, WAIT] == -np.inf)
