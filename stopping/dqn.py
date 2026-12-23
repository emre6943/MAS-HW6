"""Deep Q-network on the uncapped state (t, x, z) (Question 5).

Standard DQN: an online and a target network, uniform experience replay, epsilon-greedy
exploration and the mean squared TD error. The infeasible wait at t = 0 is excluded both
when acting and inside the target.
"""

import copy
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn

from stopping.config import ACCEPT, GAMMA, WAIT, H, State
from stopping.env import OptimalStoppingEnv
from stopping.evaluation import BatchedPolicy
from stopping.tabular import Schedule, greedy_accept_table

N_FEATURES, N_ACTIONS = 4, 2
OFFER_SCALE = 10.0
TABLE_OFFERS = 200  # Offers above this have probability below 1e-12.


def encode(states: NDArray[np.int64]) -> NDArray[np.float32]:
    """Map states[B, 3] = (t, x, z) to (t / H, x / 10, 1{z = 0}, 1{z = 1})."""
    t, x, z = states[:, 0], states[:, 1], states[:, 2]
    return np.column_stack((t / H, x / OFFER_SCALE, z == 0, z == 1)).astype(np.float32)


def make_network(hidden: Sequence[int] = (32, 32)) -> nn.Sequential:
    """Fully connected ReLU network with one linear output per action."""
    sizes = (N_FEATURES, *hidden)
    layers: list[nn.Module] = []
    for n_in, n_out in zip(sizes[:-1], sizes[1:], strict=True):
        layers += [nn.Linear(n_in, n_out), nn.ReLU()]
    layers.append(nn.Linear(sizes[-1], N_ACTIONS))
    return nn.Sequential(*layers)


def n_parameters(network: nn.Module) -> int:
    return sum(p.numel() for p in network.parameters() if p.requires_grad)


@dataclass(frozen=True)
class Batch:
    states: Tensor  # Encoded, [B, 4].
    actions: Tensor
    rewards: Tensor
    next_states: Tensor  # Encoded; zeros after a terminal transition.
    terminal: Tensor
    next_can_wait: Tensor  # False when the next state is at the deadline.


class ReplayBuffer:
    """Fixed-capacity ring buffer; the oldest transition is overwritten first."""

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError(f"Capacity must be positive, got {capacity}.")
        self.capacity = capacity
        self.n_added = 0
        self._states = torch.zeros((capacity, N_FEATURES))
        self._actions = torch.zeros(capacity, dtype=torch.int64)
        self._rewards = torch.zeros(capacity)
        self._next_states = torch.zeros((capacity, N_FEATURES))
        self._terminal = torch.zeros(capacity, dtype=torch.bool)
        self._next_can_wait = torch.zeros(capacity, dtype=torch.bool)

    def __len__(self) -> int:
        return min(self.n_added, self.capacity)

    def add(
        self,
        features: Tensor,
        action: int,
        reward: float,
        next_features: Tensor | None,
        next_can_wait: bool,
    ) -> None:
        """Store one transition; `next_features` is None when the episode ended."""
        i = self.n_added % self.capacity
        self._states[i] = features
        self._actions[i] = action
        self._rewards[i] = reward
        self._next_states[i] = 0.0 if next_features is None else next_features
        self._terminal[i] = next_features is None
        self._next_can_wait[i] = next_can_wait
        self.n_added += 1

    def sample(self, batch_size: int, rng: np.random.Generator) -> Batch:
        """Draw transitions uniformly with replacement."""
        i = torch.from_numpy(rng.integers(len(self), size=batch_size))
        return Batch(
            self._states[i],
            self._actions[i],
            self._rewards[i],
            self._next_states[i],
            self._terminal[i],
            self._next_can_wait[i],
        )


def td_targets(target_network: nn.Module, batch: Batch) -> Tensor:
    """r for terminal transitions, otherwise r + gamma max over feasible next actions."""
    with torch.no_grad():
        next_q = target_network(batch.next_states)
        next_q[~batch.next_can_wait, WAIT] = -torch.inf
        bootstrap = next_q.max(dim=1).values
        return batch.rewards + torch.where(batch.terminal, 0.0, GAMMA * bootstrap)


def select_action(
    network: nn.Module,
    state: State,
    features: Tensor,
    epsilon: float,
    rng: np.random.Generator,
) -> int:
    """Sample a feasible action from the epsilon-greedy policy."""
    if state[0] == 0:
        return ACCEPT
    if rng.random() < epsilon:
        return int(rng.integers(N_ACTIONS))
    with torch.no_grad():
        return int(network(features).argmax())


def q_values(network: nn.Module, max_offer: int = TABLE_OFFERS) -> NDArray[np.float64]:
    """Network outputs laid out like a Q-table: q[t, x, z, action], x = 0 unused.

    The last row, x = max_offer + 1, stands for all larger offers when the table is
    passed to `exact_table_value`.
    """
    shape = (H + 1, max_offer + 2, 2)
    states = np.indices(shape).reshape(3, -1).T
    with torch.no_grad():
        q = network(torch.from_numpy(encode(states))).numpy().astype(np.float64)
    q = q.reshape(*shape, N_ACTIONS)
    q[0, :, :, WAIT] = -np.inf
    return q


@dataclass(frozen=True)
class DQNConfig:
    """Hyperparameters; the defaults are the values suggested in the handout."""

    hidden: tuple[int, ...] = (32, 32)
    n_transitions: int = 100_000
    buffer_capacity: int = 50_000
    batch_size: int = 128
    learning_rate: float = 1e-3
    final_learning_rate: float = 1e-4
    target_update_every: int = 500
    learning_starts: int = 1_000  # Transitions collected before the first update.

    def __post_init__(self) -> None:
        if self.learning_starts < 1 or self.target_update_every < 1:
            raise ValueError("Warm-up and target-update periods must be positive.")


@dataclass(frozen=True)
class DQNResult:
    network: nn.Sequential
    checkpoints: NDArray[np.int64]  # Transitions seen at each snapshot.
    accept_tables: NDArray[np.bool_]  # Greedy policy per snapshot.


def train_dqn(
    seed: int,
    *,
    epsilon: Schedule,
    config: DQNConfig = DQNConfig(),
    checkpoint_every: int = 2_000,
) -> DQNResult:
    """Learn from sampled rollouts, with one gradient step per transition.

    A seed gives the same environment and exploration streams as `tabular.train`.
    """
    env_seed, action_seed, replay_seed, init_seed = np.random.SeedSequence(seed).spawn(
        4
    )
    env = OptimalStoppingEnv()
    env.rng = np.random.default_rng(env_seed)
    rng = np.random.default_rng(action_seed)
    replay_rng = np.random.default_rng(replay_seed)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(init_seed.generate_state(1)[0]))
        online = make_network(config.hidden)
    target = copy.deepcopy(online)
    optimiser = torch.optim.Adam(online.parameters(), lr=config.learning_rate)
    lr_schedule = torch.optim.lr_scheduler.LinearLR(
        optimiser,
        start_factor=1.0,
        end_factor=config.final_learning_rate / config.learning_rate,
        total_iters=max(1, config.n_transitions - config.learning_starts),
    )
    buffer = ReplayBuffer(config.buffer_capacity)

    checkpoints = [0]
    accept_tables = [greedy_accept_table(q_values(online))]
    state = env.reset()
    features = torch.from_numpy(encode(np.array([state])))[0]
    for step in range(config.n_transitions):
        progress = step / config.n_transitions
        action = select_action(online, state, features, epsilon(progress), rng)
        next_state, reward, _ = env.step(action)
        if next_state is None:
            buffer.add(features, action, reward, None, False)
            state = env.reset()
            features = torch.from_numpy(encode(np.array([state])))[0]
        else:
            next_features = torch.from_numpy(encode(np.array([next_state])))[0]
            buffer.add(features, action, reward, next_features, next_state[0] > 0)
            state, features = next_state, next_features

        n_seen = step + 1
        if n_seen >= config.learning_starts:
            batch = buffer.sample(config.batch_size, replay_rng)
            predicted = online(batch.states).gather(1, batch.actions[:, None])[:, 0]
            loss = nn.functional.mse_loss(predicted, td_targets(target, batch))
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            lr_schedule.step()
        if n_seen % config.target_update_every == 0:
            target.load_state_dict(online.state_dict())
        if n_seen % checkpoint_every == 0 or n_seen == config.n_transitions:
            checkpoints.append(n_seen)
            accept_tables.append(greedy_accept_table(q_values(online)))
    return DQNResult(online, np.array(checkpoints), np.array(accept_tables))


def dqn_policy(network: nn.Module) -> BatchedPolicy:
    """Greedy batched policy on the uncapped offers; always accepts at t = 0."""

    def policy(states: NDArray[np.int64]) -> NDArray[np.int64]:
        with torch.no_grad():
            q = network(torch.from_numpy(encode(states))).numpy()
        accept = (q[:, ACCEPT] >= q[:, WAIT]) | (states[:, 0] == 0)
        return np.where(accept, ACCEPT, WAIT)

    return policy
