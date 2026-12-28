"""Tabular Q-learning and SARSA on the state (t, min(x, C + 1), z) (Questions 3 to 5).

Only the agent's view of the offer is capped: the simulator keeps drawing unbounded
offers and accepting always pays the original x.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from stopping.config import ACCEPT, GAMMA, WAIT, H, State
from stopping.env import OptimalStoppingEnv
from stopping.evaluation import BatchedPolicy

QTable = NDArray[np.float64]  # Indexed [t, capped offer, z, action].
Schedule = Callable[[float], float]  # Training progress in [0, 1] -> epsilon or alpha.
Algorithm = Literal["q_learning", "sarsa"]


def constant_epsilon(epsilon: float = 0.2) -> Schedule:
    return lambda progress: epsilon


def linear_epsilon(start: float = 0.2, end: float = 0.01) -> Schedule:
    return lambda progress: start + (end - start) * progress


def linear_alpha(start: float = 0.1, end: float = 0.005) -> Schedule:
    return lambda progress: start + (end - start) * progress


def make_q_table(cutoff: int, initial_value: float) -> QTable:
    """Constant table; waiting at t = 0 is infeasible and stays at -inf.

    Offer index 0 is unused, so the table can be indexed by the offer itself.
    """
    if cutoff < 1:
        raise ValueError(f"Cutoff must be a positive integer, got {cutoff}.")
    q = np.full((H + 1, cutoff + 2, 2, 2), float(initial_value))
    q[0, :, :, WAIT] = -np.inf
    return q


def n_states(cutoff: int) -> int:
    """Rows of the Q-table: remaining waits x represented offers x regimes."""
    return (H + 1) * (cutoff + 1) * 2


def epsilon_greedy(
    q: QTable, state: State, epsilon: float, rng: np.random.Generator
) -> int:
    """Sample a feasible action from the epsilon-greedy policy; ties are random."""
    t, x, z = state
    if t == 0:
        return ACCEPT
    if rng.random() < epsilon:
        return int(rng.integers(2))
    accept, wait = q[t, min(x, q.shape[1] - 1), z]
    if accept == wait:
        return int(rng.integers(2))
    return ACCEPT if accept > wait else WAIT


@dataclass(frozen=True)
class TrainingResult:
    q: QTable
    visits: NDArray[np.int64]  # Update counts, same shape as q.
    checkpoints: NDArray[np.int64]  # Transitions seen at each snapshot.
    accept_tables: NDArray[np.bool_]  # Greedy policy per snapshot.


def greedy_accept_table(q: QTable) -> NDArray[np.bool_]:
    """Greedy policy as accept[t, capped offer, z]; ties accept."""
    return q[..., ACCEPT] >= q[..., WAIT]


def train(
    seed: int,
    *,
    algorithm: Algorithm = "q_learning",
    cutoff: int = 20,
    alpha: float | Schedule = 0.1,
    epsilon: Schedule,
    initial_value: float = 0.0,
    n_transitions: int = 100_000,
    checkpoint_every: int = 2_000,
) -> TrainingResult:
    """Learn from sampled rollouts started at t = H, for a fixed transition budget.

    After a wait, Q-learning bootstraps from the best next action. SARSA draws the next
    action from the current epsilon-greedy policy, bootstraps from it and executes it.
    """
    step_size = alpha if callable(alpha) else lambda progress: alpha
    for size in (step_size(0.0), step_size(1.0)):
        if not 0.0 < size <= 1.0:
            raise ValueError(f"Step size must lie in (0, 1], got {size}.")
    env_seed, action_seed = np.random.SeedSequence(seed).spawn(2)
    env = OptimalStoppingEnv()
    env.rng = np.random.default_rng(env_seed)
    rng = np.random.default_rng(action_seed)

    q = make_q_table(cutoff, initial_value)
    visits = np.zeros(q.shape, dtype=np.int64)
    checkpoints = [0]
    accept_tables = [greedy_accept_table(q)]
    state = env.reset()
    next_action: int | None = None  # SARSA: already drawn for `state`.
    for step in range(n_transitions):
        t, x, z = state
        if next_action is None:
            action = epsilon_greedy(q, state, epsilon(step / n_transitions), rng)
        else:
            action = next_action
            next_action = None
        next_state, reward, done = env.step(action)
        target = reward
        if next_state is not None:
            t_next, x_next, z_next = next_state
            next_values = q[t_next, min(x_next, cutoff + 1), z_next]
            if algorithm == "sarsa":
                progress = (step + 1) / n_transitions
                next_action = epsilon_greedy(q, next_state, epsilon(progress), rng)
                target += GAMMA * next_values[next_action]
            else:
                target += GAMMA * next_values.max()
        index = (t, min(x, cutoff + 1), z, action)
        q[index] += step_size(step / n_transitions) * (target - q[index])
        visits[index] += 1
        state = env.reset() if done or next_state is None else next_state
        if (step + 1) % checkpoint_every == 0 or step + 1 == n_transitions:
            checkpoints.append(step + 1)
            accept_tables.append(greedy_accept_table(q))
    return TrainingResult(q, visits, np.array(checkpoints), np.array(accept_tables))


def replay_update(
    q: QTable,
    index: tuple[NDArray[np.int64], ...],
    rewards: NDArray[np.float64],
    next_index: tuple[NDArray[np.int64], ...],
    terminal: NDArray[np.bool_],
    alpha: float,
) -> None:
    """Move every sampled cell a step alpha towards the mean of its sampled targets."""
    bootstrap = np.where(terminal, 0.0, GAMMA * q[next_index].max(axis=1))
    flat = np.ravel_multi_index(index, q.shape)
    cells, inverse, counts = np.unique(flat, return_inverse=True, return_counts=True)
    means = np.bincount(inverse, weights=rewards + bootstrap) / counts
    values = q.reshape(-1)
    values[cells] += alpha * (means - values[cells])


def train_with_replay(
    seed: int,
    *,
    cutoff: int = 20,
    alpha: float = 0.1,
    epsilon: Schedule,
    initial_value: float = 0.0,
    n_transitions: int = 100_000,
    checkpoint_every: int = 2_000,
    buffer_capacity: int = 50_000,
    batch_size: int = 128,
    learning_starts: int = 1_000,
) -> TrainingResult:
    """Tabular Q-learning trained like the DQN, on one replayed minibatch per transition.

    Separates the effect of replay from that of the network; `visits` counts the sampled
    transitions, not the replayed ones.
    """
    if not 0.0 < alpha <= 1.0:
        raise ValueError(f"Step size must lie in (0, 1], got {alpha}.")
    env_seed, action_seed, replay_seed = np.random.SeedSequence(seed).spawn(3)
    env = OptimalStoppingEnv()
    env.rng = np.random.default_rng(env_seed)
    rng = np.random.default_rng(action_seed)
    replay_rng = np.random.default_rng(replay_seed)

    q = make_q_table(cutoff, initial_value)
    visits = np.zeros(q.shape, dtype=np.int64)
    # Columns: t, capped x, z, action, next t, next capped x, next z.
    indices = np.zeros((buffer_capacity, 7), dtype=np.int64)
    rewards = np.zeros(buffer_capacity)
    terminal = np.zeros(buffer_capacity, dtype=np.bool_)
    checkpoints = [0]
    accept_tables = [greedy_accept_table(q)]
    state = env.reset()
    for step in range(n_transitions):
        t, x, z = state
        action = epsilon_greedy(q, state, epsilon(step / n_transitions), rng)
        next_state, reward, done = env.step(action)
        t_next, x_next, z_next = (0, 1, 0) if next_state is None else next_state
        index = (t, min(x, cutoff + 1), z, action)
        slot = step % buffer_capacity
        indices[slot] = (*index, t_next, min(x_next, cutoff + 1), z_next)
        rewards[slot], terminal[slot] = reward, done
        visits[index] += 1
        state = env.reset() if next_state is None else next_state

        n_seen = step + 1
        if n_seen >= learning_starts:
            i = replay_rng.integers(min(n_seen, buffer_capacity), size=batch_size)
            columns = tuple(indices[i].T)
            replay_update(q, columns[:4], rewards[i], columns[4:], terminal[i], alpha)
        if n_seen % checkpoint_every == 0 or n_seen == n_transitions:
            checkpoints.append(n_seen)
            accept_tables.append(greedy_accept_table(q))
    return TrainingResult(q, visits, np.array(checkpoints), np.array(accept_tables))


def exploratory_table(accept: NDArray[np.bool_], epsilon: float) -> NDArray[np.float64]:
    """Acceptance probabilities when the greedy policy is deployed epsilon-greedily."""
    probability = (1.0 - epsilon) * accept + epsilon / 2
    probability[0] = 1.0
    return probability


def tabular_policy(accept: NDArray[np.bool_]) -> BatchedPolicy:
    """Batched policy that looks actions up in accept[t, capped offer, z]."""

    def policy(states: NDArray[np.int64]) -> NDArray[np.int64]:
        t, x, z = states[:, 0], states[:, 1], states[:, 2]
        capped = np.minimum(x, accept.shape[1] - 1)
        return np.where(accept[t, capped, z], ACCEPT, WAIT)

    return policy
