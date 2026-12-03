"""Result types returned by every `train_*` and `evaluate_*` function, so algorithms can be compared."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from matplotlib.figure import Figure


@dataclass
class TrainResult:
    """Outcome of a training run.

    Attributes:
        env_steps: Env steps (summed over all envs) at which episodes ended, shape (n,).
        episode_return: Mean return of the episodes that ended at each of these steps, shape (n,).
        losses: Per-iteration training diagnostics, e.g. "p_loss" or "actor_grad_norm".
        wall_time: Training time in seconds, compilation excluded.
    """

    env_steps: np.ndarray
    episode_return: np.ndarray
    losses: dict[str, np.ndarray]
    wall_time: float


@dataclass
class EvalResult:
    """Outcome of an evaluation.

    Attributes:
        metrics: Scalar metrics. Every task reports "mean_rewards". Tracking tasks add "pos_rmse_mm" and
            "mean_steps", racing tasks add "success_count" and "avg_lap_time_s".
        episode_rewards: Return of each evaluation episode.
        fig: Evaluation plot, or None when plotting is disabled.
    """

    metrics: dict[str, float]
    episode_rewards: list[float] = field(default_factory=list)
    fig: Figure | None = None


def episode_returns(
    sum_rewards: np.ndarray, dones: np.ndarray, num_envs: int
) -> tuple[np.ndarray, np.ndarray]:
    """Mean return of the episodes that end at each env step.

    Args:
        sum_rewards: Running episode returns, shape (..., num_envs), leading axes in time order.
        dones: Episode-end flags with the same shape.
        num_envs: Number of parallel envs.

    Returns:
        The env steps at which at least one episode ended, and the mean return of those episodes.
    """
    sum_rewards = np.reshape(sum_rewards, (-1, num_envs))
    dones = np.reshape(dones, (-1, num_envs))
    ended = np.nonzero(dones.any(axis=-1))[0]
    returns = np.sum(np.where(dones, sum_rewards, 0.0), axis=-1)[ended] / np.sum(dones, axis=-1)[ended]
    return (ended + 1) * num_envs, returns


def iteration_means(losses: dict[str, np.ndarray], num_iterations: int) -> dict[str, np.ndarray]:
    """Average each loss over everything but the iteration axis (e.g. epochs and minibatches)."""
    return {k: np.reshape(v, (num_iterations, -1)).mean(axis=-1) for k, v in losses.items()}
