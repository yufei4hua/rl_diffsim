"""Shared helpers: result types, checkpoints, seed-parallel compilation and sweep configs."""

from __future__ import annotations

import dataclasses
import pickle
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

import jax
import numpy as np
from gymnasium.spaces import flatdim

from rl_diffsim.envs.wrappers import FlattenJaxObservation, NormalizeActions, NormalizeObs

if TYPE_CHECKING:
    from pathlib import Path

    from matplotlib.figure import Figure

# region Results


@dataclass
class TrainResult:
    """Outcome of a training run.

    Attributes:
        env_steps: Env steps (summed over all envs) at which episodes ended, shape (n,).
        episode_return: Mean return of the episodes that ended at each of these steps, shape (n,).
        losses: Per-iteration training diagnostics, e.g. "p_loss" or "actor_grad_norm".
        wall_time: Training time in seconds, compilation excluded.
        total_steps: Env steps (summed over all envs) taken in training.
    """

    env_steps: np.ndarray
    episode_return: np.ndarray
    losses: dict[str, np.ndarray]
    wall_time: float
    total_steps: int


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


# endregion

# region Checkpoints


def describe_env(env: Any) -> dict:
    """Observation layout and action/observation scaling of a wrapper chain."""
    desc = {
        "obs_dim": int(env.single_observation_space.shape[0]),
        "act_dim": int(env.single_action_space.shape[0]),
    }
    layer = env
    while layer is not None:
        if isinstance(layer, FlattenJaxObservation):
            # Jitted dict observations come out with sorted keys, which sets the concatenation order
            dict_space, start, layout = layer.base.single_observation_space, 0, {}
            for key in sorted(dict_space.spaces):
                size = flatdim(dict_space.spaces[key])
                layout[key] = [start, start + size]
                start += size
            desc["obs_layout"] = layout
        elif isinstance(layer, NormalizeActions):
            desc["action_coefs"] = [list(k) for k in layer.action_coefs]
        elif isinstance(layer, NormalizeObs):
            desc["obs_mean"], desc["obs_scale"] = list(layer.obs_mean), list(layer.obs_scale)
        layer = getattr(layer, "base", None)
    return desc


def save_checkpoint(path: Path, params: dict, args: Any, env: Any) -> None:
    """Save network params together with the training args and the env description.

    The checkpoint is a pickled dict:

        {
            "actor": params, ["critic": params, ...]
            "args": {...},                             # the training Args as a plain dict
            "env": {
                "obs_dim": int, "act_dim": int,
                "obs_layout": {key: [start, stop]},    # slices of the flat observation, in concat order
                "action_coefs": [k0, k1, k2],          # policy output x -> k0 + k1 * x + k2 * x**2
                "obs_mean": [...], "obs_scale": [...], # only if NormalizeObs is used
            },
        }
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({**params, "args": dataclasses.asdict(args), "env": describe_env(env)}, f)


def load_checkpoint(path: Path) -> dict:
    """Load a checkpoint. Older checkpoints only contain the network params."""
    with open(path, "rb") as f:
        return pickle.load(f)


def scale_actions(actions: np.ndarray, action_coefs: list) -> np.ndarray:
    """Map policy outputs in [-1, 1] to env actions, as NormalizeActions does in training."""
    k0, k1, k2 = (np.asarray(k, dtype=np.float32) for k in action_coefs)
    return k0 + k1 * actions + k2 * actions**2


# endregion

# region Seeds


def compile_over_seeds(fn: Callable, num_seeds: int, *args: Any) -> Callable:
    """Compile `fn` vmapped over the leading seed axis of `args`.

    With a single seed the vmap is skipped, which saves tracing time. Inputs and outputs keep the seed axis
    either way.
    """
    if num_seeds > 1:
        return jax.jit(jax.vmap(fn)).lower(*args).compile()
    compiled = jax.jit(fn).lower(*jax.tree.map(lambda x: x[0], args)).compile()

    def run(*batched_args: Any) -> Any:
        out = compiled(*jax.tree.map(lambda x: x[0], batched_args))
        return jax.tree.map(lambda x: x[None], out)

    return run


# endregion

# region Sweeps


def unflatten_tuples(cfg: dict, args_cls: type, tie: dict[str, tuple[int, ...]] | None = None) -> dict:
    """Rebuild tuple-valued Args fields from flattened sweep parameters `<name>_<i>`.

    Sweeps search over scalars, so a tuple field such as `act_coefs` is swept as `act_coefs_0`,
    `act_coefs_1`, ... Elements that are not swept keep their default.

    Args:
        cfg: The sweep config.
        args_cls: The Args class of the swept script.
        tie: Per field, indices that all take the swept value of the first one, e.g.
            `{"act_coefs": (0, 1)}` uses `act_coefs_0` for both roll and pitch.
    """
    cfg = dict(cfg)
    for name, (first, *rest) in (tie or {}).items():
        if f"{name}_{first}" in cfg:
            cfg.update({f"{name}_{i}": cfg[f"{name}_{first}"] for i in rest})
    for fld in dataclasses.fields(args_cls):
        if not isinstance(fld.default, tuple):
            continue
        keys = [f"{fld.name}_{i}" for i in range(len(fld.default))]
        if any(k in cfg for k in keys):
            cfg[fld.name] = tuple(cfg.pop(k, d) for k, d in zip(keys, fld.default))
    return cfg


# endregion
