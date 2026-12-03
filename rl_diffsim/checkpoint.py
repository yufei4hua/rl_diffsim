"""Self-describing checkpoints: network params plus what is needed to run the policy outside training.

A checkpoint is a pickled dict:

    {
        "actor": params, ["critic": params, ...]   # network params, as before
        "args": {...},                             # the training Args as a plain dict
        "env": {
            "obs_dim": int, "act_dim": int,
            "obs_layout": {key: [start, stop]},    # slices of the flat observation, in concat order
            "action_coefs": [k0, k1, k2],          # policy output x -> k0 + k1 * x + k2 * x**2
            "obs_mean": [...], "obs_scale": [...], # only if NormalizeObs is used
        },
    }
"""

from __future__ import annotations

import dataclasses
import pickle
from typing import TYPE_CHECKING, Any

import numpy as np
from gymnasium.spaces import flatdim

from rl_diffsim.envs.wrappers import FlattenJaxObservation, NormalizeActions, NormalizeObs

if TYPE_CHECKING:
    from pathlib import Path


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
    """Save network params together with the training args and the env description."""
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
