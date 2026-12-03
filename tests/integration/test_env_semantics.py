"""Integration tests for episode-end signals, observation layout, action normalization and checkpoints."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import flax.struct as struct
import jax
import jax.numpy as jp
import numpy as np
from gymnasium import spaces
from jax import Array

from rl_diffsim.checkpoint import describe_env, load_checkpoint, save_checkpoint, scale_actions
from rl_diffsim.envs.figure_8_env import FigureEightEnv
from rl_diffsim.envs.reach_pos_env import ReachPosEnv
from rl_diffsim.envs.wrappers import ActionPenalty, AutoReset, FlattenJaxObservation, NormalizeActions

NUM_ENVS = 2
FREQ = 50


def test_crash_is_terminated_not_truncated():
    """A falling drone terminates before the time limit, and the env is reset in the same step."""
    env = ReachPosEnv.create(num_envs=NUM_ENVS, max_episode_time=10.0, freq=FREQ, device="cpu")
    env = AutoReset.create(FlattenJaxObservation.create(NormalizeActions.create(env)))
    env, _ = env.reset(env, seed=0)
    action = jp.full(env.action_space.shape, -1.0)

    def step_once(env: AutoReset, _) -> tuple:
        env, (_, _, terminated, truncated, _) = env.step(env, action)
        return env, (terminated, truncated, env.unwrapped.steps[:, 0])

    _, (terminated, truncated, steps) = jax.lax.scan(step_once, env, length=2 * FREQ)
    terminated, truncated, steps = map(np.asarray, (terminated, truncated, steps))

    assert not truncated.any()
    assert terminated.any(axis=0).all(), "every drone should crash within 2 s at minimum thrust"
    np.testing.assert_array_equal(steps[terminated], 0)


def test_flatten_concatenates_obs_keys_in_sorted_order():
    """Jitted envs return dict obs with sorted keys, and Flatten concatenates them in that order."""
    env = FigureEightEnv.create(num_envs=NUM_ENVS, freq=FREQ, device="cpu")
    flat_env = FlattenJaxObservation.create(env)
    _, (obs, _) = env.reset(env, seed=0)
    _, (flat_obs, _) = flat_env.reset(flat_env, seed=0)

    assert list(obs) == sorted(obs)
    expected = jp.concatenate([jp.reshape(obs[k], (NUM_ENVS, -1)) for k in sorted(obs)], axis=-1)
    np.testing.assert_array_equal(flat_obs, expected)
    assert flat_obs.shape[-1] == flat_env.single_observation_space.shape[0]


class ActionRecorder(struct.PyTreeNode):
    """Minimal base env that stores the last action it received."""

    last_action: Array
    num_envs: int = struct.field(pytree_node=False)
    single_action_space: spaces.Box = struct.field(pytree_node=False)
    step: Callable = struct.field(pytree_node=False)
    reset: Callable = struct.field(pytree_node=False)

    @classmethod
    def create(cls, low: list, high: list) -> "ActionRecorder":
        """Create a recorder with the given action bounds."""

        def _step(env: "ActionRecorder", action: Array) -> tuple["ActionRecorder", tuple[Any, ...]]:
            zeros = jp.zeros(action.shape[0])
            return env.replace(last_action=action), (zeros, zeros, zeros > 0, zeros > 0, {})

        space = spaces.Box(np.array(low, np.float32), np.array(high, np.float32))
        return cls(
            last_action=jp.zeros((1, len(low))), num_envs=1, single_action_space=space, step=_step, reset=None
        )


def normalized_to_raw(env: NormalizeActions, x: Array) -> Array:
    """Map normalized actions of shape (n, act_dim) to the raw actions the base env receives."""
    return jax.vmap(lambda a: env.step(env, a[None])[0].base.last_action[0])(x)


def test_normalize_actions_linear():
    """Without a neutral level, [-1, 0, 1] maps linearly onto [low, mid, high]."""
    low, high = [0.0, -2.0], [1.0, 2.0]
    env = NormalizeActions.create(ActionRecorder.create(low, high))
    raw = normalized_to_raw(env, jp.array([[-1.0, -1.0], [0.0, 0.0], [1.0, 1.0]]))
    np.testing.assert_allclose(raw, [low, [0.5, 0.0], high], atol=1e-6)


def test_normalize_actions_quadratic():
    """With a neutral level, [-1, 0, 1] maps onto [low, neutral, high] and the mapping is monotonic."""
    low, high, neutral = [0.0, 0.0], [1.0, 1.0], [0.3, 0.4]
    env = NormalizeActions.create(ActionRecorder.create(low, high), neutral=jp.array(neutral))
    raw = normalized_to_raw(env, jp.array([[-1.0, -1.0], [0.0, 0.0], [1.0, 1.0]]))
    np.testing.assert_allclose(raw, [low, neutral, high], atol=1e-6)

    grid = jp.linspace(-1.0, 1.0, 101)[:, None].repeat(2, axis=1)
    assert np.all(np.diff(np.asarray(normalized_to_raw(env, grid)), axis=0) > 0)


def test_normalize_actions_quadratic_keeps_monotonic_when_neutral_is_off_center():
    """A neutral level near a bound maps 0 to neutral and the closer bound exactly, and stays monotonic."""
    low, high, neutral = [0.0, 0.0], [1.0, 1.0], [0.1, 0.9]
    env = NormalizeActions.create(ActionRecorder.create(low, high), neutral=jp.array(neutral))
    raw = np.asarray(normalized_to_raw(env, jp.linspace(-1.0, 1.0, 101)[:, None].repeat(2, axis=1)))
    np.testing.assert_allclose(raw[50], neutral, atol=1e-6)
    np.testing.assert_allclose([raw[0, 0], raw[-1, 1]], [low[0], high[1]], atol=1e-6)
    assert np.all(np.diff(raw, axis=0) >= 0)


def test_checkpoint_obs_layout_slices_flat_obs():
    """Each obs_layout slice of the flat observation equals the matching dict observation."""
    env = NormalizeActions.create(FigureEightEnv.create(num_envs=NUM_ENVS, freq=FREQ, device="cpu"))
    dict_env = ActionPenalty.create(env, num_actions=2)
    flat_env = FlattenJaxObservation.create(dict_env)
    _, (obs, _) = dict_env.reset(dict_env, seed=0)
    _, (flat_obs, _) = flat_env.reset(flat_env, seed=0)

    desc = describe_env(flat_env)
    assert set(desc["obs_layout"]) == set(obs)
    assert max(stop for _, stop in desc["obs_layout"].values()) == desc["obs_dim"] == flat_obs.shape[-1]
    for key, (start, stop) in desc["obs_layout"].items():
        np.testing.assert_array_equal(flat_obs[:, start:stop], jp.reshape(obs[key], (NUM_ENVS, -1)))


def test_checkpoint_action_coefs_match_normalize_actions():
    """scale_actions with the stored coefficients reproduces the NormalizeActions mapping."""
    env = NormalizeActions.create(ActionRecorder.create([0.0, 0.0], [1.0, 1.0]), neutral=jp.array([0.1, 0.6]))
    x = jp.linspace(-1.0, 1.0, 11)[:, None].repeat(2, axis=1)
    np.testing.assert_allclose(
        scale_actions(np.asarray(x), env.action_coefs), normalized_to_raw(env, x), atol=1e-6
    )


@dataclass(frozen=True)
class TinyArgs:
    """Stand-in for a training script's Args."""

    seed: int = 1
    hidden_size: int = 8


def test_checkpoint_roundtrip(tmp_path: Path):
    """A saved checkpoint keeps the params and adds the args and the env description."""
    env = FlattenJaxObservation.create(
        NormalizeActions.create(FigureEightEnv.create(num_envs=1, device="cpu"))
    )
    params = {"actor": {"w": np.ones(3)}}
    save_checkpoint(tmp_path / "m.ckpt", params, TinyArgs(), env)

    ckpt = load_checkpoint(tmp_path / "m.ckpt")
    np.testing.assert_array_equal(ckpt["actor"]["w"], params["actor"]["w"])
    assert ckpt["args"] == {"seed": 1, "hidden_size": 8}
    assert ckpt["env"]["act_dim"] == 4 and len(ckpt["env"]["action_coefs"]) == 3
