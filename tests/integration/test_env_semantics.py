"""Integration tests for episode-end signals, observation layout and action normalization."""

from typing import Any, Callable

import flax.struct as struct
import jax
import jax.numpy as jp
import numpy as np
from gymnasium import spaces
from jax import Array

from rl_diffsim.envs.figure_8_env import FigureEightEnv
from rl_diffsim.envs.reach_pos_env import ReachPosEnv
from rl_diffsim.envs.wrappers import AutoReset, FlattenJaxObservation, NormalizeActions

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
