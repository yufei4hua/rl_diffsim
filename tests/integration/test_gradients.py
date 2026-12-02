"""Integration test that gradients through the simulator match finite differences."""

import jax
import jax.numpy as jp
import numpy as np

from rl_diffsim.envs.figure_8_env import FigureEightEnv
from rl_diffsim.envs.wrappers import FlattenJaxObservation, NormalizeActions

HORIZON = 10


def test_reward_gradient_matches_finite_differences():
    """d(sum of rewards)/d(actions) through env.step agrees with central finite differences."""
    env = FigureEightEnv.create(num_envs=1, freq=50, device="cpu")
    env = FlattenJaxObservation.create(NormalizeActions.create(env))
    env, _ = env.reset(env, seed=0)
    act_dim = env.action_space.shape[-1]

    def total_reward(actions: jax.Array) -> jax.Array:
        def step_once(env: FlattenJaxObservation, action: jax.Array) -> tuple:
            env, (_, reward, _, _, _) = env.step(env, action[None])
            return env, reward[0]

        _, rewards = jax.lax.scan(step_once, env, actions)
        return jp.sum(rewards)

    key_actions, key_dir = jax.random.split(jax.random.PRNGKey(0))
    actions = jax.random.uniform(key_actions, (HORIZON, act_dim), minval=-0.3, maxval=0.3)
    direction = jax.random.normal(key_dir, actions.shape)
    direction = direction / jp.linalg.norm(direction)

    analytic = float(jp.vdot(jax.jit(jax.grad(total_reward))(actions), direction))
    eps = 1e-2
    f = jax.jit(total_reward)
    numeric = float((f(actions + eps * direction) - f(actions - eps * direction)) / (2 * eps))

    assert abs(analytic) > 1e-4, "gradient should not vanish"
    np.testing.assert_allclose(analytic, numeric, rtol=5e-2)
