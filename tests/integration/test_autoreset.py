"""Integration tests for masked resets and same-step autoreset."""

import jax
import jax.numpy as jp
import numpy as np
import pytest

from rl_diffsim.envs.figure_8_env import FigureEightEnv
from rl_diffsim.envs.wrappers import ActionPenalty, AutoReset, FlattenJaxObservation, NormalizeActions

NUM_ENVS = 2
FREQ = 50
EPISODE_STEPS = 25


def make_envs() -> FlattenJaxObservation:
    """Small figure-eight wrapper chain with short episodes, without autoreset."""
    env = FigureEightEnv.create(
        num_envs=NUM_ENVS, max_episode_time=EPISODE_STEPS / FREQ, freq=FREQ, device="cpu", multi_start=True
    )
    env = NormalizeActions.create(env)
    env = ActionPenalty.create(env, num_actions=1)
    return FlattenJaxObservation.create(env)


@pytest.fixture(scope="module")
def envs() -> FlattenJaxObservation:
    """Wrapper chain fixture."""
    return make_envs()


def rollout(env: AutoReset, num_steps: int) -> tuple:
    """Scan a constant-action rollout and stack obs, final obs, dones and step counters."""
    action = jp.zeros(env.action_space.shape)

    def step_once(env: AutoReset, _) -> tuple:
        env, (next_obs, reward, terminated, truncated, info) = env.step(env, action)
        return env, (next_obs, info["final_obs"], terminated, truncated, env.unwrapped.steps[:, 0])

    return jax.lax.scan(step_once, env, length=num_steps)


def test_autoreset_truncation(envs: FlattenJaxObservation):
    """Episodes end exactly every EPISODE_STEPS steps and the reset happens in the same step."""
    env = AutoReset.create(envs)
    env, _ = env.reset(env, seed=0)
    num_steps = 2 * EPISODE_STEPS + 1
    _, (next_obs, final_obs, terminated, truncated, steps) = jax.jit(rollout, static_argnums=1)(
        env, num_steps
    )
    next_obs, final_obs, terminated, truncated, steps = map(
        np.asarray, (next_obs, final_obs, terminated, truncated, steps)
    )

    expected_done = (np.arange(num_steps) + 1) % EPISODE_STEPS == 0
    assert not terminated.any()
    np.testing.assert_array_equal(truncated, np.broadcast_to(expected_done[:, None], truncated.shape))

    done = truncated
    np.testing.assert_array_equal(next_obs[~done], final_obs[~done])
    assert np.all(np.any(next_obs[done] != final_obs[done], axis=-1))
    np.testing.assert_array_equal(steps[done], 0)
    np.testing.assert_array_equal(steps[~done] % EPISODE_STEPS, (np.nonzero(~done)[0] + 1) % EPISODE_STEPS)


def test_masked_reset_only_touches_masked_envs(envs: FlattenJaxObservation):
    """A masked reset restores the masked env and leaves the others bit-identical."""
    env, _ = envs.reset(envs, seed=0)
    action = jp.full(env.action_space.shape, 0.3)
    for _ in range(3):
        env, _ = env.step(env, action)

    mask = jp.array([True, False])
    reset_env, _ = env.reset(env, mask=mask)

    penalty, reset_penalty = env.base, reset_env.base
    np.testing.assert_array_equal(reset_penalty.last_actions[1], penalty.last_actions[1])
    np.testing.assert_array_equal(reset_penalty.last_actions[0], 0.0)
    np.testing.assert_array_equal(reset_env.unwrapped.data.states.pos[1], env.unwrapped.data.states.pos[1])
    assert int(reset_env.unwrapped.steps[0, 0]) == 0
    assert int(reset_env.unwrapped.steps[1, 0]) == 3


def test_autoreset_cuts_gradient_into_new_episode(envs: FlattenJaxObservation):
    """At an episode end, the reset obs carries no gradient while the final obs does."""
    env = AutoReset.create(envs)
    env, _ = env.reset(env, seed=0)
    action = jp.zeros(env.action_space.shape)
    for _ in range(EPISODE_STEPS - 1):
        env, _ = env.step(env, action)

    def last_step(action: jax.Array, key: str) -> jax.Array:
        _, (next_obs, _, _, truncated, info) = env.step(env, action)
        obs = next_obs if key == "next_obs" else info["final_obs"]
        return jp.sum(jp.where(truncated[:, None], obs, 0.0))

    grad_next = jax.grad(last_step)(action, "next_obs")
    grad_final = jax.grad(last_step)(action, "final_obs")
    np.testing.assert_array_equal(grad_next, 0.0)
    assert np.all(np.any(np.asarray(grad_final) != 0.0, axis=-1))


def random_returns_data(num_steps: int, num_envs: int) -> dict[str, np.ndarray]:
    """Random rewards and values with one terminated and one truncated episode end."""
    rng = np.random.default_rng(0)
    terminations = np.zeros((num_steps, num_envs), dtype=bool)
    truncations = np.zeros((num_steps, num_envs), dtype=bool)
    terminations[2, 0] = True
    truncations[3, 1] = True
    return {
        "rewards": rng.normal(size=(num_steps, num_envs)).astype(np.float32),
        "values": rng.normal(size=(num_steps, num_envs)).astype(np.float32),
        "next_values": rng.normal(size=(num_steps, num_envs)).astype(np.float32),
        "terminations": terminations,
        "dones": terminations | truncations,
    }


def test_ppo_gae_matches_reference():
    """GAE equals the (gamma * lambda)-discounted sum of TD errors within each episode."""
    from rl_diffsim.ppo.train_ppo_figure8 import Args, RolloutData, compute_gae

    num_steps, num_envs = 6, 3
    args = Args.create(num_envs=num_envs, num_steps=num_steps)
    d = random_returns_data(num_steps, num_envs)
    zeros = np.zeros((num_steps, num_envs), dtype=np.float32)
    data = RolloutData(
        observations=zeros,
        actions=zeros,
        logprobs=zeros,
        sum_rewards=zeros,
        advantages=zeros,
        returns=zeros,
        **d,
    )
    advantages = np.asarray(compute_gae(args, data).advantages)

    delta = d["rewards"] + args.gamma * (1.0 - d["terminations"]) * d["next_values"] - d["values"]
    expected = np.zeros_like(delta)
    for i in range(num_envs):
        for t in range(num_steps):
            for k in range(t, num_steps):
                expected[t, i] += (args.gamma * args.gae_lambda) ** (k - t) * delta[k, i]
                if d["dones"][k, i]:
                    break
    np.testing.assert_allclose(advantages, expected, rtol=1e-5, atol=1e-5)


def test_shac_td_lambda_matches_reference():
    """TD-lambda returns equal the lambda-weighted average of n-step returns within each episode."""
    from rl_diffsim.shac.train_shac_race import Args, RolloutData, compute_td_lambda

    num_steps, num_envs = 6, 3
    args = Args.create(num_envs=num_envs, num_steps=num_steps, num_minibatches=1)
    d = random_returns_data(num_steps, num_envs)
    zeros = np.zeros((num_steps, num_envs), dtype=np.float32)
    data = RolloutData(
        observations=zeros,
        actions=zeros,
        sum_rewards=zeros,
        entropy=zeros,
        returns=zeros,
        losses=zeros,
        gates_passed=zeros,
        **d,
    )
    returns = np.asarray(compute_td_lambda(args, data).returns)

    gamma, lam = args.gamma, args.gae_lambda
    expected = np.zeros((num_steps, num_envs))
    for i in range(num_envs):
        for t in range(num_steps):
            end = next((k for k in range(t, num_steps) if d["dones"][k, i]), num_steps - 1)
            n_max = end - t + 1
            for n in range(1, n_max + 1):
                k = t + n - 1
                g = sum(gamma**j * d["rewards"][t + j, i] for j in range(n))
                g += gamma**n * (1.0 - d["terminations"][k, i]) * d["next_values"][k, i]
                weight = lam ** (n - 1) * ((1.0 - lam) if n < n_max else 1.0)
                expected[t, i] += weight * g
    np.testing.assert_allclose(returns, expected, rtol=1e-5, atol=1e-5)
