"""TD3 training script for reach position task with rotor velocity control.

TD3 (Twin Delayed Deep Deterministic Policy Gradient) implementation for
quadrotor position control using direct RPM setpoints.
"""

import functools
import pickle
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

import fire
import flax.struct as struct
import jax
import jax.lax as lax
import jax.numpy as jp
import numpy as np
import optax
from jax import Array

import wandb
from rl_diffsim.envs.figure_8_env import FigureEightEnv
from rl_diffsim.envs.reach_pos_env import ReachPosEnv
from rl_diffsim.envs.wrappers import (
    ActionPenalty,
    AngleReward,
    AutoReset,
    FlattenJaxObservation,
    NormalizeActions,
    NormalizeObs,
    PrivilegedCriticObs,
    QuatToMatrixObs,
    RecordData,
)
from rl_diffsim.results import EvalResult, TrainResult, episode_returns, iteration_means
from rl_diffsim.td3.td3_agent import TD3Agent


# region Arguments
@dataclass(frozen=True)
class Args:
    """Configuration for TD3 training."""

    seed: int = 42
    """seed of the experiment"""
    num_seeds: int = 1
    """the number of seeds (seed, seed + 1, ...) trained in parallel with jax.vmap"""
    jax_device: str = "gpu"
    """environment device"""
    exp_name: str = "td3_rprv"
    """the name of the experiment"""
    wandb_project_name: str = "rl-td3-rprv"
    """the wandb's project name"""
    wandb_entity: str = "fresssack"
    """the entity (team) of wandb's project"""

    # Algorithm specific arguments
    total_timesteps: int = 300_000
    """total timesteps of the experiments"""
    num_envs: int = 48
    """the number of parallel game environments"""
    num_steps: int = 16
    """N: number of steps per env per rollout (macro-iteration)"""
    updates_epochs: int = 96
    """M: number of gradient updates per rollout (controls G/U ratio)"""
    buffer_size: int = 262_144  # 131_072, 262_144, 524_288
    """replay buffer capacity"""
    batch_size: int = 512
    """minibatch size for updates"""
    learning_starts: int = 16_384  # 16_384, 32_768, 65_536, 98_304
    """timesteps before training starts (random exploration)"""
    actor_lr: float = 0.00205602004214704
    """the learning rate of the actor optimizer"""
    critic_lr: float = 0.0027706469470873086
    """the learning rate of the critic optimizer"""
    gamma: float = 0.98
    """the discount factor gamma"""
    tau: float = 0.5
    """target network update rate (Polyak averaging)"""
    policy_delay: int = 8
    """update actor every N critic updates"""
    exploration_noise: float = 0.2460568487712772
    """std of exploration noise during data collection"""
    policy_noise: float = 0.1
    """std of noise added to target policy (smoothing)"""
    noise_clip: float = 0.1
    """clip target policy noise"""

    # Network architecture
    hidden_size: int = 48
    """hidden size of actor and critic networks"""
    num_layers: int = 2
    """number of hidden layers in networks"""

    # to be filled in runtime
    rollout_batchsize: int = 0
    """the batch size (computed in runtime)"""
    num_iterations: int = 0
    """the number of iterations (computed in runtime)"""

    # Envs settings
    pos_min: Array = (-0.24743822110265976, -0.24743822110265976, 1.2525617788973402)
    pos_max: Array = (0.24743822110265976, 0.24743822110265976, 1.7474382211026598)
    goal_pmin: Array = (-0.0, -0.0, 1.5)
    goal_pmax: Array = (0.0, 0.0, 1.5)
    vel_min: float = -0.21660093536733904
    vel_max: float = 0.21660093536733904
    ang_vel_min: Array = (-0.5545283844691475,) * 3
    ang_vel_max: Array = (0.5545283844691475,) * 3
    # Wrapper settings
    num_last_actions: int = 4
    rpy_coef: float = 0.3918075444432536
    yaw_coef: float = 0.9101597510548902
    act_coefs: tuple = (0.05139002411790307,) * 4
    d_act_coefs: tuple = (0.273423708064949,) * 4

    @staticmethod
    def create(**kwargs: Any) -> "Args":
        """Create arguments class with computed values."""
        args = Args(**kwargs)
        assert args.updates_epochs % args.policy_delay == 0, (
            f"updates_epochs ({args.updates_epochs}) must be divisible by policy_delay ({args.policy_delay})"
        )
        rollout_batchsize = int(args.num_steps * args.num_envs)
        num_iterations = (args.total_timesteps - args.learning_starts) // rollout_batchsize
        act_coefs = (args.act_coefs[0],) * 4  # make sure all four coefficients are the same
        d_act_coefs = (args.d_act_coefs[0],) * 4
        return replace(
            args,
            rollout_batchsize=rollout_batchsize,
            num_iterations=num_iterations,
            act_coefs=act_coefs,
            d_act_coefs=d_act_coefs,
        )


# region MakeEnvs
def make_jitted_envs(num_envs: int, jax_device: str, args: Args, reset_rotor: bool = True) -> ReachPosEnv:
    """Create wrapped environments for TD3 training."""
    env: ReachPosEnv = ReachPosEnv.create(
        num_envs=num_envs,
        freq=100,
        sim_freq=500,
        drone_model="cf2x_L250",
        physics="first_principles",
        control="rotor_vel",
        device=jax_device,
        reset_rotor=reset_rotor,
        max_episode_time=7.0,
        pos_min=jp.array(args.pos_min),
        pos_max=jp.array(args.pos_max),
        goal_pmin=jp.array(args.goal_pmin),
        reward_dist_coef=6.0,
        goal_pmax=jp.array(args.goal_pmax),
        ang_vel_min=jp.array(args.ang_vel_min),
        ang_vel_max=jp.array(args.ang_vel_max),
        vel_min=args.vel_min,
        vel_max=args.vel_max,
    )

    env = NormalizeActions.create(env, neutral=jp.array([18967.0] * 4))
    env = AngleReward.create(env, rpy_coef=args.rpy_coef)
    # env = AngleRewardV2.create(env, tilt_weight=args.rpy_coef, yaw_weight=args.yaw_coef)
    env = ActionPenalty.create(
        env,
        num_actions=args.num_last_actions,
        init_last_actions=jp.array([[0.0, 0.0, 0.0, 0.0]]),
        hover_action=jp.array([0.0, 0.0, 0.0, 0.0]),
        act_coefs=args.act_coefs,
        d_act_coefs=args.d_act_coefs,
    )
    env = QuatToMatrixObs.create(env)
    env = PrivilegedCriticObs.create(env)
    env = FlattenJaxObservation.create(env)
    obs_dim = env.single_observation_space.shape[0]
    env = NormalizeObs.create(
        env,
        mean=jp.array([0.0] * (obs_dim - 4) + [18967.0] * 4),
        scale=jp.array([1.0] * (obs_dim - 4) + [3000.0] * 4),
    )

    return env


# region Utils
@struct.dataclass
class RolloutData:
    """Class for storing rollout data."""

    observations: Array
    actions: Array
    rewards: Array
    next_observations: Array
    dones: Array
    terminations: Array
    sum_rewards: Array


class ReplayBuffer(struct.PyTreeNode):
    """Preallocated circular replay buffer."""

    observations: Array = struct.field(pytree_node=True)
    actions: Array = struct.field(pytree_node=True)
    rewards: Array = struct.field(pytree_node=True)
    next_observations: Array = struct.field(pytree_node=True)
    terminations: Array = struct.field(pytree_node=True)
    ptr: Array = struct.field(pytree_node=True)
    size: Array = struct.field(pytree_node=True)
    capacity: int = struct.field(pytree_node=False)

    add: Callable = struct.field(pytree_node=False)
    sample: Callable = struct.field(pytree_node=False)
    reset: Callable = struct.field(pytree_node=False)

    @classmethod
    def create(cls, capacity: int, obs_dim: int, act_dim: int) -> "ReplayBuffer":
        """Create an empty preallocated replay buffer."""

        def _add(buffer: "ReplayBuffer", data: RolloutData) -> "ReplayBuffer":
            """Add batched RolloutData (n_steps, n_envs, ...) to buffer."""
            flat = jax.tree_util.tree_map(lambda x: x.reshape((-1,) + x.shape[2:]), data)
            batch_size = flat.observations.shape[0]
            indices = (buffer.ptr + jp.arange(batch_size)) % capacity
            return buffer.replace(
                observations=buffer.observations.at[indices].set(flat.observations),
                actions=buffer.actions.at[indices].set(flat.actions),
                rewards=buffer.rewards.at[indices].set(flat.rewards),
                next_observations=buffer.next_observations.at[indices].set(flat.next_observations),
                terminations=buffer.terminations.at[indices].set(flat.terminations),
                ptr=(buffer.ptr + batch_size) % capacity,
                size=jp.minimum(buffer.size + batch_size, capacity),
            )

        def _sample(buffer: "ReplayBuffer", batch_size: int, key: Array) -> RolloutData:
            """Sample a random batch of transitions."""
            indices = jax.random.randint(key, (batch_size,), 0, jp.minimum(buffer.size, capacity))
            return RolloutData(
                observations=buffer.observations[indices],
                actions=buffer.actions[indices],
                rewards=buffer.rewards[indices],
                next_observations=buffer.next_observations[indices],
                terminations=buffer.terminations[indices],
                dones=jp.zeros((batch_size,), dtype=jp.bool_),  # Placeholder, not used in training
                sum_rewards=jp.zeros((batch_size,)),  # Placeholder, not used in training
            )

        def _reset(buffer: "ReplayBuffer") -> "ReplayBuffer":
            """Reset buffer by setting ptr and size to 0."""
            return buffer.replace(ptr=jp.array(0, dtype=jp.int32), size=jp.array(0, dtype=jp.int32))

        return cls(
            observations=jp.zeros((capacity, obs_dim), dtype=jp.float32),
            actions=jp.zeros((capacity, act_dim), dtype=jp.float32),
            rewards=jp.zeros((capacity,), dtype=jp.float32),
            next_observations=jp.zeros((capacity, obs_dim), dtype=jp.float32),
            terminations=jp.zeros((capacity,), dtype=jp.bool_),
            ptr=jp.array(0, dtype=jp.int32),
            size=jp.array(0, dtype=jp.int32),
            capacity=capacity,
            add=jax.jit(_add),
            sample=jax.jit(_sample, static_argnames=("batch_size",)),
            reset=jax.jit(_reset),
        )


# region Rollout
@functools.partial(jax.jit, static_argnames=("args", "random_action"))
def collect_rollout(
    envs: struct.PyTreeNode,
    args: Args,
    agent: TD3Agent,
    obs: Array,
    sum_rewards: Array,
    key: Array,
    buffer: ReplayBuffer,
    random_action: bool,
) -> tuple[struct.PyTreeNode, ReplayBuffer, Array, Array, Array, RolloutData]:
    """Collect rollout data and add to buffer.

    Returns:
        (envs, buffer, next_obs, sum_rewards, key, rollout_data)
        rollout_data: RolloutData with sum_rewards for logging completed episodes
    """
    n_steps = args.num_steps if not random_action else args.learning_starts // args.num_envs

    def step_once(
        carry: tuple[struct.PyTreeNode, Array, Array, Array], _: Any
    ) -> tuple[tuple[struct.PyTreeNode, Array, Array, Array], RolloutData]:
        env, key, sum_rewards, obs = carry

        # Action selection
        if random_action:
            action, key = agent.get_random_action(args.num_envs, key)
            # action, key = agent.get_action_sample(
            #     agent.actor_states.params, obs, key, std=args.exploration_noise
            # ) # only sample policy distribution
        else:
            action, key = agent.get_action_sample(
                agent.actor_states.params, obs, key, std=args.exploration_noise
            )

        # Step environment
        env, (next_obs, reward, terminated, truncated, info) = env.step(env, action)
        done = terminated | truncated

        # Track episode rewards (accumulate, then reset for done envs)
        sum_rewards = sum_rewards + reward
        next_sum_rewards = jp.where(done, 0.0, sum_rewards)

        data = RolloutData(
            observations=obs,
            actions=action,
            rewards=reward,
            next_observations=info["final_obs"],
            dones=done,
            terminations=terminated,
            sum_rewards=sum_rewards,  # Store before reset for logging
        )

        return (env, key, next_sum_rewards, next_obs), data

    (envs, key, sum_rewards, obs), rollout_data = lax.scan(
        step_once, (envs, key, sum_rewards, obs), length=n_steps
    )

    # Add to buffer
    buffer = buffer.add(buffer, rollout_data)

    return envs, buffer, obs, sum_rewards, key, rollout_data


# region update_policy
@functools.partial(jax.jit, static_argnames=("args",))
def update_policy(
    args: Args, agent: TD3Agent, buffer: ReplayBuffer, key: Array
) -> tuple[TD3Agent, Array, Array, Array]:
    """Perform M TD3 policy updates with delayed actor updates."""
    # Pre-sample all batches
    sample_keys = jax.random.split(key, args.updates_epochs + 1)
    key = sample_keys[0]
    sample_keys = sample_keys[1:]

    def sample_batch(key: Array) -> RolloutData:
        return buffer.sample(buffer, args.batch_size, key)

    batches = jax.vmap(sample_batch)(sample_keys)

    # Update Batch Epochs (update_critic * policy_delay + update_actor * 1)
    def update_batch_epochs(
        carry: tuple[TD3Agent, Array], batch_offset: int
    ) -> tuple[tuple[TD3Agent, Array], tuple[Array, Array]]:
        agent, key = carry

        # Critic Update (*policy_delay)
        def update_critic(
            carry: tuple[TD3Agent, Array], local_idx: int
        ) -> tuple[tuple[TD3Agent, Array], Array]:
            agent, key = carry
            idx = batch_offset * args.policy_delay + local_idx

            obs = batches.observations[idx]
            actions = batches.actions[idx]
            rewards = batches.rewards[idx]
            next_obs = batches.next_observations[idx]
            terminations = batches.terminations[idx]

            # Target policy smoothing
            target_actions, key = agent.get_action_sample(
                agent.target_actor_params, next_obs, key, std=args.policy_noise, noise_clip=args.noise_clip
            )

            # Compute target Q
            target_q1 = agent.get_q(agent.target_critic1_params, next_obs, target_actions)
            target_q2 = agent.get_q(agent.target_critic2_params, next_obs, target_actions)
            target_q = rewards + args.gamma * (1.0 - terminations.astype(jp.float32)) * jp.minimum(
                target_q1, target_q2
            )

            # Twin critic loss
            def critic_loss_fn(c1_params: dict[str, Any], c2_params: dict[str, Any]) -> Array:
                q1 = agent.get_q(c1_params, obs, actions)
                q2 = agent.get_q(c2_params, obs, actions)
                return jp.mean((q1 - target_q) ** 2) + jp.mean((q2 - target_q) ** 2)

            (critic_loss, (c1_grads, c2_grads)) = jax.value_and_grad(critic_loss_fn, argnums=(0, 1))(
                agent.critic1_state.params, agent.critic2_state.params
            )

            critic1_state = agent.critic1_state.apply_gradients(grads=c1_grads)
            critic2_state = agent.critic2_state.apply_gradients(grads=c2_grads)
            agent = agent.replace(critic1_state=critic1_state, critic2_state=critic2_state)

            return (agent, key), critic_loss

        (agent, key), critic_losses = lax.scan(
            update_critic, (agent, key), jp.arange(args.policy_delay), unroll=args.policy_delay
        )  # unroll update_critic() loop

        # Actor Update (*1)
        def update_actor(agent: TD3Agent, obs: Array) -> tuple[TD3Agent, Array]:
            def actor_loss_fn(params: dict[str, Any]) -> Array:
                a = agent.get_action_mean(params, obs)
                return -jp.mean(agent.get_q(agent.critic1_state.params, obs, a))

            actor_loss, a_grads = jax.value_and_grad(actor_loss_fn)(agent.actor_states.params)
            actor_states = agent.actor_states.apply_gradients(grads=a_grads)

            # Soft update targets
            agent = agent.replace(
                actor_states=actor_states,
                target_actor_params=optax.incremental_update(
                    actor_states.params, agent.target_actor_params, args.tau
                ),
                target_critic1_params=optax.incremental_update(
                    agent.critic1_state.params, agent.target_critic1_params, args.tau
                ),
                target_critic2_params=optax.incremental_update(
                    agent.critic2_state.params, agent.target_critic2_params, args.tau
                ),
            )
            return agent, actor_loss

        last_idx = batch_offset * args.policy_delay + args.policy_delay - 1
        obs = batches.observations[last_idx]
        agent, actor_loss = update_actor(agent, obs)

        return (agent, key), (jp.mean(critic_losses), actor_loss)

    num_actor_updates = args.updates_epochs // args.policy_delay
    (agent, key), (critic_losses, actor_losses) = lax.scan(
        update_batch_epochs, (agent, key), jp.arange(num_actor_updates)
    )

    mean_critic_loss = jp.mean(critic_losses)
    mean_actor_loss = jp.mean(actor_losses)

    return agent, mean_critic_loss, mean_actor_loss, key


# region train_td3
def train_td3(
    args: Args, model_path: Path, jax_device: str, wandb_enabled: bool = False
) -> list[TrainResult]:
    """Train TD3 agent."""
    if wandb_enabled and wandb.run is None:
        wandb.init(project=args.wandb_project_name, entity=args.wandb_entity, config=vars(args))

    setup_start = time.time()
    print(f"Training on device: {jax_device}")

    # Create environments
    envs = make_jitted_envs(args.num_envs, jax_device, args)
    envs = AutoReset.create(envs)

    # Create buffer
    buffer = ReplayBuffer.create(
        capacity=args.buffer_size,
        obs_dim=envs.single_observation_space.shape[0],
        act_dim=envs.single_action_space.shape[0],
    )
    buffer = jax.device_put(buffer)

    # Create agent, envs and buffer, one of each per seed
    def init_carry(seed: Array) -> tuple:
        key = jax.random.PRNGKey(seed)
        key, init_key = jax.random.split(key)
        agent = TD3Agent.create(
            key=init_key,
            obs_dim=envs.single_observation_space.shape[0],
            act_dim=envs.single_action_space.shape[0],
            actor_obs_dim=envs.single_observation_space.shape[0] - 4,  # last 4 obs are privileged critic obs
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            actor_lr=args.actor_lr,
            critic_lr=args.critic_lr,
        )
        seed_envs, (obs, _) = envs.reset(envs, seed=seed)
        return seed_envs, agent, obs, jp.zeros((args.num_envs,), dtype=jp.float32), key, buffer

    carry = jax.vmap(init_carry)(args.seed + jp.arange(args.num_seeds))
    print(f"Setup took {time.time() - setup_start:.2f}s")

    print(f"Pre-exploration: {args.learning_starts} timesteps")
    print(f"Training: {args.num_iterations} iterations (N={args.num_steps}, M={args.updates_epochs})")

    @jax.jit
    def train_iteration(carry: tuple, _) -> tuple[tuple, tuple]:
        envs, agent, buffer, obs, sum_rewards, key = carry
        # 1. Collect rollout
        envs, buffer, obs, sum_rewards, key, rollout_data = collect_rollout(
            envs, args, agent, obs, sum_rewards, key, buffer, random_action=False
        )

        # 2. Update policy
        agent, critic_loss, actor_loss, key = update_policy(args, agent, buffer, key)

        return (envs, agent, buffer, obs, sum_rewards, key), (rollout_data, critic_loss, actor_loss)

    def train_fn(
        envs: struct.PyTreeNode,
        agent: TD3Agent,
        obs: Array,
        sum_rewards: Array,
        key: Array,
        buffer: ReplayBuffer,
    ) -> tuple[TD3Agent, tuple[RolloutData, RolloutData, Array, Array]]:
        envs, buffer, obs, sum_rewards, key, pre_rollout_data = collect_rollout(
            envs, args, agent, obs, sum_rewards, key, buffer, random_action=True
        )
        # Run training loop using scan
        (
            (envs, agent, buffer, obs, sum_rewards, key),
            (all_rollout_data, all_critic_loss, all_actor_loss),
        ) = lax.scan(
            train_iteration, (envs, agent, buffer, obs, sum_rewards, key), length=args.num_iterations
        )
        return agent, (pre_rollout_data, all_rollout_data, all_critic_loss, all_actor_loss)

    # Compile the whole training ahead of time to exclude compilation from the timing
    print("JIT compiling... ", end="", flush=True)
    compile_start = time.time()
    train_fn = jax.jit(jax.vmap(train_fn)).lower(*carry).compile()
    print(f"done ({time.time() - compile_start:.2f}s)")

    # Training
    train_start = time.time()
    print("Start training TD3...")
    agent, outputs = train_fn(*carry)
    jax.block_until_ready(agent)
    training_time = time.time() - train_start
    sps = args.total_timesteps / training_time
    print(f"Training {args.total_timesteps} steps took {training_time:.2f}s ({sps:.0f} SPS)")

    # === Post-training logging ===
    outputs = jax.device_get(outputs)
    results = []
    for seed_idx in range(args.num_seeds):
        pre_rollout_data, all_rollout_data, all_critic_loss, all_actor_loss = jax.tree.map(
            lambda x: x[seed_idx], outputs
        )
        sum_rewards = np.concatenate(
            [pre_rollout_data.sum_rewards, all_rollout_data.sum_rewards.reshape(-1, args.num_envs)]
        )
        dones = np.concatenate([pre_rollout_data.dones, all_rollout_data.dones.reshape(-1, args.num_envs)])
        env_steps, episode_return = episode_returns(sum_rewards, dones, args.num_envs)
        losses = iteration_means(
            {"critic_loss": all_critic_loss, "actor_loss": all_actor_loss}, args.num_iterations
        )
        results.append(TrainResult(env_steps, episode_return, losses, training_time))

    # Print, log and save the first seed
    env_steps, episode_return = results[0].env_steps, results[0].episode_return
    _, _, all_critic_loss, all_actor_loss = jax.tree.map(lambda x: x[0], outputs)
    agent = jax.tree.map(lambda x: x[0], agent)

    pre_exploration = env_steps <= args.learning_starts
    if np.any(pre_exploration):
        pre_reward = np.mean(episode_return[pre_exploration])
        print(f"Pre-exploration: {np.sum(pre_exploration)} episodes, mean reward: {pre_reward:.2f}")
        if wandb_enabled:
            wandb.log({"train/episode_reward": pre_reward}, step=args.learning_starts)

    if wandb_enabled:
        # Log training iterations
        for iter_idx in range(args.num_iterations):
            global_step = args.learning_starts + (iter_idx + 1) * args.rollout_batchsize

            # Log episode rewards
            in_iteration = (env_steps > global_step - args.rollout_batchsize) & (env_steps <= global_step)
            for mean_reward in episode_return[in_iteration]:
                wandb.log({"train/episode_reward": float(mean_reward)}, step=global_step)

            # Log losses every 10 iterations
            if iter_idx % 10 == 0:
                wandb.log(
                    {
                        "losses/critic_loss": float(all_critic_loss[iter_idx]),
                        "losses/actor_loss": float(all_actor_loss[iter_idx]),
                    },
                    step=global_step,
                )

    if wandb_enabled:
        wandb.log({"charts/SPS": sps}, step=args.total_timesteps)

    # Save model
    if model_path is not None:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        params = {
            "actor": agent.actor_states.params,
            "critic1": agent.critic1_state.params,
            "critic2": agent.critic2_state.params,
        }
        with open(model_path, "wb") as f:
            pickle.dump(params, f)
        print(f"Model saved to {model_path}")

    return results


# region Evaluate
def evaluate_td3(args: Args, n_eval: int, model_path: Path, render: bool, plot: bool = True) -> EvalResult:
    """Evaluate trained TD3 policy."""
    eval_env = make_jitted_envs(num_envs=1, jax_device=args.jax_device, args=args)
    eval_env = RecordData.create(eval_env)

    agent = TD3Agent.create(
        key=jax.random.PRNGKey(0),
        obs_dim=eval_env.single_observation_space.shape[0],
        act_dim=eval_env.single_action_space.shape[0],
        actor_obs_dim=eval_env.single_observation_space.shape[0] - 4,
        # last 4 obs are privileged critic obs
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
    )

    with open(model_path, "rb") as f:
        params = pickle.load(f)
    agent = agent.replace(actor_states=agent.actor_states.replace(params=params["actor"]))

    episode_rewards = []
    episode_lengths = []
    ep_seed = args.seed

    for ep in range(n_eval):
        eval_env, (obs, _) = eval_env.reset(eval_env, seed=(ep_seed := ep_seed + 1))
        done = False
        episode_reward = 0.0
        steps = 0

        while not done:
            action = agent.get_action_mean(agent.actor_states.params, obs)
            eval_env, (obs, reward, terminated, truncated, _) = eval_env.step(eval_env, action)

            if render:
                fps = 50
                if ((steps * fps) % eval_env.unwrapped.freq) < fps:
                    eval_env.render()

            done = bool(terminated | truncated)
            episode_reward += float(np.asarray(reward).item())
            steps += 1

        episode_rewards.append(episode_reward)
        episode_lengths.append(steps)
        print(f"Episode {ep + 1}/{n_eval}: reward={episode_reward:.2f}, length={steps}")

    fig = eval_env.plot_eval(save_path=f"{args.exp_name}_eval_plot.png") if plot else None
    rmse_pos = eval_env.calc_rmse()

    print(f"Eval Mean Reward: {np.mean(episode_rewards):.2f}, RMSE: {rmse_pos * 1000:.3f} mm")
    eval_env.close()

    metrics = {
        "mean_rewards": float(np.mean(episode_rewards)),
        "mean_steps": float(np.mean(episode_lengths)),
        "pos_rmse_mm": float(rmse_pos * 1000),
    }
    return EvalResult(metrics, episode_rewards, fig)


def make_eval_envs(num_envs: int, jax_device: str, args: Args, reset_rotor: bool = True) -> FigureEightEnv:
    """Create wrapped Figure-8 envs for tracking evaluation.

    This keeps action/observation wrapper behavior aligned with reach-position training,
    while omitting critic-only privileged observations and observation normalization.
    """
    env: FigureEightEnv = FigureEightEnv.create(
        num_envs=num_envs,
        freq=100,
        sim_freq=500,
        drone_model="cf2x_L250",
        physics="first_principles",
        control="rotor_vel",
        device=jax_device,
        reset_rotor=reset_rotor,
        max_episode_time=10.0,
        trajectory_time=10.0,
        n_samples=0,
        samples_dt=0.1,
        reset_randomization=lambda data, mask: data,
        reset_velocity=True,
        multi_start=False,
    )

    env = NormalizeActions.create(env, neutral=jp.array([18967.0] * 4))
    env = QuatToMatrixObs.create(env)
    env = ActionPenalty.create(
        env,
        num_actions=args.num_last_actions,
        init_last_actions=jp.array([[0.0, 0.0, 0.0, 0.0]]),
        hover_action=jp.array([0.0, 0.0, 0.0, 0.0]),
        act_coefs=args.act_coefs,
        d_act_coefs=args.d_act_coefs,
    )
    env = FlattenJaxObservation.create(env)

    return env


def _build_figure8_reference(
    trajectory_time: float, max_episode_time: float, freq: int
) -> tuple[np.ndarray, np.ndarray]:
    """Build a figure-8 reference and reference velocity."""
    n_steps = int(np.ceil(max_episode_time * freq))
    n_loops = max_episode_time / trajectory_time
    t = np.linspace(0.0, 2.0 * np.pi * n_loops, n_steps)
    radius = 1.0

    x = radius * np.sin(t)
    y = np.zeros_like(t)
    z = radius / 2.0 * np.sin(2.0 * t) + 1.25
    trajectory = np.array([x, y, z]).T

    d_x = radius * np.cos(t) * (2.0 * np.pi / trajectory_time)
    d_y = np.zeros_like(t)
    d_z = radius * np.cos(2.0 * t) * (2.0 * np.pi / trajectory_time)
    trajectory_vel = np.array([d_x, d_y, d_z]).T

    return trajectory, trajectory_vel


def evaluate_td3_tracking(
    args: Args, n_eval: int, model_path: Path, render: bool, plot: bool = True
) -> EvalResult:
    """Evaluate TD3 actor on Figure-8 tracking with goal-relative position/velocity observations."""
    eval_env = make_eval_envs(num_envs=1, jax_device=args.jax_device, args=args)
    eval_env = RecordData.create(eval_env)

    with open(model_path, "rb") as f:
        params = pickle.load(f)

    # Infer dimensions from checkpoint so eval is robust to architecture sweeps.
    actor_input_dim = params["actor"]["params"]["Dense_0"]["kernel"].shape[0]
    act_dim = params["actor"]["params"][f"Dense_{args.num_layers}"]["kernel"].shape[1]

    agent = TD3Agent.create(
        key=jax.random.PRNGKey(0),
        obs_dim=eval_env.single_observation_space.shape[0],
        act_dim=act_dim,
        actor_obs_dim=actor_input_dim,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
    )
    agent = agent.replace(actor_states=agent.actor_states.replace(params=params["actor"]))

    trajectory, trajectory_vel = _build_figure8_reference(
        trajectory_time=10.0, max_episode_time=10.0, freq=eval_env.unwrapped.freq
    )

    # Flattened observation indices for [ang_vel, last_actions, pos, quat, vel].
    num_last_actions = args.num_last_actions
    last_actions_dim = num_last_actions * eval_env.single_action_space.shape[0]
    pos_slice = slice(3 + last_actions_dim, 6 + last_actions_dim)
    vel_slice = slice(10 + 5 + last_actions_dim, 13 + 5 + last_actions_dim)
    # vel_slice = slice(10 + last_actions_dim, 13 + last_actions_dim)

    episode_rewards = []
    episode_lengths = []
    ep_seed = args.seed

    for ep in range(n_eval):
        eval_env, (obs, _) = eval_env.reset(eval_env, seed=(ep_seed := ep_seed + 1))
        done = False
        episode_reward = 0.0
        steps = 0

        while not done:
            traj_idx = min(steps, trajectory.shape[0] - 1)
            goal_pos = jp.asarray(trajectory[traj_idx], dtype=obs.dtype)
            goal_vel = jp.asarray(trajectory_vel[traj_idx], dtype=obs.dtype)
            # Convert absolute state features to goal-relative tracking features.
            obs_tracking = obs.at[:, pos_slice].set(obs[:, pos_slice] - goal_pos[None, :])
            obs_tracking = obs_tracking.at[:, vel_slice].set(obs[:, vel_slice] - goal_vel[None, :])
            action = agent.get_action_mean(agent.actor_states.params, obs_tracking)
            eval_env, (obs, reward, terminated, truncated, _) = eval_env.step(eval_env, action)

            if render:
                fps = 50
                if ((steps * fps) % eval_env.unwrapped.freq) < fps:
                    eval_env.render()

            done = bool(terminated | truncated)
            episode_reward += float(np.asarray(reward).item())
            steps += 1

        episode_rewards.append(episode_reward)
        episode_lengths.append(steps)
        print(f"Tracking episode {ep + 1}/{n_eval}: reward={episode_reward:.2f}, length={steps}")

    fig = eval_env.plot_eval(save_path=f"{args.exp_name}_tracking_eval_plot.png") if plot else None
    rmse_pos = eval_env.calc_rmse()

    print(f"Tracking Eval Mean Reward: {np.mean(episode_rewards):.2f}, RMSE: {rmse_pos * 1000:.3f} mm")
    eval_env.close()

    metrics = {
        "mean_rewards": float(np.mean(episode_rewards)),
        "mean_steps": float(np.mean(episode_lengths)),
        "pos_rmse_mm": float(rmse_pos * 1000),
    }
    return EvalResult(metrics, episode_rewards, fig)


# region Main
def main(
    wandb_enabled: bool = True,
    train: bool = True,
    n_eval: int = 1,
    render: bool = False,
    plot: bool = True,
    tracking_eval: bool = True,
):
    """Main entry point."""
    args = Args.create()
    model_path = Path(__file__).parents[2] / f"saves/{args.exp_name}_model.ckpt"
    jax_device = args.jax_device

    if train:
        train_td3(args, model_path, jax_device, wandb_enabled)

    if n_eval > 0:
        if tracking_eval:
            evaluate_td3_tracking(args, n_eval, model_path, render, plot)
        result = evaluate_td3(args, n_eval, model_path, render, plot)
        if wandb_enabled and train:
            logs = {f"eval/{k}": v for k, v in result.metrics.items()}
            if result.fig is not None:
                logs["eval/eval_plot"] = wandb.Image(result.fig)
            wandb.log(logs)
            wandb.finish()


if __name__ == "__main__":
    fire.Fire(main)
