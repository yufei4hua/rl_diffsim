"""A BPTT implementation based on Flax."""

import functools
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import fire
import flax
import flax.struct as struct
import jax
import jax.numpy as jp
import numpy as np
import optax
from jax import Array

import wandb
from rl_diffsim.bptt.bptt_agent import Agent
from rl_diffsim.envs.rand_traj_state_env import RandTrajEnv
from rl_diffsim.envs.wrappers import (
    ActionNoise,
    ActionPenalty,
    AngleReward,
    AutoReset,
    FlattenJaxObservation,
    NormalizeActions,
    RecordData,
)
from rl_diffsim.results import EvalResult, TrainResult, episode_returns, iteration_means


# region Arguments
@dataclass(frozen=True)
class Args:
    """Class to store configurations."""

    seed: int = 42
    """seed of the experiment"""
    num_seeds: int = 1
    """the number of seeds (seed, seed + 1, ...) trained in parallel with jax.vmap"""
    exp_name: str = "bptt_rtrv"
    """the name of the experiment"""
    jax_device: str = "cpu"
    """environment device"""
    wandb_project_name: str = "rl-bptt-rtrv"
    """the wandb's project name"""
    wandb_entity: str = "fresssack"
    """the entity (team) of wandb's project"""

    # Algorithm specific arguments
    total_timesteps: int = 500_000
    """total timesteps of the experiments"""
    num_envs: int = 16
    """the number of parallel game environments"""
    num_steps: int = 72
    """the number of steps to run in each environment per policy rollout"""
    anneal_actor_lr: bool = True
    """Toggle learning rate annealing for policy networks"""
    actor_lr: float = 3e-3
    """the learning rate of the actor optimizer"""
    max_grad_norm: float | None = None
    """the maximum global norm of the actor gradient (None disables clipping)"""
    log_grad_var: bool = False
    """log the variance of the per-env actor gradients (one extra backward pass per env)"""
    gamma: float = 1.0
    """the discount factor gamma"""
    num_layers: int = 2
    """the number of layers of actor networks"""
    hidden_size: int = 8
    """the hidden size of actor networks"""

    # to be filled in runtime
    batch_size: int = 0
    """the batch size (computed in runtime)"""
    num_iterations: int = 0
    """the number of iterations (computed in runtime)"""

    # Wrapper settings
    rpy_coef: float = 0.15
    act_coefs: tuple = (0.05,) * 4
    d_act_coefs: tuple = (0.05,) * 4
    """reward coefficients for training"""

    @staticmethod
    def create(**kwargs: Any) -> "Args":
        """Create arguments class."""
        args = Args(**kwargs)
        batch_size = int(args.num_envs * args.num_steps)
        num_iterations = args.total_timesteps // batch_size
        act_coefs = (args.act_coefs[0],) * 4  # make sure all four coefficients are the same
        d_act_coefs = (args.d_act_coefs[0],) * 4
        return replace(
            args,
            batch_size=batch_size,
            num_iterations=num_iterations,
            act_coefs=act_coefs,
            d_act_coefs=d_act_coefs,
        )


# region MakeEnvs
def make_jitted_envs(
    num_envs: int = None,
    jax_device: str = "cpu",
    coefs: dict = {},
    reset_rotor: bool = False,
    reset_random: bool = False,
) -> RandTrajEnv:
    """Make environments for training RL policy."""
    env: RandTrajEnv = RandTrajEnv.create(
        num_waypoints=6,
        num_envs=num_envs,
        freq=50,
        drone_model="cf21B_500",
        physics="first_principles",
        device=jax_device,
        reset_rotor=reset_rotor,
        reset_randomization=None if reset_random else lambda data, mask: data,
    )

    env = NormalizeActions.create(env)
    env = AngleReward.create(env, rpy_coef=coefs.get("rpy_coef", 0.0))
    env = ActionNoise.create(env, seed=42, bias_range=0.1, noise_std=0.0)
    env = ActionPenalty.create(
        env,
        num_actions=1,
        init_last_actions=jp.array([[0.0, 0.0, 0.0, 0.0]]),
        hover_action=jp.array([0.25, 0.25, 0.25, 0.25]),
        act_coefs=coefs.get("act_coefs", (0.0,) * 4),
        d_act_coefs=coefs.get("d_act_coefs", (0.0,) * 4),
    )
    env = FlattenJaxObservation.create(env)
    return env


# region Utils
@flax.struct.dataclass
class RolloutData:
    """Class for storing rollout data."""

    observations: Array
    actions: Array
    rewards: Array
    dones: Array
    values: Array
    sum_rewards: Array
    entropy: Array
    returns: Array
    losses: Array


# region Policy Update
@functools.partial(jax.jit, static_argnames=("args",))
def update_policy(
    envs: struct.PyTreeNode, args: Args, agent: Agent, next_obs: Array, sum_rewards: Array, key: Array
) -> float:
    """BPTT policy updates."""

    def collect_rollout(
        envs: struct.PyTreeNode, actor_params: dict, next_obs: Array, sum_rewards: Array, key: Array
    ) -> tuple[RolloutData, Array, Array, Array, Array]:
        """Collect a rollout of length args.num_steps. Returns data dict and next obs/key."""
        discounts = jp.ones((args.num_envs,))

        # loop over args.num_steps
        def step_once(carry: tuple, _) -> tuple[tuple, tuple]:
            env, key, sum_rewards, discounts, obs = carry
            # 1. get action from policy
            (action, logprob, entropy), key = agent.get_action_sample(actor_params, obs, key)
            value = 0.0  # No critic network

            # 2. step environment & compute stepwise loss
            env, (next_obs, reward, terminations, truncations, info) = env.step(env, action)

            dones = terminations | truncations
            sum_rewards = sum_rewards + reward
            next_sum_rewards = jp.where(dones, 0.0, sum_rewards)
            loss = -discounts * reward
            next_discounts = jp.where(dones, 1.0, discounts * args.gamma)

            return (env, key, next_sum_rewards, next_discounts, next_obs), RolloutData(
                observations=obs,
                actions=action,
                rewards=reward,
                dones=dones,
                values=value,
                sum_rewards=sum_rewards,
                entropy=jp.mean(entropy),
                returns=jp.zeros_like(reward),
                losses=loss,
            )

        (envs, key, sum_rewards, next_discounts, next_obs), rollout_data = jax.lax.scan(
            step_once, (envs, key, sum_rewards, discounts, next_obs), length=args.num_steps
        )

        return envs, rollout_data, next_discounts, next_obs, sum_rewards, key

    def policy_loss_fn(
        envs: struct.PyTreeNode, actor_params: dict, next_obs: Array, sum_rewards: Array, key: Array
    ) -> tuple[Array, tuple[Array, Array, Array, Array]]:
        # shac policy loss
        envs, data, next_discounts, next_obs, sum_rewards, key = collect_rollout(
            envs, actor_params, next_obs, sum_rewards, key
        )
        # compute loss as in SHAC paper Eq(5)
        losses = jp.sum(data.losses)
        return losses / (args.num_envs * args.num_steps), (envs, data, next_obs, sum_rewards, key)

    grad_var = jp.nan
    if args.log_grad_var:
        # Per-env gradients need one backward pass per env, so this diagnostic is opt-in
        def env_losses_fn(actor_params: dict) -> Array:
            data = collect_rollout(envs, actor_params, next_obs, sum_rewards, key)[1]
            return jp.sum(data.losses, axis=0) / args.num_steps

        env_grads = jax.jacrev(env_losses_fn)(agent.actor_states.params)
        grad_var = sum(jp.sum(jp.var(g, axis=0)) for g in jax.tree.leaves(env_grads))

    policy_grad_fn = jax.value_and_grad(policy_loss_fn, argnums=(1,), has_aux=True)
    (p_loss, (envs, data, next_obs, sum_rewards, key)), (g_actor,) = policy_grad_fn(
        envs, agent.actor_states.params, next_obs, sum_rewards, key
    )

    agent = agent.replace(actor_states=agent.actor_states.apply_gradients(grads=g_actor))
    return (envs, agent, key), (p_loss, optax.global_norm(g_actor), grad_var, (data, next_obs, sum_rewards))


# region Train
def train_bptt(
    args: Args, model_path: Path, jax_device: str, wandb_enabled: bool = False
) -> list[TrainResult]:
    """Train.

    JAX/Flax training: collect rollouts using the numpy env API, compute GAE in JAX,
    and update policy/value via Flax TrainState and Optax.
    """
    # setup training
    if wandb_enabled and wandb.run is None:
        wandb.init(project=args.wandb_project_name, entity=args.wandb_entity, config=vars(args))

    setup_start_time = time.time()
    print("Training on device:", jax_device)

    # make envs
    r_coefs = {"rpy_coef": args.rpy_coef, "act_coefs": args.act_coefs, "d_act_coefs": args.d_act_coefs}
    envs = make_jitted_envs(
        num_envs=args.num_envs, jax_device=jax_device, coefs=r_coefs, reset_rotor=True, reset_random=True
    )
    envs = AutoReset.create(envs)

    # setup annealing learning rate
    if args.anneal_actor_lr:
        actor_lr = optax.linear_schedule(
            init_value=args.actor_lr, end_value=0.0, transition_steps=args.num_iterations
        )
    else:
        actor_lr = args.actor_lr

    # setup agent and envs, one of each per seed
    def init_carry(seed: Array) -> tuple:
        key = jax.random.PRNGKey(seed)
        init_key, key = jax.random.split(key)
        agent = Agent.create(
            key=init_key,
            obs_dim=envs.single_observation_space.shape[0],
            act_dim=envs.single_action_space.shape[0],
            hidden_size=args.hidden_size,
            actor_lr=actor_lr,
            max_grad_norm=args.max_grad_norm,
        )
        seed_envs, (next_obs, _) = envs.reset(envs, seed=seed)
        return seed_envs, agent, key, next_obs, jp.zeros((args.num_envs,))

    carry = jax.vmap(init_carry)(args.seed + jp.arange(args.num_seeds))
    print("Make envs and agent took {:.5f} s".format(time.time() - setup_start_time))

    # Define single iteration function for scan
    def train_iteration(carry: tuple, _) -> tuple[tuple, tuple]:
        envs, agent, key, next_obs, sum_rewards = carry

        # 1. rollout and policy update
        (envs, agent, key), (p_loss, grad_norm, grad_var, (data, next_obs, sum_rewards)) = update_policy(
            envs=envs, args=args, agent=agent, next_obs=next_obs, sum_rewards=sum_rewards, key=key
        )

        # Stack only the fields used for logging, full rollouts grow with total_timesteps
        log_data = {"sum_rewards": data.sum_rewards, "dones": data.dones, "entropy": data.entropy}
        # Return carry and metrics for logging
        return (envs, agent, key, next_obs, sum_rewards), (p_loss, grad_norm, grad_var, log_data)

    # Compile the whole training loop ahead of time to exclude compilation from the timing
    def train_fn(carry: tuple) -> tuple:
        return jax.lax.scan(train_iteration, carry, length=args.num_iterations)

    start_compile_time = time.time()
    train_fn = jax.jit(jax.vmap(train_fn)).lower(carry).compile()
    print("JAX compile took {:.5f} s".format(time.time() - start_compile_time))

    # start the game
    train_start_time = time.time()
    (envs, agent, key, next_obs, sum_rewards), outputs = train_fn(carry)

    next_obs.block_until_ready()
    training_time = time.time() - train_start_time
    total_steps = args.num_iterations * args.batch_size
    print(f"Training for {total_steps} steps took {training_time:.2f} seconds.")

    # Post-training logging
    outputs = jax.device_get(outputs)
    results = []
    for seed_idx in range(args.num_seeds):
        p_losses, grad_norms, grad_vars, all_data = jax.tree.map(lambda x: x[seed_idx], outputs)
        env_steps, episode_return = episode_returns(all_data["sum_rewards"], all_data["dones"], args.num_envs)
        losses = {"p_loss": p_losses, "actor_grad_norm": grad_norms}
        if args.log_grad_var:
            losses["actor_grad_var"] = grad_vars
        losses = iteration_means(losses, args.num_iterations)
        results.append(TrainResult(env_steps, episode_return, losses, training_time))

    # Print, log and save the first seed
    p_losses, grad_norms, grad_vars, all_data = jax.tree.map(lambda x: x[0], outputs)
    agent = jax.tree.map(lambda x: x[0], agent)
    print(f"Actor grad norm: mean {np.mean(grad_norms):.3g}, max {np.max(grad_norms):.3g}")
    if args.log_grad_var:
        print(f"Per-env actor grad variance: mean {np.mean(grad_vars):.3g}, max {np.max(grad_vars):.3g}")
    env_steps, episode_return = episode_returns(all_data["sum_rewards"], all_data["dones"], args.num_envs)
    if wandb_enabled:
        # Log aggregated metrics
        for iter_idx in range(args.num_iterations):
            global_step = iter_idx * args.batch_size
            data = jax.tree_util.tree_map(lambda x: x[iter_idx], all_data)

            # Log episode rewards
            for batch_step, (sum_reward, done) in enumerate(zip(data["sum_rewards"], data["dones"])):
                if np.any(done):
                    wandb.log(
                        {"train/reward": np.mean(sum_reward[done])},
                        step=global_step + batch_step * args.num_envs,
                    )

            # Log training metrics
            wandb.log(
                {
                    "losses/p_loss": float(np.mean(p_losses[iter_idx])),
                    "losses/actor_grad_norm": float(grad_norms[iter_idx]),
                    **({"losses/actor_grad_var": float(grad_vars[iter_idx])} if args.log_grad_var else {}),
                    "losses/entropy": float(np.mean(data["entropy"])),
                    "charts/SPS": int(global_step / training_time) if training_time > 0 else 0,
                },
                step=global_step + args.batch_size,
            )

    if model_path is not None:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        params = {"actor": agent.actor_states.params}
        with open(model_path, "wb") as f:
            import pickle

            pickle.dump(params, f)
        print(f"model saved to {model_path}")

    return results


# region Evaluate
def evaluate_bptt(args: Args, n_eval: int, model_path: Path, render: bool, plot: bool = True) -> EvalResult:
    """Evaluate the trained policy (Flax/Agent).

    Loads params from `model_path` (pickle of {'actor':..., 'critic':...}) and runs
    `n_eval` episodes with deterministic actions.
    """
    r_coefs = {"rpy_coef": args.rpy_coef, "act_coefs": args.act_coefs, "d_act_coefs": args.d_act_coefs}
    eval_env = make_jitted_envs(num_envs=n_eval, jax_device=args.jax_device, coefs=r_coefs, reset_rotor=True)
    eval_env = RecordData.create(eval_env)

    agent = Agent.create(
        key=jax.random.PRNGKey(0),
        obs_dim=eval_env.single_observation_space.shape[0],
        act_dim=eval_env.single_action_space.shape[0],
        hidden_size=args.hidden_size,
    )
    with open(model_path, "rb") as f:
        import pickle

        params = pickle.load(f)
    agent = agent.replace(actor_states=agent.actor_states.replace(params=params["actor"]))

    episode_rewards = []
    episode_lengths = []
    ep_seed = args.seed

    # frames = [] # VIDEO RECORDING
    # cam_config = {
    #     "type": mujoco.mjtCamera.mjCAMERA_TRACKING,
    #     "trackbodyid": eval_env.unwrapped.sim.mj_model.body("drone:0").id,
    #     "distance": 12.0,
    #     "azimuth": 90,
    #     "elevation": -20,
    # }

    for episode in range(n_eval):
        eval_env, (obs, info) = eval_env.reset(eval_env, seed=(ep_seed := ep_seed + 1))
        done = False
        episode_reward = 0.0
        steps = 0
        while not done:
            action = agent.get_action_mean(agent.actor_states.params, obs)
            eval_env, (obs, reward, terminated, truncated, info) = eval_env.step(eval_env, action)
            if render:
                eval_env.render(world=episode)
            # frames.append(np.array(rgb_array))  # VIDEO RECORDING
            done = (terminated | truncated)[episode]
            episode_reward += float(np.mean(reward).item())
            steps += 1

        episode_rewards.append(episode_reward)
        episode_lengths.append(steps)

    fig = eval_env.plot_eval(save_path=f"{args.exp_name}_eval_plot.png") if plot else None
    rmse_pos = eval_env.calc_rmse()
    print(f"Eval Mean Reward: {np.mean(episode_rewards):.2f}, RMSE: {rmse_pos * 1000:.3f} mm")

    eval_env.close()

    # # VIDEO RECORDING
    # import imageio.v2 as imageio
    # video_path = f"saves/{args.exp_name}_eval_video.mp4"
    # imageio.mimwrite(video_path, frames, fps=50, quality=8)
    # print(f"Saved evaluation video to {video_path}")

    metrics = {
        "mean_rewards": float(np.mean(episode_rewards)),
        "mean_steps": float(np.mean(episode_lengths)),
        "pos_rmse_mm": float(rmse_pos * 1000),
    }
    return EvalResult(metrics, episode_rewards, fig)


# region Main
def main(
    wandb_enabled: bool = True, train: bool = True, n_eval: int = 1, render: bool = False, plot: bool = True
):
    """Main entry.

    Flags:
      wandb_enabled: log metrics to wandb
      train: run training
      n_eval: number of evaluation episodes to run after training (or standalone)
      render: whether to render the environment during evaluation
    """
    args = Args.create()
    model_path = Path(__file__).parents[2] / f"saves/{args.exp_name}_model.ckpt"
    jax_device = args.jax_device

    if train:  # use "--train False" to skip training
        train_bptt(args, model_path, jax_device, wandb_enabled)

    if n_eval > 0:  # use "--n_eval <N>" to perform N evaluation episodes
        result = evaluate_bptt(args, n_eval, model_path, render, plot)
        if wandb_enabled and train:
            logs = {f"eval/{k}": v for k, v in result.metrics.items()}
            if result.fig is not None:
                logs["eval/eval_plot"] = wandb.Image(result.fig)
            wandb.log(logs)
            wandb.finish()


if __name__ == "__main__":
    fire.Fire(main)
