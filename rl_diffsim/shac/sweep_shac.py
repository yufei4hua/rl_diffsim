"""Sweep it!"""

from pathlib import Path

import numpy as np
import wandb

from rl_diffsim.shac.train_shac_race import Args, evaluate_shac, train_shac
from rl_diffsim.sweep_utils import unflatten_tuples


# 1: Define objective/training function
def train():
    """Train."""
    with wandb.init(project="rl_diffsim-BPTT-sweep") as run:
        cfg = unflatten_tuples(dict(run.config), Args, tie={"act_coefs": (0, 1), "d_act_coefs": (0, 1)})
        args = Args.create(**cfg)
        model_path = Path(__file__).parents[2] / "saves/bptt_model_flax_sweep.ckpt"
        jax_device = args.jax_device
        train_result = train_shac(
            args=args, model_path=model_path, jax_device=jax_device, wandb_enabled=True
        )[0]
        # average over rewards curve: aiming at faster convergence
        mean_rewards = train_result.episode_return.mean()
        # score based on final performance
        eval_result = evaluate_shac(args=args, n_eval=20, model_path=model_path, render=False, plot=False)
        success_count = eval_result.metrics["success_count"]
        avg_lap_time = eval_result.metrics["avg_lap_time_s"]
        episode_rewards = eval_result.episode_rewards
        score = success_count - avg_lap_time * 5.0
        run.log({"score": score})
        run.log({"mean_rewards": mean_rewards})
        run.log({"final_reward": np.mean(episode_rewards)})
        run.log({"success_count": success_count})
        run.log({"avg_lap_time": avg_lap_time})


# 2: Define the search space
sweep_configuration = {
    "method": "random",  # "random", "bayes", "grid"
    "metric": {"goal": "maximize", "name": "score"},
    "parameters": {
        # "num_envs": {"values": [16, 32, 64]},
        # "num_steps": {"values": [48, 64]},
        # "num_minibatches": {"values": [4, 8, 16]},
        # "actor_lr": {"distribution": "log_uniform_values", "min": 2e-2, "max": 1e-1},
        # "critic_lr": {"distribution": "log_uniform_values", "min": 1e-3, "max": 1e-2},
        # "gamma": {"min": 0.95, "max": 0.999},
        # "gae_lambda": {"min": 0.9, "max": 0.99},
        # "update_epochs": {"values": [10, 12, 15]},
        # "hidden_size": {"values": [8, 16]},
        # "hidden_size": {"distribution": "int_uniform", "min": 16, "max": 64},
        # wrapper settings (race-specific)
        "min_vel": {"distribution": "uniform", "min": 0.5, "max": 1.0},
        "max_vel": {"distribution": "uniform", "min": 2.0, "max": 3.6},
        # "cont_gate_safe_dist": {"distribution": "uniform", "min": 0.08, "max": 0.15},
        # "cont_obst_safe_dist": {"distribution": "uniform", "min": 0.15, "max": 0.25},
        # "gate_size": {"distribution": "uniform", "min": 0.2, "max": 0.5},
        "gate_pos_coef": {"distribution": "uniform", "min": 0.2, "max": 2.0},
        "gate_vel_coef_0": {"distribution": "uniform", "min": 1.5, "max": 4.0},
        "gate_vel_coef_1": {"distribution": "uniform", "min": 0.0, "max": 1.5},
        "gate_pass_coef": {"distribution": "uniform", "min": 0.0, "max": 70.0},
        "gate_pass_pos_coef": {"distribution": "uniform", "min": 0.0, "max": 50.0},
        "gate_pass_vel_coef": {"distribution": "uniform", "min": 0.0, "max": 50.0},
        # "contact_coef_0": {"distribution": "uniform", "min": 0.0, "max": 30.0},
        "contact_coef_1": {"distribution": "uniform", "min": 20.0, "max": 100.0},
        # "act_coefs_0": {"distribution": "uniform", "min": 0.05, "max": 0.25},
        # # # "act_coefs_1": {"distribution": "uniform", "min": 0.05, "max": 0.25},
        # # # "act_coefs_2": {"distribution": "uniform", "min": 0.0, "max": 0.1},
        # # "act_coefs_3": {"distribution": "uniform", "min": 0.05, "max": 0.2},
        # # "d_act_coefs_0": {"distribution": "uniform", "min": 0.5, "max": 1.5},
        # # # "d_act_coefs_1": {"distribution": "uniform", "min": 0.5, "max": 1.5},
        # # # "d_act_coefs_2": {"distribution": "uniform", "min": 0.0, "max": 0.2},
        # # "d_act_coefs_3": {"distribution": "uniform", "min": 0.2, "max": 0.8},
    },
}

if __name__ == "__main__":
    # 3: Start the sweep
    sweep_id = wandb.sweep(
        sweep=sweep_configuration, project=f"{Args().wandb_project_name}-sweep", entity="lsy-tum"
    )

    wandb.agent(sweep_id, function=train, count=100)
