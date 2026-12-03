"""Sweep it!"""

from pathlib import Path

import numpy as np

import wandb
from rl_diffsim.ppo.train_ppo_race import Args, evaluate_ppo, train_ppo


# 1: Define objective/training function
def train():
    """Train."""
    with wandb.init(project="rl_diffsim-PPO-sweep") as run:
        cfg = dict(run.config)
        # Rebuild coefficient tuples from flattened sweep parameters if present
        # act_coefs = tuple(
        #     cfg.pop(f"act_coefs_{i}") if f"act_coefs_{i}" in cfg else Args.act_coefs[i]
        #     for i in range(len(Args.act_coefs))
        # )
        # d_act_coefs = tuple(
        #     cfg.pop(f"d_act_coefs_{i}") if f"d_act_coefs_{i}" in cfg else Args.d_act_coefs[i]
        #     for i in range(len(Args.d_act_coefs))
        # )
        # gate_size = tuple(
        #     cfg.pop(f"gate_size_{i}") if f"gate_size_{i}" in cfg else Args.gate_size[i]
        #     for i in range(len(Args.gate_size))
        # )
        # gate_vel_coef = tuple(
        #     cfg.pop(f"gate_vel_coef_{i}") if f"gate_vel_coef_{i}" in cfg else Args.gate_vel_coef[i]
        #     for i in range(len(Args.gate_vel_coef))
        # )
        # contact_coef = tuple(
        #     cfg.pop(f"contact_coef_{i}") if f"contact_coef_{i}" in cfg else Args.contact_coef[i]
        #     for i in range(len(Args.contact_coef))
        # )
        # cfg["act_coefs"] = act_coefs
        # cfg["d_act_coefs"] = d_act_coefs
        # cfg["gate_size"] = gate_size
        # cfg["gate_vel_coef"] = gate_vel_coef
        # cfg["contact_coef"] = contact_coef
        args = Args.create(**cfg)
        model_path = Path(__file__).parents[2] / "saves/ppo_model_flax_sweep.ckpt"
        jax_device = args.jax_device
        train_result = train_ppo(args=args, model_path=model_path, jax_device=jax_device, wandb_enabled=True)[
            0
        ]
        # average over rewards curve: aiming at faster convergence
        mean_rewards = train_result.episode_return.mean()
        # score based on final performance
        eval_result = evaluate_ppo(args=args, n_eval=1, model_path=model_path, render=False, plot=False)
        success_count = eval_result.metrics["success_count"]
        avg_lap_time = eval_result.metrics["avg_lap_time_s"]
        episode_rewards = eval_result.episode_rewards
        score = -avg_lap_time
        run.log({"score": score})
        run.log({"mean_rewards": mean_rewards})
        run.log({"final_reward": np.mean(episode_rewards)})
        run.log({"success_count": success_count})
        run.log({"avg_lap_time": avg_lap_time})


# 2: Define the search space
sweep_configuration = {
    "method": "bayes",  # "random", "bayes", "grid"
    "metric": {"goal": "maximize", "name": "score"},
    "parameters": {
        # "seed": {"values": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]},
        # "num_envs": {"values": [1024, 2048]},
        # "num_steps": {"values": [48, 64, 96, 128]},
        # # "num_minibatches": {"values": [4, 8, 16]},
        # # "actor_lr": {"distribution": "log_uniform_values", "min": 5e-4, "max": 2e-3},
        # # "critic_lr": {"distribution": "log_uniform_values", "min": 1e-4, "max": 5e-3},
        "gamma": {"min": 0.93, "max": 0.98},
        "gae_lambda": {"min": 0.93, "max": 0.98},
        # # "update_epochs": {"values": [7, 10, 15]},
        # # "clip_coef": {"min": 0.1, "max": 0.5},
        # # "ent_coef": {"min": 0.0, "max": 1e-2},
        # # "vf_coef": {"min": 0.5, "max": 1.0},
        # "hidden_size": {"values": [48, 64, 96]},
        # wrapper settings (race-specific)
        # "min_vel": {"distribution": "uniform", "min": 0.3, "max": 0.6},
        "max_vel": {"distribution": "uniform", "min": 2.0, "max": 4.5},
        "cont_gate_safe_dist": {"distribution": "uniform", "min": 0.1, "max": 0.2},
        "cont_obst_safe_dist": {"distribution": "uniform", "min": 0.2, "max": 0.25},
        # "gate_size_1": {"distribution": "uniform", "min": 0.2, "max": 0.5},
        "gate_vel_coef": {"distribution": "uniform", "min": 2.0, "max": 5.0},
        # "gate_vel_coef_1": {"distribution": "uniform", "min": 0.0, "max": 1.0},
        "contact_coef": {"distribution": "uniform", "min": 10.0, "max": 15.0},
        # "act_coefs_0": {"distribution": "uniform", "min": 0.05, "max": 0.25},
        # "act_coefs_1": {"distribution": "uniform", "min": 0.05, "max": 0.25},
        # "act_coefs_2": {"distribution": "uniform", "min": 0.0, "max": 0.1},
        # "act_coefs_3": {"distribution": "uniform", "min": 0.05, "max": 0.2},
        # "d_act_coefs_0": {"distribution": "uniform", "min": 0.5, "max": 1.5},
        # "d_act_coefs_1": {"distribution": "uniform", "min": 0.5, "max": 1.5},
        # "d_act_coefs_2": {"distribution": "uniform", "min": 0.0, "max": 0.2},
        # "d_act_coefs_3": {"distribution": "uniform", "min": 0.2, "max": 0.8},
    },
}


# 3: Start the sweep
sweep_id = wandb.sweep(
    sweep=sweep_configuration, project=f"{Args().wandb_project_name}_sweep", entity="fresssack"
)

wandb.agent(sweep_id, function=train, count=50)
