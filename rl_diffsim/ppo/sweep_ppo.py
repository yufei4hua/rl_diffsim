"""Sweep it!"""

import sys
from pathlib import Path

import numpy as np
import wandb

from rl_diffsim.ppo.train_ppo_race import Args, evaluate_ppo, train_ppo
from rl_diffsim.utils import unflatten_tuples


# 1: Define objective/training function
def train():
    """Train num_seeds seeds in one vmapped run and score the mean over all seeds."""
    with wandb.init(project="rl_diffsim-PPO-sweep") as run:
        cfg = unflatten_tuples(dict(run.config), Args, tie={"act_coefs": (0, 1), "d_act_coefs": (0, 1)})
        args = Args.create(**cfg)
        model_path = Path(__file__).parents[2] / f"saves/ppo_sweep_{run.id}.ckpt"
        train_results = train_ppo(
            args=args, model_path=model_path, jax_device=args.jax_device, wandb_enabled=False
        )
        scores, logs = [], {}
        for i, train_result in enumerate(train_results):
            path = model_path if i == 0 else model_path.with_name(f"{model_path.stem}_seed{i}.ckpt")
            # lv1 resets are not randomized and eval is deterministic, so one episode per seed is enough
            metrics = evaluate_ppo(args=args, n_eval=1, model_path=path, render=False, plot=False).metrics
            path.unlink()
            # progress for failed laps, speed for finished ones
            scores.append(metrics["gates_passed"] + 10.0 - metrics["avg_lap_time_s"])
            returns = train_result.episode_return
            logs |= {
                f"seed{i}/gates_passed": metrics["gates_passed"],
                f"seed{i}/lap_time": metrics["avg_lap_time_s"],
                f"seed{i}/eval_reward": metrics["mean_rewards"],
                f"seed{i}/train_return_last10": float(returns[-max(1, len(returns) // 10) :].mean()),
            }
        run.log(
            {
                "score": float(np.mean(scores)),
                "success_rate": float(
                    np.mean([logs[f"seed{i}/lap_time"] < 10.0 for i in range(len(scores))])
                ),
                "train_time": train_results[0].wall_time,
                **logs,
            }
        )


# 2: Define the search space
sweep_configuration = {
    "method": "bayes",  # "random", "bayes", "grid"
    "metric": {"goal": "maximize", "name": "score"},
    "parameters": {
        "jax_device": {"value": "gpu"},
        "num_seeds": {"value": 5},
        "seed": {"value": 0},
        "total_timesteps": {"value": 15_000_000},
        "ent_coef": {"distribution": "uniform", "min": 0.01, "max": 0.04},
        # wrapper settings (race-specific)
        "max_vel": {"distribution": "uniform", "min": 3.0, "max": 4.5},
        "gate_vel_coef": {"distribution": "uniform", "min": 3.5, "max": 5.0},
        "cont_gate_safe_dist": {"distribution": "uniform", "min": 0.12, "max": 0.2},
        "cont_obst_safe_dist": {"distribution": "uniform", "min": 0.22, "max": 0.32},
        "contact_coef": {"distribution": "uniform", "min": 14.0, "max": 50.0},
    },
}

if __name__ == "__main__":
    # 3: Start the sweep, or join a running one with `python sweep_ppo.py <sweep_id> [count]`
    project = f"{Args().wandb_project_name}-sweep"
    if len(sys.argv) > 1:
        sweep_id = sys.argv[1]
    else:
        sweep_id = wandb.sweep(sweep=sweep_configuration, project=project, entity=Args().wandb_entity)
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    wandb.agent(sweep_id, function=train, count=count, project=project, entity=Args().wandb_entity)
