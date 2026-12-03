"""Integration tests for training loops and reward improvements."""

import importlib
from pathlib import Path

import numpy as np
import pytest

TRAIN_CONFIGS = [
    {
        "id": "bptt_f8",
        "module": "rl_diffsim.bptt.train_bptt_figure8",
        "train_fn": "train_bptt",
        "eval_fn": "evaluate_bptt",
        "min_reward": 900.0,
    },
    {
        "id": "bptt_f8rv",
        "module": "rl_diffsim.bptt.train_bptt_figure8rv",
        "train_fn": "train_bptt",
        "eval_fn": "evaluate_bptt",
        "min_reward": 900.0,
    },
    {
        "id": "bptt_rp",
        "module": "rl_diffsim.bptt.train_bptt_reachpos",
        "train_fn": "train_bptt",
        "eval_fn": "evaluate_bptt",
        "min_reward": 170.0,
    },
    {
        "id": "bptt_rprv",
        "module": "rl_diffsim.bptt.train_bptt_reachposrv",
        "train_fn": "train_bptt",
        "eval_fn": "evaluate_bptt",
        "min_reward": 400.0,
    },
    {
        "id": "bptt_rt",
        "module": "rl_diffsim.bptt.train_bptt_randtraj",
        "train_fn": "train_bptt",
        "eval_fn": "evaluate_bptt",
        "min_reward": 440.0,
    },
    {
        "id": "ppo_f8",
        "module": "rl_diffsim.ppo.train_ppo_figure8",
        "train_fn": "train_ppo",
        "eval_fn": "evaluate_ppo",
        "min_reward": 900.0,
    },
    {
        "id": "shac_race",
        "module": "rl_diffsim.shac.train_shac_race",
        "train_fn": "train_shac",
        "eval_fn": "evaluate_shac",
        "min_reward": 600.0,
        "race": True,
    },
    {
        "id": "td3_rprv",
        "module": "rl_diffsim.td3.train_td3_reachposrv",
        "train_fn": "train_td3",
        "eval_fn": "evaluate_td3",
        # Multithreaded XLA:CPU is not bit-reproducible, and TD3 ends at either ~270 or ~530
        "min_reward": 200.0,
    },
]


# @pytest.mark.skip(reason="Temporarily disabled")
@pytest.mark.parametrize("cfg", TRAIN_CONFIGS, ids=lambda c: c["id"])
def test_training_and_rewards(cfg: dict, tmp_path: Path):
    """Integration test that runs a short training loop and checks that rewards improve."""
    mod = importlib.import_module(cfg["module"])
    Args = getattr(mod, "Args")
    train_fn = getattr(mod, cfg["train_fn"])
    eval_fn = getattr(mod, cfg["eval_fn"])

    args = Args.create(jax_device="cpu")
    model_path = tmp_path / f"{cfg['id']}_model_flax.ckpt"

    (train_result,) = train_fn(
        args=args, model_path=model_path, jax_device=args.jax_device, wandb_enabled=False
    )

    assert model_path.exists(), "Model file was not saved."
    assert train_result.wall_time > 0
    assert len(train_result.env_steps) == len(train_result.episode_return) > 0
    assert all(len(v) == args.num_iterations for v in train_result.losses.values())

    result = eval_fn(args=args, n_eval=1, model_path=model_path, render=False, plot=False)
    mean_reward = result.metrics["mean_rewards"]
    assert mean_reward > cfg["min_reward"], f"Eval reward {mean_reward:.2f} <= {cfg['min_reward']}"

    if cfg.get("race", False):
        assert result.metrics["success_count"] == 1, "Expected the evaluation lap to be finished."
    else:
        assert np.isfinite(result.metrics["pos_rmse_mm"])
