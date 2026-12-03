"""Compare algorithms on one task: train each over several seeds and plot the return curves.

Each algorithm trains `num_seeds` seeds in one vmapped call. The figure shows the mean and standard
deviation over seeds of the training episode return, against env steps and against wall-clock time.

Run as:

    $ python scripts/compare.py --task figure8 --num_seeds 4 --total_timesteps 1_000_000

`total_timesteps` sets the same env-step budget for every algorithm. Leave it out to use each
algorithm's tuned default budget. `jax_device` overrides every script's default device.
"""

from __future__ import annotations

import importlib
import time
from pathlib import Path
from typing import TYPE_CHECKING

import fire
import matplotlib.pyplot as plt
import numpy as np

if TYPE_CHECKING:
    from rl_diffsim.results import TrainResult

TASKS = {
    "figure8": {"bptt": "rl_diffsim.bptt.train_bptt_figure8", "ppo": "rl_diffsim.ppo.train_ppo_figure8"},
    # TD3 trains with reward_dist_coef=6.0 instead of 2.0, so its returns are on a different scale
    "reachposrv": {
        "bptt": "rl_diffsim.bptt.train_bptt_reachposrv",
        "ppo": "rl_diffsim.ppo.train_ppo_reachposrv",
        "td3": "rl_diffsim.td3.train_td3_reachposrv",
    },
    "race": {
        "bptt": "rl_diffsim.bptt.train_bptt_race",
        "shac": "rl_diffsim.shac.train_shac_race",
        "ppo": "rl_diffsim.ppo.train_ppo_race",
    },
    "race_lv2": {
        "bptt": "rl_diffsim.bptt.train_bptt_race_lv2",
        "shac": "rl_diffsim.shac.train_shac_race_lv2",
        "ppo": "rl_diffsim.ppo.train_ppo_race_lv2",
    },
}


def train_seeds(module: str, algo: str, overrides: dict) -> list[TrainResult]:
    """Train one algorithm for all seeds."""
    mod = importlib.import_module(module)
    args = mod.Args.create(**overrides)
    train_fn = getattr(mod, f"train_{algo}")
    return train_fn(args=args, model_path=None, jax_device=args.jax_device, wandb_enabled=False)


def binned_curves(results: list[TrainResult], num_bins: int) -> tuple[np.ndarray, np.ndarray]:
    """Average each seed's episode returns into log-spaced env-step bins.

    Returns:
        The bin centers and the per-seed mean return in each bin, shape (num_seeds, num_bins). Bins in
        which no episode of any seed ended are dropped.
    """
    first = min(r.env_steps[0] for r in results)
    last = max(r.env_steps[-1] for r in results)
    edges = np.geomspace(first, last + 1, num_bins + 1)
    curves = np.full((len(results), num_bins), np.nan)
    for i, r in enumerate(results):
        idx = np.digitize(r.env_steps, edges) - 1
        sums = np.bincount(idx, weights=r.episode_return, minlength=num_bins)
        counts = np.bincount(idx, minlength=num_bins)
        curves[i] = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
    keep = ~np.all(np.isnan(curves), axis=0)
    return np.sqrt(edges[:-1] * edges[1:])[keep], curves[:, keep]


def plot(all_results: dict[str, list[TrainResult]], task: str, num_bins: int) -> plt.Figure:
    """Plot mean +- std over seeds against env steps and against wall-clock time."""
    fig, (ax_steps, ax_time) = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for algo, results in all_results.items():
        steps, curves = binned_curves(results, num_bins)
        mean, std = np.nanmean(curves, axis=0), np.nanstd(curves, axis=0)
        # One compiled scan per run: wall time grows linearly with env steps
        seconds = steps * np.mean([r.wall_time / r.env_steps[-1] for r in results])
        for ax, x in ((ax_steps, steps), (ax_time, seconds)):
            ax.plot(x, mean, label=f"{algo} ({len(results)} seeds)")
            ax.fill_between(x, mean - std, mean + std, alpha=0.25)
    ax_steps.set_xlabel("env steps")
    ax_time.set_xlabel("wall-clock time [s], compilation excluded")
    ax_steps.set_ylabel("training episode return")
    for ax in (ax_steps, ax_time):
        ax.set_xscale("log")
        ax.grid(True, alpha=0.3)
    ax_steps.legend()
    fig.suptitle(f"Task: {task}")
    fig.tight_layout()
    return fig


def main(
    task: str = "figure8",
    algos: tuple[str, ...] | None = None,
    num_seeds: int = 3,
    total_timesteps: int | None = None,
    jax_device: str | None = None,
    num_bins: int = 50,
    out_dir: str = "saves",
):
    """Train every algorithm on `task` and save the comparison plot to `out_dir/compare_<task>.png`."""
    modules = TASKS[task]
    algos = tuple(modules) if algos is None else tuple(algos)
    overrides = {"num_seeds": num_seeds}
    if total_timesteps is not None:
        overrides["total_timesteps"] = int(total_timesteps)
    if jax_device is not None:
        overrides["jax_device"] = jax_device

    all_results = {}
    for algo in algos:
        start = time.time()
        all_results[algo] = train_seeds(modules[algo], algo, overrides)
        print(f"{algo}: {num_seeds} seeds took {time.time() - start:.1f} s including setup and compilation")

    print(f"\n{'algo':<6} {'env steps':>10} {'train time [s]':>15} {'final return (mean +- std)':>28}")
    for algo, results in all_results.items():
        # Final return: mean over the last 10% of the episode ends of each seed
        final = [np.mean(r.episode_return[-max(1, len(r.episode_return) // 10) :]) for r in results]
        steps, wall_time = results[0].env_steps[-1], results[0].wall_time
        print(f"{algo:<6} {steps:>10} {wall_time:>15.2f} {np.mean(final):>18.2f} +- {np.std(final):.2f}")

    fig = plot(all_results, task, num_bins)
    out_path = Path(out_dir) / f"compare_{task}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    fire.Fire(main)
