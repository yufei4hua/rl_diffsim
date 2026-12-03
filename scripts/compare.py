"""Compare algorithms on one task: evaluation performance against env steps and wall-clock time.

Each algorithm is trained at several fractions of its env-step budget (`budgets`), every budget and seed as
a separate single-seed run, so the reported wall-clock time is that of one run (compilation excluded). Every
trained policy is evaluated with deterministic actions on the same evaluation episodes. The algorithms of a
task must agree on the `Args` fields that define the task (reward coefficients, reset ranges, ...), so their
returns are comparable.

Run as:

    $ python scripts/compare.py --task figure8 --num_seeds 5

`total_timesteps` sets the same full budget for every algorithm. Leave it out to use each algorithm's tuned
default budget. `jax_device` overrides every script's default device. The plot and a results table are saved
to `out_dir/compare_<task>.{png,md}`.
"""

from __future__ import annotations

import importlib
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING

import fire
import matplotlib.pyplot as plt
import numpy as np

if TYPE_CHECKING:
    from rl_diffsim.utils import EvalResult, TrainResult

TASKS = {
    "figure8": {
        "fields": ("n_samples", "samples_dt", "rpy_coef", "act_coefs", "d_act_coefs"),
        "algos": {"bptt": "rl_diffsim.bptt.train_bptt_figure8", "ppo": "rl_diffsim.ppo.train_ppo_figure8"},
    },
    "reachposrv": {
        "fields": (
            "max_episode_time",
            "reward_dist_coef",
            "pos_min",
            "pos_max",
            "goal_pmin",
            "goal_pmax",
            "vel_min",
            "vel_max",
            "ang_vel_min",
            "ang_vel_max",
            "rpy_coef",
            "act_coefs",
            "d_act_coefs",
        ),
        "algos": {
            "bptt": "rl_diffsim.bptt.train_bptt_reachposrv",
            "ppo": "rl_diffsim.ppo.train_ppo_reachposrv",
            "td3": "rl_diffsim.td3.train_td3_reachposrv",
        },
    },
    "race": {
        "fields": (),
        "algos": {
            "bptt": "rl_diffsim.bptt.train_bptt_race",
            "shac": "rl_diffsim.shac.train_shac_race",
            "ppo": "rl_diffsim.ppo.train_ppo_race",
        },
    },
    "race_lv2": {
        "fields": (),
        "algos": {
            "bptt": "rl_diffsim.bptt.train_bptt_race_lv2",
            "shac": "rl_diffsim.shac.train_shac_race_lv2",
            "ppo": "rl_diffsim.ppo.train_ppo_race_lv2",
        },
    },
}


def check_task_fields(args: dict[str, object], fields: tuple[str, ...]) -> None:
    """Raise if the algorithms disagree on a task-defining Args field."""
    mismatches = []
    for name in fields:
        values = {algo: getattr(a, name, "<missing>") for algo, a in args.items()}
        if len({repr(v) for v in values.values()}) > 1:
            mismatches.append(f"  {name}: {values}")
    if mismatches:
        raise ValueError("The algorithms do not train on the same task:\n" + "\n".join(mismatches))


def run_seed(
    module: object, algo: str, args: object, n_eval: int, ckpt_dir: Path
) -> tuple[TrainResult, EvalResult]:
    """Train one seed, then evaluate the trained policy."""
    model_path = ckpt_dir / f"{algo}_seed{args.seed}_model.ckpt"
    train = getattr(module, f"train_{algo}")
    evaluate = getattr(module, f"evaluate_{algo}")
    (train_result,) = train(args=args, model_path=model_path, jax_device=args.jax_device, wandb_enabled=False)
    eval_result = evaluate(args, n_eval, model_path, render=False, plot=False)
    plt.close("all")
    return train_result, eval_result


Runs = list[list[tuple["TrainResult", "EvalResult"]]]
"""Results per budget, then per seed."""

METRICS = {"mean_rewards": "eval return", "pos_rmse_mm": "eval position RMSE [mm]"}


def plot(all_runs: dict[str, Runs], task: str) -> plt.Figure:
    """Plot each eval metric, mean +- std over seeds, against env steps and against wall-clock time."""
    fig, axes = plt.subplots(len(METRICS), 2, figsize=(12, 4 * len(METRICS)), sharex="col", squeeze=False)
    for algo, runs in all_runs.items():
        steps = [np.mean([t.total_steps for t, _ in seeds]) for seeds in runs]
        seconds = [np.mean([t.wall_time for t, _ in seeds]) for seeds in runs]
        for row, key in enumerate(METRICS):
            values = np.array([[e.metrics.get(key, np.nan) for _, e in seeds] for seeds in runs])
            mean, std = values.mean(axis=1), values.std(axis=1)
            for ax, x in zip(axes[row], (steps, seconds)):
                ax.errorbar(x, mean, yerr=std, marker="o", capsize=3, label=f"{algo} ({len(runs[0])} seeds)")
    for row, label in enumerate(METRICS.values()):
        axes[row, 0].set_ylabel(label)
    axes[-1, 0].set_xlabel("env steps")
    axes[-1, 1].set_xlabel("wall-clock time of one run [s], compilation excluded")
    for ax in axes.flat:
        ax.set_xscale("log")
        ax.grid(True, alpha=0.3)
    axes[1, 0].set_yscale("log")
    axes[1, 1].set_yscale("log")
    axes[0, 0].legend()
    fig.suptitle(f"Task: {task}")
    fig.tight_layout()
    return fig


def summary_table(all_runs: dict[str, Runs], devices: dict[str, str]) -> str:
    """Markdown table of training cost and evaluation metrics at every budget, mean +- std over seeds."""

    def fmt(values: list[float], digits: int = 1) -> str:
        return f"{np.mean(values):.{digits}f} ± {np.std(values):.{digits}f}"

    rows = [
        "| algo | device | env steps | train time [s] | eval return | eval pos RMSE [mm] |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for algo, runs in all_runs.items():
        for seeds in runs:
            train, evals = [t for t, _ in seeds], [e for _, e in seeds]
            rows.append(
                f"| {algo} | {devices[algo]} | {train[0].total_steps:,} "
                f"| {fmt([t.wall_time for t in train], 2)} "
                f"| {fmt([e.metrics['mean_rewards'] for e in evals])} "
                f"| {fmt([e.metrics.get('pos_rmse_mm', np.nan) for e in evals])} |"
            )
    return "\n".join(rows)


def main(
    task: str = "figure8",
    algos: tuple[str, ...] | None = None,
    num_seeds: int = 5,
    n_eval: int = 10,
    budgets: tuple[float, ...] = (0.125, 0.25, 0.5, 1.0),
    total_timesteps: int | None = None,
    jax_device: str | None = None,
    out_dir: str = "saves",
):
    """Train and evaluate every algorithm on `task` and save the comparison to `out_dir/compare_<task>.*`."""
    spec = TASKS[task]
    algos = tuple(spec["algos"]) if algos is None else tuple(algos)
    modules = {algo: importlib.import_module(spec["algos"][algo]) for algo in algos}
    overrides = {}
    if total_timesteps is not None:
        overrides["total_timesteps"] = int(total_timesteps)
    if jax_device is not None:
        overrides["jax_device"] = jax_device
    base_args = {algo: mod.Args.create(**overrides) for algo, mod in modules.items()}
    check_task_fields(base_args, spec["fields"])

    all_runs = {}
    with tempfile.TemporaryDirectory() as ckpt_dir:
        for algo, mod in modules.items():
            start, base = time.time(), base_args[algo]
            all_runs[algo] = []
            for frac in budgets:
                budget = {**overrides, "total_timesteps": int(frac * base.total_timesteps)}
                if mod.Args.create(**budget).num_iterations < 1:
                    print(f"{algo}: skipping budget {frac}, less than one iteration")
                    continue
                seeds = base.seed + np.arange(num_seeds)
                all_runs[algo].append(
                    [
                        run_seed(mod, algo, mod.Args.create(**budget, seed=int(s)), n_eval, Path(ckpt_dir))
                        for s in seeds
                    ]
                )
            print(f"{algo}: took {time.time() - start:.1f} s incl. setup, compile and eval")

    devices = {algo: a.jax_device for algo, a in base_args.items()}
    table = summary_table(all_runs, devices)
    print("\n" + table)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    plot(all_runs, task).savefig(out / f"compare_{task}.png", dpi=150)
    shared = {name: getattr(next(iter(base_args.values())), name) for name in spec["fields"]}
    report = [
        f"# Benchmark: {task}",
        "",
        f"Each algorithm is trained at {', '.join(f'{b:g}' for b in budgets)} of its env-step budget, "
        f"{num_seeds} seeds each, every seed a separate run. Train time is one run, compilation excluded. "
        f"Eval: {n_eval} episodes per seed with deterministic actions. Values are mean ± std over seeds.",
        "",
        table,
        "",
        "Shared task settings: " + (", ".join(f"`{k}={v}`" for k, v in shared.items()) or "not checked"),
        "",
        f"![compare_{task}](compare_{task}.png)",
        "",
    ]
    (out / f"compare_{task}.md").write_text("\n".join(report))
    print(f"\nSaved {out / f'compare_{task}.png'} and {out / f'compare_{task}.md'}")


if __name__ == "__main__":
    fire.Fire(main)
