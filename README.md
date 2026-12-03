# Reinforcement Learning with Differentiable Simulation for Quadrotors

<p align="center">
  <img src="saves/figure8_snapshot.png" width="45%" alt="Figure8 Tracking">
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="saves/race_snapshot.png" width="45%" alt="Autonomous Drone Racing">
</p>


[![Ruff Check]][Ruff Check URL] [![Tests]][Tests URL]

[Ruff Check]: https://github.com/yufei4hua/rl_diffsim/actions/workflows/ruff.yml/badge.svg?style=flat-square
[Ruff Check URL]: https://github.com/yufei4hua/rl_diffsim/actions/workflows/ruff.yml  

[Tests]: https://github.com/yufei4hua/rl_diffsim/actions/workflows/testing.yml/badge.svg  
[Tests URL]: https://github.com/yufei4hua/rl_diffsim/actions/workflows/testing.yml  


## Overview

An implementation of a reinforcement learning framework for quadrotor control using differentiable simulation, built on top of [Crazyflow](https://github.com/utiasDSL/crazyflow) and [JAX](https://github.com/jax-ml/jax). The core idea is to leverage gradients through the simulator dynamics to train policies via backpropagation through time (BPTT), enabling highly sample-efficient policy learning.

This project implements and compares gradient-based reinforcement learning algorithms such as:

- Short Horizon Actor-Critic (SHAC)
	- From “Accelerated Policy Learning with Parallel Differentiable Simulation”
- (Short-Horizon) Backpropagation Through Time (BPTT)
- PPO as a model-free baseline
- TD3 as an off-policy baseline (asymmetric actor-critic)

Tasks: figure-8 tracking, reaching a position, random trajectory tracking and drone racing through gates (two difficulty levels).
Policies command either attitude and collective thrust, or the rotor velocities directly (scripts with the `rv` suffix).

## Highlights

- Refactored the entire RL training pipeline in pure JAX, achieving **~17×** speedup over the original PyTorch implementation.

- The environments are fully **JAX-native** and support Gym-like wrappers usage—no PyTorch dependency.

- Demonstrated **~70×** higher sample efficiency of BPTT over PPO while reducing wall-clock training time by **~50%**.

- The whole training loop, environment steps included, is compiled ahead of time into one XLA program. Several seeds can train in parallel in that program (`num_seeds`).

- Trained policies run in simulation and on real Crazyflies, with the same controller interface.


## Installation

### Prerequisites

Install [Pixi](https://pixi.sh) if you don't have it already.

```bash
curl -fsSL https://pixi.sh/install.sh | sh
```

### One-line installation & activation

Clone this repository and run:

```bash
pixi shell
# or the GPU version
pixi shell -e gpu
```

## Training

The repository is organized as:

```
rl_diffsim/
├── envs/          # JAX-native environments and wrappers
├── control/       # Controllers for simulation and deployment
├── bptt/          # Algo: BPTT
├── shac/          # Algo: SHAC
├── ppo/           # Algo: PPO
├── td3/           # Algo: TD3
├── utils.py       # Result types, checkpoints, seed-parallel compilation, sweep helpers
saves/             # Saved models and plots
scripts/           # Simulation, deployment, export and comparison scripts
tests/             # Integration tests
```

Each algorithm provides standalone training scripts for different tasks. A script trains, saves the policy to `saves/<exp_name>_model.ckpt` and then evaluates it, saving the evaluation plot next to the checkpoint.

Hyperparameters are the defaults of the `Args` dataclass at the top of each script; edit them there. Set `num_seeds` to train several seeds in parallel. The first seed is logged and saved.

### BPTT

#### Figure-8 Tracking

```bash
python rl_diffsim/bptt/train_bptt_figure8.py
python rl_diffsim/bptt/train_bptt_figure8rv.py      # Rotor velocity interface
```

#### Reach Position

```bash
python rl_diffsim/bptt/train_bptt_reachpos.py
python rl_diffsim/bptt/train_bptt_reachposrv.py     # Rotor velocity interface
```

#### Random Trajectory

```bash
python rl_diffsim/bptt/train_bptt_randtraj.py
```

#### Drone Racing
```bash
python rl_diffsim/bptt/train_bptt_race.py
python rl_diffsim/bptt/train_bptt_race_lv2.py
```

### SHAC

#### Drone Racing

```bash
python rl_diffsim/shac/train_shac_race.py
python rl_diffsim/shac/train_shac_race_lv2.py
```

### PPO (Baseline)

The PPO scripts run on the GPU by default (`jax_device = "gpu"`), so use `pixi shell -e gpu`.

#### Figure-8 Tracking

```bash
python rl_diffsim/ppo/train_ppo_figure8.py
```

#### Reach Position

```bash
python rl_diffsim/ppo/train_ppo_reachposrv.py
```

#### Drone Racing

```bash
python rl_diffsim/ppo/train_ppo_race.py
python rl_diffsim/ppo/train_ppo_race_lv2.py
```

### TD3

The TD3 script also runs on the GPU by default.

#### Reach Position

```bash
python rl_diffsim/td3/train_td3_reachposrv.py     # Rotor velocity interface
```

### Comparing Algorithms

Train several algorithms on one task over multiple seeds and plot return against env steps and wall-clock time:

```bash
python scripts/compare.py --task figure8 --num_seeds 4 --total_timesteps 300_000 --jax_device cpu
```

Tasks: `figure8`, `reachposrv`, `race`, `race_lv2`. The plot is saved to `saves/compare_<task>.png`.

### CL Arguments

All training scripts support the following optional flags:

| Flag | Description |
| --- | --- |
| -w False | Disable Weights & Biases logging |
| -t False | Skip training and directly run evaluation |
| -n N | Evaluate multiple episodes |
| -r True | Enable rendering during evaluation |
| -p False | Disable plotting during evaluation |

#### Example Usage

Train without wandb and evaluate without rendering:

```bash
python rl_diffsim/bptt/train_bptt_figure8.py -w False -r False
```

Evaluate a trained model 10 times without retraining:

```bash
python rl_diffsim/bptt/train_bptt_race.py -t False -n 10
```

### Time the training

Each script prints the setup, compile and training times separately. The training time excludes JAX compilation, so a single run gives the training time:

```bash
python rl_diffsim/bptt/train_bptt_figure8.py -w False
# Make envs and agent took ... s
# JAX compile took ... s
# Training for 25600 steps took ... seconds.
```

Compiled programs are cached in `./jax_cache`, so later runs from the same directory compile faster.

## Simulation and Deployment

`scripts/sim.py` and `scripts/deploy.py` run a controller from `rl_diffsim/control/` on the environment set in a config file in `scripts/`. The `[controller] file` entry picks the controller, for example `attitude_rl_race.py`, which loads a trained checkpoint from `saves/`.

```bash
python scripts/sim.py --config config_race.toml           # simulate
pixi shell -e deploy                                      # ROS 2, cfclient and mocap setup
python scripts/deploy.py --config config_race.toml        # fly the real drone
```

To run a policy onboard the Crazyflie, export the actor weights to a C header:

```bash
python scripts/export.py --exp_name bptt_rprv --out actor_params.h
```

## Development

```bash
pixi run -e tests tests                         # integration tests
ruff check . && ruff format --check .           # lint and format, as in CI
```
