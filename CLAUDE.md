# CLAUDE.md

Context for Claude (and other contributors) working in this repository: what it contains, how it is laid out, how algorithms and environments are written, and the conventions to follow when extending it.

## 1. Project overview

`rl_diffsim`: a reinforcement learning framework built on **JAX + Flax + Crazyflow (differentiable MuJoCo/JAX quadrotor simulation)** for training Crazyflie flight policies that can be deployed on real drones.

- Core idea: backpropagate through the simulated dynamics (BPTT / SHAC) to train policies with far better sample efficiency than PPO.
- Algorithms:
  - **BPTT** (short-horizon Backpropagation Through Time, with a deterministic and a stochastic agent)
  - **SHAC** (Short-Horizon Actor-Critic, *Accelerated Policy Learning with Parallel Differentiable Simulation*)
  - **PPO** (model-free baseline)
  - **TD3** (model-free off-policy baseline, asymmetric actor-critic, rotor-velocity reach-position task)
- Tasks: figure-8 tracking, reach position, random trajectory tracking, drone racing through gates (lv1 / lv2 difficulty).
- Control interfaces: `attitude` (roll/pitch/yaw + collective thrust, default), `force_torque`, `rotor_vel` (direct rotor velocities, scripts with an `rv` suffix).
- README highlights: the training pipeline was rewritten in pure JAX, about 17× faster than the original PyTorch version; BPTT is about 70× more sample efficient than PPO with about 50% less wall-clock time.

## 2. Setup and common commands

Dependencies are managed by **pixi** (features and environments in `pyproject.toml`, linux-64 only).

```bash
pixi shell              # default environment: sim + rl (CPU)
pixi shell -e gpu       # GPU (jax[cuda12])
pixi shell -e deploy    # real drones: + ROS2 Kilted + cfclient, runs setup_mocap.sh on activation
pixi run -e tests tests # pytest -v tests
ruff check . && ruff format --check --diff .   # lint / format checks run in CI
```

Training and evaluation (every training script is a standalone entry point, arguments parsed by `fire`):

```bash
python rl_diffsim/bptt/train_bptt_figure8.py             # train + evaluate
python rl_diffsim/bptt/train_bptt_figure8.py -w False    # without wandb
python rl_diffsim/bptt/train_bptt_race.py -t False -n 10 # skip training, evaluate 10 episodes
#   -w wandb_enabled   -t train   -n n_eval   -r render   -p plot
```

- Hyperparameters are not command-line arguments: edit the defaults of the `Args` dataclass at the top of the script (sweep scripts override them through `Args.create(**cfg)`).
- Models are saved to `saves/{exp_name}_model.ckpt` by `save_checkpoint` in `rl_diffsim/utils.py`: a pickled `{"actor": params[, "critic": ...], "args": {...}, "env": {obs_layout, action_coefs, ...}}`, read back with `load_checkpoint`. The eval plot is saved next to the checkpoint as `{exp_name}_eval_plot.png` (`plot_eval(save_path)` only saves when given a path).
- Multiple seeds: `Args.num_seeds`. The whole training function is `jax.vmap`ped and compiled once (no vmap for a single seed); the first seed is logged and saved.
- Benchmarks: `scripts/compare.py --task <task>` trains every algorithm of a task at several fractions of its env-step budget, each seed a separate single-seed run, evaluates every policy deterministically and writes `saves/compare_<task>.{png,md}` (eval return and position RMSE against env steps and wall-clock time). The algorithms of a task must agree on the task-defining `Args` fields listed in `TASKS[task]["fields"]` (reward coefficients, reset ranges, episode length); `compare.py` refuses to run otherwise.
- `rl_diffsim/__init__.py` enables the persistent JAX compilation cache `./jax_cache` (relative to the working directory). Scripts print setup, compile and training time separately; the training time excludes compilation, so one run is enough for timing.
- Device: `Args.jax_device` in each script, `"cpu"` or `"gpu"` (BPTT and SHAC default to cpu, PPO and TD3 to gpu).

## 3. Directory layout

```
rl_diffsim/
├── __init__.py                 # enables the JAX compilation cache
├── utils.py                    # regions: Results (TrainResult/EvalResult) / Checkpoints (save/load_checkpoint, describe_env, scale_actions) / Seeds (compile_over_seeds) / Sweeps (unflatten_tuples)
├── envs/                       # JAX-native environments + wrappers
│   ├── drone_env.py            # DroneEnv base class (struct.PyTreeNode) + create_action_space()
│   ├── figure_8_env.py         # FigureEightEnv: figure-8 tracking
│   ├── reach_pos_env.py        # ReachPosEnv: reach and hover at a position
│   ├── rand_traj_env.py        # RandTrajEnv: random trajectory tracking
│   ├── rand_traj_state_env.py  # experimental RandTrajEnv variant (obs with velocity error / commanded acceleration), used by train_bptt_randtrajrv.py
│   ├── drone_race_env.py       # DroneRaceEnv + RaceData: gates/obstacles, collisions, gate passing
│   ├── race_utils.py           # track loading, gate passing, collision masks, random tracks, reset randomization factories
│   ├── randomize.py            # pure randomization functions for the sim reset pipeline (pos/attitude/mass/inertia/gates/obstacles)
│   ├── wrappers.py             # generic wrappers (see §5)
│   ├── wrappers_race.py        # RaceWrapper (race obs + reward + curriculum) / RecordRaceData
│   ├── real_drone_env.py       # real-drone env (gymnasium.Env, not JAX) for deployment
│   ├── real_race_env.py        # real-drone race env
│   └── assets/                 # gate/obstacle MuJoCo xml and textures
├── bptt/   bptt_agent.py, bptt_agent_deterministic.py, train_bptt_{figure8,figure8rv,reachpos,reachposrv,randtraj,randtrajrv,race,race_lv2}.py, sweep_bptt.py
├── shac/   shac_agent.py, train_shac_{race,race_lv2}.py, sweep_shac.py
├── ppo/    ppo_agent.py,  train_ppo_{figure8,reachposrv,race,race_lv2}.py, sweep_ppo.py, sweep_ppo_reachposrv.py
├── td3/    td3_agent.py,  train_td3_reachposrv.py, sweep_td3_reachposrv.py
└── control/                    # deployment controllers (same interface in sim and on real drones)
    ├── controller.py           # abstract base: compute_control / step_callback / episode_callback
    ├── attitude_rl_f8.py, attitude_rl_race.py, rotvel_rl_rp.py   # RL controllers loading a ckpt (rebuild the obs in JAX and run the policy)
    └── attitude_controller.py, attitude_race.py, state_controller.py, rotvel_mellinger.py  # classical controllers
scripts/
├── sim.py / deploy.py          # run env + controller from config*.toml in simulation / on real drones (ROS2 mocap)
├── export.py                   # export the Flax actor's Dense params to a C header (onboard inference)
├── compare.py                  # benchmark: algorithms × budgets × seeds on one task, eval curves and table to saves/compare_<task>.*
├── utils.py                    # dynamic controller/env loading, Recorder plots
└── config.toml, config_race.toml, config_race_lv2.toml   # track / sim / deployment configs
tests/integration/
├── test_env.py                 # pytree field marking, jit + lax.scan rollout shapes
├── test_env_semantics.py       # episode-end signals, obs layout, action normalization, checkpoints
├── test_autoreset.py           # masked resets and same-step autoreset
├── test_gradients.py           # simulator gradients vs finite differences
└── test_training.py            # short training + evaluation with reward lower bounds (bptt_f8/f8rv/rp/rprv/rt, ppo_f8, shac_race, td3_rprv)
saves/                          # checkpoints and plots; only race policies, their plots and README snapshots are tracked (see .gitignore)
```

## 4. Environment style: `struct.PyTreeNode` vector envs

All simulation envs are **immutable `flax.struct.PyTreeNode` dataclasses**. The whole env, sim state included, is one pytree, so it can be passed to `jax.jit` and used as a `lax.scan` carry, compiling env steps straight into the algorithm's iteration.

### 4.1 Fields

```python
class DroneEnv(struct.PyTreeNode):
    # static (pytree_node=False): constants, spaces, the Sim object, functions -- static metadata for jit
    sim: Sim = struct.field(pytree_node=False)
    num_envs: int = struct.field(pytree_node=False)
    single_action_space / action_space / single_observation_space / observation_space ...
    reset: Callable = struct.field(pytree_node=False)
    step: Callable = struct.field(pytree_node=False)
    # dynamic (pytree_node=True): arrays that change over time
    data: SimData = struct.field(pytree_node=True)
    steps: Array = struct.field(pytree_node=True)
```

- Constants added by subclasses (`FigureEightEnv`, `DroneRaceEnv`, ...), such as trajectories and offsets, use `pytree_node=False`; new dynamic state (e.g. `mjx_data`, `race_data`) uses `pytree_node=True`.
- Non-jitted methods (`render`, `close`, `unwrapped`) are ordinary methods on the class.

### 4.2 `create()` factory + closures

- Each env is built by `@classmethod create(cls, ...)`: it creates the `Sim`, edits the sim's `reset_pipeline` / `step_pipeline` (randomization functions are inserted into the reset pipeline, then `sim.build_reset_fn()` is called), precomputes constants and spaces, and then **defines pure functions inside `create`** (`_obs / _reward / _terminated / _truncated / _apply_action / _reset / _step`) that capture the constants by closure.
- It ends with `return cls(..., reset=jax.jit(_reset), step=jax.jit(_step))`.
- Subclasses do not inherit the parent's `_step`; they rewrite it in full in their own `create`, so every env stays self-contained and readable.
- Config arguments are bound with `functools.partial` (e.g. `_apply_action = functools.partial(_apply_action, control=control)`).

### 4.3 Calling convention (functional: the env is passed in and returned)

```python
env, (obs, info) = env.reset(env, seed=42)                 # full reset
env, (obs, info) = env.reset(env, mask=done)               # partial reset: only envs where mask is True
env, (obs, reward, terminated, truncated, info) = env.step(env, action)
```

- `step` / `reset` are jitted functions stored on the instance. **Their first argument is the env itself**, and they return the new env (`env.replace(...)`).
- All outputs have a batch axis `(num_envs, ...)`; inside the sim shapes are `(n_worlds, n_drones=1, ...)`, and the obs takes `[:, 0, :]`.
- `info` is usually `{}`; `DroneRaceEnv` adds `target_gate`; `AutoReset` adds `final_obs` to the step info.

### 4.4 Reset semantics (important): same-step autoreset

- Base envs **do not autoreset**: `_step` = (1) apply action → (2) `sim._step(data, n_substeps)` → (3) compute terminated/truncated → (4) return obs / reward. Stepping past done is meaningless.
- `reset(env, *, seed=None, options=None, mask=None)`: `mask=None` is a full reset. A `mask` (`(num_envs,)` bool) resets only the selected envs via `jp.where`, without reseeding and without clearing global state (e.g. `RaceWrapper.progress_coef`, `CollectObsStatistics` statistics). Every base env and wrapper must support `mask` and reset only its own state for the selected envs (e.g. `ActionPenalty.last_actions`, `ActionNoise.action_bias`).
- In training, `AutoReset` wraps the **outermost** layer of the chain: each step first runs the whole chain's step, then calls `reset(mask=done)` for envs with `done = terminated | truncated`. The returned `obs` is the reset initial obs, `reward` / `terminated` / `truncated` come from the real transition, and `info["final_obs"]` is the obs at the end of that transition (equal to the returned obs for envs that are not done). The `jp.where` also cuts the gradient from the new episode back into the old one.
- Evaluation (`RecordData` / `RecordRaceData`) does **not** use `AutoReset`: the eval loop stops at done.
- Standard algorithm-side handling: bootstrap with `V(info["final_obs"])`, zeroed only when `terminated` (`truncated` still bootstraps); episode boundaries cut on the current step's `done` (GAE / TD-λ / discount reset). The TD3 buffer stores `(obs, action, reward, final_obs, terminations)`.

### 4.5 Other conventions

- Actions are `jp.clip`ped to the action space inside the env; figure8 also has a straight-through (STE) clip for differentiable training.
- With `control == "rotor_vel"` the sim's controller pipeline is removed (`sim.step_pipeline[2:]`) and actions are written directly to `data.controls.rotor_vel`.
- Randomness lives in `data.core.rng_key`, which reset randomization functions split and write back.
- The `if __name__ == "__main__":` block at the end of each env/wrapper file is a jit + `lax.scan` rollout smoke test with timing.

## 5. Wrapper style

Wrappers are also `struct.PyTreeNode`s. The wrapped env lives in `base` (`pytree_node=True`), so the whole wrapper chain is still one jittable pytree.

```python
@struct.dataclass
class MyWrapper(Wrapper):
    base: struct.PyTreeNode = struct.field(pytree_node=True)
    some_state: Array = struct.field(pytree_node=True)      # the wrapper's own dynamic state (optional)
    step: Callable = struct.field(pytree_node=False)
    reset: Callable = struct.field(pytree_node=False)

    @property
    def single_observation_space(self): ...                 # override the property if the obs/action space changes

    @classmethod
    def create(cls, base, coef: float = 0.1) -> "MyWrapper":
        def _reset(env, *, seed=None, options=None, mask=None):
            base_env, (obs, info) = env.base.reset(env.base, seed=seed, options=options, mask=mask)
            return env.replace(base=base_env), (obs, info)

        def _step(env, action):
            base_env, (obs, reward, terminated, truncated, info) = env.base.step(env.base, action)
            reward = reward - coef * ...                    # modify obs / reward / action
            return env.replace(base=base_env), (obs, reward, terminated, truncated, info)

        return cls(base=base, step=jax.jit(_step), reset=jax.jit(_reset))
```

- The `Wrapper` base class delegates `*_space`, `num_envs`, `steps`, `render` and `close` to `base`; `unwrapped` recursively returns the innermost env (for `env.unwrapped.data`, `race_data`, ...).
- Wrappers in `envs/wrappers.py`: `AutoReset` (same-step autoreset, see §4.4, training only, must be outermost), `NormalizeActions` ([-1,1] → physical range), `ActionTransform` (rotvec actions), `ZeroYaw`, `AngleReward`, `ActionNoise` (bias + Gaussian noise, bias resampled on reset), `ActionPenalty` (energy/smoothness penalty, adds `last_actions` to the obs), `PrivilegedCriticObs` (privileged obs `~privileged_obs`, rotor velocities), `AngleRewardV2` (quaternion tilt/yaw penalty), `QuatToMatrixObs`, `CollectObsStatistics` / `NormalizeObs` (collect statistics and normalize the flat obs), `StopLargeAngVel` (terminate on large angular velocity), `StackObs`, `FlattenJaxObservation`, `ObsNoise` (must come after Flatten), `RecordData` (records eval trajectories, `calc_rmse`, `plot_eval`). Racing only: `RaceWrapper`, `RecordRaceData`.
- Typical wrapper order (in each training script's `make_jitted_envs()`):
  `Env.create → [RaceWrapper] → NormalizeActions → ZeroYaw → [ActionNoise] → ActionPenalty → [PrivilegedCriticObs] → FlattenJaxObservation → [ObsNoise]`; `train_<algo>()` adds `AutoReset` on top for training, evaluation adds `RecordData` / `RecordRaceData`.
- A wrapper's `_reset` has the signature `(env, *, seed=None, options=None, mask=None)` and passes `mask` on to `env.base.reset`; wrappers with their own state update only the selected envs when `mask` is not None. Wrappers that do not change reset use `reset=jax.jit(cls.passthrough_reset)`.
- **Observation dict keys are sorted alphabetically** (JAX sorts dict keys when flattening pytrees), so the concatenation order after Flatten follows the key names. Race obs keys are therefore prefixed `drone_` / `gate_` / `obst_`, and the privileged obs is named `~privileged_obs` so it sorts last (the TD3 actor only sees the front part via `obs[..., :actor_obs_dim]`). Keep this in mind when adding obs keys.
- Curriculum: `RaceWrapper` reward coefficients can be `(start, end)` tuples, linearly interpolated by `progress_coef` (which grows by `num_envs / total_timesteps` per step).

## 6. Algorithm style (cleanrl-style single files)

Each `train_<algo>_<task>.py` is a **self-contained single-file implementation**. Code may be duplicated across tasks of the same algorithm (e.g. `train_ppo_race.py` and `train_ppo_race_lv2.py` differ only in hyperparameters) for readability and freedom in what gets jitted. Files are split into `# region <Name>` sections in a fixed order:

1. **`# region Arguments`**: `@dataclass(frozen=True) class Args`, each field followed by a `"""docstring"""`. Runtime fields such as `batch_size` and `num_iterations` are computed in `Args.create(**kwargs)` with `dataclasses.replace`. `Args` is frozen and hashable, so it can be a `jax.jit` static argument (`static_argnames=("args",)`).
2. **`# region MakeEnvs`**: `make_jitted_envs(num_envs, jax_device, coefs/args, ...)` creates the env and applies the wrappers.
3. **`# region Utils`**: `@flax.struct.dataclass class RolloutData` (observations / actions / rewards / dones / terminations / values / next_values / sum_rewards / ...; `dones` is the current step's `terminated | truncated`), stacked as the output of `lax.scan`.
4. **Algorithm core** (pure functions, each `@functools.partial(jax.jit, static_argnames=("args",))`):
   - PPO: `collect_rollout` (also computes `V(final_obs)` every step) → `compute_gae` (reverse `lax.scan`, δ = r + γ(1−term)V(s′) − V(s), A = δ + γλ(1−done)A′) → `update_policy` (two nested `lax.scan`s over epochs and minibatches, shuffled with `jax.random.permutation`).
   - BPTT: `update_policy` defines `collect_rollout` (`lax.scan` over `num_steps`) and `policy_loss_fn` inside, and takes `jax.value_and_grad` of the whole rollout -- gradients flow through the env steps.
   - SHAC: BPTT-style policy update plus a terminal value term (differentiable `V(final_obs)` bootstrapped at episode ends and at the end of the window, 0 when `terminated`); `compute_td_lambda` (reverse `lax.scan`); `update_value` (PPO-style clipped value loss).
   - TD3: `ReplayBuffer` (PyTreeNode, preallocated ring buffer, jitted `add/sample/reset`), `collect_rollout(random_action=...)`, `update_policy` (all batches sampled up front with vmap, `lax.scan` + `lax.cond` for the delayed actor update, `optax.incremental_update` for soft target updates).
5. **`# region Train`**: `train_<algo>(args, model_path, jax_device, wandb_enabled)`
   - builds the env, the lr schedule (`optax.linear_schedule` annealing) and the Agent;
   - `init_carry(seed)` creates the agent and resets the env, and is `jax.vmap`ped over `args.seed + jp.arange(num_seeds)`;
   - **the whole training loop is written as `train_fn` = `jax.lax.scan(train_iteration, carry, jp.arange(num_iterations))` and compiled ahead of time with `compile_over_seeds(train_fn, args.num_seeds, carry)`** (`rl_diffsim/utils.py`: `jax.jit(jax.vmap(...))` for several seeds; no vmap for a single seed, which saves tracing time and matches the un-vmapped numerics). Timing excludes compilation. The carry is `(envs, agent, key, next_obs, sum_rewards)`;
   - the scan stacks only the fields needed for logging (`log_data`), and wandb logging happens after training (no I/O inside jit);
   - `save_checkpoint` saves the first seed; returns `list[TrainResult]` (one per seed, with the episode returns, losses, wall time and `total_steps`).
6. **`# region Evaluate`**: `evaluate_<algo>(args, n_eval, model_path, render, plot)` with `num_envs=1` + `RecordData`, deterministic actions from `get_action_mean`, stepping in a Python loop; returns an `EvalResult` (`metrics` has `mean_rewards`, plus `pos_rmse_mm` for tracking tasks and `success_count` / `avg_lap_time_s` for racing).
7. **`# region Main`**: `main(wandb_enabled=True, train=True, n_eval=1, render=False, plot=True)` + `fire.Fire(main)`.

### Agents (`<algo>/<algo>_agent.py`)

- Networks are `flax.linen` `nn.Module`s (`@nn.compact` MLPs, `orthogonal` init, output layer `orthogonal(0.01)` + `tanh` to [-1,1]; stochastic policies add a state-independent `actor_logstd` parameter).
- `Agent` is a `struct.PyTreeNode`: `flax.training.train_state.TrainState`s (`optax.adamw(eps=1e-5)`) are pytree fields; the inference functions `get_action_sample / get_action_mean / get_action_logprob / get_value / get_q` are built as closures in `create()`, jitted and stored as static fields, and take the params explicitly: `agent.get_action_mean(agent.actor_states.params, obs)`.
- Parameter updates: `agent.replace(actor_states=agent.actor_states.apply_gradients(grads=g))`.
- Random keys are passed explicitly as `(output), new_key = fn(..., key)`.

## 7. Code conventions

- Ruff: `line-length = 110`, rules `E, F, I, D, TCH, ANN` (google docstrings, type-annotated functions); `ruff format` with double quotes and `skip-magic-trailing-comma`. CI runs `ruff check` and `ruff format --check`.
- Aliases: `import jax.numpy as jp`, `import flax.struct as struct`, `from jax import Array`, `from jax.scipy.spatial.transform import Rotation as R`.
- Functional style: no in-place mutation; use `.replace(...)`, `.at[...].set(...)`, `leaf_replace(states, mask, ...)`.
- Inside jit, avoid Python side effects and Python control flow on traced values; use `jp.where` / `lax.cond` / `lax.scan`.
- New files follow the existing structure: module docstring → imports → `# region` sections → `if __name__ == "__main__":` smoke test.

## 8. Extending

- **New algorithm**: create `rl_diffsim/<algo>/` with `<algo>_agent.py` and `train_<algo>_<task>.py`, following the §6 region structure; reuse existing envs and wrappers; add a config entry (module, train_fn, eval_fn, min_reward) to `tests/integration/test_training.py`; add the commands to the README.
- **New environment**: subclass `DroneEnv`, override `create()` (with its own `_obs/_reward/_step/_reset` closures), mark new constant fields `pytree_node=False` and dynamic fields `pytree_node=True`; add it to the parametrized list in `tests/integration/test_env.py`.
- **New wrapper**: follow the §5 template in `envs/wrappers.py` (racing-specific ones go in `wrappers_race.py`); when the spaces change, override `single_*_space` and the batched `*_space` properties.
- **Deployment**: implement a `Controller` subclass in `control/` that loads the ckpt, set `[controller] file` in `scripts/config*.toml`, check it in simulation with `scripts/sim.py`, then fly it with `scripts/deploy.py`; for onboard inference, export a C header with `scripts/export.py`.

## 9. Improvement goals

Known issues and planned improvements are tracked in [GOALS.md](GOALS.md) (by priority, P0–P5). Check it before changing related code and tick items off when done.
