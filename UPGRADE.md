# rl_diffsim 依赖升级计划

> 状态：计划（尚未执行）。编写日期 2026-12-04。
> 依据：在云端沙盒中对当前工作区代码做的两次预演——按 `pixi.lock` 精确复现的基线环境、低风险依赖升级环境、crazyflow `main` 试升级环境。

## 0. 目标、范围与原则

**目标**：把仓库的依赖升级到当前可用版本，最终升级到上游 crazyflow 最新版，并保证训练和测试能跑通。

**原则**

1. **先跑通，不调参。** 任何阶段都不改超参数，也不为了达到阈值去重新调参。
2. **分两个阶段，每个阶段独立提交、独立验收。** 先升级低风险依赖（阶段 1），跑通后再升级 crazyflow 及其连带依赖（阶段 2）。阶段 1 不通过就不进入阶段 2。
3. **只修 bug，不钻调参。** 升级后如果训练不收敛，只允许做第 5 节列出的、有明确原因的修复；仍然不行就记录现象并停止，写进汇报。
4. **每一步保持可回退。** 在独立分支上进行；`pyproject.toml` 和 `pixi.lock` 的改动单独提交，代码改动单独提交。

**不在本次范围内（不修改、不验证）**

- 部署相关的一切：pixi 的 `deploy` / `kilted` feature（`cfclient`、`drone-estimators`、ROS Kilted）、`ros_ws/`、`setup_mocap.sh`、`scripts/deploy.py`、`scripts/export.py`、`rl_diffsim/envs/real_drone_env.py`、`rl_diffsim/envs/real_race_env.py`、`rl_diffsim/control/*`。
  - 例外：如果阶段 2 删除依赖后，这些文件里的 `import` 会在 `import rl_diffsim` 或运行测试时报错，只做"能 import"的最小修改，不做任何功能验证，并在汇报中标注"未验证"。
- 调参、重新训练正式模型、更新 README 中的结果数字。
- 采用上游的新功能（body rate 控制、内置域随机化、新 contact API、传感器等）。这些列入第 7 节的后续工作。
- 性能优化。只记录吞吐量变化，不做优化。

## 1. 当前状态（基线）

### 1.1 锁定版本（`pixi.lock`，default/tests 环境）

| 包 | 锁定版本 | 备注 |
|---|---|---|
| python | 3.12.12 | `pyproject` 中为 `>=3.11.12,<3.14` |
| crazyflow | `utiasDSL/crazyflow@0.1.0b0`（提交 `d630bc0`，2025-12-19） | 上游已迁到 `learnsyslab/crazyflow` |
| drone-models / drone-controllers | 0.1.0b0 / 0.1.0b0 | |
| jax / jaxlib | 0.8.1 | 被 crazyflow 0.1.0b0 的 `jax<0.8.2` 上限卡住 |
| mujoco / mujoco-mjx | 3.4.0 | |
| flax / optax | 0.12.1 / 0.2.6 | |
| gymnasium | 1.2.2 | rl_diffsim 只用到 `spaces` |
| scipy | 1.17.0 | |
| warp-lang | 1.10.1 | 代码中没有直接 import |
| wandb | 0.23.1 | |

### 1.2 基线测试结果

在沙盒中按上表版本复现（Python 3.13，CPU）：42 个测试全部通过。训练测试（`tests/integration/test_training.py`，seed 0）的评估结果如下：

| 测试 | 基线评估值 | 阈值 |
|---|---|---|
| bptt_f8 | 981.7 | 900 |
| bptt_f8rv | 939.0 | 900（不稳定，见下） |
| bptt_rp | 191.7 | 170 |
| bptt_rprv | 434.9 | 400 |
| bptt_rt | 472.9 | 450 |
| ppo_f8 | 994.7 | 900 |
| shac_race | 693.0，过 4 道门，跑完一圈 | 600 |
| td3_rprv | 464.1 | 400 |

已知的测试不稳定：在**未升级的基线**上，`bptt_f8rv` 换 seed 1 和 2 分别得到 737.6 和 948.8，即同样会低于阈值 900。因此升级后单次 `bptt_f8rv` 失败不能直接判定为退化，需要按第 3.4 节的多 seed 规则判断。

**阶段 0 第一件事：在你本机的 pixi `tests` 环境中重新跑一次基线，以本机结果为准。** 沙盒的 Python 版本不同，数值可能略有差异。

## 2. 阶段 0：准备

1. 从当前新建的分支 `upgrade`开始。
2. 确认工作区干净，当前代码已提交。
3. 运行并保存基线：
   ```bash
   pixi run -e tests tests 2>&1 | tee upgrade_logs/phase0_baseline.log
   pixi run ruff check . && pixi run ruff format --check .
   ```
   从日志中摘出每个训练测试的 `Eval Mean Reward` / RMSE / 过门数，填入汇报的对比表。
4. 记录 `pixi list -e tests` 的输出，作为升级前的版本快照。

## 3. 阶段 1：低风险依赖升级

### 3.1 升级列表

以下组合已在沙盒中解析通过（在 `jax==0.8.1`、`mujoco==3.4.0` 和 crazyflow 0.1.0b0 保持不变的前提下）：

| 包 | 从 | 到 | 说明 |
|---|---|---|---|
| optax | 0.2.6 | 0.2.9 | 小版本。`optax.global_norm` 已弃用，改为 `optax.tree.norm` |
| flax | 0.12.1 | 0.12.6 | 在 jax 0.8.1 下能解析到的最高版本；更高的 0.12.x 需要更新的 jax，留到阶段 2 |
| wandb | 0.23.1 | 0.31.3 | 只用于日志 |
| scipy | 1.17.0 | 1.18.1 | |
| numpy | 当前锁定版本 | 2.5.x | |
| matplotlib | 当前锁定版本 | 最新 | 只用于画评估图 |
| gymnasium | 1.2.2 | 1.4.0 | 只用到 `spaces`；也是阶段 2 中 crazyflow 的最低要求，提前升级可以减少阶段 2 的变量 |
| pytest | 当前锁定版本 | 最新 | 只影响 tests 环境 |

**阶段 1 必须保持不变的包**

| 包 | 固定在 | 原因 |
|---|---|---|
| jax / jaxlib / jax[cuda12] | 0.8.1 | crazyflow 0.1.0b0 要求 `jax<0.8.2` |
| mujoco / mujoco-mjx | 3.4.0 | 沙盒中实测：crazyflow 0.1.0b0 配 mujoco 4.1 时 `bptt_rp` / `bptt_rprv` 训练测试失败，换回 3.4.0 后通过。必须显式加 `<4` 上限，防止 `pixi update` 把它带上去 |
| warp-lang | 1.10.1 | 和 MuJoCo/MJX 相关，留到阶段 2 一起处理 |
| crazyflow、drone-models、drone-controllers | 不变 | 阶段 2 处理 |
| ruff | 不变 | 新版本可能改变 lint 和格式化结果，与本次升级无关；如果要升，单独做一个提交 |
| 部署相关包 | 不变 | 不在范围内 |

### 3.2 操作步骤

1. 在 `pyproject.toml` 中加上版本约束，让 pixi 只动目标包：
   - `sim` feature：`"mujoco>=3.4,<4"`、`"mujoco-mjx>=3.4,<4"`、`"warp-lang==1.10.1"`、`"gymnasium[array-api]>=1.4"`。
   - `rl` feature：`"flax>=0.12.6"`、`"optax>=0.2.9"`、`"wandb>=0.31"`。
2. 只更新目标包，不要整体运行 `pixi update`：
   ```bash
   pixi update optax flax wandb scipy numpy matplotlib gymnasium pytest
   ```
3. 所有环境共用 `solve-group = "default"`，`deploy` 环境也会被重新求解。
   - 如果 `pixi lock` 因为 `deploy` 环境冲突而失败，**不要修改部署相关依赖**。停下来，在汇报中写明冲突的包和原因。
   - 可选的折中办法：把 `deploy` 环境暂时改为独立的 solve-group。但这属于改动部署配置，需要先得到确认。
4. 代码修改（只有一项）：把 BPTT 训练脚本里的 `optax.global_norm(...)` 改为 `optax.tree.norm(...)`，用于日志里的梯度范数。用 `grep -rn "optax.global_norm" rl_diffsim` 找出所有位置。
5. 提交：依赖变更一个提交，`global_norm` 的替换一个提交。

### 3.3 验收标准

- `pixi run -e tests tests` 全部通过。`bptt_f8rv` 按第 3.4 节的规则判断。
- 训练测试的数值和阶段 0 的基线处于同一量级；单项下降超过约 10% 的，记录下来。
- `ruff check .` 和 `ruff format --check .` 的结果与基线一致。
- `pixi lock` 能够正常求解（包括 `deploy` 环境）。

### 3.4 对不稳定测试的判定规则

单次训练测试失败时，在**同一环境**下改用 seed 1 和 2 再各跑一次：
- 3 个 seed 中至少 2 个达到阈值：判定为测试本身不稳定，不算退化，在汇报中注明。
- 否则：判定为真实退化，停下来分析。

改 seed 的方法是在一个临时脚本里调用 `Args.create(seed=...)`，再执行和 `test_training.py` 相同的训练加评估流程。**不要修改测试文件本身。**

## 4. 阶段 2：升级 crazyflow 及相关依赖

### 4.1 上游 crazyflow 的主要更新

差距：从 `d630bc0`（2025-12-19）到 `main` 的 `f33bdea`（2026-11-30），共 109 个提交。中间发布了 0.1.0、0.2.0、0.2.1、0.3.0、0.3.1、0.4.0；0.4.0 之后还有 27 个提交。不算文档和示例，约 173 个文件，+21k / −6k 行。

**物理模型和参数（会改变仿真结果）**
- #86：修正 first_principles 模型中陀螺进动项的符号。
- #132：修正 `quat_dot`（原来误按 wxyz 顺序写，crazyflow 用的是 xyzw）。仿真积分本身走 rotvec，不经过这个函数；主要影响符号（CasADi）模型。
- #134：去掉 `SimStateDeriv`，修正辛积分器。
- #129：根据新的系统辨识更新参数。cf2x_L250 质量从 31.9 g 改为 32.8 g，阻力和惯量也有修改；cf21B_500 变化很小。
- #102、#109、#120：转速和推力的 clip 修正。

**Mellinger 控制器（与真机固件对齐）**
- #156、#172：新增与 Crazyflie 固件逐项对比的 fuzzing 测试。
- #160：修正 kd_z 项。
- #162：推力 clip 改为在电机推力层面做：低于 `thrust_min` 的电机直接关闭；最大电机推力超出 `thrust_max` 时，所有电机统一减去超出量。
- #163：推力为零时重置积分器。
- #165：修正链式控制器里的重复 clip。
- #84、#94：state 控制器支持求梯度。

**API 和结构**
- #71：`drone_models` 和 `drone_controllers` 并入 crazyflow，分别变成 `crazyflow.dynamics` 和 `crazyflow.control`。
- `Physics` 改名为 `Dynamics`；`Sim(physics=, drone_model=)` 改为 `Sim(dynamics=, drone=)`；`sim.drone_model` 改为 `sim.drone`；默认机型改为 brushless 的 `cf21B_500`（#78）。
- #68：pipeline 从 tuple 改为带名字的 `OrderedDict`，提供 `crazyflow.sim.pipeline` 中的 `append_fn`、`remove_fn`、`insert_fn_before`、`replace_fn` 等函数。reset pipeline 的函数签名改为 `(data, default_data, mask)`，并且 reset 本身成为第一个名为 `reset` 的阶段。
- 新增原生的 `Control.rotor_vel` 和 `Control.body_rate`（#112）。
- 无人机 body 改名为 `"{i}:drone"`；无人机变成 MJX 中的 mocap 体（占 mocap 索引 0）；螺旋桨成为独立的 `"{i}:prop*"` body（#167）。
- #144：重写 contact API（`sim.contacts`、`contact_bodies`、忽略掩码）。
- `import crazyflow` 时要求环境变量 `SCIPY_ARRAY_API=1`；如果 scipy 已经先被 import，会直接报错。

**新功能（本次不采用，见第 7 节）**
- #105：所有动力学参数都可以按 world 做域随机化，包括质量、惯量、推力曲线、扭矩曲线、电机动力学、桨惯量、臂长、阻力，以及风扰。
- body rate 控制、sharding、SimData donation（#110）、大规模 swarm 优化、`fused_mjx_model`。
- 射线和深度传感器、IMU 示例、Gaussian splatting 可视化、地面效应和下洗气流插件、新机型 Holybro X500。

**依赖要求**
- Python ≥ 3.12；`jax>=0.7.0,!=0.10.2`（不再有上限）；`mujoco>=4.0`、`mujoco-mjx>=4.0`；`gymnasium[mujoco]>=1.4`；`scipy>=1.17`。
- 新增依赖：`casadi`、`einops`、`imageio`、`array-api-compat`、`array-api-extra`。

### 4.2 依赖变更

| 包 | 变更 | 说明 |
|---|---|---|
| crazyflow | `crazyflow @ git+https://github.com/learnsyslab/crazyflow.git@f33bdea` | 固定到具体提交，这是沙盒试升级验证过的版本。**不要用 PyPI 上的 0.4.0**：它缺少 0.4.0 之后的 MuJoCo 4 适配（#159）、contact API 重写（#144）、控制器修正（#160 至 #165），也就不是这里验证过的版本 |
| drone-models、drone-controllers | 从 `sim` feature 中删除 | 已经并入 crazyflow。部署依赖 `drone-estimators` 是否会把它们间接带进来，不在本次处理范围 |
| jax / jaxlib / jax[cuda12] | 升到最新的 0.12.x（注意排除 0.10.2） | 沙盒用 0.12.1 跑通。0.12.1 起默认把捕获的非标量常量作为输入传入（`jax_use_simplified_jaxpr_constants`），env 静态字段中的数组会受此影响，这是预期行为 |
| flax | 升到最新的 0.12.x | 沙盒为 0.12.12；linen 照常可用 |
| optax | 保持阶段 1 的 0.2.9 | |
| mujoco / mujoco-mjx | 去掉阶段 1 加的 `<4` 上限，改为 `>=4.0` | 沙盒为 4.1.0 |
| warp-lang | 先查清楚是否需要 | 代码中没有直接 import。删掉后测试如果仍然全部通过，就删除；否则升到与 mujoco 4 兼容的版本 |
| python | `pyproject` 中改为 `>=3.12,<3.14` | crazyflow 新版要求 ≥ 3.12；`requires-python` 同步修改 |

阶段 1 中关于 `deploy` 求解冲突的处理规则同样适用于这里。

### 4.3 本仓库需要随之修改的地方

第一轮只做让代码跑通的最小改动，toml 配置里的字段名暂时不改。沙盒试升级共改动 16 个文件，+102 / −70 行；对应的补丁 `crazyflow_upgrade_trial.patch` 已在对话中提供，可以参考。

**A. import 和命名**

| 旧写法 | 新写法 | 涉及位置 |
|---|---|---|
| `from crazyflow.control.control import Control` | `from crazyflow.control import Control` | 所有 env 文件 |
| `from crazyflow.sim.physics import Physics`、`from crazyflow.sim import Physics, Sim`、`from crazyflow import Control, Physics` | `from crazyflow.dynamics import Dynamics`（第一轮可以写成 `Dynamics as Physics`，减少改动） | env 文件、`scripts/utils.py` 等 |
| `from drone_models.core import load_params` | `from crazyflow.dynamics import load_params`，签名仍然是 `(dynamics, drone)`，返回 dict | env 文件 |
| `from drone_models.transform import force2pwm` | `from crazyflow.control.transform import force2pwm` | 用到的地方 |
| `from drone_controllers.mellinger.params import ForceTorqueParams` 和 `ForceTorqueParams.load(drone)` | 在 `drone_env.py` 中新增 `load_force_torque_params(drone)`，返回 `SimpleNamespace(**crazyflow.control.core.load_params("mellinger", drone)["core"])`，其中包含 `thrust_min`、`thrust_max`、`rpm2thrust` | `drone_env.create_action_space` |
| `Sim(..., drone_model=X, physics=Y)` | `Sim(..., drone=X, dynamics=Y)` | 每个 env 的 `create()` |
| `sim.drone_model` | `sim.drone` | |

**B. pipeline**

在 `drone_env.py` 中新增两个辅助函数，其余 env 统一调用它们：

```python
from crazyflow.sim.pipeline import append_fn, remove_fn


def add_reset_fn(sim: Sim, *fns: Callable) -> None:
    """Append reset randomizations with the old (data, mask) signature to the sim reset pipeline."""
    for fn in fns:
        name = getattr(fn, "__name__", None) or getattr(getattr(fn, "func", None), "__name__", "reset_fn")
        append_fn(sim.reset_pipeline, lambda data, default_data, mask, fn=fn: fn(data, mask), name=name)


def remove_controllers(sim: Sim) -> None:
    """Remove the onboard controller stages to command rotor velocities directly."""
    for name in ("state_controller", "attitude_controller", "force_torque_controller"):
        if name in sim.step_pipeline:
            remove_fn(sim.step_pipeline, name)
```

| 旧写法 | 新写法 |
|---|---|
| `sim.reset_pipeline += (fn1, fn2)` | `add_reset_fn(sim, fn1, fn2)` |
| `sim.reset_pipeline = sim.reset_pipeline + (build_reset_fn(randomizations),)`（`race_utils.py`） | `add_reset_fn(sim, build_reset_fn(randomizations))` |
| `sim.step_pipeline = sim.step_pipeline[2:]`（rotor_vel 模式下删掉控制器） | `remove_controllers(sim)`。第一轮先用这个。原生的 `Control.rotor_vel` 是更好的写法，但会改变 `_apply_action` 写入的字段，放到后续工作中 |
| `sim.step_pipeline = sim.step_pipeline[:-1]`（删掉 `clip_floor_pos`） | `remove_fn(sim.step_pipeline, "clip_floor_pos")` |
| `sim.step_pipeline[:2] + (disturbance_fn,) + sim.step_pipeline[2:]` | `insert_fn_before(sim.step_pipeline, "clip_rotor_vel_cmd", disturbance_fn, name="disturbance")`，即仍然插在控制器之后、积分之前 |

新版的 step pipeline 中，在 `integration` 之前多了一个 `clip_rotor_vel_cmd` 阶段，会把转速指令 clip 到 `[0, rpm_max]`。按当前的动作空间上下界不会触发这个 clip，但仍需留意。

**C. 竞速环境**

1. `race_utils.py` 和 `drone_race_env.py`：把 body 名 `f"drone:{i}"` 改为 `f"{i}:drone"`。
2. **必须修复的潜在 bug（`drone_race_env.py` 的 `_step_race`）**：
   ```python
   # 旧：gates_pos 已经按 gate_mj_ids 取过一次，这里又用 mocap id 去索引它
   gate_ids = race_data.gate_mj_ids[race_data.target_gate % n_gates]
   gate_pos = gates_pos[jp.arange(gates_pos.shape[0])[:, None], gate_ids]
   gate_quat = gates_quat[jp.arange(gates_quat.shape[0])[:, None], gate_ids]
   # 新：直接用门的下标
   gate_idx = race_data.target_gate % n_gates
   gate_pos = gates_pos[jp.arange(gates_pos.shape[0])[:, None], gate_idx]
   gate_quat = gates_quat[jp.arange(gates_quat.shape[0])[:, None], gate_idx]
   ```
   旧版 crazyflow 中门的 mocap id 恰好是 0 到 3，和数组下标一致，所以问题一直没有暴露；新版中无人机占了 mocap 索引 0，门的 id 整体后移一位，过门检测就会检查错误的门。沙盒实测：修复前，旧版训练的 SHAC 策略在新环境里只得 21 分；修复后得 625 分并跑完一圈。
   **这一项在阶段 0 或阶段 1 就可以作为独立提交先合入**：对旧版 crazyflow 行为完全不变，在旧环境下跑一次 `shac_race` 确认即可。
3. 碰撞掩码：螺旋桨现在是独立的 `"{i}:prop*"` body，而 `load_contact_masks` 只统计了 `"{i}:drone"` 这一个 body 的 geom。第一轮保持原样，但要在汇报中记录"螺旋桨与门和障碍物的碰撞目前不计入"。

**D. 测试和其他**

- `tests/integration/test_env.py` 中依赖旧 API 的地方，同步修改 body 名和 import。
- 确保所有入口文件都**先 import crazyflow**（或 `rl_diffsim`），再 import scipy。`rl_diffsim/__init__.py` 目前满足这个顺序；直接 `import scipy` 的脚本或测试要检查一遍。
- 部署相关文件（`rl_diffsim/control/*`、`real_*_env.py`）只修到能 import 为止，见第 0 节的例外说明。沙盒中这些文件只改了 import 和 `Sim` 的参数名就能正常 import；`rotvel_mellinger.py` 中 `build_control_fns` 现在返回 `(name, fn)` 二元组，需要改成 `tuple(fn for _, fn in build_control_fns(...))`。

### 4.4 执行顺序

1. 修改依赖，执行 `pixi lock` 和 `pixi install -e tests`，提交依赖变更。
2. 按第 4.3 节的 A 到 D 做机械修改，直到 `python -c "import rl_diffsim.envs.drone_race_env, rl_diffsim.envs.figure_8_env"` 能正常 import。
3. 跑不需要训练的测试：
   ```bash
   pixi run -e tests pytest tests --deselect tests/integration/test_training.py
   ```
   必须全部通过（沙盒中 34 个测试全部通过）。
4. 跑训练测试 `pytest tests/integration/test_training.py -rA`，失败项按第 3.4 节判定。
5. 失败项如果判定为真实退化，进入第 5 节处理。
6. 运行 `ruff check`、`ruff format --check`，提交代码。

### 4.5 预期结果（来自沙盒试升级）

| 测试 | 基线 | 试升级（已修门索引 bug） | 判断 |
|---|---|---|---|
| 非训练测试（34 个） | 全部通过 | 全部通过 | 正常 |
| bptt_f8 / rp / rprv / rt | 981.7 / 191.7 / 434.9 / 472.9 | 954.3 / 197.5 / 440.7 / 471.6 | 正常 |
| ppo_f8 / td3_rprv | 994.7 / 464.1 | 994.5 / 495.0 | 正常 |
| bptt_f8rv | 939.0 | 815.7 | 测试本身不稳定；按第 3.4 节判定，seed 1 和 2 分别为 839.9 和 787.5 |
| shac_race | 693，过 4 道门 | 339，过 3 道门；seed 1 到 3 为 68 到 277，均未跑完一圈 | **真实退化**，预计需要第 5 节的修复 1 |

其他已经观察到的变化：
- 同样的姿态指令下，控制器响应不同（角速度和转速轨迹有明显差异），随机动作下 episode 明显更长。
- CPU 吞吐量：figure8 提升约 35%，竞速下降约 30%（512 个环境）。只做记录，不做处理。

## 5. 训练不收敛时允许的修复（有界）

只有在第 3.4 节判定为真实退化时才进入这一节。每项修复只做一次，用 3 个 seed 的短训练（即 `test_training` 的配置）验证；仍然不行就停止并记录。**不改任何超参数。**

### 修复 1：控制器推力饱和处的梯度截断（针对 shac_race，可能也影响 BPTT 竞速）

- **现象**：沙盒中，对 20 步 rollout 末端位置求梯度。在推力 0.75、横滚 0.5 这种激进机动下，新版对第一步动作的梯度全部为 0，而旧版是 0.18；不饱和时两版的梯度几乎相同。
- **原因**：新版 `control_force_torque2rotor_vel` 中，当最大电机推力超过 `thrust_max` 时，所有电机统一减去超出量（`excess`）。这样一来，总推力对推力指令的导数恰好为 0；低于 `thrust_min` 的电机直接被 `where` 置零，同样没有梯度。旧版是对每个电机单独 clip，没被 clip 的电机仍然保留梯度。
- **修复方案**：在 rl_diffsim 中实现一个 straight-through 版本的 `force_torque_controller` 阶段：前向计算与上游完全一致，反向时让 clip 部分的梯度直接通过（`x + jax.lax.stop_gradient(clipped - x)`）。做法是复制 `crazyflow/sim/sim.py` 中 `force_torque_controller` 阶段对应的函数，以及 `crazyflow/control/mellinger/control.py` 中的电机分配函数，只把其中的 `where` / `clip` 改成 STE 形式。然后在创建 env 后，用 `crazyflow.sim.pipeline.replace_fn(sim.step_pipeline, ste_fn, name="force_torque_controller")` 替换掉原来的阶段。只在竞速 env 上启用，或者做成一个 env 参数，默认开启。
- **验证**：重跑上面的梯度对比，饱和区的梯度应该不再为 0；再按 3 个 seed 跑 `shac_race`。
- **判定**：3 个 seed 中至少 2 个达到阈值，或者明显回到基线量级（能跑完一圈），就算修复成功；否则停止，记录结果。

### 修复 2：检查明显的语义 bug（任何任务退化时都适用，只做检查）

按以下顺序检查，确认有问题才修：
1. 按 mocap id 或 body 名做索引的地方，是否还有和门索引 bug 同类的问题。用 `grep -n "mj_ids\[\|mocap_ids\[\|body(" rl_diffsim/envs` 查找。
2. reset pipeline 中旧 reset 函数是否都已经通过 `add_reset_fn` 注册，并且 mask 的语义正确：每个环境在 reset 之后的位置、`steps`、`target_gate` 都应回到初值。
3. 动作空间的上下界与新的 `clip_rotor_vel_cmd` 范围、新的 `thrust_min` / `thrust_max` 是否一致。

**禁止的做法**：修改学习率、horizon、奖励系数、网络结构、`max_grad_norm` 等超参数；修改测试阈值；为了让测试通过而改 seed。

## 6. 完成后的汇报内容

全部做完后（或者在某一步按规则停止时），写一份汇报，包含以下内容：

1. **执行到了哪一步**：阶段 1 和阶段 2 是否完成；如果中途停止，停在了哪一步、原因是什么。
2. **版本对比表**：升级前和升级后各个包的版本，摘自 `pixi list -e tests`。
3. **代码改动摘要**：按文件列出，标明哪些是机械迁移、哪些是 bug 修复、哪些部署文件只改到能 import（未验证）。
4. **测试结果表**：基线、阶段 1、阶段 2 三列；对每个失败项写明第 3.4 节的多 seed 判定结果。
5. **第 5 节修复的结果**：做了哪些修复，修复前后的对比数据。
6. **未解决的问题和风险**：例如螺旋桨碰撞没有计入、吞吐量变化、`deploy` 环境的求解情况、哪些部署文件未经验证。
7. **建议的下一步**：从第 7 节里挑出优先级最高的事项。

## 7. 后续工作（本次不做）

- 把 config 和代码里的 `physics` / `drone_model` 字段统一改名为 `dynamics` / `drone`。
- rotor_vel 任务改用原生的 `Control.rotor_vel`；评估是否引入 `Control.body_rate`（CTBR）作为新的动作接口。
- 用上游内置的按 world 域随机化替代或扩充 `randomize.py`。
- 碰撞检测改用新的 contact API，并把螺旋桨计入碰撞。
- 针对新的动力学和控制器重新调参，重训所有任务，更新 README 中的结果。
- 解决测试不稳定的问题：训练测试改为多 seed 取中位数，或者放宽阈值。
- 部署链路升级：`drone-estimators`、`cfclient`、ROS，并做真机验证。
- 竞速环境的吞吐量下降：尝试 `fused_mjx_model`；在 GPU 上测一下实际影响。
- 在 wandb 的 config 中记录 crazyflow 的版本（提交哈希），避免跨版本比较结果。
