# K1 Humanoid Mission Race — RL Term Project

Teach the **ROBOTIS AI Sapiens K1 Rev.1** humanoid to finish an obstacle course in simulation as fast and as cleanly as you can.
The course runs in [MuJoCo](https://mujoco.org) through [mjlab](https://github.com/mujocolab/mjlab) 1.2.0.

![one lap: rough terrain, stairs, zig-zag and goal, low hurdles](mission/docs/course_run.gif)

*One lap by the reference driver, each section time-lapsed (the speed-up is shown in each panel). Record your own with `python scripts/record_video.py`.*

> **Basis.** This course was built and tuned around the K1 velocity-tracking walking policy of
> [`cyclo_mjlab_locomotion`](https://github.com/moon0108/cyclo_mjlab_locomotion) (ROBOTIS, Apache-2.0).
> That policy was trained with [ROBOTIS `cyclo_mjlab`](https://github.com/ROBOTIS-GIT/cyclo_mjlab) on mjlab 1.2 / MuJoCo 3.5, and exported to ONNX for that project's browser demo.
> The stairs variant (`Cyclo-Velocity-Loco-Stairs-K1-Rev1-v0`) was used to drive the reference laps, so its input and output define the default interface below ([architecture](#how-the-pieces-fit-together), [policy I/O](#policy-inputs-and-outputs)).
> (It is not one of the ROBOTIS example deployment policies shipped in `ai_sapiens_sim2real`.)
> **Policy files are not included in this repository.** You train your own (see [Bring your own policy](#5-bring-your-own-policy)).

![course, perspective view](mission/docs/course_persp.png)

---

## 1. Quick start

Requirements: Linux, an NVIDIA GPU with a recent driver, and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/lab-dream/kw_rl_termprj_2026.git
cd kw_rl_termprj_2026
./setup.sh                 # once: creates .venv (Python 3.11) with pinned packages
source activate.sh         # every new terminal: activates .venv, cd mission/

python -m pytest -q tests  # course geometry tests (no policy needed)
```

Driving the robot needs a walking policy. Put your exported actor at `policies/k1_stairs.onnx` (the default path), or pass it on the command line (see [Bring your own policy](#5-bring-your-own-policy)):

```bash
python scripts/run_course.py                           # reference driver + policies/k1_stairs.onnx, MuJoCo viewer
python scripts/run_course.py --teleop                  # drive it yourself
```

Common variations:

```bash
python scripts/run_course.py --onnx path/to/actor.onnx                 # your exported actor
python scripts/run_course.py --checkpoint-file logs/.../model_XXXX.pt   # your rsl_rl checkpoint
python scripts/run_course.py --policy my_policy.py:make_policy           # any Python policy
python scripts/run_course.py --driver my_driver.py:make_driver           # your own driver
python scripts/run_course.py --no-viewer --runs 16 --fall respawn       # headless statistics
python scripts/record_video.py --onnx path/to/actor.onnx               # record a lap as a GIF (offscreen)
```

Every finished run is appended to `mission/logs/course_runs.csv`.

### Controls

| Where | Key | Action |
|---|---|---|
| MuJoCo viewer | `R` | **Respawn**: stand the robot up in its default pose where it fell (counted) |
| MuJoCo viewer | `Enter` | Reset and start a new run |
| MuJoCo viewer | `Space` / `-` `=` | Pause / slow down / speed up |
| MuJoCo viewer | mouse | Move the camera; double-click a body and Ctrl+drag to push it |
| K1 Teleop window (`--teleop`) | `W`/`↑` (+`Shift`) | Forward (faster) |
| | `A` / `D` | Strafe left / right |
| | `Q` / `E`, `←` / `→` | Turn left / right |
| | `Space` | Stop |
| | `R` | Respawn |

With `--teleop`, click the **K1 Teleop** window first, then hold the keys.
There is no backward key because the reference walking policy was only trained to walk forward.

### On-screen scoreboard

The top-right corner of the MuJoCo viewer always shows:

```
Lap time        42.18 s
Status          RUNNING  CP 2/4
Goal            no
Wall hits       1
Respawns (R)    0
```

The top-left corner shows simulation status (speed, real-time factor).

---

## 2. Project layout

```
kw_rl_termprj_2026/
├── setup.sh, activate.sh       environment setup / activation
├── requirements.lock.txt       pinned packages (installed by setup.sh)
├── policies/                   put policy files here (not in git; see policies/README.md)
├── mission/                    the course (Python package k1_course)
│   ├── src/k1_course/
│   │   ├── course_cfg.py         map: every dimension of the course      [OPEN]
│   │   ├── terrain.py            map: builds the course geometry         [OPEN]
│   │   ├── env_cfg.py            env config (obs, sensors, ball, ...)    [OPEN, two PROTECTED blocks]
│   │   ├── controller.py         control loop, CourseState, Driver       [OPEN]
│   │   ├── follower.py           reference driver (scripted)             [OPEN]
│   │   ├── teleop.py             keyboard driver                         [OPEN]
│   │   ├── policy.py             ONNX / checkpoint / custom policy loaders [OPEN]
│   │   ├── referee.py            scoring: wall hits, falls, respawn      [PROTECTED]
│   │   ├── lap_timer.py          scoring: lap timing, checkpoints, CSV   [PROTECTED]
│   │   └── viewer.py             viewer + scoreboard                     [PROTECTED, extensible]
│   ├── scripts/                  run_course.py, record_video.py, render_course.py, measure_robot.py
│   ├── examples/                 switch_policy.py, straight_driver.py
│   ├── tests/                    course geometry tests
│   └── docs/                     course images and the lap video
├── tools/                      play_onnx.py, teleop_onnx.py (policy on its training terrain)
└── third_party/                upstream framework, robot model, training tasks
    ├── cyclo_mjlab/              ROBOTIS framework on mjlab + K1 Rev.1 model  [PROTECTED]
    └── cyclo_mjlab_locomotion/   K1 velocity tasks (flat, stairs) used for the pretrained policies
```

Each source file starts with an `[OPEN]` or `[PROTECTED]` note that says what may be changed.

### How the pieces fit together

```mermaid
flowchart LR
  subgraph SIM["Simulation: mjlab env (MuJoCo Warp, physics 200 Hz)"]
    ROBOT["K1 Rev.1<br/>23 position-controlled joints"]
    COURSE["Course<br/>terrain, walls, ball, goal"]
  end
  subgraph CTRL["CourseController (50 Hz)"]
    REF["Referee<br/>lap timer, wall hits, falls, respawn<br/>[PROTECTED]"]
    DRV["Driver<br/>reference follower / teleop / yours"]
    OBS["obs['actor'] (80)"]
    POL["Locomotion policy<br/>ONNX / .pt / yours"]
  end
  SIM -- "CourseState: pose, ball, lap status" --> DRV
  SIM -- "IMU gyro, gravity, joint pos/vel" --> OBS
  DRV -- "command (vx, vy, wz)" --> OBS
  OBS --> POL
  POL -- "23 joint position offsets" --> ROBOT
  POL -. "previous action" .-> OBS
  SIM -. "contacts, poses" .-> REF
  REF -- "scoreboard, CSV" --> HUD["Viewer / logs/course_runs.csv"]
```

The driver decides **where** to go (a body-velocity command); the locomotion policy decides **how** to move the legs to follow that command.
You may replace either one, or both, e.g. with a single end-to-end policy.

### How one control step works

```
CourseController(obs)                         every 0.02 s (50 Hz)
 ├─ referee.step()        lap timer, wall hits, falls, respawn requests   [PROTECTED]
 ├─ driver.command(state) -> (vx, vy, wz)    follower / teleop / yours    [OPEN]
 ├─ write the command into obs["actor"] and the command term
 └─ policy(obs) -> 23 joint targets           ONNX / checkpoint / yours   [OPEN]
```

---

## 3. The mission

### Course map

![course, top view](mission/docs/course_top.png)

The robot spawns at the bottom-left corner facing east. It drives the square loop **counter-clockwise** and then leaves south through the **stem**, so the route is a "P".

### Coordinates

All positions below are in the **course frame**: metres, x = east, y = north, z = up, origin = spawn point.
This is the frame used by `CourseState`, `CourseCfg` and the CSV log.
The course frame is the MuJoCo **world frame** shifted by the env origin `(-4.667, -3.564, 0)`:

```
world = course + (-4.667, -3.564, 0)        # in code: pos_course = pos_w - env.scene.env_origins
```

### Global dimensions

| Item | Value |
|---|---|
| Loop centreline | square (0,0) → (L,0) → (L,L) → (0,L), **L = 9.333 m** |
| Corridor width | **1.19 m** (3 × K1 shoulder width + one more); soccer corridor **2.74 m** |
| Walls and central block | height **1.5 m**, thickness 0.10 m, semi-transparent |
| Stem | x = 0, from y = 0 down to y = −5.0 |
| Floor | flat z = 0 except the rough section and the stairs |
| Robot (default pose) | 1.33 m tall, 0.48 m wide (arms), 0.28 m deep |

### Sections in driving order

#### 1. Rough terrain — bottom side (y = 0), driving +x

![rough terrain](mission/docs/section_1_rough.png)

| Item | Value |
|---|---|
| Extent | x 1.40 → 8.33 (world x −3.27 → 3.67), full corridor width |
| Layout | rocks (x 1.40–3.13) → cross-slope banks (3.13–6.60) → rocks (6.60–8.33), one heightfield |
| Rocks | 157 dome rocks, 3–5 cm (first zone) and 3–6 cm (last zone) high, 4–10 cm radius; small 1.5–3.5 cm rocks on the banks |
| Banks | tilted **8°** across the track: first the robot's left side is low, then the right side; 0.5–1.0 m smooth twists between them |
| Other | ±1 cm ground noise everywhere; fixed seed, so every run sees the same terrain |

#### 2. Stairs — right side (x = L = 9.33), driving +y

![stairs](mission/docs/section_2_stairs.png)

| Item | Value |
|---|---|
| Steps | 6 up, a 1.5 m platform, 6 down; **step height 0.11 m**, tread 0.30 m, full corridor width |
| Positions | up-steps start at y = 1.56, platform y 3.06–4.86 at z = 0.66 m, last step ends at y = 6.36 (world y −2.01 → 2.79) |

#### 3. Soccer — top side, driving −x (corridor y 8.74 → 11.48, 2.74 m wide)

![zig-zag walls](mission/docs/section_3_zigzag.png)

**Zig-zag walls.** Four 1.5 m high walls stick into the corridor. They alternate between the outer wall (the robot's right) and the central block (the robot's left), and each leaves a 1.19 m gap.

| Wall | x (world x) | Attached to | Free gap centre y |
|---|---|---|---|
| 1 | 7.47 (2.80) | outer wall (right) | 9.33 |
| 2 | 5.99 (1.32) | central block (left) | 10.88 |
| 3 | 4.51 (−0.16) | outer wall (right) | 9.33 |
| 4 | 3.03 (−1.64) | central block (left) | 10.88 |

![ball and goal](mission/docs/section_3_goal.png)

| Item | Course frame | World frame | Notes |
|---|---|---|---|
| **Ball** start | **(1.20, 10.11)** | (−3.47, 6.54) | On the corridor centreline. Diameter 0.22 m, 0.43 kg, hollow. |
| **Goal** centre | **x = 1.20**, goal line y = 11.48 | x −3.47, y 7.91 | In the north wall, opening south, straight ahead of the ball. Mouth 0.60 m wide and 0.40 m high, 0.60 m deep. |

The goal counts when the whole ball is past the goal line between the posts.

#### 4. Low hurdles — left side (x = 0), driving −y

![low hurdles](mission/docs/section_4_hurdles.png)

| Item | Value |
|---|---|
| Hurdles | 3, **0.143 m** high, 0.10 m thick, full corridor width |
| Positions | y = 7.00, 5.06, 3.11 (world y 3.44, 1.49, −0.45) |

#### 5. Bonus — stem (x = 0), driving −y

![bonus hurdle](mission/docs/section_5_bonus.png)

| Item | Value |
|---|---|
| Lap line (green) | y = −1.0 (world y −4.56) |
| High hurdle (red) | **0.35 m** high (≈ K1 knee height) at y = −2.0 (world y −5.56) |
| Bonus finish (yellow) | y = −3.5 (world y −7.06) |

See [Bonus mission](#bonus-mission-not-part-of-the-lap-time) below: this part is **not** included in the lap time.

### Timing and checkpoints

| Event | Condition |
|---|---|
| Lap clock starts | robot root crosses **x = 1.0** heading east (green line) |
| CP1 rough terrain | x > 8.33 on the bottom side |
| CP2 stairs | y > 6.76 on the right side |
| CP3 goal | the ball is in the goal (it may be scored any time before) |
| CP4 low hurdles | y < 2.11 on the left side |
| **Lap finish** | all four checkpoints, then cross **y = −1.0** in the stem (green line) |

The **lap time** is simulation time from the start line to the lap line, so it does not depend on your computer's speed.

### Bonus mission (not part of the lap time)

After the lap line, the robot may continue south over the **0.35 m high hurdle** and cross the **bonus finish line at y = −3.5** (yellow line) within 40 s.
This is **purely a bonus**. It is **not** included in the lap time, and failing it does not affect the lap result.

### Wall hits, falls and respawns

* **Wall hits**: every new contact between any part of the robot and a wall counts as one hit. Walls are the outer walls, the central block, the zig-zag walls and the goal frame. The floor, rough terrain, stairs, hurdles and the ball never count. Contacts less than 0.3 s apart count once. Hits are counted until the lap line.
* **Falls**: the robot counts as fallen when its root drops below 0.45 m above the local ground or the torso tilts more than 70°. In the viewer the run continues and the robot stays down until you press `R`.
* **Respawn (`R`)**: puts the robot back in its default standing pose at the nearest free spot, facing the same way. If it fell on a hurdle or a zig-zag wall, it reappears on the near side, so it has to cross the obstacle again. Every respawn is counted.
* A run is **DNF** if a checkpoint is missed at the lap line or the lap takes longer than 600 s. In headless runs it is also DNF when the robot makes no progress for 40 s, or when it falls with `--fall dnf`.

Lap time, wall hits and respawns are all shown on screen and written to the CSV.
How wall hits and respawns are weighted in grading is announced separately.

### Reference result (scripted driver + the `cyclo_mjlab_locomotion` stairs policy)

Measured with `python scripts/run_course.py --no-viewer --runs 16 --fall respawn` (auto-respawn after 1 s on the ground):

| Laps completed | Goals | Lap time | Wall hits / run | Respawns / run | Bonus |
|---|---|---|---|---|---|
| 10/16 | 10/16 | 120.1 ± 15.2 s (min 104.7) | 4.8 (max 16) | 0.8 (max 5) | 0/16 |

The reference driver is deliberately simple. Known weak spots that you can beat:

* It wobbles over the 0.143 m hurdles: most wall hits and falls happen there.
* It stops under the ball, turns in place and steps up behind it before pushing, which is slow (≈ 40 s for the soccer section). The push still misses the goal often (6 of the 16 runs above; every failed lap failed there).
* It cannot clear the 0.35 m bonus hurdle; that policy was never trained for it.

---

## 4. What you may change

### Do not modify (`[PROTECTED]`)

| File / directory | Why |
|---|---|
| `mission/src/k1_course/referee.py` | Scoring: wall hits, falls, respawn behaviour |
| `mission/src/k1_course/lap_timer.py` | Scoring: lap clock, checkpoints, CSV format |
| `mission/src/k1_course/viewer.py` | The scoreboard and the `R` key. Add your own text and keys through the constructor (`extra_hud=`, `key_callback=`) instead of editing it. |
| The two `[PROTECTED]` blocks in `mission/src/k1_course/env_cfg.py` | Wall-contact sensor and episode timing used by the referee |
| `third_party/cyclo_mjlab/` (includes the K1 robot model) | Every team must use the same robot and simulator |
| Pinned simulator packages in `requirements.lock.txt` (`mujoco`, `mujoco-warp`, `warp-lang`, `mjlab`) | Same physics for everyone |

### Free to change

**Everything else.** That includes the map files (`course_cfg.py`, `terrain.py`), which you can use to build training terrains such as a corridor with zig-zag walls or a hurdle row.
Official evaluation always uses the default `CourseCfg()`.

Examples of what is welcome:

* train new policies (your own tasks, rewards, curricula, terrains);
* use several policies and switch or blend between them;
* write your own driver, state machine or planner, or a learned high-level policy;
* add your own GUI: a separate window, plots, or extra text in the viewer;
* add sensors or observations for your own policies;
* add packages to the environment (keep the pinned simulator versions).

### Plug-in points

| You want to … | Do this |
|---|---|
| Run your **own policy** | `--onnx actor.onnx`, `--checkpoint-file model.pt`, or `--policy file.py:make_policy` where `make_policy(env, device)` returns `policy(obs) -> actions` (see `examples/switch_policy.py`) |
| Use **several policies** | Wrap them in one callable; `examples/switch_policy.py` switches between two ONNX files by course section |
| Write your **own driver** | `--driver file.py:make_driver` where `make_driver(course, env_id)` returns an object with `reset()` and `command(state) -> (vx, vy, wz)` (see `examples/straight_driver.py`) |
| Show **your own info** in the viewer | `CourseViewer(env, ctrl, referee, extra_hud=lambda i: [("mode", "kick")])`, shown bottom-left |
| Add **keys** in the viewer | `CourseViewer(..., key_callback=fn)`; `fn(keycode)` runs on the viewer thread |
| Read **scores** from your code | `referee.timers[i]` (`status`, `lap_time`, `wall_hits`, `respawns`, `goal_scored`), `referee.hud(i)` |
| Change the **map** for training | `CourseCfg(...)`, e.g. `CourseCfg(low_hurdle_height=0.2, fin_x=())` |

`CourseState` (what a driver receives every step): `env_id, t, dt, x, y, z, yaw, ball_x, ball_y, lap_status, checkpoints`, all in the course frame.

## 5. Bring your own policy

Policy files are not distributed with this repository: `policies/*.onnx` and `*.pt` are git-ignored.
Train your own policy (or use one handed out by the instructor) and connect it in one of these ways:

| Policy format | Where to put it | How to run it |
|---|---|---|
| Exported ONNX actor | `policies/k1_stairs.onnx` | `python scripts/run_course.py` (the default path) |
| Exported ONNX actor, any name | `policies/<name>.onnx` (or anywhere) | `python scripts/run_course.py --onnx ../policies/<name>.onnx` |
| rsl_rl checkpoint (`model_<it>.pt`) | anywhere, e.g. `policies/` or your `logs/` folder | `--checkpoint-file path/model_<it>.pt [--checkpoint-task <task id>]` |
| Anything else (several policies, a switch, extra inputs, …) | your own Python file | `--policy my_policy.py:make_policy` with `make_policy(env, device) -> policy(obs) -> actions` |

The same options work for `scripts/record_video.py`, and `tools/play_onnx.py --onnx` plays an ONNX actor on its training terrain.
`examples/switch_policy.py` shows a custom policy that uses two ONNX files (`policies/k1_flat.onnx` on flat ground, `policies/k1_stairs.onnx` on rough terrain and stairs).

### Policy inputs and outputs

This is the interface of the stairs walking policy the course was built around, and of every policy trained with the `Cyclo-Velocity-Loco-*-K1-Rev1-v0` tasks.
If your policy uses the same interface, it plugs in directly.

**Input**: `obs["actor"]`, shape `(num_envs, 80)`, float32, one control step (no history)

| obs slice | Term | Size | Source |
|---|---|---|---|
| 0–2 | base angular velocity | 3 | IMU gyro on the pelvis |
| 3–5 | projected gravity | 3 | gravity direction in the base frame |
| 6–8 | velocity command (vx, vy, wz) | 3 | written by the controller from the driver |
| 9–10 | gait phase (sin, cos), period 0.6 s | 2 | clock from episode time; (0, 0) while the command is near zero (speed + turn rate < 0.1) |
| 11–33 | joint positions − default pose | 23 | joint encoders |
| 34–56 | joint velocities | 23 | joint encoders |
| 57–79 | previous action | 23 | last policy output |

**Output**: actions, shape `(num_envs, 23)`. These are joint position offsets from the default standing pose.
The joint target is `default_pos + scale * action`, with per-joint scales in `K1_REV1_ACTION_SCALE` (`third_party/cyclo_mjlab/source/assets/robots/robotis_k1/k1_rev1.py`).
Each joint's PD position controller tracks that target.

Joint order: left leg (hip pitch, hip roll, hip yaw, knee, ankle pitch, ankle roll), right leg (same order), waist yaw, left arm (shoulder pitch, shoulder roll, shoulder yaw, elbow, wrist roll), right arm (same order).

**Timing**: the policy runs at 50 Hz (`step_dt` 0.02 s); physics runs at 200 Hz (decimation 4).

**Command ranges in training**: vx 0 to 1.5 m/s (forward only; the stairs columns used 0.3 to 0.8 m/s), vy ±0.5 m/s, wz ±1 rad/s.
Commands outside these ranges were never seen in training.

A policy trained on your own task may use a different observation set.
In that case, build your env config on top of `make_course_env_cfg()` so that the course produces the same observations your policy was trained with, and load it with `--policy`.

### Training

The walking tasks live in `third_party/cyclo_mjlab_locomotion`. Run from that directory:

```bash
cd ../third_party/cyclo_mjlab_locomotion
python scripts/train.py Cyclo-Velocity-Loco-Stairs-K1-Rev1-v0 --env.scene.num-envs 2048
python scripts/play.py  Cyclo-Velocity-Loco-Stairs-K1-Rev1-v0 \
  --checkpoint-file logs/rsl_rl/k1_velocity_stairs/<run>/model_<iteration>.pt --num-envs 1
```

Checkpoints are saved under `logs/rsl_rl/<experiment>/<run>/model_<iteration>.pt`.
`play.py` also writes `exported/policy.onnx` next to the checkpoint (`--export-only True` skips the viewer).
Copy that file to `policies/` and run it on the course:

```bash
cp logs/rsl_rl/k1_velocity_stairs/<run>/exported/policy.onnx ../../policies/k1_stairs.onnx
cd ../../mission && python scripts/run_course.py
```

To train for course sections, register your own task built from these configs, e.g. one that uses `CourseTerrainCfg` or your own terrain.
Then run the result with `--checkpoint-file ... --checkpoint-task <your task id>`.

---

## 6. Define your problem first

Rather than tuning blindly, state for each improvement **what the problem is, what you claim will fix it, and what evidence shows it worked**.
Your report should be built from such chains.

| | Example 1 | Example 2 |
|---|---|---|
| **Problem** | The robot should never touch a wall. | We want to combine several policies, but the robot falls while switching between them. |
| **Hypothesis / claim** | If we train in a separate environment with a penalty for getting close to walls, the robot will stay clear of them. | Adding a dedicated transition policy that takes over during the switch will prevent the falls. |
| **Evidence** | We tried it: over N runs the wall-hit count dropped to 0 (CSV log, videos). | We tried it: falls during switching dropped from X/N to Y/N. |

Good evidence is measurable and repeatable.
Use `--no-viewer --runs N` and compare the CSV before and after the change.

---

## 7. Troubleshooting

| Symptom | Fix |
|---|---|
| `No display found` | Run from a desktop session, or use `--no-viewer` |
| Keys do nothing with `--teleop` | Click the **K1 Teleop** window first |
| `R` does nothing | Click the MuJoCo viewer window first (or press `R` in the Teleop window) |
| Packages from conda or ROS leak in | Always `source activate.sh`; it deactivates conda and clears `PYTHONPATH` |
| Slow simulation | Check the top-left real-time factor; close other GPU applications |
| `ONNX policy not found` | Put a policy at `policies/k1_stairs.onnx` or pass `--onnx` / `--checkpoint-file` / `--policy` |

## License

The course code (`mission/`, `tools/`) is provided for the course. Upstream components keep their own licenses: see `third_party/*/LICENSE`, `NOTICE` and `THIRD_PARTY_LICENSES.md`.
The walking policy the course was built around comes from [`cyclo_mjlab_locomotion`](https://github.com/moon0108/cyclo_mjlab_locomotion) (Copyright ROBOTIS CO., LTD., Apache-2.0); it is not redistributed here.

## Verified Demo Environment

새로운 가상환경에서 setup.sh를 실행하여 의존성을 설치하고,
자동 주행 및 수동 조작이 정상적으로 실행되는 것을 검증했습니다.

### Required Model and Configuration

- models/actor_1216_7400_verified.ts
- configs/cyclo_1216_env.yaml
- configs/cyclo_1216_sim2real.yaml

위 파일들은 CNN 정책 추론과 Sim-to-Sim 관절 제어 설정에 사용됩니다.
run_demo.sh에서 필요한 환경 변수를 자동으로 설정합니다.

RTX 5060 Ti 환경에서 설치 및 실행을 검증했으며,
RTX 3060 환경에서는 NVIDIA 드라이버 및 CUDA 호환성 확인이 필요합니다.

Note: 정상적인 시연 환경 실행을 확인하였으나,
레퍼런스 코스 전체 완주에는 실패하였습니다.
