# Microduck RL + Hopscotch (ROS 2 Humble and Jazzy)

This branch adds **Hopscotch**, a hopscotch game for the
[Microduck](https://github.com/pollen-robotics/microduck) robot, as a ROS 2
application on top of the RL policies from
[pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl).
You do not need the robot: everything runs in simulation.

> **Only tested in simulation.** The latest changes (control panel, camera
> recalibration, playground, ball approach) have not been tried on a real duck
> or with a real camera.

### Which ROS 2 version?

One branch, `rayuela-ros2-humble`, serves both versions, despite its name:

| ROS 2 | Ubuntu | Python of ROS | Status |
|---|---|---|---|
| **Jazzy** | 24.04 | 3.12 | Latest changes built and tested here |
| **Humble** | 22.04 | 3.10 | Latest changes built and tested, in a `ros:humble` container |
| Others (Kilted, Rolling...) | - | - | Not tested |

Not sure which one you have? `ls /opt/ros` prints it. The commands below use
`$ROS_DISTRO`, which ROS sets when you source it, so they are the same for both.

The older
[rayuela-ros2-jazzy](https://github.com/dasanplaen-cmyk/microduck_rl-rayuela/tree/rayuela-ros2-jazzy)
branch does not have the latest changes and keeps the previous (Spanish)
package and topic names. You do not need it to use Jazzy.

![The hopscotch board in its playground](docs/images/playground.jpg)

For everything that is not the game (training tasks, the BAM actuator model,
backlash variants, project structure, publishing a policy), see the
[original Pollen Robotics repository](https://github.com/pollen-robotics/microduck_rl).
The reward-design rules and the workflow for creating new tasks are in
[AGENTS.md](AGENTS.md).

**Contents**

- [Hopscotch: a hopscotch game](#hopscotch-a-hopscotch-game)
  - [Nodes](#nodes) · [Topics](#topics) · [Launch arguments](#launch-arguments) · [Policies](#policies) · [How it works](#how-it-works)
- [Finding the ball with the head camera](#finding-the-ball-with-the-head-camera)
- [Setup](#setup)
  - [0. Requirements](#0-requirements) · [1. Clone](#1-clone) · [2. Project venv](#2-project-venv-terminal-a) · [3. ROS 2](#3-ros-2-terminal-b) · [4. Build](#4-build-the-ros-2-workspace-terminal-b) · [5. Launch](#5-launch-the-game-terminal-b) · [6. Without ROS 2](#6-without-ros-2-terminal-a)
- [Troubleshooting](#troubleshooting)

## Hopscotch: a hopscotch game

<!-- VIDEO: one run. Kick, ball lands on a square, duck walks/rolls to it. -->

The duck kicks a ball onto a hopscotch board, a camera works out which square
it landed on, and the duck walks, or rolls, to that square. You play it from a
[control panel in the browser](#control-panel) or from the keyboard. The game
lives in [`ros2_microduck/`](ros2_microduck/) and doubles as the end-to-end
integration test for the whole policy family. Squares are numbered 1 to 9,
and 10 is the *sky* (the half-circle at the far end).

https://github.com/user-attachments/assets/3912fb5d-77c5-415f-b958-27979f76b475

### Nodes

| Node | What it does |
|---|---|
| `sim_worker.py` + `bridge_node` | The simulation: MuJoCo and the ONNX policies with the BAM actuators they were trained on, running in the project venv. `bridge_node` connects it to ROS (see [How it works](#how-it-works)) and publishes the camera, the duck pose and `current_policy`. |
| `vision_node` | Calibrates the angled camera, again whenever it is moved, rectifies it to a metric top-down view, finds the ball and reports the square it stops on. |
| `control_node` | Drives the duck to the reported square, or to the one you ask for, and back to HOME on request. |
| `web_node` | The [control panel](#control-panel). |
| `teleop_keyboard` | Manual driving, tricks, and "kick to square N" (digits 1-9, 0 = sky). |

Source: [`ros2_microduck/src/hopscotch/hopscotch/`](ros2_microduck/src/hopscotch/hopscotch/).
Besides one file per node, it holds the shared modules:

| Module | Contents | Imported by |
|---|---|---|
| `sim_setup.py` | Policy loading, walk/stand thresholds, command handling, cameras | `sim_worker` |
| `ros_utils.py` | ROS message builders and the common `main()` | every rclpy node |
| `board_geometry.py` | Board, camera and kick-calibration tables | everything (stdlib only) |
| `camera_calibration.py` | Where the camera is, from the fiducials and the duck | `vision_node` (no ROS) |
| `web_server.py` | The HTTP side of the control panel; the page is in [`web/`](ros2_microduck/src/hopscotch/web/) | `web_node` (stdlib only) |
| `kick_command.py` | The `behavior_cmd` kick grammar | `sim_setup`, `vision_node` (stdlib only) |
| `sim_ipc.py` | Socket protocol between `sim_worker` and `bridge_node` | both (stdlib only) |
| `paths.py` | Finds the checkout at runtime | everything (stdlib only) |

The custom messages `TargetSquare` and `CameraStatus` are in
[`ros2_microduck/src/hopscotch_msgs/`](ros2_microduck/src/hopscotch_msgs/).

### Control panel

![The control panel: the board, the orders and the camera](docs/images/control_panel.jpg)

The launch file starts it: open <http://localhost:8080>. Press a square and the
duck walks there; **Go home** and **Stop** do what they say, also half way to a
square. With *Kick the ball there* selected, the squares kick the ball instead;
the duck has to be at home, and steady, for that. Below the camera you see
which markers it recognises and whether it is calibrated.
**Bump the camera** (simulation only) moves it, to watch it recalibrate.

To use it from a phone on the same network, launch with `web_host:=0.0.0.0` and
open `http://<address of this computer>:8080`. There is no password: anybody on
that network can then move the duck.

### Topics

| Topic | Type | Publisher → subscriber |
|---|---|---|
| `/hopscotch/cmd_vel` | `geometry_msgs/Twist` | control / teleop → sim |
| `/hopscotch/behavior_cmd` | `std_msgs/String` | control / teleop → sim, vision, control |
| `/hopscotch/go_home` | `std_msgs/Bool` | teleop / web → control |
| `/hopscotch/go_to_square` | `std_msgs/Int32` | web → control, vision |
| `/hopscotch/activity` | `std_msgs/String` | control → web (latched) |
| `/hopscotch/duck_pose` | `geometry_msgs/PoseStamped` | sim → control, vision, web |
| `/hopscotch/current_policy` | `std_msgs/String` | sim → control |
| `/hopscotch/angled_camera/image_raw` | `sensor_msgs/Image` | sim → vision |
| `/hopscotch/angled_camera/camera_info` | `sensor_msgs/CameraInfo` | sim → vision (latched) |
| `/hopscotch/camera_status` | `hopscotch_msgs/CameraStatus` | vision → web (latched) |
| `/hopscotch/recalibrate` | `std_msgs/Empty` | web → vision |
| `/hopscotch/sim/camera_offset` | `geometry_msgs/Twist` | web → sim. Moves the simulated camera (m, rad) from its place; zeros put it back |
| `/hopscotch/topdown_camera/image_raw` | `sensor_msgs/Image` | vision (rectified board) |
| `/hopscotch/ball/position` | `geometry_msgs/PointStamped` | vision |
| `/hopscotch/target_square` | `hopscotch_msgs/TargetSquare` | vision → control |

`behavior_cmd` accepts `kick_left`, `kick_right`, `kick_right:<m/s>` (kick
with a target ball speed), `kick_square:<N>` (pick the foot and speed for
square N), `roulade`, `ground_pick`, `toggle_sit` and `stop`. For example:

```bash
ros2 topic pub --once /hopscotch/behavior_cmd std_msgs/msg/String "{data: 'kick_square:7'}"
ros2 topic pub --once /hopscotch/go_home std_msgs/msg/Bool "{data: true}"
ros2 topic pub --once /hopscotch/go_to_square std_msgs/msg/Int32 "{data: 5}"
```

### Launch arguments

| Argument | Default | Effect |
|---|---|---|
| `use_viewer` | `false` | Opens the MuJoCo viewer. |
| `enable_vision` | `true` | Runs `vision_node`. |
| `enable_control` | `true` | Runs `control_node`. |
| `enable_web` | `true` | Runs `web_node`. |
| `web_host`, `web_port` | `127.0.0.1`, `8080` | Where the control panel listens. `0.0.0.0` opens it to the network. |
| `venv_python` | `<repo>/.venv/bin/python3` | Interpreter that runs `sim_worker.py`. |
| `vis_raw` | `false` | Debug window with the angled camera. |
| `vis_rect` | `false` | Debug window with the rectified board and the detected ball. |
| `vertical_view` | `false` | Rotates the rectified board view (and the published `/hopscotch/topdown_camera/image_raw`) so the sky is at the top. |

### Policies

The game loads these ONNX files from [`policies-v1/`](policies-v1/), which is
included in the repo:

| File | Trained by |
|---|---|
| `alpha_walking.onnx` | `Mjlab-Velocity-Flat-MicroDuck` |
| `alpha_standing.onnx` | `Mjlab-StandUp-Flat-MicroDuck` |
| `alpha_sitstand.onnx` | `Mjlab-SitStand-Flat-MicroDuck` |
| `alpha_ground_pick.onnx` | `Mjlab-GroundPick-Flat-MicroDuck` |
| `roulade.onnx` | `Mjlab-Roulade-Flat-MicroDuck` |
| `ball_kick_speed_right.onnx`, `ball_kick_speed_left.onnx` | `Mjlab-BallKickSpeed-{Right,Left}-Flat-MicroDuck` |
| `ball_approach.onnx` | `Mjlab-BallApproach-Flat-MicroDuck` (only used by [the camera demo](#finding-the-ball-with-the-head-camera), not by the game) |

If either BallKickSpeed file is missing, the game falls back to
`ball_kick_right.onnx` / `ball_kick_left.onnx` (fixed-strength kicks). To
replace a policy, export your own run with `scripts/export.py` (see the
[Quickstart](https://github.com/pollen-robotics/microduck_rl#quickstart) in
the original repo) and save it under the same file name.

### How it works

**Two Python interpreters.** `rclpy` belongs to ROS's system Python (3.10 on
Humble, 3.12 on Jazzy), while mujoco, onnxruntime and bam live in the project's
Python 3.12 venv. So `sim_worker.py` runs the simulation in the venv, and
`bridge_node` republishes its pose and camera frames as ROS topics and sends
`cmd_vel` and `behavior_cmd` back over a Unix socket. The wire format is in
`sim_ipc.py`. That file and `kick_command.py` (the command grammar above)
use only the standard library, because both interpreters import them.
`paths.py` finds the checkout at runtime, so no home directory is hardcoded.

**Camera calibration.** The four coloured fiducials give the position of the
camera, and with it the view into a metric top-down canvas. `vision_node` checks
them in every image. When they shift, it stops reporting the ball, waits until
the camera has been still for half a second, and calibrates again. If only three
are in view it uses the duck too: three points fit several camera positions, and
the right one is where the camera sees the duck at the position the robot
reports. With fewer it says so and waits. In simulation, about 200 random moves of
up to some 20 cm gave these errors on the board:

| In view | Calibrated | Median error | Worst |
|---|---|---|---|
| 4 fiducials | 127 of 127 | 1 mm | 3 mm |
| 3 fiducials and the duck | 65 of 71 | 4-8 mm | 92 mm |

Squares are 300 mm wide, so aim for four. The discs are found up to about 4 m
away. It publishes the result as the `world` → `angled_cam` transform.

With a real camera, publish its `camera_info`: its focal length and distortion
are used, and it may be mounted anywhere that shows the fiducials. Set
`FIDUCIAL_HEIGHT_M` in `camera_calibration.py` to 0 for printed markers, and
check the colour thresholds. This has not been tried on a real camera.

**Vision.** On the top-down canvas the ball is a blob of known size. It is picked
by *solidity* rather than size or circularity: the duck is orange too, and at
the far end of the board the homography stretches the ball into a 2:1 ellipse,
which ruins circularity but not convexity. When the duck lies on the ball and
the two blobs merge, a Hough circle search recovers the ball.

**Control.** Every command is bang-bang, because the gait has measured dead
zones: no net motion below 0.25 m/s, and no in-place rotation below about
1.5 rad/s. A command that tapers to zero looks exactly like a frozen
controller.

**Kick calibration.** `scripts/kick_sweep.py` runs the kick policy in the
loop and measures what each commanded speed actually does: travel, exit
speed, off-axis angle, and whether the duck stayed on its feet. These sweeps
produce the per-foot tables in `board_geometry.py` that map a square to a
kick command, and they are the acceptance test for a retrained kick. A typed
speed (`kick_right:<m/s>`) is clamped to the range those sweeps covered
(`KICK_SPEED_LIMITS`), and a speed that is not a positive number is rejected.

**Playground.** [`hopscotch_scene.xml`](src/mjlab_microduck/robot/microduck/hopscotch_scene.xml)
puts the board on a schoolyard with a slide, swings, a seesaw, a sandpit and a
goal ([`playground.xml`](src/mjlab_microduck/robot/microduck/playground.xml)).
All of it is scenery: it stands outside the board, does not collide, and leaves
the floor and ball physics untouched, so the kick tables stay valid. It also
avoids the colours `vision_node` looks for. `tests/test_playground.py` checks
all of that, so run it after moving things around.

**Mirrored policies.** The two kick tasks are mirror images and the robot is
symmetric, so `scripts/mirror_policy.py` turns the right-foot policy into a
left-foot one by permuting and sign-flipping the 61-D observation and the 14-D
action, and can bake that into a standalone `.onnx`. The mirrored policy beat
the separately trained left policy (+1.5° of drift mid-range against +19.6°)
and is what makes all ten squares reachable.

## Finding the ball with the head camera

In the game the simulator puts the ball in front of the foot before every kick,
because the kick policies are blind and need it within about 15 mm. This demo
does it for real: the duck looks for the ball with its own camera, walks up to
it, lines up with the direction it has to kick in, and kicks.

```bash
uv run python scripts/ball_approach_demo.py --trials 10
uv run python scripts/ball_approach_demo.py --trials 10 --approach policies-v1/ball_approach.onnx
uv run python scripts/ball_approach_demo.py --trials 3 --video duck.mp4
```

(On a machine without a display, put `MUJOCO_GL=egl` in front.)

The head camera frames are rendered at 15 fps, the ball is found in them by
colour, and its position on the ground follows from the camera pose. From there
there are two ways to walk to it:

| | How | Reached the ball | Good kick | Median time | Ball within 15 mm |
|---|---|---|---|---|---|
| Baseline (default) | The walking policy, steered by a hand-written controller ([`ball_seek.py`](src/mjlab_microduck/ball_seek.py)) | 76 of 80 | 75 | 7.1 s | 55 |
| `--approach policies-v1/ball_approach.onnx` | One policy trained for the whole approach, `Mjlab-BallApproach-Flat-MicroDuck` | 76 of 80 | 76 | 3.1 s | 18 |

Same 80 simulated trials for both: ball 0.25-1 m away, kick direction up to 30°
off. A good kick is over half the commanded speed and within 20° of the aim.
The trained policy is twice as fast, but it stops with the ball about 20 mm too
far forward (12 mm for the baseline), so its kicks have less margin. In the
training environment the same policy stops within about 10 mm, so part of the
gap comes from the change of simulator. To make it more precise, the first
thing to try is a smaller `distance_std` in `ball_spot_reward`.

Train and export the second one with:

```bash
uv run train Mjlab-BallApproach-Flat-MicroDuck --env.scene.num-envs 64 --agent.max_iterations 5   # smoke test
uv run train Mjlab-BallApproach-Flat-MicroDuck --env.scene.num-envs 2048
uv run python scripts/export.py Mjlab-BallApproach-Flat-MicroDuck --checkpoint-file <model.pt> --onnx-file ball_approach.onnx
```

2048 environments fit in 4 GB of GPU memory (about 2.5 s per iteration on a
laptop RTX 4050). No images are rendered in training: the ball is projected
through the real camera pose and field of view, with the frame rate, delay,
noise and missed detections of a real detector. The observation keeps the 61-D
layout of the other policies. The three twist slots carry the ball position and
the kick direction, and the head slots a command that keeps the ball in view.

None of this has run on the real robot yet. There, the ball detector needs its
colour thresholds checked against the real camera and light, and the kick
direction has to come from integrating the gyro.

## Setup

The project uses **two separate Python environments**, each in its own
terminal:

| Terminal | Environment | Python | Contains | Used for |
|---|---|---|---|---|
| A | Project venv (`.venv/`, managed by `uv`) | 3.12 | mjlab, MuJoCo Warp, torch, rsl_rl, onnxruntime, BAM | Training, ONNX export, simulation with BAM actuators |
| B | ROS 2 (system Python) | 3.10 on Humble, 3.12 on Jazzy | rclpy, messages, colcon, OpenCV | The hopscotch nodes (vision, control, teleop, bridge) |

**Keep them apart**, on Jazzy too. Do not source ROS in terminal A: ROS's
packages leak into the venv through `PYTHONPATH`. If your `~/.bashrc` sources
ROS (`source /opt/ros/...`), start terminal A with `unset PYTHONPATH`.
Likewise, do not activate the venv in terminal B (VS Code may do it for you):
`colcon build` then picks up the wrong Python.

### 0. Requirements

- Ubuntu 22.04 with ROS 2 Humble, or Ubuntu 24.04 with ROS 2 Jazzy.
- An NVIDIA GPU, **only for training**. The policies of the game and `infer_policy.py` run on CPU.
- Working graphics drivers (OpenGL) of any brand for the game, which draws the camera images. Without them (some virtual machines and containers) it still works, but about five times slower.
- About 10 GB of free disk space.

### 1. Clone

```bash
git clone -b rayuela-ros2-humble https://github.com/dasanplaen-cmyk/microduck_rl-rayuela ~/microduck_rl-rayuela
cd ~/microduck_rl-rayuela
```

The nodes find the repo on their own as long as you build `ros2_microduck/`
inside the clone (step 4). Otherwise, export
`MICRODUCK_RL_ROOT=/path/to/microduck_rl-rayuela`.

### 2. Project venv (terminal A)

```bash
unset PYTHONPATH                                  # only if your ~/.bashrc sources ROS
sudo apt install -y curl git
curl -LsSf https://astral.sh/uv/install.sh | sh   # install uv
exec $SHELL                                       # reload PATH so `uv` is found
cd ~/microduck_rl-rayuela
uv sync                                           # creates .venv/ with Python 3.12
```

On ARM machines (DGX Spark, Jetson), run `export UV_HTTP_TIMEOUT=600` first.

Check the install:

```bash
uv run list-envs        # should list Mjlab-BallKickSpeed-*
uv run --with pytest pytest tests/test_ball_kick_speed_cfg.py tests/test_hopscotch_paths.py
uv run train Mjlab-BallKickSpeed-Right-Flat-MicroDuck \
    --env.scene.num-envs 64 --agent.max_iterations 5     # smoke test, needs a GPU
```

### 3. ROS 2 (terminal B)

If you do not have ROS 2 yet, follow the official guide for your Ubuntu:

- Ubuntu 22.04: [ROS 2 Humble](https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debs.html)
- Ubuntu 24.04: [ROS 2 Jazzy](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html)

Then open a new terminal and source **the line of your version**:

```bash
source /opt/ros/humble/setup.bash   # Ubuntu 22.04
source /opt/ros/jazzy/setup.bash    # Ubuntu 24.04
```

`echo $ROS_DISTRO` should now print `humble` or `jazzy`. Do this in every new
terminal that runs a `ros2` or `colcon` command. Install what the game needs:

```bash
sudo apt install -y python3-colcon-common-extensions python3-rosdep
sudo rosdep init      # only the first time on this computer; it is fine if it says it already exists
rosdep update
cd ~/microduck_rl-rayuela/ros2_microduck
rosdep install --from-paths src --ignore-src -y
```

### 4. Build the ROS 2 workspace (terminal B)

In the same terminal, with ROS sourced:

```bash
cd ~/microduck_rl-rayuela/ros2_microduck
colcon build --symlink-install && source install/setup.bash
ros2 interface show hopscotch_msgs/msg/TargetSquare   # checks the custom message
(cd src/hopscotch && python3 -m pytest test/test_camera_calibration.py test/test_web_server.py)   # optional
```

If you built this workspace before the packages were renamed from `rayuela` to
`hopscotch`, delete `ros2_microduck/build`, `install` and `log` first, or the
old packages stay available next to the new ones.

### 5. Launch the game (terminal B)

```bash
ros2 launch hopscotch hopscotch.launch.py use_viewer:=true
```

Then open <http://localhost:8080> for the [control panel](#control-panel).

The simulation runs with the venv's Python (`.venv/bin/python3`), so step 2
must be done first. If your venv is somewhere else, add
`venv_python:=/path/to/python3`. To see what the vision node detects, add
`vis_rect:=true` (rectified board with the ball), `vis_raw:=true` (angled
camera) and `vertical_view:=true` (board shown vertically, sky at the top).

Run the keyboard teleop in a third terminal with ROS sourced:

```bash
source /opt/ros/humble/setup.bash   # Ubuntu 22.04
source /opt/ros/jazzy/setup.bash    # Ubuntu 24.04
source ~/microduck_rl-rayuela/ros2_microduck/install/setup.bash
ros2 run hopscotch teleop_keyboard
```

| Key | Action |
|---|---|
| Arrows | Walk forward / backward, turn left / right |
| Space | Zero the velocity command |
| `1`-`9`, `0` | Kick the ball to square 1-9, or to the sky (10) |
| `k` / `l` | Kick with the left / right foot |
| `r` | Roulade (forward roll) |
| `g` | Ground pick |
| `y` | Sit / stand |
| `h` | Go back to HOME |
| `x` | Stop everything (behaviour, target, go-home) |
| `q` | Quit |

### 6. Without ROS 2 (terminal A)

A simpler simulation to try the trained policies, with no ROS involved:

```bash
cd ~/microduck_rl-rayuela
uv run scripts/infer_policy.py --new-cmd-obs --walking policies-v1/alpha_walking.onnx \
    --standing policies-v1/alpha_standing.onnx --roulade policies-v1/roulade.onnx \
    --sitstand policies-v1/alpha_sitstand.onnx --ground-pick policies-v1/alpha_ground_pick.onnx \
    --kick-right policies-v1/ball_kick_speed_right.onnx --kick-left policies-v1/ball_kick_speed_left.onnx \
    --kick-speed-commanded --kick-speed 0.3
```

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: rclpy` inside `uv run` | Expected: rclpy is not in the venv | Run ROS commands in terminal B |
| Odd import errors in `uv run` | ROS is sourced in that terminal | `unset PYTHONPATH`, or open a terminal without `source /opt/ros/...` |
| `ModuleNotFoundError: No module named 'em'` during `colcon build` | The project venv is active in terminal B, so CMake uses its Python | `deactivate`, or open a fresh terminal |
| `No module named 'lark'` when pytest starts | With ROS sourced, pytest loads ROS's pytest plugins | `pyproject.toml` already blocks them; if another plugin shows up, `unset PYTHONPATH` |
| `A module that was compiled using NumPy 1.x cannot be run in NumPy 2.x` in a ROS node | A NumPy 2 in `~/.local` (from some earlier `pip install --user`) shadows apt's NumPy 1, which `python3-opencv` was built against | In terminal B: `PIP_BREAK_SYSTEM_PACKAGES=1 python3 -m pip install --user opencv-python` (the variable is needed on Ubuntu 24.04 and ignored on 22.04) |
| `ros2: command not found`, or `Package 'hopscotch' not found` | ROS, or the workspace, is not sourced in this terminal | `source /opt/ros/<humble or jazzy>/setup.bash`, then `source ~/microduck_rl-rayuela/ros2_microduck/install/setup.bash` |
| Errors about missing files or modules after changing ROS version | `build/` and `install/` belong to the other version | Delete `ros2_microduck/build`, `install` and `log`, and build again |
| The duck moves in slow motion | No graphics acceleration: the camera images are drawn by the CPU | Install the drivers of your graphics card. In a container, give it the GPU (`--gpus all -e NVIDIA_DRIVER_CAPABILITIES=all`) |
| The simulation stops at start-up on a machine without a display | MuJoCo opens a window context by default | Put `MUJOCO_GL=egl` in front of `ros2 launch` |
| The control panel does not open, or `Address already in use` | Another program uses port 8080 | Launch with `web_port:=8081` and open that port |
| `IndexError` in `select_gpus()` when training on ARM | Torch without CUDA | See the aarch64 section of [AGENTS.md](AGENTS.md) |
| `sim_worker.py` does not start | `<repo>/.venv` does not exist | Run `uv sync` (step 2) or pass `venv_python:=...` |
| `Cannot find the microduck_rl checkout` | The ROS 2 workspace was built outside the clone | Build inside `ros2_microduck/` as in step 4, or `export MICRODUCK_RL_ROOT=/path/to/microduck_rl-rayuela` |
| The duck does not move in ROS | ONNX files missing from `policies-v1/` | Restore them from the repo (`git checkout -- policies-v1/`) or export your own ([Policies](#policies)) |

## License

Apache 2.0, see [LICENSE](LICENSE). Based on
[pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl).
