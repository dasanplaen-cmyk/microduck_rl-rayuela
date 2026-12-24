"""The duck finds a ball with its own head camera, walks up to it and kicks it.

CPU MuJoCo with BAM actuators, like infer_policy. Every camera frame is really
rendered and the ball is found in it by colour, so this tests the whole chain:
image -> ball position -> walking -> standing -> kick. The ball is never moved
by the script once the trial starts.

Two ways to get to the ball:

  --approach FILE.onnx  a policy trained on Mjlab-BallApproach-Flat-MicroDuck
  (no --approach)       baseline: the walking policy, steered by the same
                        teacher the approach policy was trained with

The kick policies were trained with the ball within 15 mm of where they expect
it, so that is the number to look at in the results.

    uv run python scripts/ball_approach_demo.py --trials 10
    uv run python scripts/ball_approach_demo.py --approach policies-v1/ball_approach.onnx --video duck.mp4
"""

import argparse
import collections
import contextlib
import io
import math
import os
import sys

import mujoco
import numpy as np
import torch
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import infer_policy as ip

from mjlab_microduck import ball_seek
from mjlab_microduck.sim.camera import Camera

MODELS = "src/mjlab_microduck/robot/microduck"
CONTROL_DT = 0.02
DECIMATION = 4
# Training applies every motor target 15 to 30 ms late. Without that delay the
# approach policy settles too early and stops ~10 mm short of the ball.
MOTOR_DELAY = 4           # physics steps, 20 ms
NEAR_CLIP = 0.01          # m
FRAME_EVERY = round(1.0 / ball_seek.CAMERA_FPS / CONTROL_DT)
# Hand over to the kick once the camera has said "on the spot" for this long.
READY_S = 0.5
READY_DISTANCE = 0.02
READY_HEADING = math.radians(8.0)
SETTLE_S = 0.6            # standing policy, before the kick
KICK_S = 2.0
# The walking policy ignores slower commands than these (see "Control" in the
# README): the baseline has to push the teacher's command over the dead zone.
WALK_SPEED, WALK_TURN = 0.30, 1.5
# Starting diagonally takes more than that. If the ball has not come closer or
# moved in view for STALL_S, push harder until it does.
WALK_SPEED_STALLED = 0.45
STALL_S, STALL_DISTANCE = 0.8, 0.01


def find_ball(rgb: np.ndarray) -> tuple[float, float, float] | None:
    """Largest orange blob in a frame: (u, v) of the ball's centre and its radius, in pixels."""
    r, g, b = (rgb[..., i].astype(np.int16) for i in range(3))
    # Orange: red well above blue, green in between. Scale-free, so it holds
    # in the ball's own shadow.
    mask = (r > 60) & (b < 0.35 * r) & (g > 0.30 * r) & (g < 0.72 * r)
    labels, count = ndimage.label(mask)
    if count == 0:
        return None
    areas = np.bincount(labels.ravel())[1:]
    best = int(areas.argmax())
    if areas[best] < 12:
        return None
    rows, cols = ndimage.find_objects(labels)[best]
    height, width = mask.shape
    # Next to the feet the ball sticks out of the image, and the middle of what
    # is left of it is not its centre: measure from the side that is visible.
    radius = max(rows.stop - rows.start, cols.stop - cols.start) / 2

    def centre(start: int, stop: int, size: int) -> float:
        if start == 0 and stop < size:
            return stop - radius
        if stop == size and start > 0:
            return start + radius
        return (start + stop) / 2

    return centre(cols.start, cols.stop, width), centre(rows.start, rows.stop, height), radius


class BallCamera:
    """Ball position in the robot's yaw frame, from rendered head camera frames."""

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        # MuJoCo does not draw what is closer than znear * extent, and a ball at
        # the feet is only ~10 cm from the lens.
        model.vis.map.znear = NEAR_CLIP / model.stat.extent
        self.camera = Camera(model, "head_camera")
        self.focal = self.camera.height / 2 / math.tan(math.radians(model.cam_fovy[self.camera.camera]) / 2)
        self.feet = [model.site(f"{side}_foot").id for side in ("left", "right")]
        self.image: np.ndarray | None = None

    def look(self, data: mujoco.MjData, root: np.ndarray, yaw: float) -> torch.Tensor | None:
        self.camera.renderer.update_scene(data, camera=self.camera.camera)
        self.image = self.camera.renderer.render()
        blob = find_ball(self.image)
        if blob is None:
            return None
        u, v, radius = blob
        # MuJoCo cameras look along -z, with x right and y up.
        ray = np.array([
            (u - self.camera.width / 2) / self.focal,
            -(v - self.camera.height / 2) / self.focal,
            -1.0,
        ])
        # Camera pose relative to the feet: on the robot, joint encoders + IMU.
        ray = data.cam_xmat[self.camera.camera].reshape(3, 3) @ ray
        origin = data.cam_xpos[self.camera.camera] - np.array([*root[:2], 0.0])
        origin[2] -= min(data.site_xpos[foot][2] for foot in self.feet)
        c, s = math.cos(-yaw), math.sin(-yaw)
        to_yaw_frame = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        ball, usable = ball_seek.ray_to_ball(
            torch.tensor(to_yaw_frame @ origin, dtype=torch.float32)[None],
            torch.tensor(to_yaw_frame @ ray, dtype=torch.float32)[None],
        )
        if not bool(usable):
            return None
        # Something orange of the wrong size is not the ball.
        distance = math.hypot(float((ball[0] - torch.tensor((to_yaw_frame @ origin)[:2])).norm()), origin[2])
        if not 0.5 < radius / (self.focal * ball_seek.BALL_RADIUS / distance) < 1.8:
            return None
        return ball


class Duck:
    """The simulated robot, its policies and its camera."""

    def __init__(self, args):
        bam = ip.load_bam_model(ip.BAM_KP_FW, 7.4, 0.0)
        self.model, self.data, self.bam, _ = ip.load_mujoco_with_bam(args.scene, bam, 0.005, 0.1, ip.BAM_VIN_MIN)
        self.learned = args.approach is not None
        self.policy = ip.PolicyInference(
            self.model, self.data, bam_ctrl=self.bam,
            walking_onnx_path=args.approach or f"{args.policies}/alpha_walking.onnx",
            standing_onnx_path=f"{args.policies}/alpha_standing.onnx",
            kick_left_onnx_path=f"{args.policies}/ball_kick_speed_left.onnx",
            kick_right_onnx_path=f"{args.policies}/ball_kick_speed_right.onnx",
            use_projected_gravity=True, new_cmd_obs=True,
            kick_duration=KICK_S, kick_speed_commanded=True,
        )
        self.camera = BallCamera(self.model)
        self.root_adr = self.policy._trunk_qpos_adr
        self.ball_adr, self.ball_vel = self.policy.ball_qpos_adr, self.policy.ball_qvel_adr
        self.on_step = lambda: None
        self.targets: collections.deque[np.ndarray] = collections.deque()

    @property
    def root(self) -> np.ndarray:
        return self.data.qpos[self.root_adr:self.root_adr + 7]

    @property
    def yaw(self) -> float:
        w, x, y, z = self.root[3:7]
        return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

    @property
    def tilt(self) -> float:
        return math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * float(self.root[4] ** 2 + self.root[5] ** 2))))

    def reset(self, ball_xy: tuple[float, float]) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.root[:] = [0, 0, 0.125, 1, 0, 0, 0]
        self.data.qpos[self.policy.joint_qpos_indices] = self.policy.default_pose
        self.data.qpos[self.ball_adr:self.ball_adr + 7] = [*ball_xy, ball_seek.BALL_RADIUS, 1, 0, 0, 0]
        self.bam.reset(self.data.qpos)
        self.policy.behavior_mode = None
        self.policy.last_action[:] = 0.0
        self.policy.set_position_targets(self.policy.default_pose)
        self.targets = collections.deque([self.policy.default_pose.copy()] * MOTOR_DELAY)
        self.stand()
        mujoco.mj_forward(self.model, self.data)

    def step(self) -> None:
        self.policy.apply_action(self.policy.infer())
        target = self.bam.q_target.copy()
        for _ in range(DECIMATION):
            self.targets.append(target)
            self.bam.q_target[:] = self.targets.popleft()
            self.bam.update()
            mujoco.mj_step(self.model, self.data)
        self.policy.update_behavior(CONTROL_DT)
        self.on_step()

    def stand(self) -> None:
        self.policy.switch_threshold = math.inf
        self.policy.head_offset[:] = 0.0
        self.policy.set_vel_cmd(0.0, 0.0, 0.0)

    def walk(self, twist: np.ndarray, gaze: np.ndarray) -> None:
        """Feed the approach (or walking) policy: twist slots and head slots."""
        self.policy.switch_threshold = -1.0
        self.policy.head_offset[:] = gaze
        self.policy.set_vel_cmd(*twist)

    def ball_error(self, foot: float) -> tuple[float, float]:
        """TRUE ball position minus where the kick expects it (forward, left), in metres."""
        dx, dy = self.data.qpos[self.ball_adr:self.ball_adr + 2] - self.root[:2]
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return c * dx + s * dy - ball_seek.KICK_BALL_X, -s * dx + c * dy - foot * ball_seek.KICK_BALL_ABS_Y


def over_dead_zone(twist: torch.Tensor, stalled: bool) -> torch.Tensor:
    """The teacher's command, sped up until the walking policy reacts to it."""
    twist = twist.clone()
    speed = twist[:, :2].norm(dim=-1, keepdim=True)
    if float(speed) > 0.0:
        twist[:, :2] *= (WALK_SPEED_STALLED if stalled else WALK_SPEED) / speed
    elif float(twist[0, 2].abs()) > 0.0:
        twist[:, 2] = torch.sign(twist[:, 2]) * WALK_TURN
    return twist


def approach(duck: Duck, kick_yaw: float, foot: float, max_s: float) -> float | None:
    """Drive the duck to the ball. Returns how long it took, None if it did not get there."""
    side = torch.tensor([foot])
    ball, age = torch.zeros(1, 2), math.inf
    arrived = torch.zeros(1, dtype=torch.bool)
    gaze = None
    ready = 0.0
    stall_ball, stall_s = ball, 0.0
    for tick in range(int(max_s / CONTROL_DT)):
        age += CONTROL_DT
        if tick % FRAME_EVERY == 0:
            measured = duck.camera.look(duck.data, duck.root, duck.yaw)
            if measured is not None:
                ball, age = measured, 0.0
        seen = torch.tensor([age < ball_seek.BALL_HOLD_S])
        heading = ball_seek.wrap(torch.tensor([kick_yaw - duck.yaw], dtype=torch.float32))
        if math.isinf(age):
            lost_for = tick * CONTROL_DT
        else:
            lost_for = age - ball_seek.BALL_HOLD_S
        target = ball_seek.gaze_target(ball, seen, torch.tensor([lost_for]))
        gaze = target if gaze is None else gaze + CONTROL_DT / ball_seek.GAZE_TAU_S * (target - gaze)

        spot = float(ball_seek.kick_spot(ball, heading, side).norm())
        on_spot = bool(seen) and spot < READY_DISTANCE and abs(float(heading)) < READY_HEADING
        if duck.learned:
            twist = ball_seek.actor_slots(ball, heading, side, seen)
        else:
            head_pitch = torch.tensor([float(duck.policy.get_joint_pos_relative()[6])])
            twist, arrived = ball_seek.approach_velocity(ball, heading, side, seen, arrived, head_pitch)
            moved = float((ball - stall_ball).norm()) > STALL_DISTANCE
            stall_ball, stall_s = (ball, 0.0) if moved else (stall_ball, stall_s + CONTROL_DT)
            twist = over_dead_zone(twist, stall_s > STALL_S)
        duck.walk(twist[0].numpy(), gaze[0].numpy())
        duck.step()
        if duck.tilt > math.radians(60.0):
            return None
        ready = ready + CONTROL_DT if on_spot else 0.0
        if ready >= READY_S:
            return (tick + 1) * CONTROL_DT
    return None


def settle(duck: Duck) -> None:
    duck.stand()
    for _ in range(int(SETTLE_S / CONTROL_DT)):
        duck.step()


def kick(duck: Duck, foot: float, speed: float) -> tuple[float, float]:
    """Kick, and return the ball's peak speed and its world direction then."""
    duck.policy.trigger_behavior("kick_left" if foot > 0 else "kick_right", kick_speed=speed, place_ball=False)
    best, direction = 0.0, 0.0
    for _ in range(int((KICK_S + 1.0) / CONTROL_DT)):
        duck.step()
        vx, vy = duck.data.qvel[duck.ball_vel:duck.ball_vel + 2]
        if math.hypot(vx, vy) > best:
            best, direction = math.hypot(vx, vy), math.atan2(vy, vx)
    return best, direction


def record(duck: Duck, frames: list[np.ndarray]) -> mujoco.Renderer:
    """Collect a 25 fps film: a follow camera, with the duck's own view inset.

    The caller closes the returned renderer."""
    renderer = mujoco.Renderer(duck.model, height=480, width=640)
    film = mujoco.MjvCamera()
    film.distance, film.azimuth, film.elevation = 1.3, 125.0, -25.0
    ticks = 0

    def grab() -> None:
        nonlocal ticks
        ticks += 1
        if ticks % 2:
            return
        film.lookat[:] = [duck.root[0] + 0.15, duck.root[1], 0.08]
        renderer.update_scene(duck.data, camera=film)
        frame = renderer.render().copy()
        if duck.camera.image is not None:
            # The head camera is mounted a quarter turn off.
            view = np.rot90(duck.camera.image, k=-1)[::2, ::2]
            frame[8:8 + view.shape[0], -8 - view.shape[1]:-8] = view
        frames.append(frame)

    duck.on_step = grab
    return renderer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--approach", help="BallApproach policy (ONNX). Without it: the walking-policy baseline")
    parser.add_argument("--policies", default="policies-v1", help="Folder with the standing, walking and kick policies")
    parser.add_argument("--scene", default=f"{MODELS}/hopscotch_scene.xml", help="Scene XML with a ball")
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--distance", type=float, nargs=2, default=(0.25, 1.0), metavar=("MIN", "MAX"),
                        help="How far away the ball starts (m)")
    parser.add_argument("--bearing", type=float, default=0.5, help="Half-width of the arc it starts in (rad)")
    parser.add_argument("--turn", type=float, default=0.5, help="Largest kick direction, away from the ball (rad)")
    parser.add_argument("--speed", type=float, default=0.8, help="Commanded ball speed (m/s)")
    parser.add_argument("--max-s", type=float, default=25.0, help="Give up the approach after this long")
    parser.add_argument("--video", help="Write a film of every trial to this .mp4")
    args = parser.parse_args()

    with contextlib.redirect_stdout(io.StringIO()):
        duck = Duck(args)
    frames: list[np.ndarray] = []
    renderers = [duck.camera.camera.renderer]
    if args.video:
        renderers.append(record(duck, frames))
    rng = np.random.default_rng(args.seed)
    print(f"{'ball':>14} {'aim':>5} {'foot':>5} | {'time':>5} {'fwd mm':>7} {'left mm':>7} {'turn':>5} | "
          f"{'speed':>5} {'off aim':>7}")
    arrivals, errors, kicks = 0, [], 0
    for _ in range(args.trials):
        distance, bearing = rng.uniform(*args.distance), rng.uniform(-args.bearing, args.bearing)
        kick_yaw = bearing + rng.uniform(-args.turn, args.turn)
        foot = float(rng.choice((-1.0, 1.0)))
        start = (distance * math.cos(bearing), distance * math.sin(bearing))
        row = f"{start[0]:6.2f}, {start[1]:5.2f}  {math.degrees(kick_yaw):5.0f} {'left' if foot > 0 else 'right':>5} | "
        with contextlib.redirect_stdout(io.StringIO()):
            duck.reset(start)
            for _ in range(25):
                duck.step()
            seconds = approach(duck, kick_yaw, foot, args.max_s)
            if seconds is not None:
                settle(duck)
                forward, left = duck.ball_error(foot)
                turn = math.degrees(math.remainder(duck.yaw - kick_yaw, 2 * math.pi))
                speed, direction = kick(duck, foot, args.speed)
        if seconds is None:
            print(row + ("fell" if duck.tilt > math.radians(60.0) else "did not get there"), flush=True)
            continue
        off = math.degrees(math.remainder(direction - kick_yaw, 2 * math.pi))
        good = speed > 0.5 * args.speed and abs(off) < 20.0
        arrivals, kicks = arrivals + 1, kicks + good
        errors.append(math.hypot(forward, left) * 1000)
        print(row + f"{seconds:4.1f}s {forward * 1000:7.0f} {left * 1000:7.0f} {turn:5.0f} | {speed:5.2f} {off:7.0f}",
              flush=True)
    print(f"\nreached the ball: {arrivals}/{args.trials}")
    if errors:
        print(f"ball position error: median {np.median(errors):.0f} mm, worst {max(errors):.0f} mm "
              f"({sum(e <= 15 for e in errors)}/{len(errors)} within the 15 mm the kick was trained for)")
        print(f"good kicks (over half the speed, within 20 deg of the aim): {kicks}/{args.trials}")
    if args.video:
        import mediapy

        mediapy.write_video(args.video, frames, fps=25)
        print(f"film: {args.video}")
    # Left to the garbage collector, EGL is already gone and every one complains.
    for renderer in renderers:
        renderer.close()


if __name__ == "__main__":
    main()
