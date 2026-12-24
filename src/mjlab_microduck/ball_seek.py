"""Geometry of "find the ball with the head camera and stand ready to kick it".

Shared by training (the BallApproach command term) and deployment
(scripts/ball_approach_demo.py), so the policy is fed at run time exactly what
it was fed in training. Pure functions on batched torch tensors, no simulator.

Frames: "yaw frame" is the robot root projected on the ground, x forward and
y left. Angles in radians, counter-clockwise positive.

What the actor sees, in the three twist slots of the 61D layout:

    [ball x, ball y - foot offset, kick heading error]

  * ball position in the yaw frame, shifted sideways by the kicking foot, so
    "ready to kick" is (KICK_BALL_X, 0, 0) for either foot: one policy, both feet;
  * (0, 0) means "no ball in sight" — a ball can never be there;
  * the heading error is where to kick relative to where the robot faces. On
    the robot it comes from integrating the gyro, not from the camera.
"""

from __future__ import annotations

import math

import torch

# Ball centre the kick policies were trained on (microduck_ball_kick_env_cfg).
KICK_BALL_X = 0.09
KICK_BALL_ABS_Y = 0.042
BALL_RADIUS = 0.035

# Head camera: 640x360 with a 45 deg field of view on the short side, mounted a
# quarter turn off, so the long side is vertical.
CAMERA_FPS = 15.0
CAMERA_HALF_FOV_LATERAL = math.radians(22.5)
CAMERA_HALF_FOV_VERTICAL = math.atan(math.tan(CAMERA_HALF_FOV_LATERAL) * 640 / 360)

# Beyond this the ball is a handful of pixels and the ground projection is
# mostly noise.
MAX_BALL_DISTANCE = 1.5
# Detections are held this long before the ball counts as lost.
BALL_HOLD_S = 0.4

# Teacher: a velocity command that walks to the kick spot.
MAX_SPEED = 0.25          # m/s
MIN_SPEED = 0.06          # below this the gait does not move the robot
MAX_TURN = 0.8            # rad/s
SEARCH_TURN = 0.6         # rad/s, always to the left: the policy has no memory
SETBACK = 0.10            # m, line up this far behind the spot first
# "Arrived" has hysteresis, or the robot would shuffle forever at the border.
ARRIVE_DISTANCE, LEAVE_DISTANCE = 0.012, 0.025
ARRIVE_HEADING, LEAVE_HEADING = math.radians(5.0), math.radians(10.0)

# Gaze: neck and head deltas from HOME, order (neck_pitch, head_pitch,
# head_yaw, head_roll), positive pitch looks down.
GAZE_CAMERA_X, GAZE_CAMERA_Z = 0.075, 0.20
GAZE_MAX_PITCH = 1.1      # what the walking recipe trains the head joint for
GAZE_MAX_YAW = 0.9
# Searching alternates between the ball at the feet (0.09 to ~0.45 m) and the
# far ground (0.2 m to MAX_BALL_DISTANCE): no single pitch covers both.
GAZE_SEARCH_PITCHES = (1.0, 0.45)
GAZE_SEARCH_PERIOD_S = 2.0
GAZE_TAU_S = 0.15


def wrap(angle: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def rotate(xy: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Rotate (N, 2) vectors counter-clockwise by (N,) angles."""
    c, s = torch.cos(angle), torch.sin(angle)
    return torch.stack((c * xy[:, 0] - s * xy[:, 1], s * xy[:, 0] + c * xy[:, 1]), dim=-1)


def kick_spot(ball: torch.Tensor, heading_error: torch.Tensor, foot: torch.Tensor) -> torch.Tensor:
    """Where the robot root must stand to kick ``ball``, in the yaw frame.

    ``foot`` is +1 for the left foot and -1 for the right one.
    """
    offset = torch.stack((torch.full_like(foot, KICK_BALL_X), foot * KICK_BALL_ABS_Y), dim=-1)
    return ball - rotate(offset, heading_error)


def approach_velocity(
    ball: torch.Tensor,
    heading_error: torch.Tensor,
    foot: torch.Tensor,
    seen: torch.Tensor,
    arrived: torch.Tensor,
    head_pitch: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Teacher command (vx, vy, wz) in the yaw frame, and the new arrived flag.

    ``head_pitch`` is the measured delta from HOME. A robot that sees no ball
    turns to look for it, but only once its head is down: with a level head the
    ball may simply be at its feet.
    """
    spot = kick_spot(ball, heading_error, foot)
    distance = spot.norm(dim=-1)
    arrived = torch.where(
        arrived,
        (distance < LEAVE_DISTANCE) & (heading_error.abs() < LEAVE_HEADING),
        (distance < ARRIVE_DISTANCE) & (heading_error.abs() < ARRIVE_HEADING),
    )

    # Line up behind the spot before closing in, so the feet do not sweep the
    # ball away sideways.
    lateral = rotate(-spot, -heading_error)[:, 1].abs()
    misaligned = ((lateral + 0.15 * heading_error.abs() - 0.02) / 0.06).clamp(0.0, 1.0)
    back = torch.stack((-SETBACK * misaligned, torch.zeros_like(misaligned)), dim=-1)
    goal = spot + rotate(back, heading_error)

    to_goal = goal.norm(dim=-1).clamp(min=1e-6)
    speed = (1.5 * to_goal).clamp(MIN_SPEED, MAX_SPEED)
    linear = goal / to_goal.unsqueeze(-1) * speed.unsqueeze(-1)

    # Far away face the way we walk, close by face the way we kick.
    far = ((to_goal - 0.15) / 0.30).clamp(0.0, 1.0)
    bearing = torch.atan2(goal[:, 1], goal[:, 0])
    face = wrap(heading_error + far * wrap(bearing - heading_error))
    turn = (2.0 * face).clamp(-MAX_TURN, MAX_TURN)

    command = torch.cat((linear, turn.unsqueeze(-1)), dim=-1)
    search = torch.zeros_like(command)
    search[:, 2] = SEARCH_TURN * ((head_pitch - 0.2) / 0.2).clamp(0.0, 1.0)
    command = torch.where(seen.unsqueeze(-1), command, search)
    arrived = arrived & seen
    return command * (~arrived).unsqueeze(-1), arrived


def gaze_target(ball: torch.Tensor, seen: torch.Tensor, lost_for: torch.Tensor) -> torch.Tensor:
    """Head command (N, 4) that centres ``ball`` (yaw frame) in the image.

    ``lost_for`` is how long (s) no ball has been in sight; ignored when seen.
    """
    dx, dy = ball[:, 0] - GAZE_CAMERA_X, ball[:, 1]
    # Only the head pitch moves: at the kick spot the ball is almost under the
    # camera and the wide side of the image still covers it.
    pitch = torch.atan2(torch.full_like(dx, GAZE_CAMERA_Z - BALL_RADIUS), torch.hypot(dx, dy))
    # Up close the bearing from the camera is ill-conditioned: use the root's.
    yaw = torch.atan2(dy, ball[:, 0].clamp(min=0.05)) * ((ball[:, 0] - 0.10) / 0.15).clamp(0.0, 1.0)
    gaze = torch.zeros(ball.shape[0], 4, device=ball.device)
    near, far = GAZE_SEARCH_PITCHES
    look_near = lost_for.clamp(min=0.0) % GAZE_SEARCH_PERIOD_S < GAZE_SEARCH_PERIOD_S / 2
    search = torch.where(look_near, torch.full_like(pitch, near), torch.full_like(pitch, far))
    gaze[:, 1] = torch.where(seen, pitch.clamp(0.0, GAZE_MAX_PITCH), search)
    gaze[:, 2] = torch.where(seen, yaw.clamp(-GAZE_MAX_YAW, GAZE_MAX_YAW), torch.zeros_like(yaw))
    return gaze


def actor_slots(
    ball: torch.Tensor, heading_error: torch.Tensor, foot: torch.Tensor, seen: torch.Tensor
) -> torch.Tensor:
    """The three twist slots of the actor observation (see the module docstring)."""
    slots = torch.stack((ball[:, 0], ball[:, 1] - foot * KICK_BALL_ABS_Y, heading_error), dim=-1)
    slots[:, :2] = slots[:, :2] * seen.unsqueeze(-1)
    return slots


def ray_to_ball(
    camera: torch.Tensor, ray: torch.Tensor, max_distance: float = MAX_BALL_DISTANCE
) -> tuple[torch.Tensor, torch.Tensor]:
    """Intersect a viewing ray with the plane of the ball's centre.

    ``camera`` (N, 3) and ``ray`` (N, 3) share any frame whose z is up and
    whose origin is on the ground. Returns (N, 2) and whether the hit is usable.
    """
    drop = camera[:, 2] - BALL_RADIUS
    down = -ray[:, 2]
    scale = drop / down.clamp(min=1e-3)
    offset = ray[:, :2] * scale.unsqueeze(-1)
    usable = (down > 1e-3) & (drop > 0.0) & (offset.norm(dim=-1) < max_distance)
    return camera[:, :2] + offset, usable


def in_view(ray_camera: torch.Tensor, margin: float = 0.0) -> torch.Tensor:
    """Is a direction (N, 3) in the head_camera SITE frame inside the image?

    The site's axes are x out of the lens, y left, z up.
    """
    depth, left, up = ray_camera.unbind(-1)
    lateral = torch.atan2(left.abs(), depth)
    vertical = torch.atan2(up.abs(), depth)
    return (
        (depth > 0.0)
        & (lateral < CAMERA_HALF_FOV_LATERAL - margin)
        & (vertical < CAMERA_HALF_FOV_VERTICAL - margin)
    )
