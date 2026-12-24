"""BallApproach: camera model, teacher and cfg invariants (CPU)."""

import itertools
import math

import mujoco
import pytest
import torch

from mjlab_microduck import ball_seek
from mjlab_microduck.robot.microduck_constants import MICRODUCK_GROUNDCONTACT_XML
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.microduck_ball_approach_env_cfg import (
    SPAWN_STAGES,
    make_microduck_ball_approach_env_cfg,
)
from mjlab_microduck.tasks.microduck_ball_kick_env_cfg import (
    BALL_OFFSET_ABS_Y,
    BALL_OFFSET_X,
    BALL_RADIUS,
)
from mjlab_microduck.tasks.microduck_velocity_env_cfg import make_microduck_velocity_env_cfg


@pytest.fixture(scope="module")
def cfg():
    return make_microduck_ball_approach_env_cfg()


def _t(*values):
    return torch.tensor(values, dtype=torch.float32)


# ── cfg ──────────────────────────────────────────────────────────────────────

def test_actor_layout_is_the_shared_one(cfg):
    base = make_microduck_velocity_env_cfg()
    assert list(cfg.observations["actor"].terms) == list(base.observations["actor"].terms)
    assert cfg.observations["actor"].terms["command"].func is mdp.ball_camera_slots


def test_only_the_critic_sees_the_true_ball(cfg):
    privileged = {mdp.ball_spot_state, mdp.ball_pos_in_base, mdp.ball_vel_in_base}
    assert privileged <= {t.func for t in cfg.observations["critic"].terms.values()}
    assert not privileged & {t.func for t in cfg.observations["actor"].terms.values()}


def test_reward_signs(cfg):
    assert cfg.rewards["ball_spot"].weight > 0
    assert cfg.rewards["ball_disturbed"].weight < 0  # a cost, >= 0


def test_resting_on_the_head_ends_the_episode(cfg):
    # A duck that fell on its face rests at ~59 deg: it must not be paid for that.
    assert cfg.terminations["fell_over"].params["limit_angle"] < math.radians(55.0)


def test_gaze_is_updated_after_the_ball_estimate(cfg):
    names = list(cfg.commands)
    assert names.index("twist") < names.index("head_pose")


def test_ball_is_placed_after_the_robot(cfg):
    names = list(cfg.events)
    assert names.index("reset_base") < names.index("reset_ball")


def test_spawn_only_widens():
    for a, b in zip(SPAWN_STAGES, SPAWN_STAGES[1:]):
        assert a["step"] < b["step"]
        for key in ("bearing", "kick_heading", "lost_prob"):
            assert a[key] <= b[key]
        assert a["distance"][1] <= b["distance"][1]


# ── geometry ─────────────────────────────────────────────────────────────────

def test_kick_spot_matches_the_kick_training():
    assert (ball_seek.KICK_BALL_X, ball_seek.KICK_BALL_ABS_Y) == (BALL_OFFSET_X, BALL_OFFSET_ABS_Y)
    assert ball_seek.BALL_RADIUS == BALL_RADIUS


@pytest.mark.parametrize("foot", [-1.0, 1.0])
def test_ready_to_kick_looks_the_same_for_both_feet(foot):
    ball = _t([BALL_OFFSET_X, foot * BALL_OFFSET_ABS_Y])
    seen = torch.tensor([True])
    slots = ball_seek.actor_slots(ball, _t(0.0), _t(foot), seen)
    assert slots[0].tolist() == pytest.approx([BALL_OFFSET_X, 0.0, 0.0], abs=1e-6)
    command, arrived = ball_seek.approach_velocity(ball, _t(0.0), _t(foot), seen, torch.tensor([False]), _t(0.0))
    assert arrived.item() and command.abs().max() == 0.0


def test_teacher_reaches_the_spot_without_walking_through_the_ball():
    cases = list(itertools.product(
        [(0.8, 0.0), (0.6, 0.4), (0.6, -0.4), (0.25, 0.1), (0.15, -0.1)], [-0.8, 0.0, 0.8], [-1.0, 1.0]))
    n = len(cases)
    ball_w = _t(*[list(c[0]) for c in cases])
    kick_yaw = torch.atan2(ball_w[:, 1], ball_w[:, 0]) + _t(*[c[1] for c in cases])
    foot = _t(*[c[2] for c in cases])
    seen = torch.ones(n, dtype=torch.bool)
    pos, yaw, arrived = torch.zeros(n, 2), torch.zeros(n), ~seen
    closest = torch.full((n,), 9.0)
    for _ in range(int(15.0 / 0.02)):
        rel = ball_seek.rotate(ball_w - pos, -yaw)
        closest = torch.minimum(closest, rel.norm(dim=-1))
        v, arrived = ball_seek.approach_velocity(rel, ball_seek.wrap(kick_yaw - yaw), foot, seen, arrived, yaw)
        pos = pos + ball_seek.rotate(v[:, :2], yaw) * 0.02
        yaw = yaw + v[:, 2] * 0.02
    assert arrived.all(), [c for c, a in zip(cases, arrived) if not a]
    # At the spot the ball is 99 mm away; closer means a foot has swept it.
    assert closest.min() > 0.085


@pytest.mark.parametrize("head_pitch, turns", [(0.0, False), (0.45, True), (1.0, True)])
def test_a_lost_ball_is_searched_for_with_the_head_down(head_pitch, turns):
    command, _ = ball_seek.approach_velocity(
        _t([0.5, 0.0]), _t(0.0), _t(1.0), torch.tensor([False]), torch.tensor([True]), _t(head_pitch))
    assert command[0, :2].abs().max() == 0.0 and (command[0, 2] > 0.0) == turns


@pytest.mark.parametrize("ball", [(0.09, 0.042), (0.09, -0.042), (0.3, 0.05), (0.7, 0.1), (1.2, -0.2)])
def test_the_search_covers_near_and_far(ball):
    lost = torch.tensor([False])
    looks = [ball_seek.gaze_target(torch.zeros(1, 2), lost, _t(t))[0] for t in (0.5, 1.5)]
    assert any(ball_seek.in_view(_scene_with_ball(ball, g)[2].unsqueeze(0)).item() for g in looks)


def _scene_with_ball(ball_xy, gaze):
    """Robot at HOME with the head at ``gaze`` and a ball on the ground."""
    spec = mujoco.MjSpec.from_file(str(MICRODUCK_GROUNDCONTACT_XML))
    model = spec.compile()
    data = mujoco.MjData(model)
    home = {"neck_pitch": 0.3491, "head_pitch": 0.3491, "head_yaw": 0.0, "head_roll": 0.0}
    root = next(j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE)
    adr = model.jnt_qposadr[root]
    data.qpos[adr:adr + 7] = [0, 0, 0.115, 1, 0, 0, 0]
    for (name, q), delta in zip(home.items(), gaze):
        data.joint(name).qpos[0] = q + float(delta)
    mujoco.mj_forward(model, data)
    site = data.site("head_camera")
    rot = torch.tensor(site.xmat.reshape(3, 3), dtype=torch.float32)
    cam = torch.tensor(site.xpos, dtype=torch.float32)
    ray = torch.tensor([*ball_xy, BALL_RADIUS]) - cam
    return cam, ray, rot.T @ ray


@pytest.mark.parametrize("ball", [
    (0.09, 0.042), (0.09, -0.042), (0.15, 0.05), (0.25, -0.1), (0.4, 0.3), (0.8, -0.5), (1.2, 0.0)])
def test_gaze_keeps_the_ball_in_the_image(ball):
    gaze = ball_seek.gaze_target(_t(list(ball)), torch.tensor([True]), _t(0.0))
    cam, ray, ray_cam = _scene_with_ball(ball, gaze[0])
    assert ball_seek.in_view(ray_cam.unsqueeze(0), margin=math.radians(3)).item()
    # ... and the ground projection gives the ball back.
    measured, usable = ball_seek.ray_to_ball(cam.unsqueeze(0), ray.unsqueeze(0))
    assert usable.item() and measured[0].tolist() == pytest.approx(ball, abs=1e-3)


def test_a_level_head_cannot_see_a_ball_at_the_feet():
    _, _, ray_cam = _scene_with_ball((0.09, 0.042), torch.zeros(4))
    assert not ball_seek.in_view(ray_cam.unsqueeze(0)).item()
