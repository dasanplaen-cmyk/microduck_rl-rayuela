"""The playground scenery must not interfere with the game: same floor and ball
physics, a clear kick line, an unobstructed board and no fiducial look-alikes.
"""

import colorsys
import math
import pathlib
import sys

import mujoco
import numpy as np
import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
SCENE = REPO / "src/mjlab_microduck/robot/microduck/hopscotch_scene.xml"
sys.path.insert(0, str(REPO / "ros2_microduck" / "src" / "hopscotch"))

from hopscotch import board_geometry as bg  # noqa: E402

GAME_PREFIXES = ("floor", "board_", "square_", "fiducial_", "start_spot", "ball_geom")


@pytest.fixture(scope="module")
def scene():
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def _name(model, geom):
    return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom) or ""


def _scenery(model):
    robot = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "trunk_base")
    for geom in range(model.ngeom):
        body = model.geom_bodyid[geom]
        if model.body_rootid[body] != robot and not _name(model, geom).startswith(GAME_PREFIXES):
            yield geom


def _corners(model, data, geom):
    """World corners of the geom's local bounding box."""
    centre, half = model.geom_aabb[geom][:3], model.geom_aabb[geom][3:]
    signs = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3)
    return data.geom_xpos[geom] + (centre + signs * half) @ data.geom_xmat[geom].reshape(3, 3).T


def test_there_is_scenery(scene):
    assert len(list(_scenery(scene[0]))) > 80


def test_floor_and_ball_physics_are_the_calibrated_ones(scene):
    model, _ = scene
    floor, ball = model.geom("floor"), model.geom("ball_geom")
    assert floor.friction == pytest.approx([1.0, 0.005, 0.0001])
    assert ball.friction == pytest.approx([0.5, 0.005, 0.002])
    assert ball.condim[0] == 6
    assert model.body("ball").mass[0] == pytest.approx(0.015)


def test_kick_line_is_clear(scene):
    # The hardest calibrated kick travels 3.6 m and drifts up to 7.5 deg.
    model, data = scene
    reach = max(row[1] for table in bg.KICK_TABLES.values() for row in table) + bg.KICK_BALL_OFFSET_X
    for geom in _scenery(model):
        if not model.geom_contype[geom]:
            continue
        low, high = _corners(model, data, geom).min(0), _corners(model, data, geom).max(0)
        in_line = high[0] > -0.6 and low[0] < reach + 0.1 and high[1] > -0.75 and low[1] < 0.75
        assert not in_line, _name(model, geom)


def test_nothing_hides_the_board_from_the_camera(scene):
    # Project every corner from the camera onto the ground: if none falls on
    # the canvas vision_node works on, no geom can cover any of it.
    model, data = scene
    cam = np.array(bg.CAMERA_POSITION)
    (x0, x1), (y0, y1) = bg.TOPDOWN_WORLD_X_RANGE, bg.TOPDOWN_WORLD_Y_RANGE
    for geom in _scenery(model):
        corners = _corners(model, data, geom)
        if corners[:, 2].max() < 0.001 or corners[:, 2].min() >= cam[2]:
            continue  # painted on the ground, under the board plate
        z = np.minimum(corners[:, 2], cam[2] - 0.05)
        ground = cam[:2] + (corners[:, :2] - cam[:2]) * (cam[2] / (cam[2] - z))[:, None]
        low, high = ground.min(0), ground.max(0)
        covers = high[0] > x0 and low[0] < x1 and high[1] > y0 and low[1] < y1
        assert not covers, _name(model, geom)


def test_scenery_avoids_the_fiducial_colours(scene):
    model, _ = scene
    for geom in _scenery(model):
        mat = model.geom_matid[geom]
        rgb = 255 * (model.mat_rgba[mat] if mat >= 0 else model.geom_rgba[geom])[:3]
        for name, (_, _, ref) in bg.FIDUCIALS.items():
            assert math.dist(rgb, ref) > 80, f"{_name(model, geom)} looks like {name}"


def test_square_colours_are_too_pale_to_be_detected(scene):
    # vision_node only looks at saturation >= 100/255, for ball and fiducials.
    model, _ = scene
    for square in range(1, 11):
        rgb = model.geom(f"square_fill_{square}").rgba[:3]
        assert colorsys.rgb_to_hsv(*rgb)[1] < 100 / 255
