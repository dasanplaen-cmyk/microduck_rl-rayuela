"""Ball detection and baseline command shaping of scripts/ball_approach_demo.py."""

import pathlib
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
import ball_approach_demo as demo  # noqa: E402

from mjlab_microduck.robot.microduck_constants import MICRODUCK_STANDUP_ROBOT_CFG  # noqa: E402

ORANGE, CORAL, YELLOW, GRASS = (230, 127, 5), (230, 107, 97), (247, 204, 64), (110, 160, 90)


def _frame(discs, height=360, width=640):
    image = np.full((height, width, 3), GRASS, dtype=np.uint8)
    v, u = np.mgrid[:height, :width] + 0.5
    for cu, cv, radius, colour in discs:
        image[(u - cu) ** 2 + (v - cv) ** 2 < radius**2] = colour
    return image


def test_ball_centre_and_radius():
    assert demo.find_ball(_frame([(200, 150, 40, ORANGE)])) == pytest.approx((200, 150, 40), abs=1)


@pytest.mark.parametrize("centre", [(300, 345), (300, 15), (625, 180), (12, 180)])
def test_centre_survives_the_image_border(centre):
    # Next to the feet about a third of the ball is out of the image.
    u, v, radius = demo.find_ball(_frame([(*centre, 45, ORANGE)]))
    assert (u, v, radius) == pytest.approx((*centre, 45), abs=1.5)


def test_playground_colours_are_not_the_ball():
    assert demo.find_ball(_frame([(200, 150, 60, CORAL), (400, 150, 60, YELLOW)])) is None


def test_a_few_pixels_are_not_a_ball():
    assert demo.find_ball(_frame([(200, 150, 1.5, ORANGE)])) is None


def test_baseline_command_clears_the_dead_zone():
    slow = torch.tensor([[0.06, 0.08, 0.3]])
    walk = demo.over_dead_zone(slow, stalled=False)
    assert float(walk[0, :2].norm()) == pytest.approx(demo.WALK_SPEED)
    assert float(walk[0, 0] / walk[0, 1]) == pytest.approx(0.75)
    assert float(demo.over_dead_zone(slow, stalled=True)[0, :2].norm()) == pytest.approx(demo.WALK_SPEED_STALLED)
    turn = demo.over_dead_zone(torch.tensor([[0.0, 0.0, -0.6]]), stalled=False)
    assert turn.tolist() == [[0.0, 0.0, -demo.WALK_TURN]]
    assert demo.over_dead_zone(torch.zeros(1, 3), stalled=True).abs().sum() == 0


def test_the_motors_are_as_late_as_in_training():
    for actuator in MICRODUCK_STANDUP_ROBOT_CFG.articulation.actuators:
        assert actuator.delay_min_lag <= demo.MOTOR_DELAY <= actuator.delay_max_lag
