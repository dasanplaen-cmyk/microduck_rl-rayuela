"""The camera calibration, on drawn views of the board (no simulator, no ROS)."""

import math

import cv2
import numpy as np
import pytest

from hopscotch import board_geometry, camera_calibration as cal

INTRINSICS = cal.Intrinsics.simulated()
SCENE_CAMERA = board_geometry.CAMERA_POSITION
DUCK = (0.6, 0.1)


def look_at(position, target=(0.55, 0.0, 0.0), roll=0.0) -> cal.Calibration:
    """The true pose of a camera, in the form the module reports it."""
    forward = np.subtract(target, position).astype(float)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, (0.0, 0.0, 1.0))
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    c, s = math.cos(roll), math.sin(roll)
    rotation = np.array([c * right + s * down, c * down - s * right, forward])
    return cal.Calibration(rotation, -rotation @ np.array(position, dtype=float),
                           INTRINSICS.k, (), 0.0)


def draw(camera, hide=(), duck=DUCK, ball=(1.6, -0.2)) -> np.ndarray:
    """The board as that camera sees it: discs, duck feet and ball."""
    image = np.full((720, 1280, 3), 190, dtype=np.uint8)

    def disc(x, y, z, radius, rgb):
        angles = np.linspace(0.0, 2.0 * math.pi, 40, endpoint=False)
        ring = np.array([(x + radius * math.cos(a), y + radius * math.sin(a), z) for a in angles])
        polygon = np.round(camera.project(ring) * 16).astype(np.int32)
        cv2.fillPoly(image, [polygon], tuple(int(v) for v in rgb[::-1]), cv2.LINE_AA, shift=4)

    for name, (x, y, rgb) in board_geometry.FIDUCIALS.items():
        if name not in hide:
            disc(x, y, cal.FIDUCIAL_HEIGHT_M, cal.FIDUCIAL_RADIUS_M, rgb)
    for x, y in filter(None, (duck, ball)):
        disc(x, y, 0.0, 0.03, (255, 140, 0))
    return image


def solve(image, duck=DUCK, previous=None):
    return cal.calibrate(cal.find_fiducials(image), INTRINSICS, duck,
                         cal.find_orange(image), previous)


@pytest.mark.parametrize("position, roll", [
    (SCENE_CAMERA, 0.0), ((0.3, -1.4, 1.7), 0.1), ((-0.6, 0.9, 1.8), -0.1)])
def test_four_fiducials_give_the_camera_pose(position, roll):
    truth = look_at(position, roll=roll)
    found = solve(draw(truth))
    assert len(found.fiducials) == 4
    assert math.dist(found.position, position) < 0.01
    assert np.allclose(found.rotation, truth.rotation, atol=0.01)


def test_from_anywhere_around_the_board():
    rng = np.random.default_rng(1)
    world = np.array([(x, y, cal.FIDUCIAL_HEIGHT_M) for x, y, _ in board_geometry.FIDUCIALS.values()])
    tried = 0
    while tried < 40:
        position = rng.uniform((-1.5, -2.0, 1.0), (3.5, 2.0, 2.2))
        truth = look_at(position, rng.uniform((0.5, -0.2, 0.0), (1.4, 0.2, 0.0)))
        if not np.all(np.abs(truth.project(world) - (640, 360)) < (600, 320)):
            continue  # it does not see the four discs whole
        if max(math.dist(position, disc) for disc in world) > 3.7:
            continue  # beyond about 4 m a disc is too few pixels to be found
        tried += 1
        found = solve(draw(truth, duck=None, ball=None), duck=None)
        assert found is not None and math.dist(found.position, position) < 0.02, position


def test_the_canvas_homography_puts_the_floor_where_it_is():
    truth = look_at((0.1, -1.1, 1.6))
    found = solve(draw(truth))
    for point in [(0.45, 0.0), (1.35, 0.15), (2.1, -0.3)]:
        pixel = truth.project(np.array([(*point, 0.0)]))[0]
        canvas = cv2.perspectiveTransform(pixel.reshape(1, 1, 2), found.canvas_homography())
        assert math.dist(board_geometry.canvas_to_world(*canvas.ravel()), point) < 0.005


@pytest.mark.parametrize("hidden", list(board_geometry.FIDUCIALS))
def test_three_fiducials_need_the_duck(hidden):
    image = draw(look_at(SCENE_CAMERA), hide=(hidden,))
    found = solve(image, previous=SCENE_CAMERA)
    assert hidden not in found.fiducials
    assert math.dist(found.position, SCENE_CAMERA) < 0.05
    assert solve(image, duck=None) is None
    # The robot says it is where the camera sees nothing orange.
    assert solve(image, duck=(2.2, 0.3)) is None


def test_two_fiducials_are_not_enough():
    assert solve(draw(look_at(SCENE_CAMERA), hide=("near_left", "far_left"))) is None


class Film:
    """Feeds a CalibrationMonitor at the camera's 16 Hz."""

    def __init__(self):
        self.monitor = cal.CalibrationMonitor(INTRINSICS)
        self.now = 0.0

    def show(self, image, seconds=1.0, duck=DUCK) -> int:
        """Returns how many times it calibrated."""
        times = 0
        for _ in range(round(seconds * 16)):
            self.now += 1.0 / 16.0
            times += self.monitor.update(image, self.now, duck)
        return times


def test_it_calibrates_once_and_then_leaves_it_alone():
    film = Film()
    assert film.show(draw(look_at(SCENE_CAMERA)), 3.0) == 1
    assert film.monitor.state == cal.CALIBRATED


def test_a_moved_camera_is_recalibrated():
    film = Film()
    film.show(draw(look_at(SCENE_CAMERA)))
    for step in range(8):  # on its way: a different view in every frame
        moving = look_at((SCENE_CAMERA[0] + 0.03 * step, SCENE_CAMERA[1], SCENE_CAMERA[2]))
        assert film.show(draw(moving), 1.0 / 16.0) == 0
    assert film.monitor.state == cal.MOVING
    assert film.monitor.calibration is None  # nothing is measured meanwhile
    place = (0.1, -1.0, 1.6)
    assert film.show(draw(look_at(place))) == 1
    assert math.dist(film.monitor.calibration.position, place) < 0.01
    assert film.monitor.count == 2


def test_the_duck_walking_over_a_fiducial_is_not_a_move():
    film = Film()
    film.show(draw(look_at(SCENE_CAMERA)))
    assert film.show(draw(look_at(SCENE_CAMERA), hide=("near_left",)), 2.0) == 0
    assert film.monitor.state == cal.CALIBRATED


def test_a_covered_camera_is_lost_until_it_sees_the_board_again():
    film = Film()
    film.show(draw(look_at(SCENE_CAMERA)))
    film.show(np.zeros((720, 1280, 3), dtype=np.uint8), 2.0)
    assert film.monitor.state == cal.LOST
    assert film.monitor.calibration is None
    assert film.show(draw(look_at(SCENE_CAMERA))) == 1


def test_restart_calibrates_again():
    film = Film()
    image = draw(look_at(SCENE_CAMERA))
    film.show(image)
    film.monitor.restart()
    assert film.monitor.calibration is None
    assert film.show(image) == 1
