"""Hopscotch modules that need neither ROS 2 nor MuJoCo: the board, the kick
planner, the kick grammar and the simulator's wire protocol.
"""

import pathlib
import socket
import sys
import xml.etree.ElementTree as ET

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
ROBOT_DIR = REPO / "src" / "mjlab_microduck" / "robot" / "microduck"
sys.path.insert(0, str(REPO / "ros2_microduck" / "src" / "hopscotch"))

from hopscotch import board_geometry as bg, kick_command, sim_ipc  # noqa: E402

SQUARES = range(1, 11)


@pytest.fixture(scope="module")
def board():
    root = ET.parse(ROBOT_DIR / "hopscotch_board.xml").getroot()
    return {el.get("name"): el for el in root.iter() if el.get("name")}


def _floats(el, attr):
    return [float(v) for v in el.get(attr).split()]


@pytest.mark.parametrize("square", SQUARES)
def test_square_centres_are_inside_their_square(square):
    assert bg.square_for_point(*bg.square_center(square)) == square


def test_off_the_board_is_no_square():
    for x, y in [(0.0, 0.0), (0.45, 0.2), (1.05, -0.2), (2.6, 0.0), (2.4, 0.35)]:
        assert bg.square_for_point(x, y) is None


@pytest.mark.parametrize("square", SQUARES)
def test_every_square_is_reachable_from_home(square):
    assert bg.kick_lands_on_square(square)


def test_kick_planner_follows_the_duck():
    # From 0.3 m further back the ball needs 0.3 m more travel, so a harder
    # kick. The landing prediction has to move with the duck too: it used to
    # stay at HOME, and picked the foot for the wrong spot.
    assert bg.kick_for_square(7, duck_x=-0.3)[1] > bg.kick_for_square(7)[1]
    _, x_home, _ = bg.predict_kick("kick_right", 1.0)
    _, x_back, _ = bg.predict_kick("kick_right", 1.0, duck_x=-0.3)
    assert x_back == pytest.approx(x_home - 0.3)
    assert not bg.kick_lands_on_square(1, duck_x=1.0)


def test_kick_grammar():
    assert kick_command.parse_kick_command("kick_left", 0.0) == ("kick_left", None)
    assert kick_command.parse_kick_command(" kick_right:1.25 ", 0.0) == ("kick_right", 1.25)
    assert kick_command.parse_kick_command("kick_square:7", 0.0) == bg.kick_for_square(7)
    assert kick_command.target_square("kick_square:7") == 7
    assert kick_command.target_square("kick_right:1.25") is None
    assert not kick_command.is_kick_command("stop")


def test_kick_speed_is_clamped_to_the_trained_range():
    low, high = bg.KICK_SPEED_LIMITS
    assert kick_command.parse_kick_command("kick_left:0.01", 0.0)[1] == low
    assert kick_command.parse_kick_command("kick_left:9", 0.0)[1] == high


@pytest.mark.parametrize("cmd", [
    "kick_right:nan", "kick_right:inf", "kick_right:-1", "kick_right:fast",
    "kick_square:", "kick_square:0", "kick_square:11", "kick_square:x", "roulade",
])
def test_bad_kick_commands_raise(cmd):
    with pytest.raises(ValueError):
        kick_command.parse_kick_command(cmd, 0.0)


def test_kick_speed_limits_match_the_training_range():
    source = (REPO / "src/mjlab_microduck/tasks/microduck_ball_kick_speed_env_cfg.py").read_text()
    assert f"KICK_SPEED_RANGE = ({bg.KICK_SPEED_LIMITS[0]}, {bg.KICK_SPEED_LIMITS[1]})" in source


def test_geometry_matches_the_scene(board):
    for name, (x, y, rgb) in bg.FIDUCIALS.items():
        geom = board[f"fiducial_{name}"]
        assert _floats(geom, "pos")[:2] == pytest.approx([x, y])
        assert [255 * v for v in _floats(geom, "rgba")[:3]] == pytest.approx(rgb)
    cam = board[bg.CAMERA_NAME]
    assert _floats(cam, "pos") == pytest.approx(bg.CAMERA_POSITION)
    assert _floats(cam, "fovy") == [bg.CAMERA_FOVY_DEG]
    # The lines across the board sit on the edges of the squares.
    edges = sorted({x for sq in bg.SQUARES for x in sq[1:3]})
    lines = [_floats(board[f"board_hline_{i}"], "pos")[0] for i in range(len(edges))]
    assert lines == pytest.approx(edges)


def test_wire_protocol_round_trip():
    a, b = socket.socketpair()
    with a, b:
        image = bytes(range(12))
        sim_ipc.send_frame(a, sim_ipc.MSG_IMAGE, sim_ipc.pack_image(0, 1.7e9 + 0.25, 2, 2, image))
        sim_ipc.send_frame(a, sim_ipc.MSG_BEHAVIOR, sim_ipc.pack_behavior("kick_square:7"))
        kind, body = sim_ipc.read_frame(b)
        assert kind == sim_ipc.MSG_IMAGE
        assert sim_ipc.unpack_image(body) == (0, 1.7e9 + 0.25, 2, 2, image)
        kind, body = sim_ipc.read_frame(b)
        assert (kind, sim_ipc.unpack_behavior(body)) == (sim_ipc.MSG_BEHAVIOR, "kick_square:7")
        a.shutdown(socket.SHUT_WR)
        assert sim_ipc.read_frame(b) is None
