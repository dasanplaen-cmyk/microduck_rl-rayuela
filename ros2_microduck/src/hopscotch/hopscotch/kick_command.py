"""Kick commands on /hopscotch/behavior_cmd, shared by sim_setup (sim_worker) and
vision_node (stdlib only — imported from both the venv and ROS's Python).

Grammar:
    kick_right / kick_left      fixed-speed kick (the original policies)
    kick_right:1.25             kick with a target ball exit speed, m/s
                                (clamped to board_geometry.KICK_SPEED_LIMITS)
    kick_square:7              pick foot + speed to land on square 7
                                (board_geometry.kick_for_square)
"""

import math

from hopscotch import board_geometry

KICK_FEET = ("kick_left", "kick_right")


def is_kick_command(cmd: str) -> bool:
    name = cmd.strip().split(":", 1)[0]
    return name in KICK_FEET or name == "kick_square"


def parse_kick_command(cmd: str, duck_x: float) -> tuple[str, float | None]:
    """Resolve a kick command to (behavior name, target speed or None).

    ``duck_x``: current trunk x, for kick_square's distance (the duck is
    assumed to face down the board, as it does after going home).
    Raises ValueError on a malformed command.
    """
    name, _, arg = cmd.strip().partition(":")
    if name == "kick_square":
        return board_geometry.kick_for_square(int(arg), duck_x=duck_x)
    if name in KICK_FEET:
        if not arg:
            return name, None
        speed = float(arg)
        # float() also takes "nan" and "inf"; a NaN here would go straight
        # into the policy's observation and come back as NaN joint targets.
        if not math.isfinite(speed) or speed <= 0.0:
            raise ValueError(f"kick speed must be a positive number, got {arg!r}")
        low, high = board_geometry.KICK_SPEED_LIMITS
        return name, min(max(speed, low), high)
    raise ValueError(f"not a kick command: {cmd!r}")


def target_square(cmd: str) -> int | None:
    """The square a valid kick_square command aims at; None for other kicks."""
    name, _, arg = cmd.strip().partition(":")
    return int(arg) if name == "kick_square" else None
