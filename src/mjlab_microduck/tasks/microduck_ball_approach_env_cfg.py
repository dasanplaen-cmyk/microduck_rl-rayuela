"""Microduck BallApproach — find the ball with the head camera, walk up to it
and stop exactly where the kick policies need it.

The kick policies are blind: they were trained with the ball within 15 mm of
the toe, and until now an operator (or the simulator) had to put it there. This
policy closes that gap, so the robot can chain

    BallApproach  ->  standing  ->  BallKickSpeed (left or right)

Built on the velocity recipe, so DR, noise, delays and gait rewards stay in
sync with the walking policy. What changes:

  - Twist slots (actor): the ball as the camera reports it, not a velocity (see
    mjlab_microduck.ball_seek). The layout stays 61D.
  - Twist command (rewards, critic): a velocity teacher that knows the true ball
    position. Every tracking and gait term of the recipe follows it unchanged,
    so this is as learnable as walking — the policy only has to work out the
    teacher's command from what the camera shows.
  - Head slots: a gaze command that keeps the ball in the image. With a level
    head the camera sees no ground closer than ~0.4 m, and at the kick spot the
    ball is almost under it.
  - Added rewards: standing on the spot (centimetres, where velocity tracking
    is blind) and not touching the ball on the way.

Images are not rendered in training: the ball is projected through the real
camera pose and field of view, with a detector's rate, latency, noise and
dropouts. That is what lets thousands of envs run on one GPU, and it leaves
colour and lighting to the detector, where they can be fixed without retraining.
"""

import dataclasses
import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    ObservationTermCfg,
    RewardTermCfg,
)

from mjlab_microduck.robot.microduck_constants import (
    MICRODUCK_BALL_CFG,
    MICRODUCK_STANDUP_ROBOT_CFG,
)
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    NUM_STEPS_PER_ENV,
    MicroduckRlCfg,
    make_microduck_velocity_env_cfg,
)

# 1 m at 0.25 m/s, plus searching, lining up and standing still for a while.
EPISODE_LENGTH_S = 10.0

SPOT_REWARD_WEIGHT = 3.0
BALL_DISTURBED_WEIGHT = -5.0

# Looking down at the ball, the duck falls on its face and comes to rest propped
# on its head at ~59 deg. The recipe's 70 deg limit never fires there, and lying
# still with the head on target pays: with it, two thirds of the robots ended up
# like that after 500 iterations.
FELL_OVER_LIMIT = math.radians(45.0)

# Where the ball starts: first in plain sight and close, then all around.
SPAWN_STAGES = [
    {"step": 0,
     "distance": (0.18, 0.40), "bearing": 0.25, "kick_heading": 0.15, "at_spot_prob": 0.30, "lost_prob": 0.0},
    {"step": 400 * NUM_STEPS_PER_ENV,
     "distance": (0.18, 0.70), "bearing": 0.40, "kick_heading": 0.35, "at_spot_prob": 0.25, "lost_prob": 0.05},
    {"step": 800 * NUM_STEPS_PER_ENV,
     "distance": (0.18, 1.00), "bearing": 0.60, "kick_heading": 0.60, "at_spot_prob": 0.20, "lost_prob": 0.15},
    {"step": 1200 * NUM_STEPS_PER_ENV,
     "distance": (0.18, 1.20), "bearing": 0.60, "kick_heading": 0.80, "at_spot_prob": 0.20, "lost_prob": 0.20},
]


def make_microduck_ball_approach_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_velocity_env_cfg(play=play)
    cfg.episode_length_s = EPISODE_LENGTH_S

    # Same robot model as the kick envs (the one with the head_camera frame,
    # and whose whole leg can touch the ball). The robot stays the first entity.
    cfg.scene.entities = {"robot": MICRODUCK_STANDUP_ROBOT_CFG, "ball": MICRODUCK_BALL_CFG}
    cfg.sim.nconmax = 50

    # ── Commands ─────────────────────────────────────────────────────────────
    twist = cfg.commands["twist"]
    accepted = {f.name for f in dataclasses.fields(microduck_mdp.BallApproachCommandCfg)}
    approach = microduck_mdp.BallApproachCommandCfg(
        **{k: v for k, v in vars(twist).items() if k in accepted}
    )
    # The kick direction and the camera's calibration error last an episode.
    approach.resampling_time_range = (1.0e6, 1.0e6)
    approach.debug_vis = False
    # Order matters: the gaze reads the ball estimate of the approach command.
    cfg.commands = {
        "twist": approach,
        "head_pose": microduck_mdp.BallGazeCommandCfg(
            resampling_time_range=(1.0e6, 1.0e6), approach_command="twist"
        ),
        "body_pose": cfg.commands["body_pose"],
    }

    # ── Observations ─────────────────────────────────────────────────────────
    cfg.observations["actor"].terms["command"] = ObservationTermCfg(
        func=microduck_mdp.ball_camera_slots, params={"command_name": "twist"}
    )
    critic = cfg.observations["critic"].terms
    critic["ball_spot"] = ObservationTermCfg(
        func=microduck_mdp.ball_spot_state, params={"command_name": "twist"}
    )
    critic["ball_position"] = ObservationTermCfg(
        func=microduck_mdp.ball_pos_in_base, params={"asset_name": "ball"}
    )
    critic["ball_velocity"] = ObservationTermCfg(
        func=microduck_mdp.ball_vel_in_base, params={"asset_name": "ball"}
    )

    # ── Rewards ──────────────────────────────────────────────────────────────
    cfg.rewards["ball_spot"] = RewardTermCfg(
        func=microduck_mdp.ball_spot_reward, weight=SPOT_REWARD_WEIGHT, params={"command_name": "twist"}
    )
    cfg.rewards["ball_disturbed"] = RewardTermCfg(
        func=microduck_mdp.ball_disturbed_cost, weight=BALL_DISTURBED_WEIGHT, params={"asset_name": "ball"}
    )

    # ── Terminations ─────────────────────────────────────────────────────────
    cfg.terminations["fell_over"].params["limit_angle"] = FELL_OVER_LIMIT

    # ── Events: the ball, once the robot's own reset is done ─────────────────
    stage = SPAWN_STAGES[-1 if play else 0]
    cfg.events["reset_ball"] = EventTermCfg(
        func=microduck_mdp.reset_ball_for_approach,
        mode="reset",
        params={k: v for k, v in stage.items() if k != "step"} | {"asset_name": "ball"},
    )

    # ── Curriculum ───────────────────────────────────────────────────────────
    # These two widen command ranges that no longer exist here.
    del cfg.curriculum["standing_envs"]
    del cfg.curriculum["head_pose_range"]
    if not play:
        cfg.curriculum["ball_spawn"] = CurriculumTermCfg(
            func=microduck_mdp.ball_approach_curriculum,
            params={"event_name": "reset_ball", "stages": SPAWN_STAGES},
        )
    return cfg


MicroduckBallApproachRlCfg = dataclasses.replace(
    MicroduckRlCfg, experiment_name="ball_approach", run_name="ball_approach", max_iterations=2000
)
