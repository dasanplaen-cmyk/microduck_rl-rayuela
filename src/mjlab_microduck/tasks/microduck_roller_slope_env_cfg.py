"""Microduck roller slope — balanced passive descent.

The robot spawns just onto a descending ramp, already rolling, and lets itself
glide while staying upright. No steering: the twist command is neutralised
(rel_standing_envs=1.0). Custom flat+ramp terrain (FlatRampTerrainCfg), steepness
curriculum (terrain_levels_slope). Unified 61D obs → interchangeable at runtime
(--new-cmd-obs) — inherited as is from make_microduck_velocity_rollers_env_cfg
(DR/obs untouched here).
"""

import math
import os

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as base_mdp
from mjlab.managers import CurriculumTermCfg, EventTermCfg, RewardTermCfg, TerminationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg, RslRlModelCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.slope_terrain import FlatRampTerrainCfg, RAMP_DEG_MAX
from mjlab_microduck.tasks.microduck_velocity_rollers_env_cfg import (
    make_microduck_velocity_rollers_env_cfg,
)
from mjlab_microduck.tasks.symmetry import PpoWithSymmetryCfg

# Geometry of the flat+ramp+run-out terrain.
FLAT_LENGTH        = 2.0
RAMP_LENGTH_RANGE  = (3.0, 8.0)   # horizontal ramp length, drawn at random per tile
RUNOUT_LENGTH      = 4.0          # plat de sortie en bas
SPAWN_ON_RAMP      = 0.3          # spawn this many m onto the ramp (gravity -> rolling, no skidding)
ENTRY_VELOCITY_X   = (0.25, 0.45) # small initial momentum forward/downhill (m/s)
TILE_SIZE          = (15.0, 4.0)  # >= flat + ramp_max + runout (= 14) + marge
SPAWN_YAW          = (0.0, 0.0)   # facing downhill (+x), fixed

# Steepness in PLAY: None = random (as in training). Set a value 0..1 to force a
# given slope (1.0 = the steepest ~20°, 0.5 = medium). Can be overridden without
# editing the code through the env variable SLOPE_PLAY_DIFFICULTY
# (e.g. SLOPE_PLAY_DIFFICULTY=1.0 uv run play ...; "none"/"random" = random).
PLAY_DIFFICULTY    = None


def _resolve_play_difficulty():
    """Play difficulty: env SLOPE_PLAY_DIFFICULTY, else the constant."""
    raw = os.environ.get("SLOPE_PLAY_DIFFICULTY")
    if raw is None:
        return PLAY_DIFFICULTY
    raw = raw.strip().lower()
    if raw in ("", "none", "random"):
        return None
    try:
        return max(0.0, min(1.0, float(raw)))
    except ValueError:
        print(f"[roller_slope] invalid SLOPE_PLAY_DIFFICULTY='{raw}' -> default {PLAY_DIFFICULTY}")
        return PLAY_DIFFICULTY

# "Fell into the void" termination: below the lowest run-out flat (steepest and
# longest ramp), with a margin => never fires during a normal descent, only if the
# robot leaves the solid ground.
_MAX_DROP  = RAMP_LENGTH_RANGE[1] * math.tan(math.radians(RAMP_DEG_MAX))
VOID_FLOOR = -_MAX_DROP - 0.5


def make_microduck_roller_slope_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_velocity_rollers_env_cfg(play=play)

    # === TERRAIN: flat + ramp (random length) + run-out flat ===
    cfg.scene.terrain = TerrainEntityCfg(
        terrain_type="generator",
        terrain_generator=TerrainGeneratorCfg(
            size=TILE_SIZE,
            curriculum=True,
            num_rows=10,          # 10 niveaux de raideur
            num_cols=1,
            difficulty_range=(0.0, 1.0),
            sub_terrains={
                "flat_ramp": FlatRampTerrainCfg(
                    flat_length=FLAT_LENGTH,
                    ramp_length_range=RAMP_LENGTH_RANGE,
                    runout_length=RUNOUT_LENGTH,
                    spawn_on_ramp=SPAWN_ON_RAMP,
                )
            },
        ),
        max_init_terrain_level=0,  # curriculum: start on the gentlest ramp
    )

    # In play: show varied slopes. difficulty None -> random steepnesses (level drawn
    # over all the rows); a value 0..1 forces a given steepness (1.0 = the steepest).
    # Controlled through SLOPE_PLAY_DIFFICULTY.
    if play:
        play_difficulty = _resolve_play_difficulty()
        if play_difficulty is not None:
            cfg.scene.terrain.terrain_generator.difficulty_range = (play_difficulty, play_difficulty)
        else:
            cfg.scene.terrain.max_init_terrain_level = None

    # === Neutralised COMMAND (pure balance) ===
    command = cfg.commands["twist"]
    command.rel_standing_envs = 1.0
    command.rel_heading_envs = 0.0
    command.ranges.lin_vel_x = (0.0, 0.0)
    command.ranges.lin_vel_y = (0.0, 0.0)
    if getattr(command.ranges, "ang_vel_z", None) is not None:
        command.ranges.ang_vel_z = (0.0, 0.0)

    # === RESET: always facing downhill (+x), NO base push ===
    # The inherited yaw is random (-180°/+180°) -> fix it at 0 (facing down the
    # slope). No base velocity injected here: the robot spawns on the ramp (see
    # spawn_on_ramp) and gravity makes the wheels roll (momentum in the wheels,
    # without slip). The former base push (fast base, still wheels) skidded ->
    # contact spike -> NaN divergence, and the robot "walked to a stop" instead of
    # rolling.
    cfg.events["reset_base"].params["pose_range"]["yaw"] = SPAWN_YAW
    # NO base push here (moving base + still wheels = skidding jolt on the first
    # step). The initial momentum is given as consistent ROLLING (base + wheels,
    # ω·r = v) by reset_rolling_entry below -> clean start.
    cfg.events["reset_base"].params["velocity_range"] = {}

    # === REWARDS: FREE balance (it places its own centre of mass) ===
    # NO fixed pose reward: the standing posture of flat ground is no longer dictated
    # (it kept the robot from bending/leaning). It is free to move its CoM
    # (hips/knees, tilt) to hold on the slope. We only reward: staying upright,
    # living, gliding, going straight — and not falling (terminations).
    keep = {"action_rate_l2"}
    for name in list(cfg.rewards.keys()):
        if name not in keep:
            del cfg.rewards[name]

    cfg.rewards["upright"] = RewardTermCfg(
        func=microduck_mdp.body_upright_gaussian,
        weight=3.0,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)), "std": 0.2},
    )
    cfg.rewards["alive"] = RewardTermCfg(func=microduck_mdp.is_alive, weight=1.0)
    # LET ITSELF GLIDE (roll), NOT accelerate/run: rewards the wheels ROLLING
    # downhill, capped at cap_speed. Capped => no incentive to push faster; based on
    # the wheels => "running" (pushing the base without rolling) pays nothing.
    # Without a glide reward the optimum would be to stay still; with it, the robot
    # lets itself roll as long as it keeps its balance.
    cfg.rewards["wheel_glide"] = RewardTermCfg(
        func=microduck_mdp.wheel_glide_reward, weight=2.0, params={"cap_speed": 0.35},
    )
    # GO STRAIGHT: hold the spawn yaw (= 0 = facing downhill). It is corrective (the
    # robot can recover), the right way to go straight. NB: the PPO symmetry
    # (SYMMETRY_CFG) is written for the old 51D obs -> unusable here.
    cfg.rewards["heading_hold"] = RewardTermCfg(
        func=microduck_mdp.heading_hold_reward, weight=1.5, params={"std": 0.4},
    )
    cfg.rewards["feet_flat"] = RewardTermCfg(
        func=microduck_mdp.feet_flat_penalty,
        weight=-2.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", site_names=("left_foot", "right_foot")),
            "sensor_name": "feet_ground_contact",
        },
    )
    cfg.rewards["neck_action_rate_l2"] = RewardTermCfg(
        func=microduck_mdp.neck_action_rate_l2, weight=-0.5,
    )
    # KEEP THE HEAD STRAIGHT: penalises the neck/head joint deviation from the home
    # position. The fixed LEG pose was removed (for free balance), but nothing held
    # the head -> it wandered anywhere. This constrains ONLY the head/neck, not the
    # legs.
    cfg.rewards["neck_joint_pos_l2"] = RewardTermCfg(
        func=microduck_mdp.neck_joint_pos_l2, weight=-0.75,
    )
    cfg.rewards["joint_torques_l2"] = RewardTermCfg(
        func=microduck_mdp.joint_torques_l2, weight=-1e-3,
    )
    cfg.rewards["action_rate_l2"].weight = -1.0

    # === TERMINATIONS: fall + fell into the void ===
    # The run-out flat gives solid ground at the bottom of the ramp, so there is no
    # need to terminate "at the edge" (terrain_edge_reached cut long ramps too
    # early). Kept: fall (bad_orientation), NaN, and "fell into the void" (trunk
    # below the lowest run-out flat) in case the robot leaves the solid ground.
    cfg.terminations["fell_over"] = TerminationTermCfg(
        func=base_mdp.bad_orientation,
        params={"limit_angle": 1.0, "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",))},
    )
    if "out_of_terrain_bounds" in cfg.terminations:
        del cfg.terminations["out_of_terrain_bounds"]
    cfg.terminations["fell_into_void"] = TerminationTermCfg(
        func=microduck_mdp.root_height_below,
        params={"min_height": VOID_FLOOR, "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",))},
    )
    cfg.terminations["nan_state"] = TerminationTermCfg(
        func=microduck_mdp.robot_state_is_nan, time_out=False,
    )

    # === OBS: sanitise NaN/Inf (robustness to rare contact divergences) ===
    # A rare contact (~1 in 25M env steps) makes the free joint diverge to NaN.
    # Because of the one-substep lag, the nan_state termination only catches it ON
    # THE NEXT STEP (reset), but the NaN already reaches the current step's obs ->
    # rsl_rl's check_nan kills the training run. nan_policy="sanitize" replaces
    # NaN/Inf by 0 in the returned obs (no crash); nan_state then resets the env.
    for grp in ("actor", "critic"):
        cfg.observations[grp].nan_policy = "sanitize"

    # === EVENTS ===
    cfg.events["reset_action_history"] = EventTermCfg(
        func=microduck_mdp.reset_action_history, mode="reset",
    )
    # Rolling start (momentum in the wheels, no skidding). AFTER reset_base.
    cfg.events["reset_rolling_entry"] = EventTermCfg(
        func=microduck_mdp.reset_rolling_entry, mode="reset",
        params={"speed_range": ENTRY_VELOCITY_X},
    )

    # === CURRICULUM: gentle -> steep ===
    # Starts on the gentlest slope (2°) and promotes to steeper ones (up to 20°) once
    # the robot has gone down far enough (terrain_levels_slope, based on the distance
    # covered). It works because wheel_glide makes the robot MOVE FORWARD (it used to
    # stay still -> never promoted). It learns balance progressively instead of being
    # thrown onto 20° straight away (where it nose-dives).
    for name in list(cfg.curriculum.keys()):
        del cfg.curriculum[name]
    cfg.curriculum["terrain_levels"] = CurriculumTermCfg(func=microduck_mdp.terrain_levels_slope)

    return cfg


MicroduckRollerSlopeRlCfg = RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=True,
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"},
    ),
    critic=RslRlModelCfg(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True),
    algorithm=PpoWithSymmetryCfg(
        value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2,
        entropy_coef=0.01, num_learning_epochs=5, num_mini_batches=4,
        learning_rate=1.0e-3, schedule="adaptive", gamma=0.99, lam=0.95,
        desired_kl=0.01, max_grad_norm=1.0, symmetry_cfg=None,
    ),
    wandb_project="mjlab_microduck",
    experiment_name="roller_slope",
    run_name="roller_slope",
    save_interval=250,
    num_steps_per_env=24,
    max_iterations=8_000,
)
