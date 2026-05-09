# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Initial Go2 ladder-climbing task scaffold.

This starts from Isaac Lab's Unitree Go2 rough-locomotion task and adds a
static ladder USD asset to every cloned environment. The reward remains mostly
velocity-locomotion based for now; ladder-specific progress/contact rewards
should be added once the scene, robot reset pose, and contact bodies are
verified visually.
"""

from __future__ import annotations

import math

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import mdp as base_mdp
from isaaclab.envs.mdp.commands.commands_cfg import UniformVelocityCommandCfg
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from isaaclab_tasks.manager_based.locomotion.velocity import mdp as velocity_mdp
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.rough_env_cfg import (
    UnitreeGo2RoughEnvCfg,
)
from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import MySceneCfg, RewardsCfg

from . import mdp

LADDER_USD_PATH = "C:/Users/yajie/robot_climb_ladder_issac/assets/ladder/ladder.usda"
GO2_USD_PATH = (
    "https://omniverse-content-production.s3-us-west-2.amazonaws.com/"
    "Assets/Isaac/6.0/Isaac/IsaacLab/Robots/Unitree/Go2/go2.usd"
)
GO2_LADDER_YAW = 0.0
LADDER_APPROACH_TARGET = (0.55, 0.0, 0.0)
LADDER_BASE_X = 0.9
LADDER_CENTER_Y = 0.0
LADDER_INCLINATION_DEG = 70.0
LADDER_RUNG_SPACING = 0.3
LADDER_LAST_RUNG_INDEX = 11
LADDER_FIRST_RUNG_COMMAND_TARGET = (0.65, 0.0, 0.0)
LADDER_SECOND_RUNG_COMMAND_TARGET = (0.70, 0.0, 0.0)


@configclass
class LadderTargetVelocityCommandCfg(UniformVelocityCommandCfg):
    """Configuration for the ladder-relative velocity command."""

    class_type: str = (
        "ladder_climb_lab.tasks.manager_based.ladder_climb_lab.mdp.commands:LadderTargetVelocityCommand"
    )
    target_pos: tuple[float, float, float] = LADDER_APPROACH_TARGET
    speed_range: tuple[float, float] = (0.2, 0.5)


def y_rot_quat_xyzw(degrees: float) -> tuple[float, float, float, float]:
    """Return an Isaac Lab quaternion, ordered as ``(x, y, z, w)``."""
    half_angle = math.radians(degrees) * 0.5
    return (0.0, math.sin(half_angle), 0.0, math.cos(half_angle))


def ladder_inclination_quat_xyzw(inclination_degrees: float) -> tuple[float, float, float, float]:
    """Convert ladder inclination from ground-plane degrees to an Isaac Lab quaternion.

    Args:
        inclination_degrees: 90 means vertical. 70 means leaning 20 degrees
            away from vertical around the world Y axis.
    """
    return y_rot_quat_xyzw(90.0 - inclination_degrees)


def iter_event_cfgs(events_cfg):
    """Iterate concrete event configs, including preset alternatives."""
    yielded_ids = set()
    for name in ("default", "physx", "newton"):
        event_cfg = getattr(events_cfg, name, None)
        if event_cfg is not None and id(event_cfg) not in yielded_ids:
            yielded_ids.add(id(event_cfg))
            yield event_cfg
    if id(events_cfg) not in yielded_ids:
        yield events_cfg


@configclass
class LadderSceneCfg(MySceneCfg):
    """Go2 locomotion scene with one ladder per environment."""

    ladder = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Ladder",
        spawn=sim_utils.UsdFileCfg(usd_path=LADDER_USD_PATH),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(0.9, 0.0, 0.0),
            rot=ladder_inclination_quat_xyzw(LADDER_INCLINATION_DEG),
        ),
        collision_group=0,
    )


@configclass
class LadderRewardsCfg(RewardsCfg):
    """Reward terms for the ladder-climbing task."""

    approach_target = RewTerm(
        func=mdp.approach_target_exp,
        weight=3.0,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "target_x": LADDER_APPROACH_TARGET[0],
            "target_y": LADDER_APPROACH_TARGET[1],
        },
    )
    face_ladder = RewTerm(
        func=mdp.face_ladder_exp,
        weight=1.0,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "target_x": LADDER_BASE_X,
            "target_y": LADDER_CENTER_Y,
            "std": 0.45,
        },
    )
    approach_ladder = RewTerm(
        func=mdp.approach_ladder_progress,
        weight=2.0,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "start_x": -0.55,
            "target_x": 0.35,
        },
    )
    progress_up_ladder = RewTerm(
        func=mdp.gated_base_height_progress,
        weight=4.0,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "minimum_height": 0.25,
            "maximum_height": 2.5,
            "gate_start_x": 0.15,
            "gate_width": 0.25,
        },
    )
    ladder_corridor = RewTerm(
        func=mdp.ladder_corridor_exp,
        weight=1.0,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "ladder_base_x": LADDER_BASE_X,
            "ladder_center_y": LADDER_CENTER_Y,
            "ladder_inclination_deg": LADDER_INCLINATION_DEG,
            "approach_offset_x": -0.45,
            "x_std": 0.45,
            "y_std": 0.35,
        },
    )
    upright_ladder = RewTerm(
        func=mdp.upright_exp,
        weight=0.5,
        params={"asset_cfg": SceneEntityCfg("robot"), "std": 0.5},
    )
    base_height_l2 = RewTerm(
        func=base_mdp.base_height_l2,
        weight=-4.0,
        params={"target_height": 0.42, "sensor_cfg": SceneEntityCfg("height_scanner")},
    )
    feet_slide = RewTerm(
        func=velocity_mdp.feet_slide,
        weight=-0.20,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
        },
    )
    joint_deviation_thigh = RewTerm(
        func=base_mdp.joint_deviation_l1,
        weight=-0.04,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*_thigh_joint")},
    )
    joint_deviation_calf = RewTerm(
        func=base_mdp.joint_deviation_l1,
        weight=-0.04,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*_calf_joint")},
    )
    foot_clearance = RewTerm(
        func=mdp.foot_clearance_exp,
        weight=0.35,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"), "target_height": 0.08},
    )
    front_feet_first_rung = RewTerm(
        func=mdp.front_feet_first_rung_exp,
        weight=3.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["FL_foot", "FR_foot"]),
            "ladder_base_x": LADDER_BASE_X,
            "ladder_center_y": LADDER_CENTER_Y,
            "ladder_inclination_deg": LADDER_INCLINATION_DEG,
            "rung_height": 0.3,
        },
    )
    front_feet_second_rung = RewTerm(
        func=mdp.front_feet_rung_exp,
        weight=1.5,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["FL_foot", "FR_foot"]),
            "ladder_base_x": LADDER_BASE_X,
            "ladder_center_y": LADDER_CENTER_Y,
            "ladder_inclination_deg": LADDER_INCLINATION_DEG,
            "rung_index": 2,
            "rung_spacing": LADDER_RUNG_SPACING,
        },
    )
    rear_feet_first_rung = RewTerm(
        func=mdp.front_feet_rung_exp,
        weight=3.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["RL_foot", "RR_foot"]),
            "ladder_base_x": LADDER_BASE_X,
            "ladder_center_y": LADDER_CENTER_Y,
            "ladder_inclination_deg": LADDER_INCLINATION_DEG,
            "rung_index": 1,
            "rung_spacing": LADDER_RUNG_SPACING,
        },
    )
    front_feet_any_rung = RewTerm(
        func=mdp.front_feet_any_rung_exp,
        weight=2.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["FL_foot", "FR_foot"]),
            "ladder_base_x": LADDER_BASE_X,
            "ladder_center_y": LADDER_CENTER_Y,
            "ladder_inclination_deg": LADDER_INCLINATION_DEG,
            "min_rung_index": 1,
            "max_rung_index": LADDER_LAST_RUNG_INDEX,
            "rung_spacing": LADDER_RUNG_SPACING,
        },
    )
    rung_height_progress = RewTerm(
        func=mdp.rung_height_progress,
        weight=6.0,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "ladder_base_x": LADDER_BASE_X,
            "ladder_center_y": LADDER_CENTER_Y,
            "ladder_inclination_deg": LADDER_INCLINATION_DEG,
            "rung_spacing": LADDER_RUNG_SPACING,
            "last_rung_index": LADDER_LAST_RUNG_INDEX,
        },
    )
    final_success = RewTerm(
        func=mdp.reached_ladder_height_reward,
        weight=20.0,
        params={"asset_cfg": SceneEntityCfg("robot"), "target_height": 2.9, "min_x": 1.35, "max_y_abs": 0.45},
    )
    base_contact_penalty = RewTerm(
        func=base_mdp.is_terminated_term,
        weight=-2.0,
        params={"term_keys": "base_contact"},
    )


@configclass
class LadderClimbGo2EnvCfg(UnitreeGo2RoughEnvCfg):
    """Initial ladder-climbing environment for Unitree Go2."""

    scene: LadderSceneCfg = LadderSceneCfg(num_envs=2048, env_spacing=4.0)
    rewards: LadderRewardsCfg = LadderRewardsCfg()

    def __post_init__(self):
        super().__post_init__()

        self.episode_length_s = 20.0
        self.viewer.eye = (4.0, -5.0, 3.0)
        self.viewer.lookat = (0.7, 0.0, 1.2)
        self.scene.robot.spawn.usd_path = GO2_USD_PATH
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.scene.terrain.max_init_terrain_level = None
        self.curriculum.terrain_levels = None

        # Start Go2 facing the ladder, close enough for approach/contact tests.
        reset_base_params = {
            "pose_range": {
                "x": (-0.6, -0.4),
                "y": (-0.15, 0.15),
                "yaw": (GO2_LADDER_YAW - 0.10, GO2_LADDER_YAW + 0.10),
            },
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        }
        for event_cfg in iter_event_cfgs(self.events):
            if getattr(event_cfg, "reset_base", None) is not None:
                event_cfg.reset_base.params = reset_base_params

        self.commands.base_velocity = LadderTargetVelocityCommandCfg(
            asset_name="robot",
            resampling_time_range=(10.0, 10.0),
            rel_standing_envs=0.0,
            rel_heading_envs=1.0,
            heading_command=False,
            heading_control_stiffness=0.8,
            debug_vis=True,
            # Aim at the near-side ladder approach point, not the ladder center/behind it.
            target_pos=LADDER_FIRST_RUNG_COMMAND_TARGET,
            speed_range=(0.2, 0.5),
            ranges=LadderTargetVelocityCommandCfg.Ranges(
                lin_vel_x=(0.2, 0.5), lin_vel_y=(-0.5, 0.5), ang_vel_z=(-0.6, 0.6), heading=None
            ),
        )
        self.rewards.approach_target.params["target_x"] = LADDER_FIRST_RUNG_COMMAND_TARGET[0]
        self.rewards.approach_target.params["target_y"] = LADDER_FIRST_RUNG_COMMAND_TARGET[1]
        self.terminations.success = DoneTerm(
            func=mdp.reached_ladder_height,
            params={"asset_cfg": SceneEntityCfg("robot"), "target_height": 2.9, "min_x": 1.35, "max_y_abs": 0.45},
        )

        # Reduce generic velocity-tracking dominance and add first-stage
        # ladder rewards. These are coarse shaping terms for initial training;
        # rung-specific contact rewards should be added after scene validation.
        self.rewards.track_lin_vel_xy_exp.weight = 0.75
        self.rewards.track_ang_vel_z_exp.weight = 0.25
        self.rewards.base_height_l2.weight = -0.5


@configclass
class LadderApproachGo2EnvCfg(LadderClimbGo2EnvCfg):
    """Stage 1: approach the near-side ladder target and face the ladder."""

    def __post_init__(self):
        super().__post_init__()

        self.episode_length_s = 8.0
        self.commands.base_velocity.target_pos = LADDER_APPROACH_TARGET
        self.commands.base_velocity.speed_range = (0.45, 0.85)
        self.rewards.approach_target.params["target_x"] = LADDER_APPROACH_TARGET[0]
        self.rewards.approach_target.params["target_y"] = LADDER_APPROACH_TARGET[1]
        self.terminations.success = DoneTerm(
            func=mdp.reached_approach_target,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "target_x": LADDER_APPROACH_TARGET[0],
                "target_y": LADDER_APPROACH_TARGET[1],
                "tolerance": 0.18,
            },
        )

        self.rewards.track_lin_vel_xy_exp.weight = 0.50
        self.rewards.track_ang_vel_z_exp.weight = 0.30
        self.rewards.approach_target.weight = 5.0
        self.rewards.face_ladder.weight = 2.0
        self.rewards.approach_ladder.weight = 1.0
        self.rewards.ladder_corridor.weight = 0.5
        self.rewards.progress_up_ladder.weight = 0.0
        self.rewards.front_feet_first_rung.weight = 0.0
        self.rewards.front_feet_second_rung.weight = 0.0
        self.rewards.rear_feet_first_rung.weight = 0.0
        self.rewards.front_feet_any_rung.weight = 0.0
        self.rewards.rung_height_progress.weight = 0.0
        self.rewards.final_success.weight = 0.0
        self.rewards.foot_clearance.weight = 0.15


@configclass
class LadderFirstRungGo2EnvCfg(LadderClimbGo2EnvCfg):
    """Stage 2: approach closer and place the front feet on the first rung."""

    def __post_init__(self):
        super().__post_init__()

        self.episode_length_s = 12.0
        self.commands.base_velocity.target_pos = LADDER_FIRST_RUNG_COMMAND_TARGET
        self.commands.base_velocity.speed_range = (0.45, 0.85)
        self.rewards.approach_target.params["target_x"] = LADDER_FIRST_RUNG_COMMAND_TARGET[0]
        self.rewards.approach_target.params["target_y"] = LADDER_FIRST_RUNG_COMMAND_TARGET[1]
        self.terminations.success = DoneTerm(
            func=mdp.front_feet_near_rung,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=["FL_foot", "FR_foot"]),
                "ladder_base_x": LADDER_BASE_X,
                "ladder_center_y": LADDER_CENTER_Y,
                "ladder_inclination_deg": LADDER_INCLINATION_DEG,
                "rung_index": 1,
                "rung_spacing": LADDER_RUNG_SPACING,
                "tolerance": 0.35,
            },
        )

        self.rewards.track_lin_vel_xy_exp.weight = 0.35
        self.rewards.track_ang_vel_z_exp.weight = 0.25
        self.rewards.approach_target.weight = 1.5
        self.rewards.face_ladder.weight = 1.5
        self.rewards.approach_ladder.weight = 0.75
        self.rewards.ladder_corridor.weight = 1.5
        self.rewards.progress_up_ladder.weight = 1.0
        self.rewards.front_feet_first_rung.weight = 7.0
        self.rewards.front_feet_second_rung.weight = 1.0
        self.rewards.rear_feet_first_rung.weight = 0.0
        self.rewards.front_feet_any_rung.weight = 0.0
        self.rewards.rung_height_progress.weight = 0.0
        self.rewards.final_success.weight = 0.0
        self.rewards.foot_clearance.weight = 0.75
        self.rewards.base_height_l2.weight = -1.0


@configclass
class LadderSecondRungGo2EnvCfg(LadderClimbGo2EnvCfg):
    """Stage 3: keep first-rung behavior and reach the second rung."""

    def __post_init__(self):
        super().__post_init__()

        self.episode_length_s = 14.0
        self.commands.base_velocity.target_pos = LADDER_SECOND_RUNG_COMMAND_TARGET
        self.commands.base_velocity.speed_range = (0.08, 0.25)
        self.rewards.approach_target.params["target_x"] = LADDER_SECOND_RUNG_COMMAND_TARGET[0]
        self.rewards.approach_target.params["target_y"] = LADDER_SECOND_RUNG_COMMAND_TARGET[1]
        self.terminations.success = DoneTerm(
            func=mdp.front_feet_near_rung,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=["FL_foot", "FR_foot"]),
                "ladder_base_x": LADDER_BASE_X,
                "ladder_center_y": LADDER_CENTER_Y,
                "ladder_inclination_deg": LADDER_INCLINATION_DEG,
                "rung_index": 2,
                "rung_spacing": LADDER_RUNG_SPACING,
                "tolerance": 0.42,
            },
        )

        self.rewards.track_lin_vel_xy_exp.weight = 0.20
        self.rewards.track_ang_vel_z_exp.weight = 0.20
        self.rewards.approach_target.weight = 2.0
        self.rewards.face_ladder.weight = 1.0
        self.rewards.approach_ladder.weight = 0.5
        self.rewards.ladder_corridor.weight = 3.0
        self.rewards.progress_up_ladder.weight = 0.75
        self.rewards.front_feet_first_rung.weight = 4.0
        self.rewards.front_feet_second_rung.weight = 4.0
        self.rewards.rear_feet_first_rung.weight = 4.0
        self.rewards.front_feet_any_rung.weight = 0.75
        self.rewards.rung_height_progress.weight = 0.5
        self.rewards.final_success.weight = 0.0
        self.rewards.foot_clearance.weight = 0.75
        self.rewards.base_height_l2.weight = -0.2


@configclass
class LadderClimbGo2EnvCfg_PLAY(LadderClimbGo2EnvCfg):
    """Smaller deterministic configuration for visual play/debug."""

    def __post_init__(self):
        super().__post_init__()

        self.scene.num_envs = 16
        self.scene.env_spacing = 4.0
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 4
            self.scene.terrain.terrain_generator.num_cols = 4
            self.scene.terrain.terrain_generator.curriculum = False
        self.scene.terrain.max_init_terrain_level = None

        self.observations.policy.enable_corruption = False
        for event_cfg in iter_event_cfgs(self.events):
            if hasattr(event_cfg, "base_external_force_torque"):
                event_cfg.base_external_force_torque = None
            if hasattr(event_cfg, "push_robot"):
                event_cfg.push_robot = None


@configclass
class LadderApproachGo2EnvCfg_PLAY(LadderApproachGo2EnvCfg):
    """Smaller deterministic configuration for approach-stage visual debug."""

    def __post_init__(self):
        super().__post_init__()

        self.scene.num_envs = 16
        self.scene.env_spacing = 4.0
        self.observations.policy.enable_corruption = False
        for event_cfg in iter_event_cfgs(self.events):
            if hasattr(event_cfg, "base_external_force_torque"):
                event_cfg.base_external_force_torque = None
            if hasattr(event_cfg, "push_robot"):
                event_cfg.push_robot = None


@configclass
class LadderFirstRungGo2EnvCfg_PLAY(LadderFirstRungGo2EnvCfg):
    """Smaller deterministic configuration for first-rung visual debug."""

    def __post_init__(self):
        super().__post_init__()

        self.scene.num_envs = 16
        self.scene.env_spacing = 4.0
        self.observations.policy.enable_corruption = False
        for event_cfg in iter_event_cfgs(self.events):
            if hasattr(event_cfg, "base_external_force_torque"):
                event_cfg.base_external_force_torque = None
            if hasattr(event_cfg, "push_robot"):
                event_cfg.push_robot = None


@configclass
class LadderSecondRungGo2EnvCfg_PLAY(LadderSecondRungGo2EnvCfg):
    """Smaller deterministic configuration for second-rung visual debug."""

    def __post_init__(self):
        super().__post_init__()

        self.scene.num_envs = 16
        self.scene.env_spacing = 4.0
        self.observations.policy.enable_corruption = False
        for event_cfg in iter_event_cfgs(self.events):
            if hasattr(event_cfg, "base_external_force_torque"):
                event_cfg.base_external_force_torque = None
            if hasattr(event_cfg, "push_robot"):
                event_cfg.push_robot = None
