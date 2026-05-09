# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
import os

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import mdp as base_mdp
from isaaclab.envs.mdp.commands.commands_cfg import UniformVelocityCommandCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from isaaclab_tasks.manager_based.locomotion.velocity import mdp as velocity_mdp
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.rough_env_cfg import UnitreeGo2RoughEnvCfg
from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import MySceneCfg, RewardsCfg

from . import mdp
from .mdp.ladder_terrain import MeshLadderTerrainCfg

LADDER_USD_PATH = "C:/Users/yajie/robot_climb_ladder_issac/assets/ladder/ladder.usda"
GO2_USD_PATH = (
    os.environ.get("LADDER_MOB_GO2_USD_PATH")
    or "https://omniverse-content-production.s3-us-west-2.amazonaws.com/"
    "Assets/Isaac/6.0/Isaac/IsaacLab/Robots/Unitree/Go2/go2.usd"
)
GO2_LADDER_YAW = 0.0
LADDER_APPROACH_TARGET = (0.70, 0.0, 0.0)
LADDER_MOUNT_TARGET = (0.55, 0.0, 0.0)
LADDER_BASE_X = 0.9
LADDER_CENTER_Y = 0.0
LADDER_INCLINATION_DEG = 70.0
LADDER_RUNG_SPACING = 0.3
LADDER_LAST_RUNG_INDEX = 11
TOP_PLATFORM_POS = (2.55, 0.0, 2.75)
TOP_PLATFORM_SIZE = (0.90, 1.10, 0.24)
TOP_GOAL_POS = (2.45, 0.0, 3.15)
EASY_LADDER_INCLINATION_DEG = 50.0
EASY_TOP_PLATFORM_POS = (3.30, 0.0, 2.35)
EASY_TOP_GOAL_POS = (3.20, 0.0, 2.85)
EASY_SUPPORT_START_S = -0.55
EASY_SUPPORT_LENGTH = LADDER_RUNG_SPACING * LADDER_LAST_RUNG_INDEX - EASY_SUPPORT_START_S
EASY_SUPPORT_SIZE = (0.055, 0.52, EASY_SUPPORT_LENGTH)
RAMP_LADDER_INCLINATION_DEG = 30.0
RAMP_SUPPORT_START_S = -0.75
RAMP_SUPPORT_LENGTH = LADDER_RUNG_SPACING * LADDER_LAST_RUNG_INDEX - RAMP_SUPPORT_START_S
RAMP_SUPPORT_SIZE = (0.10, 2.00, RAMP_SUPPORT_LENGTH)
RAMP_TOP_PLATFORM_POS = (4.25, 0.0, 1.75)
RAMP_TOP_GOAL_POS = (4.05, 0.0, 2.15)
LOCAL_FLAT_TERRAIN_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(4.0, 4.0),
    border_width=0.0,
    num_rows=64,
    num_cols=64,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    difficulty_range=(0.0, 0.0),
    use_cache=False,
    sub_terrains={"flat": terrain_gen.MeshPlaneTerrainCfg(proportion=1.0)},
)
LADDER_GENERATED_TERRAIN_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(9.0, 4.5),
    border_width=0.0,
    num_rows=16,
    num_cols=16,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=None,
    curriculum=True,
    difficulty_range=(0.0, 1.0),
    use_cache=False,
    sub_terrains={
        "generated_ladder": MeshLadderTerrainCfg(
            proportion=1.0,
            inclination_range=(30.0, 90.0),
            ladder_base_x_range=(0.72, 0.92),
            ladder_center_y_range=(-0.08, 0.08),
            ladder_width_range=(1.05, 0.82),
            rung_spacing_range=(0.36, 0.30),
            rung_radius_range=(0.045, 0.030),
            rail_thickness_range=(0.070, 0.045),
            num_rungs_range=(8, 11),
        )
    },
)


def y_rot_quat_xyzw(degrees: float) -> tuple[float, float, float, float]:
    half_angle = math.radians(degrees) * 0.5
    return (0.0, math.sin(half_angle), 0.0, math.cos(half_angle))


def ladder_inclination_quat_xyzw(inclination_degrees: float) -> tuple[float, float, float, float]:
    return y_rot_quat_xyzw(90.0 - inclination_degrees)


def ladder_midpoint_pos(inclination_degrees: float, length: float, start_s: float = 0.0) -> tuple[float, float, float]:
    lean_rad = math.radians(90.0 - inclination_degrees)
    half_length = start_s + 0.5 * length
    return (
        LADDER_BASE_X + half_length * math.sin(lean_rad),
        LADDER_CENTER_Y,
        half_length * math.cos(lean_rad),
    )


def iter_event_cfgs(events_cfg):
    yielded_ids = set()
    for name in ("default", "physx", "newton"):
        event_cfg = getattr(events_cfg, name, None)
        if event_cfg is not None and id(event_cfg) not in yielded_ids:
            yielded_ids.add(id(event_cfg))
            yield event_cfg
    if id(events_cfg) not in yielded_ids:
        yield events_cfg


def set_ladder_geometry_params(cfg, inclination_deg: float):
    """Keep command, observation, reward, and termination ladder constants in sync."""
    cfg.scene.ladder.init_state.rot = ladder_inclination_quat_xyzw(inclination_deg)
    cfg.commands.base_velocity.ladder_inclination_deg = inclination_deg
    cfg.observations.policy.base_pos_ladder.params["ladder_inclination_deg"] = inclination_deg
    cfg.observations.policy.nearest_rung_phase.params["ladder_inclination_deg"] = inclination_deg
    cfg.observations.policy.foot_pos_ladder.params["ladder_inclination_deg"] = inclination_deg
    if hasattr(cfg.observations, "privileged"):
        cfg.observations.privileged.ladder_state.params["ladder_inclination_deg"] = inclination_deg
    for reward_name in (
        "commanded_height_progress",
        "ladder_top_progress",
        "ladder_corridor",
        "feet_on_rungs",
        "front_feet_commanded_rung",
        "front_feet_lifted",
        "best_front_foot_commanded_rung",
        "best_front_foot_lifted",
        "active_front_foot_lift",
        "active_front_foot_rung",
        "front_feet_behind_ladder",
        "rear_feet_support",
        "reached_command_height",
    ):
        reward = getattr(cfg.rewards, reward_name, None)
        if reward is not None and "ladder_inclination_deg" in reward.params:
            reward.params["ladder_inclination_deg"] = inclination_deg
    if hasattr(cfg.terminations, "success") and "ladder_inclination_deg" in cfg.terminations.success.params:
        cfg.terminations.success.params["ladder_inclination_deg"] = inclination_deg


@configclass
class LadderMoBCommandCfg(UniformVelocityCommandCfg):
    """Lightweight config for the string-resolved Ladder-MoB command implementation."""

    class_type: str = "ladder_climb_lab.tasks.manager_based.ladder_mob.mdp.commands:LadderMoBCommand"

    stage: str = "full"
    auto_phase: bool = True
    phase_probabilities: tuple[float, float, float] = (0.34, 0.33, 0.33)
    approach_target: tuple[float, float, float] = LADDER_APPROACH_TARGET
    mount_target: tuple[float, float, float] = LADDER_MOUNT_TARGET
    approach_zone_x: float = 0.16
    approach_zone_y: float = 0.16
    approach_done_distance: float = 0.25
    mount_done_height: float = 0.48
    force_climb_height: float = 1000.0
    climb_front_offset_x: float = -0.08
    climb_target_x: float = -1.0
    climb_target_y: float = 0.0
    approach_speed_range: tuple[float, float] = (0.45, 0.85)
    mount_speed_range: tuple[float, float] = (0.10, 0.35)
    climb_speed_range: tuple[float, float] = (0.04, 0.16)
    climb_vz_range: tuple[float, float] = (0.08, 0.18)
    target_height_norm_range: tuple[float, float] = (0.0, 1.0)
    stand_off_x_range: tuple[float, float] = (-0.55, -0.30)
    swing_height_range: tuple[float, float] = (0.08, 0.22)
    gait_frequency_range: tuple[float, float] = (1.2, 2.2)
    duty_factor: float = 0.55
    target_slowdown_distance: float = 0.65
    ladder_base_x: float = LADDER_BASE_X
    ladder_center_y: float = LADDER_CENTER_Y
    ladder_inclination_deg: float = LADDER_INCLINATION_DEG
    rung_spacing: float = LADDER_RUNG_SPACING
    last_rung_index: int = LADDER_LAST_RUNG_INDEX


@configclass
class LadderMoBSceneCfg(MySceneCfg):
    """Go2 scene with one command-conditioned ladder per environment."""

    ladder = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Ladder",
        spawn=sim_utils.UsdFileCfg(usd_path=LADDER_USD_PATH),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(LADDER_BASE_X, LADDER_CENTER_Y, 0.0),
            rot=ladder_inclination_quat_xyzw(LADDER_INCLINATION_DEG),
        ),
        collision_group=0,
    )
    top_platform = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/TopPlatform",
        spawn=sim_utils.CuboidCfg(
            size=TOP_PLATFORM_SIZE,
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.2, dynamic_friction=1.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.35, 0.55)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=TOP_PLATFORM_POS),
        collision_group=0,
    )


@configclass
class LadderMoBTopGoalEasySceneCfg(LadderMoBSceneCfg):
    """Easy top-goal scene with a temporary support board for curriculum bootstrapping."""

    support_board = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/SupportBoard",
        spawn=sim_utils.CuboidCfg(
            size=EASY_SUPPORT_SIZE,
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.5, dynamic_friction=1.2),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.16, 0.24, 0.18)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=ladder_midpoint_pos(EASY_LADDER_INCLINATION_DEG, EASY_SUPPORT_LENGTH, EASY_SUPPORT_START_S),
            rot=ladder_inclination_quat_xyzw(EASY_LADDER_INCLINATION_DEG),
        ),
        collision_group=0,
    )
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[2.0, 1.0]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )


@configclass
class LadderMoBCommandsCfg:
    """20D ladder behavior command.

    Format:
    ``[vx_body, vy_body, yaw_rate, climb_vz, phase_approach, phase_mount, phase_climb,
    target_height_norm, incline_sin, incline_cos, stand_off_x, swing_height, gait_phase_sin,
    gait_phase_cos, desired_contact_FL, desired_contact_FR, desired_contact_RL, desired_contact_RR,
    active_front_foot, climb_enabled]``.
    """

    base_velocity = LadderMoBCommandCfg(
        asset_name="robot",
        resampling_time_range=(6.0, 6.0),
        rel_standing_envs=0.0,
        rel_heading_envs=1.0,
        heading_command=False,
        heading_control_stiffness=0.9,
        debug_vis=True,
        stage="full",
        approach_target=LADDER_APPROACH_TARGET,
        mount_target=LADDER_MOUNT_TARGET,
        ladder_base_x=LADDER_BASE_X,
        ladder_center_y=LADDER_CENTER_Y,
        ladder_inclination_deg=LADDER_INCLINATION_DEG,
        rung_spacing=LADDER_RUNG_SPACING,
        last_rung_index=LADDER_LAST_RUNG_INDEX,
        ranges=LadderMoBCommandCfg.Ranges(
            lin_vel_x=(-0.8, 0.8), lin_vel_y=(-0.4, 0.4), ang_vel_z=(-0.8, 0.8), heading=None
        ),
    )


@configclass
class LadderMoBObservationsCfg:
    """Actor observations for ladder-conditioned locomotion."""

    @configclass
    class PolicyCfg(ObsGroup):
        base_ang_vel = ObsTerm(func=base_mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=base_mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        ladder_command = ObsTerm(func=base_mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(func=base_mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=base_mdp.joint_vel_rel, noise=Unoise(n_min=-1.5, n_max=1.5))
        actions = ObsTerm(func=base_mdp.last_action)
        base_pos_ladder = ObsTerm(
            func=mdp.base_pos_ladder_frame,
            params={
                "ladder_base_x": LADDER_BASE_X,
                "ladder_center_y": LADDER_CENTER_Y,
                "ladder_inclination_deg": LADDER_INCLINATION_DEG,
            },
        )
        ladder_heading_error = ObsTerm(
            func=mdp.ladder_heading_error_sin_cos,
            params={"ladder_base_x": LADDER_BASE_X, "ladder_center_y": LADDER_CENTER_Y},
        )
        nearest_rung_phase = ObsTerm(
            func=mdp.nearest_rung_phase_sin_cos,
            params={
                "ladder_base_x": LADDER_BASE_X,
                "ladder_center_y": LADDER_CENTER_Y,
                "ladder_inclination_deg": LADDER_INCLINATION_DEG,
                "rung_spacing": LADDER_RUNG_SPACING,
            },
        )
        foot_pos_ladder = ObsTerm(
            func=mdp.foot_pos_ladder_frame,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=["FL_foot", "FR_foot", "RL_foot", "RR_foot"]),
                "ladder_base_x": LADDER_BASE_X,
                "ladder_center_y": LADDER_CENTER_Y,
                "ladder_inclination_deg": LADDER_INCLINATION_DEG,
            },
        )
        foot_contacts = ObsTerm(
            func=mdp.foot_contact_states,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=["FL_foot", "FR_foot", "RL_foot", "RR_foot"])},
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class LadderMoBTeacherObservationsCfg(LadderMoBObservationsCfg):
    """Teacher observations with height scan, IMU history, and privileged state."""

    @configclass
    class TeacherCfg(ObsGroup):
        height_scan = ObsTerm(
            func=base_mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            clip=(-1.0, 1.0),
        )
        imu_lin_acc_history = ObsTerm(
            func=mdp.base_lin_acc,
            params={"asset_cfg": SceneEntityCfg("robot", body_names="base")},
            history_length=10,
        )
        imu_ang_vel_history = ObsTerm(
            func=base_mdp.base_ang_vel,
            history_length=10,
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class PrivilegedCfg(ObsGroup):
        body_contact_states = ObsTerm(
            func=mdp.body_contact_states,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=["base", ".*_thigh", ".*_calf", ".*_foot"])},
        )
        feet_contact_forces = ObsTerm(
            func=mdp.feet_contact_forces,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=["FL_foot", "FR_foot", "RL_foot", "RR_foot"])},
        )
        friction_coefficients = ObsTerm(func=mdp.constant_foot_friction)
        external_wrenches = ObsTerm(func=mdp.zero_external_wrenches)
        added_base_mass = ObsTerm(func=mdp.zero_added_base_mass)
        foot_air_times = ObsTerm(
            func=mdp.foot_air_times,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=["FL_foot", "FR_foot", "RL_foot", "RR_foot"])},
        )
        feet_pos_base = ObsTerm(
            func=mdp.feet_pos_base_frame,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=["FL_foot", "FR_foot", "RL_foot", "RR_foot"])},
        )
        ladder_state = ObsTerm(
            func=mdp.ladder_state_vector,
            params={
                "ladder_inclination_deg": LADDER_INCLINATION_DEG,
                "ladder_width": 0.6,
                "rung_radius": 0.025,
                "rung_spacing": LADDER_RUNG_SPACING,
                "num_rungs": LADDER_LAST_RUNG_INDEX + 1,
            },
        )
        ladder_pose = ObsTerm(
            func=mdp.ladder_pose_base_frame,
            params={"ladder_base_x": LADDER_BASE_X, "ladder_center_y": LADDER_CENTER_Y, "ladder_yaw": 0.0},
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    teacher: TeacherCfg = TeacherCfg()
    privileged: PrivilegedCfg = PrivilegedCfg()


@configclass
class LadderMoBTeacherTopGoalObservationsCfg(LadderMoBTeacherObservationsCfg):
    """Teacher observations plus a top-platform goal vector."""

    @configclass
    class TeacherCfg(LadderMoBTeacherObservationsCfg.TeacherCfg):
        top_goal = ObsTerm(func=mdp.top_goal_base_frame, params={"goal_pos": TOP_GOAL_POS})

    teacher: TeacherCfg = TeacherCfg()


@configclass
class LadderMoBTeacherTopGoalEasyObservationsCfg(LadderMoBTeacherTopGoalObservationsCfg):
    """Teacher top-goal observations for the shallow-ladder curriculum stage."""

    @configclass
    class TeacherCfg(LadderMoBTeacherObservationsCfg.TeacherCfg):
        height_scan = ObsTerm(
            func=mdp.procedural_ladder_height_scan,
            params={
                "ladder_base_x": LADDER_BASE_X,
                "ladder_center_y": LADDER_CENTER_Y,
                "ladder_inclination_deg": EASY_LADDER_INCLINATION_DEG,
                "support_s_min": EASY_SUPPORT_START_S,
                "support_length": EASY_SUPPORT_LENGTH,
                "support_width": EASY_SUPPORT_SIZE[1],
            },
            clip=(-1.0, 1.0),
        )
        top_goal = ObsTerm(func=mdp.top_goal_base_frame, params={"goal_pos": EASY_TOP_GOAL_POS})

    teacher: TeacherCfg = TeacherCfg()


@configclass
class LadderMoBPaperTeacherRampObservationsCfg(LadderMoBTeacherTopGoalEasyObservationsCfg):
    """Paper-style teacher observations: goal-conditioned, no low-level command vector."""

    @configclass
    class PolicyCfg(LadderMoBTeacherTopGoalEasyObservationsCfg.PolicyCfg):
        ladder_command = None
        top_goal = ObsTerm(func=mdp.top_goal_base_frame, params={"goal_pos": RAMP_TOP_GOAL_POS})

    @configclass
    class TeacherCfg(LadderMoBTeacherTopGoalEasyObservationsCfg.TeacherCfg):
        top_goal = ObsTerm(func=mdp.top_goal_base_frame, params={"goal_pos": RAMP_TOP_GOAL_POS})

    policy: PolicyCfg = PolicyCfg()
    teacher: TeacherCfg = TeacherCfg()


@configclass
class LadderMoBPaperTeacherEasyObservationsCfg(LadderMoBTeacherTopGoalEasyObservationsCfg):
    """Paper-style teacher observations for the real-ladder easy curriculum stage."""

    @configclass
    class PolicyCfg(LadderMoBTeacherTopGoalEasyObservationsCfg.PolicyCfg):
        ladder_command = None
        top_goal = ObsTerm(func=mdp.top_goal_base_frame, params={"goal_pos": EASY_TOP_GOAL_POS})

    policy: PolicyCfg = PolicyCfg()


@configclass
class LadderMoBRewardsCfg(RewardsCfg):
    """Rewards for one command-conditioned ladder policy."""

    approach_target = RewTerm(
        func=mdp.approach_target_exp,
        weight=4.0,
        params={"target_x": LADDER_APPROACH_TARGET[0], "target_y": LADDER_APPROACH_TARGET[1]},
    )
    face_ladder = RewTerm(
        func=mdp.face_ladder_exp,
        weight=1.5,
        params={"ladder_base_x": LADDER_BASE_X, "ladder_center_y": LADDER_CENTER_Y, "std": 0.45},
    )
    body_forward_to_target = RewTerm(
        func=mdp.body_forward_to_target_exp,
        weight=0.0,
        params={"goal_pos": TOP_GOAL_POS, "std": 0.65},
    )
    track_lin_vel_xy_exp = RewTerm(
        func=base_mdp.track_lin_vel_xy_exp, weight=0.8, params={"command_name": "base_velocity", "std": math.sqrt(0.25)}
    )
    track_ang_vel_z_exp = RewTerm(
        func=base_mdp.track_ang_vel_z_exp, weight=0.4, params={"command_name": "base_velocity", "std": math.sqrt(0.25)}
    )
    track_climb_velocity = RewTerm(
        func=mdp.track_climb_velocity_exp, weight=1.5, params={"command_name": "base_velocity", "std": 0.14}
    )
    commanded_height_progress = RewTerm(
        func=mdp.commanded_height_progress,
        weight=4.0,
        params={
            "command_name": "base_velocity",
            "ladder_base_x": LADDER_BASE_X,
            "ladder_center_y": LADDER_CENTER_Y,
            "ladder_inclination_deg": LADDER_INCLINATION_DEG,
            "rung_spacing": LADDER_RUNG_SPACING,
            "last_rung_index": LADDER_LAST_RUNG_INDEX,
        },
    )
    top_goal_distance = RewTerm(func=mdp.top_goal_distance_exp, weight=0.0, params={"goal_pos": TOP_GOAL_POS, "std": 1.2})
    top_goal_progress = RewTerm(
        func=mdp.top_goal_progress,
        weight=0.0,
        params={"goal_pos": TOP_GOAL_POS, "start_pos": (-0.65, 0.0, 0.42)},
    )
    ladder_top_progress = RewTerm(
        func=mdp.ladder_top_progress,
        weight=0.0,
        params={
            "ladder_base_x": LADDER_BASE_X,
            "ladder_center_y": LADDER_CENTER_Y,
            "ladder_inclination_deg": LADDER_INCLINATION_DEG,
            "rung_spacing": LADDER_RUNG_SPACING,
            "last_rung_index": LADDER_LAST_RUNG_INDEX,
        },
    )
    ladder_corridor = RewTerm(
        func=mdp.ladder_corridor_ladder_frame_exp,
        weight=2.0,
        params={
            "ladder_base_x": LADDER_BASE_X,
            "ladder_center_y": LADDER_CENTER_Y,
            "ladder_inclination_deg": LADDER_INCLINATION_DEG,
            "target_front_offset_x": -0.15,
        },
    )
    feet_on_rungs = RewTerm(
        func=mdp.feet_on_rungs_exp,
        weight=2.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["FL_foot", "FR_foot", "RL_foot", "RR_foot"]),
            "ladder_base_x": LADDER_BASE_X,
            "ladder_center_y": LADDER_CENTER_Y,
            "ladder_inclination_deg": LADDER_INCLINATION_DEG,
            "rung_spacing": LADDER_RUNG_SPACING,
        },
    )
    front_feet_commanded_rung = RewTerm(
        func=mdp.front_feet_commanded_rung_exp,
        weight=2.0,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot", body_names=["FL_foot", "FR_foot"]),
            "ladder_base_x": LADDER_BASE_X,
            "ladder_center_y": LADDER_CENTER_Y,
            "ladder_inclination_deg": LADDER_INCLINATION_DEG,
            "rung_spacing": LADDER_RUNG_SPACING,
            "last_rung_index": LADDER_LAST_RUNG_INDEX,
        },
    )
    front_feet_lifted = RewTerm(
        func=mdp.front_feet_lifted_to_commanded_rung,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot", body_names=["FL_foot", "FR_foot"]),
            "ladder_base_x": LADDER_BASE_X,
            "ladder_center_y": LADDER_CENTER_Y,
            "ladder_inclination_deg": LADDER_INCLINATION_DEG,
            "rung_spacing": LADDER_RUNG_SPACING,
            "last_rung_index": LADDER_LAST_RUNG_INDEX,
        },
    )
    best_front_foot_commanded_rung = RewTerm(
        func=mdp.best_front_foot_commanded_rung_exp,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot", body_names=["FL_foot", "FR_foot"]),
            "ladder_base_x": LADDER_BASE_X,
            "ladder_center_y": LADDER_CENTER_Y,
            "ladder_inclination_deg": LADDER_INCLINATION_DEG,
            "rung_spacing": LADDER_RUNG_SPACING,
            "last_rung_index": LADDER_LAST_RUNG_INDEX,
        },
    )
    best_front_foot_lifted = RewTerm(
        func=mdp.best_front_foot_lifted_to_commanded_rung,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot", body_names=["FL_foot", "FR_foot"]),
            "ladder_base_x": LADDER_BASE_X,
            "ladder_center_y": LADDER_CENTER_Y,
            "ladder_inclination_deg": LADDER_INCLINATION_DEG,
            "rung_spacing": LADDER_RUNG_SPACING,
            "last_rung_index": LADDER_LAST_RUNG_INDEX,
        },
    )
    gait_contact_schedule = RewTerm(
        func=mdp.desired_foot_contact_schedule,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["FL_foot", "FR_foot", "RL_foot", "RR_foot"]),
        },
    )
    active_front_foot_lift = RewTerm(
        func=mdp.active_front_foot_lift_exp,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot", body_names=["FL_foot", "FR_foot"]),
            "ladder_base_x": LADDER_BASE_X,
            "ladder_center_y": LADDER_CENTER_Y,
            "ladder_inclination_deg": LADDER_INCLINATION_DEG,
        },
    )
    active_front_foot_rung = RewTerm(
        func=mdp.active_front_foot_commanded_rung_exp,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot", body_names=["FL_foot", "FR_foot"]),
            "ladder_base_x": LADDER_BASE_X,
            "ladder_center_y": LADDER_CENTER_Y,
            "ladder_inclination_deg": LADDER_INCLINATION_DEG,
            "rung_spacing": LADDER_RUNG_SPACING,
            "last_rung_index": LADDER_LAST_RUNG_INDEX,
        },
    )
    front_feet_behind_ladder = RewTerm(
        func=mdp.front_feet_behind_ladder_plane_l2,
        weight=0.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["FL_foot", "FR_foot"]),
            "ladder_base_x": LADDER_BASE_X,
            "ladder_center_y": LADDER_CENTER_Y,
            "ladder_inclination_deg": LADDER_INCLINATION_DEG,
        },
    )
    rear_feet_support = RewTerm(
        func=mdp.rear_feet_support_lower_rung_exp,
        weight=1.25,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot", body_names=["RL_foot", "RR_foot"]),
            "ladder_base_x": LADDER_BASE_X,
            "ladder_center_y": LADDER_CENTER_Y,
            "ladder_inclination_deg": LADDER_INCLINATION_DEG,
            "rung_spacing": LADDER_RUNG_SPACING,
            "last_rung_index": LADDER_LAST_RUNG_INDEX,
        },
    )
    reached_command_height = RewTerm(
        func=mdp.reached_command_height_reward,
        weight=10.0,
        params={
            "command_name": "base_velocity",
            "ladder_base_x": LADDER_BASE_X,
            "ladder_center_y": LADDER_CENTER_Y,
            "ladder_inclination_deg": LADDER_INCLINATION_DEG,
            "rung_spacing": LADDER_RUNG_SPACING,
            "last_rung_index": LADDER_LAST_RUNG_INDEX,
        },
    )
    feet_air_time = RewTerm(
        func=velocity_mdp.feet_air_time,
        weight=0.25,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"), "command_name": "base_velocity", "threshold": 0.25},
    )
    feet_slide = RewTerm(
        func=velocity_mdp.feet_slide,
        weight=-0.20,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
        },
    )
    base_height_l2 = RewTerm(
        func=base_mdp.base_height_l2,
        weight=-0.5,
        params={"target_height": 0.42, "sensor_cfg": SceneEntityCfg("height_scanner")},
    )
    flat_orientation_l2 = RewTerm(func=base_mdp.flat_orientation_l2, weight=-0.5)
    dof_pos_limits = RewTerm(func=base_mdp.joint_pos_limits, weight=-5.0)
    dof_torques_l2 = RewTerm(func=base_mdp.joint_torques_l2, weight=-1.0e-5)
    dof_acc_l2 = RewTerm(func=base_mdp.joint_acc_l2, weight=-2.5e-7)
    action_rate_l2 = RewTerm(func=base_mdp.action_rate_l2, weight=-0.02)
    undesired_contacts = RewTerm(
        func=base_mdp.undesired_contacts,
        weight=-1.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_thigh", ".*_calf"]), "threshold": 1.0},
    )
    base_contact_penalty = RewTerm(
        func=base_mdp.is_terminated_term,
        weight=-2.0,
        params={"term_keys": "base_contact"},
    )


@configclass
class LadderMoBGo2EnvCfg(UnitreeGo2RoughEnvCfg):
    """Base command-conditioned ladder environment."""

    scene: LadderMoBSceneCfg = LadderMoBSceneCfg(num_envs=2048, env_spacing=4.0)
    observations: LadderMoBObservationsCfg = LadderMoBObservationsCfg()
    commands: LadderMoBCommandsCfg = LadderMoBCommandsCfg()
    rewards: LadderMoBRewardsCfg = LadderMoBRewardsCfg()

    def __post_init__(self):
        super().__post_init__()

        self.episode_length_s = 18.0
        self.viewer.eye = (2.4, -2.6, 1.8)
        self.viewer.lookat = (0.65, 0.0, 0.55)
        self.scene.robot.spawn.usd_path = GO2_USD_PATH
        if os.environ.get("LADDER_MOB_LOCAL_TERRAIN", "0") == "1":
            self.scene.terrain.terrain_type = "generator"
            self.scene.terrain.terrain_generator = LOCAL_FLAT_TERRAIN_CFG
            self.scene.terrain.use_terrain_origins = False
            self.scene.terrain.env_spacing = self.scene.env_spacing
            self.scene.terrain.visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.0, 0.0))
            self.scene.sky_light.spawn.texture_file = None
            self.commands.base_velocity.debug_vis = False
        else:
            self.scene.terrain.terrain_type = "plane"
            self.scene.terrain.terrain_generator = None
        self.scene.terrain.max_init_terrain_level = None
        self.curriculum.terrain_levels = None
        self._apply_ladder_mob_reward_settings()

        reset_base_params = {
            "pose_range": {
                "x": (-0.75, -0.45),
                "y": (-0.20, 0.20),
                "yaw": (GO2_LADDER_YAW - 0.15, GO2_LADDER_YAW + 0.15),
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

        self.terminations.success = DoneTerm(
            func=mdp.reached_command_height,
            params={
                "command_name": "base_velocity",
                "ladder_base_x": LADDER_BASE_X,
                "ladder_center_y": LADDER_CENTER_Y,
                "ladder_inclination_deg": LADDER_INCLINATION_DEG,
                "rung_spacing": LADDER_RUNG_SPACING,
                "last_rung_index": LADDER_LAST_RUNG_INDEX,
            },
        )

    def _apply_ladder_mob_reward_settings(self):
        # UnitreeGo2RoughEnvCfg mutates several locomotion terms in __post_init__;
        # re-apply the command-conditioned ladder balance after that mutation.
        self.rewards.approach_target.weight = 4.0
        self.rewards.approach_target.params["zone_x"] = 0.14
        self.rewards.approach_target.params["zone_y"] = 0.14
        self.rewards.face_ladder.weight = 1.5
        self.rewards.track_lin_vel_xy_exp.weight = 0.8
        self.rewards.track_ang_vel_z_exp.weight = 0.4
        self.rewards.track_climb_velocity.weight = 1.5
        self.rewards.commanded_height_progress.weight = 4.0
        self.rewards.top_goal_distance.weight = 0.0
        self.rewards.top_goal_progress.weight = 0.0
        self.rewards.ladder_top_progress.weight = 0.0
        self.rewards.ladder_corridor.weight = 2.0
        self.rewards.feet_on_rungs.weight = 2.0
        self.rewards.front_feet_commanded_rung.weight = 2.0
        self.rewards.front_feet_lifted.weight = 0.0
        self.rewards.best_front_foot_commanded_rung.weight = 0.0
        self.rewards.best_front_foot_lifted.weight = 0.0
        self.rewards.gait_contact_schedule.weight = 0.0
        self.rewards.active_front_foot_lift.weight = 0.0
        self.rewards.active_front_foot_rung.weight = 0.0
        self.rewards.front_feet_behind_ladder.weight = 0.0
        self.rewards.rear_feet_support.weight = 1.25
        self.rewards.reached_command_height.weight = 10.0
        self.rewards.feet_air_time.weight = 0.25
        self.rewards.feet_air_time.params["sensor_cfg"] = SceneEntityCfg("contact_forces", body_names=".*_foot")
        self.rewards.feet_air_time.params["threshold"] = 0.25
        self.rewards.feet_slide.weight = -0.20
        self.rewards.base_height_l2.weight = -4.0
        self.rewards.flat_orientation_l2.weight = -1.0
        self.rewards.dof_pos_limits.weight = -5.0
        self.rewards.dof_torques_l2.weight = -1.0e-5
        self.rewards.dof_acc_l2.weight = -2.5e-7
        self.rewards.action_rate_l2.weight = -0.02
        self.rewards.undesired_contacts = RewTerm(
            func=base_mdp.undesired_contacts,
            weight=-1.0,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_thigh", ".*_calf"]),
                "threshold": 0.5,
            },
        )


@configclass
class LadderMoBApproachGo2EnvCfg(LadderMoBGo2EnvCfg):
    """Milestone 1: command-conditioned approach/facing."""

    def __post_init__(self):
        super().__post_init__()

        self.episode_length_s = 8.0
        self.commands.base_velocity.stage = "approach"
        self.commands.base_velocity.target_height_norm_range = (0.0, 0.0)
        self.commands.base_velocity.approach_zone_x = 0.20
        self.commands.base_velocity.approach_zone_y = 0.18
        self.terminations.success = DoneTerm(
            func=mdp.reached_approach_target,
            params={
                "target_x": LADDER_APPROACH_TARGET[0],
                "target_y": LADDER_APPROACH_TARGET[1],
                "zone_x": 0.20,
                "zone_y": 0.18,
                "tolerance": 0.03,
            },
        )
        self.rewards.track_climb_velocity.weight = 0.0
        self.rewards.commanded_height_progress.weight = 0.0
        self.rewards.feet_on_rungs.weight = 0.0
        self.rewards.front_feet_commanded_rung.weight = 0.0
        self.rewards.rear_feet_support.weight = 0.0
        self.rewards.reached_command_height.weight = 0.0
        self.rewards.approach_target.weight = 6.0
        self.rewards.face_ladder.weight = 2.0
        self.rewards.approach_target.params["zone_x"] = 0.20
        self.rewards.approach_target.params["zone_y"] = 0.18
        self.rewards.approach_target.params["x_std"] = 0.24
        self.rewards.approach_target.params["y_std"] = 0.18
        self.rewards.base_height_l2.weight = -6.0
        self.rewards.feet_air_time.weight = 0.45
        self.rewards.flat_orientation_l2.weight = -1.5


@configclass
class LadderMoBMountGo2EnvCfg(LadderMoBGo2EnvCfg):
    """Milestone 2: approach, align, and mount the first low rung zone."""

    def __post_init__(self):
        super().__post_init__()

        self.episode_length_s = 12.0
        self.commands.base_velocity.stage = "mount"
        # Skip the base rung zone. The USD has rung_00 at z=0, while target index 1 is still
        # only 0.3 m up the ladder frame and encouraged low static poses. Ask for rung index 2.
        self.commands.base_velocity.target_height_norm_range = (0.12, 0.16)
        self.commands.base_velocity.mount_speed_range = (0.08, 0.25)
        self.terminations.success = DoneTerm(
            func=mdp.any_front_foot_near_commanded_rung,
            params={
                "command_name": "base_velocity",
                "asset_cfg": SceneEntityCfg("robot", body_names=["FL_foot", "FR_foot"]),
                "ladder_base_x": LADDER_BASE_X,
                "ladder_center_y": LADDER_CENTER_Y,
                "ladder_inclination_deg": LADDER_INCLINATION_DEG,
                "rung_spacing": LADDER_RUNG_SPACING,
                "last_rung_index": LADDER_LAST_RUNG_INDEX,
                "tolerance": 0.18,
                "minimum_base_height": 0.34,
            },
        )
        self.terminations.low_base = DoneTerm(
            func=base_mdp.root_height_below_minimum,
            params={"minimum_height": 0.26},
        )
        self.rewards.commanded_height_progress.weight = 0.0
        self.rewards.approach_target.weight = 0.8
        self.rewards.face_ladder.weight = 0.8
        self.rewards.track_lin_vel_xy_exp.weight = 0.35
        self.rewards.track_ang_vel_z_exp.weight = 0.25
        self.rewards.ladder_corridor.params["target_front_offset_x"] = -0.42
        self.rewards.base_height_l2.weight = -12.0
        self.rewards.feet_air_time.weight = 0.35
        self.rewards.feet_on_rungs.weight = 2.0
        self.rewards.front_feet_commanded_rung.weight = 0.0
        self.rewards.front_feet_lifted.weight = 0.0
        self.rewards.best_front_foot_commanded_rung.params["x_std"] = 0.36
        self.rewards.best_front_foot_commanded_rung.params["y_std"] = 0.32
        self.rewards.best_front_foot_commanded_rung.params["z_std"] = 0.20
        self.rewards.best_front_foot_commanded_rung.weight = 30.0
        self.rewards.best_front_foot_lifted.params["min_lift_fraction"] = 0.35
        self.rewards.best_front_foot_lifted.params["x_std"] = 0.65
        self.rewards.best_front_foot_lifted.weight = 24.0
        self.rewards.gait_contact_schedule.weight = 1.0
        self.rewards.active_front_foot_lift.weight = 12.0
        self.rewards.active_front_foot_rung.weight = 18.0
        self.rewards.dof_pos_limits.weight = -10.0
        self.rewards.rear_feet_support.weight = 0.0
        self.rewards.reached_command_height.weight = 0.0


@configclass
class LadderMoBPartialClimbGo2EnvCfg(LadderMoBGo2EnvCfg):
    """Milestone 3: sample low-to-mid target heights on the same policy interface."""

    def __post_init__(self):
        super().__post_init__()

        self.episode_length_s = 16.0
        self.commands.base_velocity.stage = "climb"
        self.commands.base_velocity.target_height_norm_range = (0.15, 0.45)
        self.commands.base_velocity.climb_vz_range = (0.06, 0.14)
        self.rewards.commanded_height_progress.weight = 5.0
        self.rewards.approach_target.weight = 1.0
        self.rewards.face_ladder.weight = 1.0
        self.rewards.feet_on_rungs.weight = 3.0
        self.rewards.front_feet_commanded_rung.weight = 3.5
        self.rewards.front_feet_lifted.weight = 2.0
        self.rewards.rear_feet_support.weight = 2.0


@configclass
class LadderMoBFullClimbGo2EnvCfg(LadderMoBGo2EnvCfg):
    """Milestone 4: full ladder target-height curriculum."""

    def __post_init__(self):
        super().__post_init__()

        self.episode_length_s = 20.0
        self.commands.base_velocity.stage = "full"
        self.commands.base_velocity.target_height_norm_range = (0.25, 1.0)
        self.commands.base_velocity.climb_vz_range = (0.05, 0.16)
        self.rewards.commanded_height_progress.weight = 6.0


@configclass
class LadderMoBTeacherMountGo2EnvCfg(LadderMoBMountGo2EnvCfg):
    """Teacher milestone: mount with WTW-style gait commands and privileged observations."""

    observations: LadderMoBTeacherObservationsCfg = LadderMoBTeacherObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.stand_off_x_range = (-0.58, -0.36)
        self.commands.base_velocity.approach_target = (0.56, 0.0, 0.0)
        self.commands.base_velocity.approach_zone_x = 0.22
        self.commands.base_velocity.approach_zone_y = 0.20
        self.commands.base_velocity.approach_done_distance = 0.02
        self.commands.base_velocity.mount_target = (0.42, 0.0, 0.0)
        self.commands.base_velocity.swing_height_range = (0.12, 0.26)
        self.commands.base_velocity.gait_frequency_range = (1.0, 2.0)
        self.commands.base_velocity.duty_factor = 0.60
        teacher_reset_base_params = {
            "pose_range": {
                "x": (-0.85, 0.52),
                "y": (-0.24, 0.24),
                "yaw": (GO2_LADDER_YAW - 0.35, GO2_LADDER_YAW + 0.35),
            },
            "velocity_range": {
                "x": (-0.15, 0.15),
                "y": (-0.08, 0.08),
                "z": (0.0, 0.0),
                "roll": (-0.15, 0.15),
                "pitch": (-0.15, 0.15),
                "yaw": (-0.20, 0.20),
            },
        }
        for event_cfg in iter_event_cfgs(self.events):
            if getattr(event_cfg, "reset_base", None) is not None:
                event_cfg.reset_base.params = teacher_reset_base_params
            if getattr(event_cfg, "reset_robot_joints", None) is not None:
                event_cfg.reset_robot_joints.params["position_range"] = (0.75, 1.25)
                event_cfg.reset_robot_joints.params["velocity_range"] = (-0.25, 0.25)
        self.terminations.low_base.params["minimum_height"] = 0.28
        self.rewards.base_height_l2.weight = -10.0
        self.rewards.approach_target.weight = 0.25
        self.rewards.approach_target.params["target_x"] = 0.56
        self.rewards.approach_target.params["zone_x"] = 0.22
        self.rewards.approach_target.params["zone_y"] = 0.20
        self.rewards.ladder_corridor.weight = 5.0
        self.rewards.ladder_corridor.params["target_front_offset_x"] = -0.58
        self.rewards.ladder_corridor.params["x_std"] = 0.22
        self.rewards.feet_on_rungs.params["target_foot_x"] = -0.08
        self.rewards.best_front_foot_commanded_rung.params["target_foot_x"] = -0.08
        self.rewards.active_front_foot_rung.params["target_foot_x"] = -0.08
        self.terminations.success.params["target_foot_x"] = -0.08
        self.rewards.gait_contact_schedule.weight = 1.0
        self.rewards.gait_contact_schedule.params["minimum_base_height"] = 0.28
        self.rewards.active_front_foot_lift.weight = 10.0
        self.rewards.active_front_foot_lift.params["minimum_base_height"] = 0.28
        self.rewards.active_front_foot_rung.weight = 16.0
        self.rewards.active_front_foot_rung.params["minimum_base_height"] = 0.28
        self.rewards.front_feet_behind_ladder.weight = -30.0
        self.rewards.front_feet_behind_ladder.params["max_front_x"] = 0.02
        self.rewards.undesired_contacts.weight = -5.0
        self.rewards.undesired_contacts.params["threshold"] = 0.25
        self.rewards.base_contact_penalty.weight = -8.0


@configclass
class LadderMoBTeacherFullClimbGo2EnvCfg(LadderMoBFullClimbGo2EnvCfg):
    """Teacher milestone: full command-conditioned ladder climbing with privileged observations."""

    observations: LadderMoBTeacherObservationsCfg = LadderMoBTeacherObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.stand_off_x_range = (-0.62, -0.32)
        self.commands.base_velocity.approach_target = (0.56, 0.0, 0.0)
        self.commands.base_velocity.approach_zone_x = 0.22
        self.commands.base_velocity.approach_zone_y = 0.20
        self.commands.base_velocity.approach_done_distance = 0.02
        self.commands.base_velocity.swing_height_range = (0.12, 0.30)
        self.commands.base_velocity.gait_frequency_range = (0.8, 1.8)
        self.commands.base_velocity.duty_factor = 0.62
        self.rewards.approach_target.params["target_x"] = 0.56
        self.rewards.approach_target.params["zone_x"] = 0.22
        self.rewards.approach_target.params["zone_y"] = 0.20


@configclass
class LadderMoBTeacherTopGoalGo2EnvCfg(LadderMoBTeacherFullClimbGo2EnvCfg):
    """Teacher milestone: reach the top platform goal instead of a local rung target."""

    observations: LadderMoBTeacherTopGoalObservationsCfg = LadderMoBTeacherTopGoalObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 22.0
        self.viewer.eye = (2.8, -4.2, 2.4)
        self.viewer.lookat = (1.35, 0.0, 1.45)
        self.commands.base_velocity.stage = "full"
        self.commands.base_velocity.target_height_norm_range = (0.75, 1.0)
        self.commands.base_velocity.mount_done_height = 0.30
        self.commands.base_velocity.climb_vz_range = (0.08, 0.20)
        self.commands.base_velocity.climb_speed_range = (0.06, 0.18)
        self.commands.base_velocity.mount_speed_range = (0.10, 0.28)
        self.commands.base_velocity.approach_target = (0.56, 0.0, 0.0)
        self.commands.base_velocity.approach_zone_x = 0.24
        self.commands.base_velocity.approach_zone_y = 0.22
        self.commands.base_velocity.approach_done_distance = 0.03
        self.commands.base_velocity.climb_front_offset_x = -0.22
        self.commands.base_velocity.stand_off_x_range = (-0.65, -0.36)
        self.commands.base_velocity.swing_height_range = (0.16, 0.36)
        self.commands.base_velocity.gait_frequency_range = (0.8, 1.8)
        self.terminations.success = DoneTerm(
            func=mdp.reached_top_goal,
            params={"goal_pos": TOP_GOAL_POS, "tolerance": 0.60, "minimum_height": 2.25},
        )
        self.terminations.low_base = DoneTerm(
            func=base_mdp.root_height_below_minimum,
            params={"minimum_height": 0.24},
        )
        top_goal_reset_base_params = {
            "pose_range": {
                "x": (-0.85, 0.52),
                "y": (-0.26, 0.26),
                "yaw": (GO2_LADDER_YAW - 0.40, GO2_LADDER_YAW + 0.40),
            },
            "velocity_range": {
                "x": (-0.18, 0.18),
                "y": (-0.10, 0.10),
                "z": (0.0, 0.0),
                "roll": (-0.15, 0.15),
                "pitch": (-0.15, 0.15),
                "yaw": (-0.20, 0.20),
            },
        }
        for event_cfg in iter_event_cfgs(self.events):
            if getattr(event_cfg, "reset_base", None) is not None:
                event_cfg.reset_base.params = top_goal_reset_base_params
            if getattr(event_cfg, "reset_robot_joints", None) is not None:
                event_cfg.reset_robot_joints.params["position_range"] = (0.75, 1.25)
                event_cfg.reset_robot_joints.params["velocity_range"] = (-0.30, 0.30)

        self.rewards.approach_target.weight = 0.25
        self.rewards.approach_target.params["target_x"] = 0.56
        self.rewards.approach_target.params["zone_x"] = 0.24
        self.rewards.approach_target.params["zone_y"] = 0.22
        self.rewards.face_ladder.weight = 1.0
        self.rewards.track_lin_vel_xy_exp.weight = 0.45
        self.rewards.track_ang_vel_z_exp.weight = 0.25
        self.rewards.track_climb_velocity.weight = 0.8
        self.rewards.commanded_height_progress.weight = 0.0
        self.rewards.top_goal_distance.weight = 8.0
        self.rewards.top_goal_distance.params["std"] = 1.55
        self.rewards.top_goal_progress.weight = 8.0
        self.rewards.ladder_top_progress.weight = 6.0
        self.rewards.ladder_corridor.weight = 4.0
        self.rewards.ladder_corridor.params["target_front_offset_x"] = -0.50
        self.rewards.ladder_corridor.params["x_std"] = 0.28
        self.rewards.feet_on_rungs.weight = 1.5
        self.rewards.front_feet_commanded_rung.weight = 0.0
        self.rewards.front_feet_lifted.weight = 0.0
        self.rewards.best_front_foot_commanded_rung.weight = 0.0
        self.rewards.best_front_foot_lifted.weight = 0.0
        self.rewards.active_front_foot_lift.weight = 4.0
        self.rewards.active_front_foot_lift.params["minimum_base_height"] = 0.26
        self.rewards.active_front_foot_rung.weight = 2.0
        self.rewards.active_front_foot_rung.params["minimum_base_height"] = 0.26
        self.rewards.gait_contact_schedule.weight = 0.7
        self.rewards.gait_contact_schedule.params["minimum_base_height"] = 0.26
        self.rewards.front_feet_behind_ladder.weight = -10.0
        self.rewards.front_feet_behind_ladder.params["max_front_x"] = 0.08
        self.rewards.rear_feet_support.weight = 0.5
        self.rewards.reached_command_height.weight = 0.0
        self.rewards.base_height_l2.weight = -6.0
        self.rewards.flat_orientation_l2.weight = -0.8
        self.rewards.dof_pos_limits.weight = -6.0
        self.rewards.undesired_contacts.weight = -4.0
        self.rewards.undesired_contacts.params["threshold"] = 0.30
        self.rewards.base_contact_penalty.weight = -6.0


@configclass
class LadderMoBTeacherTopGoalEasyGo2EnvCfg(LadderMoBTeacherTopGoalGo2EnvCfg):
    """Teacher milestone: easier shallow ladder for the top-goal curriculum."""

    scene: LadderMoBTopGoalEasySceneCfg = LadderMoBTopGoalEasySceneCfg(num_envs=2048, env_spacing=4.0)
    observations: LadderMoBTeacherTopGoalEasyObservationsCfg = LadderMoBTeacherTopGoalEasyObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        set_ladder_geometry_params(self, EASY_LADDER_INCLINATION_DEG)
        self.scene.top_platform.init_state.pos = EASY_TOP_PLATFORM_POS
        self.viewer.eye = (3.25, -4.8, 2.15)
        self.viewer.lookat = (1.7, 0.0, 1.15)
        self.commands.base_velocity.target_height_norm_range = (0.45, 0.80)
        self.commands.base_velocity.climb_vz_range = (0.06, 0.16)
        self.commands.base_velocity.climb_speed_range = (0.08, 0.22)
        self.commands.base_velocity.approach_target = (0.48, 0.0, 0.0)
        self.commands.base_velocity.mount_target = (0.48, 0.0, 0.0)
        self.commands.base_velocity.approach_zone_x = 0.30
        self.commands.base_velocity.approach_zone_y = 0.26
        self.commands.base_velocity.approach_done_distance = 0.04
        self.commands.base_velocity.climb_front_offset_x = -0.38
        self.commands.base_velocity.stand_off_x_range = (-0.82, -0.52)
        easy_support_reset_params = {
            "ground_pose_range": {
                "x": (-0.85, 0.52),
                "y": (-0.26, 0.26),
                "yaw": (GO2_LADDER_YAW - 0.40, GO2_LADDER_YAW + 0.40),
            },
            "velocity_range": {
                "x": (-0.18, 0.18),
                "y": (-0.10, 0.10),
                "z": (0.0, 0.0),
                "roll": (-0.15, 0.15),
                "pitch": (-0.15, 0.15),
                "yaw": (-0.20, 0.20),
            },
            "support_probability": 0.22,
            "ladder_base_x": LADDER_BASE_X,
            "ladder_center_y": LADDER_CENTER_Y,
            "ladder_inclination_deg": EASY_LADDER_INCLINATION_DEG,
            "support_s_range": (0.65, 1.45),
            "lateral_range": (-0.10, 0.10),
            "root_clearance": 0.56,
            "yaw_range": (GO2_LADDER_YAW - 0.12, GO2_LADDER_YAW + 0.12),
        }
        for event_cfg in iter_event_cfgs(self.events):
            if getattr(event_cfg, "reset_base", None) is not None:
                event_cfg.reset_base.func = mdp.reset_root_state_mixed_ground_support
                event_cfg.reset_base.params = easy_support_reset_params
        self.terminations.success.params["goal_pos"] = EASY_TOP_GOAL_POS
        self.terminations.success.params["tolerance"] = 0.65
        self.terminations.success.params["minimum_height"] = 1.70
        self.terminations.low_base.params["minimum_height"] = 0.30
        self.terminations.base_contact.params["threshold"] = 0.50
        self.terminations.body_contact = DoneTerm(
            func=base_mdp.illegal_contact,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_thigh", ".*_calf"]), "threshold": 5.0},
        )
        self.rewards.approach_target.params["target_x"] = 0.48
        self.rewards.approach_target.params["zone_x"] = 0.30
        self.rewards.approach_target.params["zone_y"] = 0.26
        self.rewards.top_goal_distance.params["goal_pos"] = EASY_TOP_GOAL_POS
        self.rewards.top_goal_distance.params["std"] = 1.45
        self.rewards.top_goal_progress.params["goal_pos"] = EASY_TOP_GOAL_POS
        self.rewards.top_goal_progress.weight = 12.0
        self.rewards.ladder_top_progress.weight = 8.0
        self.rewards.ladder_corridor.weight = 6.0
        self.rewards.ladder_corridor.params["target_front_offset_x"] = -0.62
        self.rewards.ladder_corridor.params["x_std"] = 0.36
        self.rewards.front_feet_behind_ladder.params["max_front_x"] = 0.10
        self.rewards.active_front_foot_lift.weight = 0.0
        self.rewards.active_front_foot_rung.weight = 0.0
        self.rewards.gait_contact_schedule.weight = 0.25
        self.rewards.feet_on_rungs.weight = 0.25
        self.rewards.base_height_l2.weight = -0.25
        self.rewards.undesired_contacts.weight = -8.0
        self.rewards.undesired_contacts.params["threshold"] = 0.20
        self.rewards.base_contact_penalty.weight = -12.0


@configclass
class LadderMoBTeacherTopGoalRampGo2EnvCfg(LadderMoBTeacherTopGoalEasyGo2EnvCfg):
    """Teacher bootstrap: shallow ramp support before the ladder-like easy stage."""

    def __post_init__(self):
        super().__post_init__()
        set_ladder_geometry_params(self, RAMP_LADDER_INCLINATION_DEG)
        self.scene.support_board.spawn.size = RAMP_SUPPORT_SIZE
        self.scene.support_board.init_state.pos = ladder_midpoint_pos(
            RAMP_LADDER_INCLINATION_DEG, RAMP_SUPPORT_LENGTH, RAMP_SUPPORT_START_S
        )
        self.scene.support_board.init_state.rot = ladder_inclination_quat_xyzw(RAMP_LADDER_INCLINATION_DEG)
        self.scene.top_platform.init_state.pos = RAMP_TOP_PLATFORM_POS
        self.viewer.eye = (-2.2, -0.85, 1.35)
        self.viewer.lookat = (1.1, 0.0, 0.65)

        self.observations.teacher.height_scan.params["ladder_inclination_deg"] = RAMP_LADDER_INCLINATION_DEG
        self.observations.teacher.height_scan.params["scan_center_x"] = 0.65
        self.observations.teacher.height_scan.params["support_s_min"] = RAMP_SUPPORT_START_S
        self.observations.teacher.height_scan.params["support_length"] = RAMP_SUPPORT_LENGTH
        self.observations.teacher.height_scan.params["support_width"] = RAMP_SUPPORT_SIZE[1]
        self.observations.teacher.top_goal.params["goal_pos"] = RAMP_TOP_GOAL_POS
        self.observations.privileged.ladder_state.params["ladder_inclination_deg"] = RAMP_LADDER_INCLINATION_DEG

        self.commands.base_velocity.target_height_norm_range = (0.25, 0.55)
        self.commands.base_velocity.climb_vz_range = (0.04, 0.12)
        self.commands.base_velocity.climb_speed_range = (0.25, 0.45)
        self.commands.base_velocity.climb_target_x = RAMP_TOP_GOAL_POS[0] - 0.45
        self.commands.base_velocity.climb_target_y = RAMP_TOP_GOAL_POS[1]
        self.commands.base_velocity.target_slowdown_distance = 1.0
        self.commands.base_velocity.stand_off_x_range = (-0.80, -0.45)
        self.commands.base_velocity.force_climb_height = 0.70

        ramp_support_reset_params = {
            "ground_pose_range": {
                "x": (-0.85, 0.70),
                "y": (-0.30, 0.30),
                "yaw": (GO2_LADDER_YAW - 0.45, GO2_LADDER_YAW + 0.45),
            },
            "velocity_range": {
                "x": (-0.18, 0.18),
                "y": (-0.10, 0.10),
                "z": (0.0, 0.0),
                "roll": (-0.15, 0.15),
                "pitch": (-0.15, 0.15),
                "yaw": (-0.20, 0.20),
            },
            "support_probability": 0.40,
            "replay_probability": 0.50,
            "ladder_base_x": LADDER_BASE_X,
            "ladder_center_y": LADDER_CENTER_Y,
            "ladder_inclination_deg": RAMP_LADDER_INCLINATION_DEG,
            "support_s_range": (-0.20, 3.00),
            "lateral_range": (-0.22, 0.22),
            "root_clearance": 0.42,
            "root_clearance_range": (0.34, 0.55),
            "yaw_range": (GO2_LADDER_YAW - 0.22, GO2_LADDER_YAW + 0.22),
            "align_pitch_to_support": True,
            "replay_pose_noise": {
                "x": (-0.04, 0.04),
                "y": (-0.04, 0.04),
                "z": (-0.03, 0.05),
                "roll": (-0.08, 0.08),
                "pitch": (-0.08, 0.08),
                "yaw": (-0.10, 0.10),
            },
            "replay_min_height": 0.32,
            "replay_min_upright": 0.45,
            "joint_pos_noise": 0.08,
            "joint_vel_noise": 0.25,
            "replay_joint_pos_noise": 0.04,
            "replay_joint_vel_noise": 0.20,
        }
        for event_cfg in iter_event_cfgs(self.events):
            if getattr(event_cfg, "reset_base", None) is not None:
                event_cfg.reset_base.params = ramp_support_reset_params

        self.terminations.success.params["goal_pos"] = RAMP_TOP_GOAL_POS
        self.terminations.success.params["tolerance"] = 0.75
        self.terminations.success.params["minimum_height"] = 1.00
        self.terminations.low_base = None
        self.terminations.body_contact = None
        self.terminations.base_contact = None
        self.rewards.top_goal_distance.params["goal_pos"] = RAMP_TOP_GOAL_POS
        self.rewards.top_goal_distance.params["std"] = 1.70
        self.rewards.top_goal_progress.params["goal_pos"] = RAMP_TOP_GOAL_POS
        self.rewards.top_goal_progress.params["minimum_base_height"] = 0.38
        self.rewards.top_goal_progress.params["minimum_upright"] = 0.55
        self.rewards.ladder_top_progress.params["minimum_base_height"] = 0.38
        self.rewards.ladder_top_progress.params["minimum_upright"] = 0.55
        self.rewards.ladder_corridor.params["x_std"] = 0.48
        self.rewards.undesired_contacts.weight = -0.2
        self.rewards.undesired_contacts.params["threshold"] = 50.0
        self.rewards.base_contact_penalty = None
        self.rewards.flat_orientation_l2.weight = -1.6
        self.rewards.base_height_l2.weight = -0.8


@configclass
class LadderMoBPaperTeacherRampGo2EnvCfg(LadderMoBTeacherTopGoalRampGo2EnvCfg):
    """Goal-conditioned teacher ramp task following the ladder paper more closely.

    The old LadderMoB phase/gait/rung command is removed from observations and
    command-tracking rewards. The actor is driven by goal position, proprioception,
    IMU history, height scan, privileged state, ladder state, and ladder pose.
    """

    observations: LadderMoBPaperTeacherRampObservationsCfg = LadderMoBPaperTeacherRampObservationsCfg()

    def __post_init__(self):
        super().__post_init__()

        self.commands = None
        self.observations.policy.ladder_command = None
        self.observations.policy.top_goal.params["goal_pos"] = RAMP_TOP_GOAL_POS
        self.observations.teacher.top_goal.params["goal_pos"] = RAMP_TOP_GOAL_POS

        self.rewards.track_lin_vel_xy_exp = None
        self.rewards.track_ang_vel_z_exp = None
        self.rewards.track_climb_velocity = None
        self.rewards.commanded_height_progress = None
        self.rewards.front_feet_commanded_rung = None
        self.rewards.front_feet_lifted = None
        self.rewards.best_front_foot_commanded_rung = None
        self.rewards.best_front_foot_lifted = None
        self.rewards.gait_contact_schedule = None
        self.rewards.active_front_foot_lift = None
        self.rewards.active_front_foot_rung = None
        self.rewards.rear_feet_support = None
        self.rewards.reached_command_height = None

        self.rewards.approach_target.weight = 0.0
        self.rewards.face_ladder.weight = 0.4
        self.rewards.top_goal_distance.weight = 6.0
        self.rewards.top_goal_progress.weight = 14.0
        self.rewards.ladder_top_progress.weight = 12.0
        self.rewards.ladder_corridor.weight = 3.0
        self.rewards.feet_on_rungs.weight = 0.4
        self.rewards.front_feet_behind_ladder.weight = -2.0
        self.rewards.feet_slide.weight = -0.15
        self.rewards.feet_air_time = None
        self.rewards.lin_vel_z_l2.weight = -0.5
        self.rewards.flat_orientation_l2.weight = -0.6
        self.rewards.base_height_l2.weight = -0.2
        self.rewards.dof_pos_limits.weight = -5.0
        self.rewards.undesired_contacts.weight = -0.1


@configclass
class LadderMoBPaperTeacherEasyGo2EnvCfg(LadderMoBTeacherTopGoalEasyGo2EnvCfg):
    """Paper-style teacher on the real ladder with easy support-board curriculum.

    This is the next stage after the shallow ramp: it keeps the goal-conditioned
    teacher observation stack and removes the old phase/gait/rung command, while
    bringing the real ladder USD back into the scene.
    """

    observations: LadderMoBPaperTeacherEasyObservationsCfg = LadderMoBPaperTeacherEasyObservationsCfg()

    def __post_init__(self):
        super().__post_init__()

        self.commands = None
        self.observations.policy.ladder_command = None
        self.observations.policy.top_goal.params["goal_pos"] = EASY_TOP_GOAL_POS
        self.observations.teacher.top_goal.params["goal_pos"] = EASY_TOP_GOAL_POS
        self.observations.teacher.height_scan.params["support_width"] = EASY_SUPPORT_SIZE[1]
        self.observations.privileged.ladder_state.params["ladder_width"] = EASY_SUPPORT_SIZE[1]

        geometry_curriculum = {
            "inclination_start_range": (30.0, 45.0),
            "inclination_mid_range": (52.0, 68.0),
            "inclination_end_range": (70.0, 90.0),
            "rung_spacing_start_range": (0.28, 0.32),
            "rung_spacing_end_range": (0.24, 0.36),
            "width_start_range": (0.80, 1.05),
            "width_end_range": (0.62, 1.05),
            "rung_radius_start_range": (0.024, 0.028),
            "rung_radius_end_range": (0.018, 0.035),
            "ladder_base_x_range": (0.86, 0.98),
            "ladder_center_y_range": (-0.06, 0.06),
            "top_goal_s_offset_range": (0.35, 0.75),
            "top_goal_z_offset_range": (0.35, 0.65),
            "last_rung_index": LADDER_LAST_RUNG_INDEX,
            "curriculum_steps": 120_000,
        }
        for event_cfg in iter_event_cfgs(self.events):
            if getattr(event_cfg, "reset_base", None) is not None:
                event_cfg.reset_base.params["geometry_curriculum"] = geometry_curriculum
                event_cfg.reset_base.params["support_probability"] = 0.50
                event_cfg.reset_base.params["replay_probability"] = 0.45
                event_cfg.reset_base.params["support_s_range"] = (0.20, 2.80)
                event_cfg.reset_base.params["root_clearance_range"] = (0.36, 0.58)

        self.rewards.track_lin_vel_xy_exp = None
        self.rewards.track_ang_vel_z_exp = None
        self.rewards.track_climb_velocity = None
        self.rewards.commanded_height_progress = None
        self.rewards.front_feet_commanded_rung = None
        self.rewards.front_feet_lifted = None
        self.rewards.best_front_foot_commanded_rung = None
        self.rewards.best_front_foot_lifted = None
        self.rewards.gait_contact_schedule = None
        self.rewards.active_front_foot_lift = None
        self.rewards.active_front_foot_rung = None
        self.rewards.rear_feet_support = None
        self.rewards.reached_command_height = None

        self.rewards.approach_target.weight = 0.0
        self.rewards.face_ladder.weight = 0.0
        self.rewards.top_goal_distance.weight = 6.0
        self.rewards.top_goal_distance.params["goal_pos"] = EASY_TOP_GOAL_POS
        self.rewards.top_goal_distance.params["std"] = 1.55
        self.rewards.top_goal_progress.weight = 14.0
        self.rewards.top_goal_progress.params["goal_pos"] = EASY_TOP_GOAL_POS
        self.rewards.top_goal_progress.params["minimum_base_height"] = 0.34
        self.rewards.top_goal_progress.params["minimum_upright"] = 0.50
        self.rewards.ladder_top_progress.weight = 12.0
        self.rewards.ladder_top_progress.params["minimum_base_height"] = 0.34
        self.rewards.ladder_top_progress.params["minimum_upright"] = 0.50
        self.rewards.ladder_corridor.weight = 3.0
        self.rewards.ladder_corridor.params["x_std"] = 0.44
        self.rewards.feet_on_rungs.weight = 0.5
        self.rewards.front_feet_behind_ladder.weight = -1.5
        self.rewards.feet_slide.weight = -0.12
        self.rewards.feet_air_time = None
        self.rewards.lin_vel_z_l2.weight = -0.45
        self.rewards.flat_orientation_l2.weight = -0.5
        self.rewards.base_height_l2.weight = -0.2
        self.rewards.dof_pos_limits.weight = -5.0
        self.rewards.undesired_contacts.weight = -0.5
        self.rewards.undesired_contacts.params["threshold"] = 10.0
        self.rewards.base_contact_penalty = None


@configclass
class LadderMoBPaperTeacherGeneratedLadderGo2EnvCfg(LadderMoBPaperTeacherEasyGo2EnvCfg):
    """Paper-style teacher with physical generated ladder terrain tiles.

    This stage replaces the static support-board/ladder assets with real
    collision geometry produced by Isaac Lab's mesh terrain generator. The
    terrain rows encode the 30-45 degree geometry curriculum.
    """

    def __post_init__(self):
        super().__post_init__()

        self.scene.terrain.terrain_type = "generator"
        self.scene.terrain.terrain_generator = LADDER_GENERATED_TERRAIN_CFG
        self.scene.terrain.use_terrain_origins = True
        self.scene.terrain.max_init_terrain_level = 4
        self.scene.terrain.env_spacing = None
        self.scene.terrain.visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.56, 0.68, 0.60))
        self.curriculum.terrain_levels = CurrTerm(func=mdp.ladder_terrain_levels)

        self.scene.ladder = None
        self.scene.support_board = None
        self.scene.top_platform = None
        self.observations.teacher.height_scan.func = mdp.generated_ladder_height_scan
        self.observations.teacher.height_scan.params["support_width"] = 1.12
        self.observations.teacher.height_scan.params["rail_thickness"] = 0.06
        self.observations.teacher.height_scan.params["platform_length"] = 1.0
        self.observations.teacher.height_scan.params["platform_width_margin"] = 0.28
        self.observations.teacher.height_scan.params["platform_height"] = 0.22
        self.observations.teacher.height_scan.params["platform_goal_margin"] = 0.38
        self.observations.privileged.ladder_state.params["ladder_width"] = 1.12
        self.rewards.base_height_l2 = None
        self.rewards.undesired_contacts = None
        self.rewards.body_forward_to_target.weight = 2.5
        self.rewards.body_forward_to_target.params["goal_pos"] = EASY_TOP_GOAL_POS
        self.rewards.body_forward_to_target.params["std"] = 0.65
        self.terminations.base_contact = None
        self.terminations.body_contact = DoneTerm(
            func=mdp.sustained_body_contact,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["base", ".*_thigh", ".*_calf"]),
                "duration": 0.50,
            },
        )
        self.terminations.low_base = None
        self.curriculum.contact_diagnostics = CurrTerm(
            func=mdp.contact_diagnostics,
            params={
                "base_sensor_cfg": SceneEntityCfg("contact_forces", body_names="base"),
                "body_sensor_cfg": SceneEntityCfg("contact_forces", body_names=["base", ".*_thigh", ".*_calf"]),
                "low_base_height": 0.30,
            },
        )

        geometry_curriculum = {
            "inclination_start_range": (30.0, 45.0),
            "inclination_mid_range": (52.0, 68.0),
            "inclination_end_range": (70.0, 90.0),
            "rung_spacing_start_range": (0.34, 0.38),
            "rung_spacing_end_range": (0.28, 0.34),
            "width_start_range": (0.96, 1.14),
            "width_end_range": (0.76, 1.00),
            "rung_radius_start_range": (0.038, 0.050),
            "rung_radius_end_range": (0.026, 0.040),
            "ladder_base_x_range": (0.72, 0.92),
            "ladder_center_y_range": (-0.08, 0.08),
            "top_goal_s_offset_range": (0.45, 0.85),
            "top_goal_z_offset_range": (0.28, 0.55),
            "last_rung_index": LADDER_LAST_RUNG_INDEX,
            "curriculum_steps": 250_000,
        }
        for event_cfg in iter_event_cfgs(self.events):
            if getattr(event_cfg, "reset_base", None) is not None:
                event_cfg.reset_base.params["geometry_curriculum"] = geometry_curriculum
                event_cfg.reset_base.params["support_probability"] = 0.58
                event_cfg.reset_base.params["replay_probability"] = 0.36
                event_cfg.reset_base.params["support_s_range"] = (0.10, 2.70)
                event_cfg.reset_base.params["root_clearance_range"] = (0.38, 0.62)


@configclass
class LadderMoBPaperTeacherGeneratedLadderLidarGo2EnvCfg(LadderMoBPaperTeacherGeneratedLadderGo2EnvCfg):
    """Robust Ladder Climbing teacher with 5 cm depth + semantic scan input."""

    def __post_init__(self):
        super().__post_init__()

        self.observations.teacher.height_scan.func = mdp.generated_ladder_lidar_depth_semantic_scan
        self.observations.teacher.height_scan.params["resolution"] = 0.05
        self.observations.teacher.height_scan.params["sensor_offset_b"] = (0.25, 0.0, 0.12)
        self.observations.teacher.height_scan.params["max_depth"] = 5.0
        self.observations.teacher.height_scan.clip = (0.0, 5.0)


@configclass
class LadderMoBPaperTeacherEasyGo2EnvCfg_PLAY(LadderMoBPaperTeacherEasyGo2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        apply_play_settings(self)
        self.scene.height_scanner.debug_vis = False
        self.viewer.eye = (-1.8, -1.25, 1.7)
        self.viewer.lookat = (1.15, 0.0, 0.95)


@configclass
class LadderMoBPaperTeacherGeneratedLadderGo2EnvCfg_PLAY(LadderMoBPaperTeacherGeneratedLadderGo2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        apply_play_settings(self)
        terrain_generator = LADDER_GENERATED_TERRAIN_CFG.copy()
        terrain_generator.num_rows = 1
        terrain_generator.num_cols = 1
        terrain_generator.curriculum = False
        terrain_generator.difficulty_range = (0.0, 0.08)
        self.scene.terrain.terrain_generator = terrain_generator
        self.scene.terrain.max_init_terrain_level = None
        for event_cfg in iter_event_cfgs(self.events):
            if getattr(event_cfg, "reset_base", None) is not None:
                event_cfg.reset_base.params["support_probability"] = 0.0
                event_cfg.reset_base.params["replay_probability"] = 0.0
                event_cfg.reset_base.params["ground_pose_range"] = {
                    "x": (-0.78, -0.64),
                    "y": (-0.04, 0.04),
                    "z": (0.0, 0.0),
                    "roll": (0.0, 0.0),
                    "pitch": (0.0, 0.0),
                    "yaw": (-0.08, 0.08),
                }
        self.scene.height_scanner.debug_vis = False
        self.viewer.eye = (-2.8, -1.9, 1.15)
        self.viewer.lookat = (0.15, 0.0, 0.38)


@configclass
class LadderMoBPaperTeacherGeneratedLadderLidarGo2EnvCfg_PLAY(LadderMoBPaperTeacherGeneratedLadderLidarGo2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        apply_play_settings(self)
        terrain_generator = LADDER_GENERATED_TERRAIN_CFG.copy()
        terrain_generator.num_rows = 1
        terrain_generator.num_cols = 1
        terrain_generator.curriculum = False
        terrain_generator.difficulty_range = (0.0, 0.08)
        self.scene.terrain.terrain_generator = terrain_generator
        self.scene.terrain.max_init_terrain_level = None
        for event_cfg in iter_event_cfgs(self.events):
            if getattr(event_cfg, "reset_base", None) is not None:
                event_cfg.reset_base.params["support_probability"] = 0.0
                event_cfg.reset_base.params["replay_probability"] = 0.0
                event_cfg.reset_base.params["ground_pose_range"] = {
                    "x": (-0.78, -0.64),
                    "y": (-0.04, 0.04),
                    "z": (0.0, 0.0),
                    "roll": (0.0, 0.0),
                    "pitch": (0.0, 0.0),
                    "yaw": (-0.08, 0.08),
                }
        self.scene.height_scanner.debug_vis = False
        self.viewer.eye = (-2.8, -1.9, 1.15)
        self.viewer.lookat = (0.15, 0.0, 0.38)


@configclass
class LadderMoBPaperTeacherRampGo2EnvCfg_PLAY(LadderMoBPaperTeacherRampGo2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        apply_play_settings(self)
        self.scene.height_scanner.debug_vis = False
        self.viewer.eye = (-2.2, -0.85, 1.35)
        self.viewer.lookat = (1.1, 0.0, 0.65)


def apply_play_settings(cfg):
    """Apply single-env zoomed-in settings for milestone video capture."""
    cfg.scene.num_envs = 1
    cfg.scene.env_spacing = 4.0
    cfg.viewer.eye = (-2.0, -0.8, 1.25)
    cfg.viewer.lookat = (0.95, 0.0, 0.55)
    cfg.observations.policy.enable_corruption = False
    for event_cfg in iter_event_cfgs(cfg.events):
        if hasattr(event_cfg, "base_external_force_torque"):
            event_cfg.base_external_force_torque = None
        if hasattr(event_cfg, "push_robot"):
            event_cfg.push_robot = None


@configclass
class LadderMoBApproachGo2EnvCfg_PLAY(LadderMoBApproachGo2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        apply_play_settings(self)


@configclass
class LadderMoBMountGo2EnvCfg_PLAY(LadderMoBMountGo2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        apply_play_settings(self)


@configclass
class LadderMoBPartialClimbGo2EnvCfg_PLAY(LadderMoBPartialClimbGo2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        apply_play_settings(self)


@configclass
class LadderMoBFullClimbGo2EnvCfg_PLAY(LadderMoBFullClimbGo2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        apply_play_settings(self)


@configclass
class LadderMoBTeacherMountGo2EnvCfg_PLAY(LadderMoBTeacherMountGo2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        apply_play_settings(self)


@configclass
class LadderMoBTeacherFullClimbGo2EnvCfg_PLAY(LadderMoBTeacherFullClimbGo2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        apply_play_settings(self)


@configclass
class LadderMoBTeacherTopGoalGo2EnvCfg_PLAY(LadderMoBTeacherTopGoalGo2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        apply_play_settings(self)
        self.viewer.eye = (-2.3, -0.9, 1.65)
        self.viewer.lookat = (1.3, 0.0, 0.95)


@configclass
class LadderMoBTeacherTopGoalEasyGo2EnvCfg_PLAY(LadderMoBTeacherTopGoalEasyGo2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        apply_play_settings(self)
        self.viewer.eye = (-2.3, -0.9, 1.55)
        self.viewer.lookat = (1.45, 0.0, 0.85)


@configclass
class LadderMoBTeacherTopGoalRampGo2EnvCfg_PLAY(LadderMoBTeacherTopGoalRampGo2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        apply_play_settings(self)
        self.viewer.eye = (-2.2, -0.85, 1.35)
        self.viewer.lookat = (1.1, 0.0, 0.65)
