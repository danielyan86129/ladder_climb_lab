# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Unitree-style Go2 locomotion curriculum.

These configs keep Isaac Lab's Go2 asset and manager-based environment, but
move the reward balance closer to Unitree's legged-gym setup:

* train a clean gait on plane first;
* make stepping valuable through a stronger feet-air-time term;
* penalize joint-limit collapse;
* penalize thigh/calf contacts while terminating on base contact;
* transfer the same reward balance to rough terrain after plane training.
"""

from isaaclab.envs import mdp as base_mdp
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from isaaclab_tasks.manager_based.locomotion.velocity import mdp as velocity_mdp
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.rough_env_cfg import UnitreeGo2RoughEnvCfg
from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import RewardsCfg

from . import mdp as ladder_mdp


@configclass
class Go2UnitreeMimicRewardsCfg(RewardsCfg):
    """Go2 rewards closer to Unitree's legged-gym balance."""

    feet_air_time = RewTerm(
        func=velocity_mdp.feet_air_time,
        weight=0.45,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "command_name": "base_velocity",
            "threshold": 0.35,
        },
    )
    undesired_contacts = RewTerm(
        func=base_mdp.undesired_contacts,
        weight=-0.5,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_thigh", ".*_calf"]), "threshold": 1.0},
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
        func=ladder_mdp.foot_clearance_exp,
        weight=0.35,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"), "target_height": 0.08},
    )
    flat_orientation_l2 = RewTerm(func=base_mdp.flat_orientation_l2, weight=-1.0)
    dof_pos_limits = RewTerm(func=base_mdp.joint_pos_limits, weight=-5.0)


@configclass
class Go2UnitreeMimicRoughEnvCfg(UnitreeGo2RoughEnvCfg):
    """Rough-terrain Go2 task with Unitree-style reward balance."""

    rewards: Go2UnitreeMimicRewardsCfg = Go2UnitreeMimicRewardsCfg()

    def __post_init__(self):
        super().__post_init__()

        self._apply_unitree_mimic_settings()

    def _apply_unitree_mimic_settings(self):
        # Re-apply because UnitreeGo2RoughEnvCfg weakens feet_air_time and disables undesired_contacts.
        self.rewards.feet_air_time.weight = 0.45
        self.rewards.feet_air_time.params["threshold"] = 0.35
        self.rewards.feet_air_time.params["sensor_cfg"].body_names = ".*_foot"
        self.rewards.undesired_contacts = RewTerm(
            func=base_mdp.undesired_contacts,
            weight=-0.5,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_thigh", ".*_calf"]),
                "threshold": 1.0,
            },
        )
        self.rewards.base_height_l2.weight = -4.0
        self.rewards.base_height_l2.params["target_height"] = 0.42
        self.rewards.base_height_l2.params["sensor_cfg"] = SceneEntityCfg("height_scanner")
        self.rewards.feet_slide = RewTerm(
            func=velocity_mdp.feet_slide,
            weight=-0.20,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
                "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
            },
        )
        self.rewards.joint_deviation_thigh.weight = -0.04
        self.rewards.joint_deviation_thigh.params["asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=".*_thigh_joint"
        )
        self.rewards.joint_deviation_calf.weight = -0.04
        self.rewards.joint_deviation_calf.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=".*_calf_joint")
        self.rewards.foot_clearance.weight = 0.35
        self.rewards.foot_clearance.params["asset_cfg"] = SceneEntityCfg("robot", body_names=".*_foot")
        self.rewards.foot_clearance.params["target_height"] = 0.08
        self.rewards.flat_orientation_l2.weight = -1.0
        self.rewards.dof_pos_limits.weight = -5.0

        # Keep the classic Go2 tracking and effort balance.
        self.rewards.track_lin_vel_xy_exp.weight = 1.5
        self.rewards.track_ang_vel_z_exp.weight = 0.75
        self.rewards.dof_torques_l2.weight = -0.0002
        self.rewards.dof_acc_l2.weight = -2.5e-7
        self.rewards.action_rate_l2.weight = -0.02

        # Start with forward walking rather than full omnidirectional rough locomotion.
        self.commands.base_velocity.ranges.lin_vel_x = (0.1, 0.5)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.1, 0.1)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.3, 0.3)

        # Do not drop a transferred plane/mild-rough policy onto difficult terrain at reset.
        self.scene.terrain.max_init_terrain_level = 0
        terrain_generator = self.scene.terrain.terrain_generator
        if terrain_generator is not None:
            terrain_generator.sub_terrains["pyramid_stairs"].proportion = 0.0
            terrain_generator.sub_terrains["pyramid_stairs"].step_height_range = (0.02, 0.08)
            terrain_generator.sub_terrains["pyramid_stairs_inv"].proportion = 0.0
            terrain_generator.sub_terrains["pyramid_stairs_inv"].step_height_range = (0.02, 0.08)
            terrain_generator.sub_terrains["boxes"].proportion = 0.1
            terrain_generator.sub_terrains["boxes"].grid_height_range = (0.01, 0.05)
            terrain_generator.sub_terrains["random_rough"].proportion = 0.6
            terrain_generator.sub_terrains["random_rough"].noise_range = (0.005, 0.04)
            terrain_generator.sub_terrains["random_rough"].noise_step = 0.005
            terrain_generator.sub_terrains["hf_pyramid_slope"].proportion = 0.15
            terrain_generator.sub_terrains["hf_pyramid_slope"].slope_range = (0.0, 0.15)
            terrain_generator.sub_terrains["hf_pyramid_slope_inv"].proportion = 0.15
            terrain_generator.sub_terrains["hf_pyramid_slope_inv"].slope_range = (0.0, 0.15)


@configclass
class Go2UnitreeMimicPlaneEnvCfg(Go2UnitreeMimicRoughEnvCfg):
    """Plane-first phase for recovering a tall, stepping Go2 gait."""

    def __post_init__(self):
        super().__post_init__()

        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.scene.terrain.max_init_terrain_level = None
        self.curriculum.terrain_levels = None


@configclass
class Go2UnitreeMimicMildRoughEnvCfg(Go2UnitreeMimicRoughEnvCfg):
    """Intermediate terrain phase between plane walking and full rough terrain."""

    def __post_init__(self):
        super().__post_init__()

        self.scene.terrain.max_init_terrain_level = 0
        terrain_generator = self.scene.terrain.terrain_generator
        if terrain_generator is not None:
            terrain_generator.num_rows = 6
            terrain_generator.num_cols = 12
            terrain_generator.curriculum = True
            terrain_generator.sub_terrains["pyramid_stairs"].proportion = 0.0
            terrain_generator.sub_terrains["pyramid_stairs_inv"].proportion = 0.0
            terrain_generator.sub_terrains["boxes"].proportion = 0.0
            terrain_generator.sub_terrains["hf_pyramid_slope"].proportion = 0.0
            terrain_generator.sub_terrains["hf_pyramid_slope_inv"].proportion = 0.0
            terrain_generator.sub_terrains["random_rough"].proportion = 1.0
            terrain_generator.sub_terrains["random_rough"].noise_range = (0.005, 0.03)
            terrain_generator.sub_terrains["random_rough"].noise_step = 0.005


@configclass
class Go2UnitreeMimicPlaneEnvCfg_PLAY(Go2UnitreeMimicPlaneEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.scene.num_envs = 16
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False
        self.events.base_external_force_torque = None
        self.events.push_robot = None


@configclass
class Go2UnitreeMimicMildRoughEnvCfg_PLAY(Go2UnitreeMimicMildRoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.scene.num_envs = 16
        self.scene.env_spacing = 2.5
        self.scene.terrain.max_init_terrain_level = None
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 5
            self.scene.terrain.terrain_generator.num_cols = 5
            self.scene.terrain.terrain_generator.curriculum = False
        self.observations.policy.enable_corruption = False
        self.events.base_external_force_torque = None
        self.events.push_robot = None


@configclass
class Go2UnitreeMimicRoughEnvCfg_PLAY(Go2UnitreeMimicRoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.scene.num_envs = 16
        self.scene.env_spacing = 2.5
        self.scene.terrain.max_init_terrain_level = None
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 5
            self.scene.terrain.terrain_generator.num_cols = 5
            self.scene.terrain.terrain_generator.curriculum = False
        self.observations.policy.enable_corruption = False
        self.events.base_external_force_torque = None
        self.events.push_robot = None
