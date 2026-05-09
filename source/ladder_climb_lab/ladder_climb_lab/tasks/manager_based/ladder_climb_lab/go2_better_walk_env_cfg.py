# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Tuned Unitree Go2 walking task.

This task keeps Isaac Lab's rough-terrain Go2 locomotion setup, but strengthens
the rewards that discourage the low, dragging gait we saw during play.
"""

from isaaclab.envs import mdp as base_mdp
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from isaaclab_tasks.manager_based.locomotion.velocity import mdp as velocity_mdp
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.rough_env_cfg import UnitreeGo2RoughEnvCfg
from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import RewardsCfg


@configclass
class Go2BetterWalkRewardsCfg(RewardsCfg):
    """Reward terms for a taller, cleaner Go2 walking gait."""

    # Keep the trunk upright instead of allowing a low pitched/rolled crawl.
    flat_orientation_l2 = RewTerm(func=base_mdp.flat_orientation_l2, weight=-1.0)

    # Keep the base near the nominal Go2 standing height above the scanned terrain.
    base_height_l2 = RewTerm(
        func=base_mdp.base_height_l2,
        weight=-2.0,
        params={"target_height": 0.40, "sensor_cfg": SceneEntityCfg("height_scanner")},
    )

    # Make actual stepping matter. The stock Go2 rough config lowers this to 0.01.
    feet_air_time = RewTerm(
        func=velocity_mdp.feet_air_time,
        weight=0.08,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "command_name": "base_velocity",
            "threshold": 0.35,
        },
    )

    # Penalize feet dragging while in contact.
    feet_slide = RewTerm(
        func=velocity_mdp.feet_slide,
        weight=-0.05,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
        },
    )

    # Penalize thigh/calf contacts so the robot cannot solve velocity tracking by crawling.
    undesired_contacts = RewTerm(
        func=base_mdp.undesired_contacts,
        weight=-0.25,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_thigh", ".*_calf"]), "threshold": 1.0},
    )


@configclass
class Go2BetterWalkEnvCfg(UnitreeGo2RoughEnvCfg):
    """Go2 rough walking with stronger anti-crawling shaping."""

    rewards: Go2BetterWalkRewardsCfg = Go2BetterWalkRewardsCfg()

    def __post_init__(self):
        super().__post_init__()

        # Re-apply terms that the stock Go2 rough config weakens/disables in its post-init.
        self.rewards.flat_orientation_l2.weight = -1.0
        self.rewards.base_height_l2.weight = -2.0
        self.rewards.feet_air_time.weight = 0.08
        self.rewards.feet_air_time.params["threshold"] = 0.35
        self.rewards.feet_air_time.params["sensor_cfg"].body_names = ".*_foot"
        self.rewards.feet_slide.weight = -0.05
        self.rewards.undesired_contacts = RewTerm(
            func=base_mdp.undesired_contacts,
            weight=-0.25,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_thigh", ".*_calf"]),
                "threshold": 1.0,
            },
        )

        # Slightly reduce speed pressure while the posture/gait terms take hold.
        self.commands.base_velocity.ranges.lin_vel_x = (0.2, 0.6)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.15, 0.15)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.4, 0.4)


@configclass
class Go2BetterWalkEnvCfg_PLAY(Go2BetterWalkEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.scene.terrain.max_init_terrain_level = None

        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 5
            self.scene.terrain.terrain_generator.num_cols = 5
            self.scene.terrain.terrain_generator.curriculum = False

        self.observations.policy.enable_corruption = False
        self.events.base_external_force_torque = None
        self.events.push_robot = None
