# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from collections.abc import Sequence

import torch
import warp as wp

import isaaclab.utils.math as math_utils
from isaaclab.envs.mdp.commands.commands_cfg import UniformVelocityCommandCfg
from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand
from isaaclab.utils import configclass


class LadderTargetVelocityCommand(UniformVelocityCommand):
    """Velocity command that points toward a fixed ladder target in each environment.

    Isaac Lab locomotion velocity commands are expressed in the robot base frame. This
    term computes a target-directed world-frame velocity, then rotates it into the
    robot base frame so the existing policy observation and debug arrow stay compatible.
    """

    cfg: "LadderTargetVelocityCommandCfg"

    def __init__(self, cfg: "LadderTargetVelocityCommandCfg", env):
        super().__init__(cfg, env)
        self.speed_command = torch.zeros(self.num_envs, device=self.device)
        self.metrics["distance_to_ladder_target"] = torch.zeros(self.num_envs, device=self.device)

    def _resample_command(self, env_ids: Sequence[int]):
        r = torch.empty(len(env_ids), device=self.device)
        self.speed_command[env_ids] = r.uniform_(*self.cfg.speed_range)
        self._update_command()

    def _update_command(self):
        root_pos_w = wp.to_torch(self.robot.data.root_pos_w)
        root_quat_w = wp.to_torch(self.robot.data.root_quat_w)
        target_rel = torch.tensor(self.cfg.target_pos, device=self.device).unsqueeze(0).repeat(self.num_envs, 1)
        target_w = self._env.scene.env_origins + target_rel

        target_vec_w = target_w - root_pos_w
        target_vec_xy_w = target_vec_w[:, :2]
        distance_xy = torch.linalg.norm(target_vec_xy_w, dim=1).clamp_min(1.0e-6)
        direction_xy_w = target_vec_xy_w / distance_xy.unsqueeze(1)
        velocity_xy_w = direction_xy_w * self.speed_command.unsqueeze(1)

        velocity_w = torch.cat((velocity_xy_w, torch.zeros_like(self.speed_command).unsqueeze(1)), dim=1)
        velocity_b = math_utils.quat_apply_inverse(math_utils.yaw_quat(root_quat_w), velocity_w)
        self.vel_command_b[:, :2] = velocity_b[:, :2]

        target_heading = torch.atan2(target_vec_xy_w[:, 1], target_vec_xy_w[:, 0])
        heading_error = math_utils.wrap_to_pi(target_heading - wp.to_torch(self.robot.data.heading_w))
        self.vel_command_b[:, 2] = torch.clip(
            self.cfg.heading_control_stiffness * heading_error,
            min=self.cfg.ranges.ang_vel_z[0],
            max=self.cfg.ranges.ang_vel_z[1],
        )

    def _update_metrics(self):
        root_pos_w = wp.to_torch(self.robot.data.root_pos_w)
        target_rel = torch.tensor(self.cfg.target_pos, device=self.device).unsqueeze(0).repeat(self.num_envs, 1)
        target_w = self._env.scene.env_origins + target_rel
        self.metrics["distance_to_ladder_target"] = torch.linalg.norm((target_w - root_pos_w)[:, :2], dim=1)
        super()._update_metrics()


@configclass
class LadderTargetVelocityCommandCfg(UniformVelocityCommandCfg):
    """Configuration for :class:`LadderTargetVelocityCommand`."""

    class_type: type[LadderTargetVelocityCommand] = LadderTargetVelocityCommand

    target_pos: tuple[float, float, float] = (0.55, 0.0, 0.0)
    """Target position relative to each environment origin."""

    speed_range: tuple[float, float] = (0.2, 0.5)
    """Target-directed linear speed range in m/s."""
