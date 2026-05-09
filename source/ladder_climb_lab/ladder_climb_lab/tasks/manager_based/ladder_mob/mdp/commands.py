# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import warp as wp

import isaaclab.utils.math as math_utils
from isaaclab.envs.mdp.commands.commands_cfg import UniformVelocityCommandCfg
from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand
from isaaclab.utils import configclass


class LadderMoBCommand(UniformVelocityCommand):
    """Command-conditioned ladder behavior generator.

    The first three command dimensions remain Isaac Lab's base velocity command
    ``[vx_body, vy_body, yaw_rate_body]`` so existing velocity rewards still work.
    The remaining dimensions condition the policy on ladder behavior and geometry:

    ``[climb_vz, phase_approach, phase_mount, phase_climb, target_height_norm, incline_sin, incline_cos,
    stand_off_x, swing_height, gait_phase_sin, gait_phase_cos, desired_contact_FL, desired_contact_FR,
    desired_contact_RL, desired_contact_RR, active_front_foot]``.
    """

    cfg: "LadderMoBCommandCfg"

    def __init__(self, cfg: "LadderMoBCommandCfg", env):
        super().__init__(cfg, env)
        self.command_ext = torch.zeros(self.num_envs, 20, device=self.device)
        self.phase_id = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.requested_phase_id = torch.zeros_like(self.phase_id)
        self.target_height_norm = torch.zeros(self.num_envs, device=self.device)
        self.approach_speed = torch.zeros(self.num_envs, device=self.device)
        self.mount_speed = torch.zeros(self.num_envs, device=self.device)
        self.climb_speed = torch.zeros(self.num_envs, device=self.device)
        self.climb_vz = torch.zeros(self.num_envs, device=self.device)
        self.stand_off_x = torch.zeros(self.num_envs, device=self.device)
        self.swing_height = torch.zeros(self.num_envs, device=self.device)
        self.gait_frequency = torch.zeros(self.num_envs, device=self.device)
        self.gait_phase_offset = torch.zeros(self.num_envs, device=self.device)

        self.metrics["phase_approach"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["phase_mount"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["phase_climb"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["target_height_norm"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["distance_to_ladder_target"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["swing_height"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["gait_phase_offset"] = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        """The 20D ladder behavior command."""
        return self.command_ext

    def _resample_command(self, env_ids: Sequence[int]):
        if len(env_ids) == 0:
            return
        r = torch.empty(len(env_ids), device=self.device)
        self.approach_speed[env_ids] = r.uniform_(*self.cfg.approach_speed_range)
        self.mount_speed[env_ids] = r.uniform_(*self.cfg.mount_speed_range)
        self.climb_speed[env_ids] = r.uniform_(*self.cfg.climb_speed_range)
        self.climb_vz[env_ids] = r.uniform_(*self.cfg.climb_vz_range)
        self.target_height_norm[env_ids] = r.uniform_(*self.cfg.target_height_norm_range)
        self.stand_off_x[env_ids] = r.uniform_(*self.cfg.stand_off_x_range)
        self.swing_height[env_ids] = r.uniform_(*self.cfg.swing_height_range)
        self.gait_frequency[env_ids] = r.uniform_(*self.cfg.gait_frequency_range)
        self.gait_phase_offset[env_ids] = r.uniform_(0.0, 1.0)

        probs = torch.tensor(self.cfg.phase_probabilities, device=self.device)
        probs = probs / torch.clamp(torch.sum(probs), min=1.0e-6)
        self.requested_phase_id[env_ids] = torch.multinomial(probs, len(env_ids), replacement=True)
        self._update_command()

    def _update_command(self):
        root_pos_w = wp.to_torch(self.robot.data.root_pos_w)
        root_quat_w = wp.to_torch(self.robot.data.root_quat_w)
        root_pos = root_pos_w - self._env.scene.env_origins

        self._update_phase(root_pos)
        phase_approach = self.phase_id == 0
        phase_mount = self.phase_id == 1
        phase_climb = self.phase_id == 2

        target_xy = self._nearest_approach_zone_xy(root_pos)
        target_xy[phase_mount, 0] = self.cfg.mount_target[0]
        target_xy[phase_mount, 1] = self.cfg.mount_target[1]

        lean_rad = math.radians(90.0 - self.cfg.ladder_inclination_deg)
        ladder_x_at_height = self.cfg.ladder_base_x + root_pos[:, 2] * math.tan(lean_rad)
        target_xy[phase_climb, 0] = ladder_x_at_height[phase_climb] + self.cfg.climb_front_offset_x
        target_xy[phase_climb, 1] = self.cfg.ladder_center_y
        if self.cfg.climb_target_x >= 0.0:
            target_xy[phase_climb, 0] = self.cfg.climb_target_x
            target_xy[phase_climb, 1] = self.cfg.climb_target_y

        target_w = self._env.scene.env_origins[:, :2] + target_xy
        target_vec_xy_w = target_w - root_pos_w[:, :2]
        distance_xy = torch.linalg.norm(target_vec_xy_w, dim=1).clamp_min(1.0e-6)
        direction_xy_w = target_vec_xy_w / distance_xy.unsqueeze(1)

        speed = torch.where(phase_approach, self.approach_speed, torch.where(phase_mount, self.mount_speed, self.climb_speed))
        slowdown = torch.clamp(distance_xy / self.cfg.target_slowdown_distance, min=0.0, max=1.0)
        speed = speed * slowdown
        velocity_xy_w = direction_xy_w * speed.unsqueeze(1)
        velocity_w = torch.cat((velocity_xy_w, torch.zeros_like(speed).unsqueeze(1)), dim=1)
        velocity_b = math_utils.quat_apply_inverse(math_utils.yaw_quat(root_quat_w), velocity_w)

        self.vel_command_b[:, :2] = velocity_b[:, :2]
        target_heading = torch.atan2(
            torch.full_like(root_pos[:, 1], self.cfg.ladder_center_y) - root_pos[:, 1],
            torch.full_like(root_pos[:, 0], self.cfg.ladder_base_x) - root_pos[:, 0],
        )
        heading_error = math_utils.wrap_to_pi(target_heading - wp.to_torch(self.robot.data.heading_w))
        self.vel_command_b[:, 2] = torch.clip(
            self.cfg.heading_control_stiffness * heading_error,
            min=self.cfg.ranges.ang_vel_z[0],
            max=self.cfg.ranges.ang_vel_z[1],
        )

        self.command_ext[:, :3] = self.vel_command_b
        self.command_ext[:, 3] = torch.where(phase_climb, self.climb_vz, torch.zeros_like(self.climb_vz))
        self.command_ext[:, 4:7] = 0.0
        self.command_ext[phase_approach, 4] = 1.0
        self.command_ext[phase_mount, 5] = 1.0
        self.command_ext[phase_climb, 6] = 1.0
        self.command_ext[:, 7] = self.target_height_norm
        self.command_ext[:, 8] = math.sin(lean_rad)
        self.command_ext[:, 9] = math.cos(lean_rad)
        self.command_ext[:, 10] = self.stand_off_x
        self.command_ext[:, 11] = self.swing_height

        step_dt = getattr(self._env, "step_dt", self._env.cfg.sim.dt * self._env.cfg.decimation)
        phase = torch.remainder(
            self._env.episode_length_buf.float() * step_dt * self.gait_frequency + self.gait_phase_offset, 1.0
        )
        phase_angle = 2.0 * math.pi * phase
        self.command_ext[:, 12] = torch.sin(phase_angle)
        self.command_ext[:, 13] = torch.cos(phase_angle)

        fl_rr_stance = phase < self.cfg.duty_factor
        fr_rl_stance = torch.remainder(phase + 0.5, 1.0) < self.cfg.duty_factor
        self.command_ext[:, 14] = fl_rr_stance.float()
        self.command_ext[:, 15] = fr_rl_stance.float()
        self.command_ext[:, 16] = fr_rl_stance.float()
        self.command_ext[:, 17] = fl_rr_stance.float()
        self.command_ext[:, 18] = torch.where(phase < 0.5, torch.zeros_like(phase), torch.ones_like(phase))
        self.command_ext[:, 19] = torch.where(phase_mount | phase_climb, torch.ones_like(phase), torch.zeros_like(phase))

    def _update_phase(self, root_pos: torch.Tensor):
        if not self.cfg.auto_phase:
            self.phase_id[:] = self.requested_phase_id
            return

        distance_to_approach = self._approach_zone_distance(root_pos)
        if self.cfg.stage == "approach":
            self.phase_id[:] = 0
        elif self.cfg.stage == "mount":
            approach_ids = torch.zeros_like(self.phase_id)
            mount_ids = torch.ones_like(self.phase_id)
            self.phase_id[:] = torch.where(distance_to_approach > self.cfg.approach_done_distance, approach_ids, mount_ids)
        else:
            top_height = self.cfg.rung_spacing * self.cfg.last_rung_index * math.cos(
                math.radians(90.0 - self.cfg.ladder_inclination_deg)
            )
            target_height = self.target_height_norm * top_height
            force_climb = root_pos[:, 2] > self.cfg.force_climb_height
            should_approach = (distance_to_approach > self.cfg.approach_done_distance) & ~force_climb
            should_mount = root_pos[:, 2] < torch.clamp(target_height, max=self.cfg.mount_done_height)
            approach_ids = torch.zeros_like(self.phase_id)
            mount_ids = torch.ones_like(self.phase_id)
            climb_ids = torch.full_like(self.phase_id, 2)
            self.phase_id[:] = torch.where(
                force_climb,
                climb_ids,
                torch.where(should_approach, approach_ids, torch.where(should_mount, mount_ids, climb_ids)),
            )

    def _nearest_approach_zone_xy(self, root_pos: torch.Tensor) -> torch.Tensor:
        target_xy = torch.zeros(self.num_envs, 2, device=self.device)
        target_xy[:, 0] = self.cfg.approach_target[0]
        target_xy[:, 1] = self.cfg.approach_target[1]
        target_xy[:, 0] = torch.clamp(
            root_pos[:, 0],
            min=self.cfg.approach_target[0] - self.cfg.approach_zone_x,
            max=self.cfg.approach_target[0] + self.cfg.approach_zone_x,
        )
        target_xy[:, 1] = torch.clamp(
            root_pos[:, 1],
            min=self.cfg.approach_target[1] - self.cfg.approach_zone_y,
            max=self.cfg.approach_target[1] + self.cfg.approach_zone_y,
        )
        return target_xy

    def _approach_zone_distance(self, root_pos: torch.Tensor) -> torch.Tensor:
        dx = torch.clamp(torch.abs(root_pos[:, 0] - self.cfg.approach_target[0]) - self.cfg.approach_zone_x, min=0.0)
        dy = torch.clamp(torch.abs(root_pos[:, 1] - self.cfg.approach_target[1]) - self.cfg.approach_zone_y, min=0.0)
        return torch.linalg.norm(torch.stack((dx, dy), dim=1), dim=1)

    def _update_metrics(self):
        super()._update_metrics()
        root_pos = wp.to_torch(self.robot.data.root_pos_w) - self._env.scene.env_origins
        target_xy = torch.tensor(self.cfg.mount_target[:2], device=self.device)
        self.metrics["distance_to_ladder_target"] = torch.linalg.norm(root_pos[:, :2] - target_xy, dim=1)
        self.metrics["phase_approach"] = (self.phase_id == 0).float()
        self.metrics["phase_mount"] = (self.phase_id == 1).float()
        self.metrics["phase_climb"] = (self.phase_id == 2).float()
        self.metrics["target_height_norm"] = self.target_height_norm
        self.metrics["swing_height"] = self.swing_height
        self.metrics["gait_phase_offset"] = self.gait_phase_offset


@configclass
class LadderMoBCommandCfg(UniformVelocityCommandCfg):
    """Configuration for :class:`LadderMoBCommand`."""

    class_type: type[LadderMoBCommand] = LadderMoBCommand

    stage: str = "full"
    auto_phase: bool = True
    phase_probabilities: tuple[float, float, float] = (0.34, 0.33, 0.33)
    approach_target: tuple[float, float, float] = (0.70, 0.0, 0.0)
    mount_target: tuple[float, float, float] = (0.78, 0.0, 0.0)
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
    ladder_base_x: float = 0.9
    ladder_center_y: float = 0.0
    ladder_inclination_deg: float = 70.0
    rung_spacing: float = 0.3
    last_rung_index: int = 11
