# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Ladder-MoB-specific reset/randomization terms."""

from __future__ import annotations

import math

import torch
import warp as wp

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import math as math_utils


def _uniform_by_progress(
    env,
    env_count: int,
    start_range: tuple[float, float],
    end_range: tuple[float, float],
    curriculum_steps: int,
    device,
    mid_range: tuple[float, float] | None = None,
) -> torch.Tensor:
    progress = 1.0
    if curriculum_steps > 0:
        progress = min(float(getattr(env, "common_step_counter", 0)) / float(curriculum_steps), 1.0)
    if mid_range is None:
        low = start_range[0] + progress * (end_range[0] - start_range[0])
        high = start_range[1] + progress * (end_range[1] - start_range[1])
    elif progress < 0.5:
        local_progress = progress * 2.0
        low = start_range[0] + local_progress * (mid_range[0] - start_range[0])
        high = start_range[1] + local_progress * (mid_range[1] - start_range[1])
    else:
        local_progress = (progress - 0.5) * 2.0
        low = mid_range[0] + local_progress * (end_range[0] - mid_range[0])
        high = mid_range[1] + local_progress * (end_range[1] - mid_range[1])
    return math_utils.sample_uniform(low, high, (env_count,), device=device)


def sample_ladder_geometry_state(
    env,
    env_ids: torch.Tensor,
    inclination_start_range: tuple[float, float] = (30.0, 34.0),
    inclination_end_range: tuple[float, float] = (45.0, 58.0),
    inclination_mid_range: tuple[float, float] | None = None,
    rung_spacing_start_range: tuple[float, float] = (0.30, 0.30),
    rung_spacing_end_range: tuple[float, float] = (0.26, 0.34),
    width_start_range: tuple[float, float] = (0.85, 1.05),
    width_end_range: tuple[float, float] = (0.62, 1.05),
    rung_radius_start_range: tuple[float, float] = (0.025, 0.025),
    rung_radius_end_range: tuple[float, float] = (0.018, 0.035),
    ladder_base_x_range: tuple[float, float] = (0.88, 0.96),
    ladder_center_y_range: tuple[float, float] = (-0.03, 0.03),
    top_goal_s_offset_range: tuple[float, float] = (0.35, 0.70),
    top_goal_z_offset_range: tuple[float, float] = (0.35, 0.62),
    last_rung_index: int = 11,
    curriculum_steps: int = 20_000_000,
):
    """Sample per-env ladder geometry tensors used by observations, rewards, and reset starts.

    This intentionally makes geometry part of the MDP state instead of a single
    config constant. The ranges widen as ``env.common_step_counter`` increases.
    """
    if len(env_ids) == 0:
        return
    if isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)

    device = env.device
    count = len(env_ids)
    if not hasattr(env, "ladder_mob_geometry"):
        env.ladder_mob_geometry = {
            "ladder_base_x": torch.full((env.num_envs,), 0.9, device=device),
            "ladder_center_y": torch.zeros(env.num_envs, device=device),
            "ladder_inclination_deg": torch.full((env.num_envs,), 30.0, device=device),
            "rung_spacing": torch.full((env.num_envs,), 0.3, device=device),
            "last_rung_index": torch.full((env.num_envs,), float(last_rung_index), device=device),
            "ladder_width": torch.full((env.num_envs,), 0.8, device=device),
            "rung_radius": torch.full((env.num_envs,), 0.025, device=device),
            "goal_pos": torch.zeros(env.num_envs, 3, device=device),
        }

    inclination = _uniform_by_progress(
        env,
        count,
        inclination_start_range,
        inclination_end_range,
        curriculum_steps,
        device,
        mid_range=inclination_mid_range,
    )
    rung_spacing = _uniform_by_progress(env, count, rung_spacing_start_range, rung_spacing_end_range, curriculum_steps, device)
    ladder_width = _uniform_by_progress(env, count, width_start_range, width_end_range, curriculum_steps, device)
    rung_radius = _uniform_by_progress(env, count, rung_radius_start_range, rung_radius_end_range, curriculum_steps, device)
    ladder_base_x = math_utils.sample_uniform(ladder_base_x_range[0], ladder_base_x_range[1], (count,), device=device)
    ladder_center_y = math_utils.sample_uniform(ladder_center_y_range[0], ladder_center_y_range[1], (count,), device=device)
    top_s_offset = math_utils.sample_uniform(top_goal_s_offset_range[0], top_goal_s_offset_range[1], (count,), device=device)
    top_z_offset = math_utils.sample_uniform(top_goal_z_offset_range[0], top_goal_z_offset_range[1], (count,), device=device)

    last_rung = torch.full((count,), float(last_rung_index), device=device)
    lean_rad = torch.deg2rad(90.0 - inclination)
    top_s = rung_spacing * last_rung + top_s_offset
    goal = torch.zeros(count, 3, device=device)
    goal[:, 0] = ladder_base_x + top_s * torch.sin(lean_rad)
    goal[:, 1] = ladder_center_y
    goal[:, 2] = top_s * torch.cos(lean_rad) + top_z_offset

    env.ladder_mob_geometry["ladder_base_x"][env_ids] = ladder_base_x
    env.ladder_mob_geometry["ladder_center_y"][env_ids] = ladder_center_y
    env.ladder_mob_geometry["ladder_inclination_deg"][env_ids] = inclination
    env.ladder_mob_geometry["rung_spacing"][env_ids] = rung_spacing
    env.ladder_mob_geometry["last_rung_index"][env_ids] = last_rung
    env.ladder_mob_geometry["ladder_width"][env_ids] = ladder_width
    env.ladder_mob_geometry["rung_radius"][env_ids] = rung_radius
    env.ladder_mob_geometry["goal_pos"][env_ids] = goal


def reset_root_state_mixed_ground_support(
    env,
    env_ids: torch.Tensor,
    ground_pose_range: dict[str, tuple[float, float]],
    velocity_range: dict[str, tuple[float, float]],
    support_probability: float = 0.35,
    replay_probability: float = 0.0,
    ladder_base_x: float = 0.9,
    ladder_center_y: float = 0.0,
    ladder_inclination_deg: float = 50.0,
    support_s_range: tuple[float, float] = (0.25, 1.7),
    lateral_range: tuple[float, float] = (-0.18, 0.18),
    root_clearance: float = 0.40,
    root_clearance_range: tuple[float, float] | None = None,
    yaw_range: tuple[float, float] = (-0.25, 0.25),
    align_pitch_to_support: bool = False,
    replay_pose_noise: dict[str, tuple[float, float]] | None = None,
    replay_min_height: float = 0.30,
    replay_min_upright: float = 0.35,
    joint_pos_noise: float = 0.0,
    joint_vel_noise: float = 0.0,
    replay_joint_pos_noise: float = 0.0,
    replay_joint_vel_noise: float = 0.0,
    geometry_curriculum: dict | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """Reset envs across ground, support-board, and replayed previous states.

    The support-board starts expose the teacher to local climb states without
    forcing every episode to solve approach first.
    """
    if len(env_ids) == 0:
        return
    if geometry_curriculum is not None:
        sample_ladder_geometry_state(env, env_ids, **geometry_curriculum)

    asset = env.scene[asset_cfg.name]
    device = asset.device
    default_root_pose = wp.to_torch(asset.data.default_root_pose)[env_ids].clone()
    default_root_vel = wp.to_torch(asset.data.default_root_vel)[env_ids].clone()
    default_joint_pos = wp.to_torch(asset.data.default_joint_pos)[env_ids].clone()
    default_joint_vel = wp.to_torch(asset.data.default_joint_vel)[env_ids].clone()

    # Start from the same uniform ground-reset behavior used by the base task.
    ground_keys = ["x", "y", "z", "roll", "pitch", "yaw"]
    ground_ranges = torch.tensor(
        [ground_pose_range.get(key, (0.0, 0.0)) for key in ground_keys],
        device=device,
        dtype=default_root_pose.dtype,
    )
    ground_samples = math_utils.sample_uniform(
        ground_ranges[:, 0], ground_ranges[:, 1], (len(env_ids), 6), device=device
    )
    positions = default_root_pose[:, 0:3] + env.scene.env_origins[env_ids] + ground_samples[:, 0:3]
    orientations = math_utils.quat_mul(
        default_root_pose[:, 3:7],
        math_utils.quat_from_euler_xyz(ground_samples[:, 3], ground_samples[:, 4], ground_samples[:, 5]),
    )

    support_mask = torch.rand(len(env_ids), device=device) < support_probability
    if torch.any(support_mask):
        count = int(torch.sum(support_mask).item())
        geometry = getattr(env, "ladder_mob_geometry", None)
        if geometry is not None:
            selected_env_ids = env_ids[support_mask]
            ladder_base_x_t = geometry["ladder_base_x"][selected_env_ids]
            ladder_center_y_t = geometry["ladder_center_y"][selected_env_ids]
            ladder_inclination_t = geometry["ladder_inclination_deg"][selected_env_ids]
        else:
            ladder_base_x_t = torch.full((count,), ladder_base_x, device=device)
            ladder_center_y_t = torch.full((count,), ladder_center_y, device=device)
            ladder_inclination_t = torch.full((count,), ladder_inclination_deg, device=device)
        lean_rad = torch.deg2rad(90.0 - ladder_inclination_t)
        s = math_utils.sample_uniform(support_s_range[0], support_s_range[1], (count,), device=device)
        lateral = math_utils.sample_uniform(lateral_range[0], lateral_range[1], (count,), device=device)
        yaw = math_utils.sample_uniform(yaw_range[0], yaw_range[1], (count,), device=device)

        support_positions = torch.zeros(count, 3, device=device, dtype=positions.dtype)
        support_positions[:, 0] = ladder_base_x_t + s * torch.sin(lean_rad)
        support_positions[:, 1] = ladder_center_y_t + lateral
        ramp_pitch = torch.deg2rad(ladder_inclination_t)
        pitch = -ramp_pitch if align_pitch_to_support else torch.zeros_like(yaw)
        orientations[support_mask] = math_utils.quat_mul(
            default_root_pose[support_mask, 3:7],
            math_utils.quat_from_euler_xyz(
                torch.zeros_like(yaw),
                pitch,
                yaw,
            ),
        )

    vel_keys = ["x", "y", "z", "roll", "pitch", "yaw"]
    vel_ranges = torch.tensor(
        [velocity_range.get(key, (0.0, 0.0)) for key in vel_keys],
        device=device,
        dtype=default_root_vel.dtype,
    )
    velocity_samples = math_utils.sample_uniform(vel_ranges[:, 0], vel_ranges[:, 1], (len(env_ids), 6), device=device)
    velocities = default_root_vel + velocity_samples

    joint_pos = default_joint_pos
    joint_vel = default_joint_vel
    if joint_pos_noise > 0.0:
        joint_pos = joint_pos + math_utils.sample_uniform(
            -joint_pos_noise, joint_pos_noise, joint_pos.shape, device=device
        )
    if joint_vel_noise > 0.0:
        joint_vel = joint_vel + math_utils.sample_uniform(
            -joint_vel_noise, joint_vel_noise, joint_vel.shape, device=device
        )

    if torch.any(support_mask):
        if root_clearance_range is not None:
            clearance = math_utils.sample_uniform(root_clearance_range[0], root_clearance_range[1], (count,), device=device)
        else:
            clearance = torch.full((count,), root_clearance, device=device, dtype=positions.dtype)
        support_positions[:, 2] = s * torch.cos(lean_rad) + clearance
        positions[support_mask] = env.scene.env_origins[env_ids[support_mask]] + support_positions

    if replay_probability > 0.0:
        current_root_pose = torch.cat(
            [wp.to_torch(asset.data.root_pos_w)[env_ids], wp.to_torch(asset.data.root_quat_w)[env_ids]], dim=-1
        ).clone()
        current_root_vel = wp.to_torch(asset.data.root_vel_w)[env_ids].clone()
        current_joint_pos = wp.to_torch(asset.data.joint_pos)[env_ids].clone()
        current_joint_vel = wp.to_torch(asset.data.joint_vel)[env_ids].clone()

        upright = -wp.to_torch(asset.data.projected_gravity_b)[env_ids, 2]
        replayable = (current_root_pose[:, 2] > replay_min_height) & (upright > replay_min_upright)
        replay_mask = (torch.rand(len(env_ids), device=device) < replay_probability) & replayable
        if torch.any(replay_mask):
            replay_keys = ["x", "y", "z", "roll", "pitch", "yaw"]
            replay_pose_noise = replay_pose_noise or {}
            replay_ranges = torch.tensor(
                [replay_pose_noise.get(key, (0.0, 0.0)) for key in replay_keys],
                device=device,
                dtype=current_root_pose.dtype,
            )
            replay_noise = math_utils.sample_uniform(
                replay_ranges[:, 0], replay_ranges[:, 1], (len(env_ids), 6), device=device
            )
            replay_positions = current_root_pose[:, 0:3] + replay_noise[:, 0:3]
            replay_orientations = math_utils.quat_mul(
                current_root_pose[:, 3:7],
                math_utils.quat_from_euler_xyz(replay_noise[:, 3], replay_noise[:, 4], replay_noise[:, 5]),
            )
            positions[replay_mask] = replay_positions[replay_mask]
            orientations[replay_mask] = replay_orientations[replay_mask]
            velocities[replay_mask] = current_root_vel[replay_mask] + math_utils.sample_uniform(
                -0.25, 0.25, current_root_vel[replay_mask].shape, device=device
            )
            joint_pos[replay_mask] = current_joint_pos[replay_mask]
            joint_vel[replay_mask] = current_joint_vel[replay_mask]
            if replay_joint_pos_noise > 0.0:
                joint_pos[replay_mask] += math_utils.sample_uniform(
                    -replay_joint_pos_noise, replay_joint_pos_noise, joint_pos[replay_mask].shape, device=device
                )
            if replay_joint_vel_noise > 0.0:
                joint_vel[replay_mask] += math_utils.sample_uniform(
                    -replay_joint_vel_noise, replay_joint_vel_noise, joint_vel[replay_mask].shape, device=device
                )

    joint_limits = wp.to_torch(asset.data.soft_joint_pos_limits)[env_ids]
    joint_pos = torch.clamp(joint_pos, joint_limits[..., 0], joint_limits[..., 1])

    asset.write_root_pose_to_sim_index(root_pose=torch.cat([positions, orientations], dim=-1), env_ids=env_ids)
    asset.write_root_velocity_to_sim_index(root_velocity=velocities, env_ids=env_ids)
    asset.write_joint_state_to_sim(position=joint_pos, velocity=joint_vel, env_ids=env_ids)
