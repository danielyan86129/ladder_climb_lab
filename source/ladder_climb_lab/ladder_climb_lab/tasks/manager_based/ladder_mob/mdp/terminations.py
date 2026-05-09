# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
import warp as wp

from isaaclab.managers import SceneEntityCfg

from .geometry import ladder_top_height, points_to_ladder_frame, resolve_ladder_geometry


def reached_approach_target(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_x: float = 0.55,
    target_y: float = 0.0,
    zone_x: float = 0.0,
    zone_y: float = 0.0,
    tolerance: float = 0.18,
) -> torch.Tensor:
    """Terminate once the base reaches the ladder approach target zone."""
    asset = env.scene[asset_cfg.name]
    root_pos = wp.to_torch(asset.data.root_pos_w) - env.scene.env_origins
    dx = torch.clamp(torch.abs(root_pos[:, 0] - target_x) - zone_x, min=0.0)
    dy = torch.clamp(torch.abs(root_pos[:, 1] - target_y) - zone_y, min=0.0)
    return torch.linalg.norm(torch.stack((dx, dy), dim=1), dim=1) <= tolerance


def reached_command_height(
    env,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ladder_base_x: float = 0.9,
    ladder_center_y: float = 0.0,
    ladder_inclination_deg: float = 70.0,
    rung_spacing: float = 0.3,
    last_rung_index: int = 11,
    tolerance: float = 0.12,
    min_phase_climb: float = 0.5,
) -> torch.Tensor:
    """Terminate when the robot reaches its command-conditioned ladder height."""
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    root_pos_env = wp.to_torch(asset.data.root_pos_w) - env.scene.env_origins
    root_ladder = points_to_ladder_frame(root_pos_env, ladder_base_x, ladder_center_y, ladder_inclination_deg)
    target_height = torch.clamp(command[:, 7] * ladder_top_height(ladder_inclination_deg, rung_spacing, last_rung_index), min=rung_spacing)
    close_to_ladder = torch.abs(root_ladder[:, 0]) < 0.45
    centered = torch.abs(root_ladder[:, 1]) < 0.45
    return (command[:, 6] >= min_phase_climb) & close_to_ladder & centered & (root_ladder[:, 2] >= target_height - tolerance)


def reached_top_goal(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    goal_pos: tuple[float, float, float] = (2.45, 0.0, 3.15),
    tolerance: float = 0.55,
    minimum_height: float = 2.35,
) -> torch.Tensor:
    """Terminate once the base reaches the top landing goal volume."""
    asset = env.scene[asset_cfg.name]
    root_pos_env = wp.to_torch(asset.data.root_pos_w) - env.scene.env_origins
    goal = resolve_ladder_geometry(env, goal_pos=goal_pos)["goal_pos"]
    distance = torch.linalg.norm(root_pos_env - goal, dim=1)
    return (distance <= tolerance) & (root_pos_env[:, 2] >= minimum_height)


def sustained_body_contact(
    env,
    sensor_cfg: SceneEntityCfg,
    duration: float = 0.50,
) -> torch.Tensor:
    """Terminate only when non-foot body contact persists longer than a grace period."""
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    contact_time = wp.to_torch(contact_sensor.data.current_contact_time)[:, sensor_cfg.body_ids]
    return torch.any(contact_time > duration, dim=1)


def front_feet_near_commanded_rung(
    env,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    ladder_base_x: float = 0.9,
    ladder_center_y: float = 0.0,
    ladder_inclination_deg: float = 70.0,
    rung_spacing: float = 0.3,
    last_rung_index: int = 11,
    foot_spacing: float = 0.18,
    tolerance: float = 0.28,
) -> torch.Tensor:
    """Terminate when selected feet are close to the command-implied rung pair."""
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    foot_pos_env = wp.to_torch(asset.data.body_pos_w)[:, asset_cfg.body_ids, :] - env.scene.env_origins[:, None, :]
    foot_ladder = points_to_ladder_frame(foot_pos_env, ladder_base_x, ladder_center_y, ladder_inclination_deg)

    if foot_ladder.shape[1] == 1:
        foot_ladder = foot_ladder.repeat(1, 2, 1)
    elif foot_ladder.shape[1] > 2:
        foot_ladder = foot_ladder[:, :2, :]

    target_rung = torch.ceil(command[:, 7] * last_rung_index).clamp(min=1.0)
    target_z = target_rung.unsqueeze(1) * rung_spacing
    y_targets = torch.tensor([-foot_spacing, foot_spacing], device=foot_ladder.device, dtype=foot_ladder.dtype)
    targets = torch.zeros_like(foot_ladder)
    targets[:, :, 1] = y_targets
    targets[:, :, 2] = target_z
    swapped_targets = targets.flip(1)

    direct_dist = torch.linalg.norm(foot_ladder - targets, dim=2)
    swapped_dist = torch.linalg.norm(foot_ladder - swapped_targets, dim=2)
    best_pair_dist = torch.minimum(torch.mean(direct_dist, dim=1), torch.mean(swapped_dist, dim=1))
    return best_pair_dist <= tolerance


def any_front_foot_near_commanded_rung(
    env,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ladder_base_x: float = 0.9,
    ladder_center_y: float = 0.0,
    ladder_inclination_deg: float = 70.0,
    rung_spacing: float = 0.3,
    last_rung_index: int = 11,
    foot_spacing: float = 0.18,
    target_foot_x: float = 0.0,
    tolerance: float = 0.18,
    minimum_base_height: float = 0.34,
) -> torch.Tensor:
    """Terminate when either front foot reaches the commanded rung while the base stays off the ground."""
    asset = env.scene[asset_cfg.name]
    robot = env.scene[robot_cfg.name]
    command = env.command_manager.get_command(command_name)
    foot_pos_env = wp.to_torch(asset.data.body_pos_w)[:, asset_cfg.body_ids, :] - env.scene.env_origins[:, None, :]
    foot_ladder = points_to_ladder_frame(foot_pos_env, ladder_base_x, ladder_center_y, ladder_inclination_deg)
    root_height = wp.to_torch(robot.data.root_pos_w)[:, 2]

    target_rung = torch.ceil(command[:, 7] * last_rung_index).clamp(min=1.0)
    target_z = target_rung.unsqueeze(1) * rung_spacing
    y_targets = torch.tensor([-foot_spacing, foot_spacing], device=foot_ladder.device, dtype=foot_ladder.dtype)
    targets = torch.zeros(foot_ladder.shape[0], 2, 3, device=foot_ladder.device, dtype=foot_ladder.dtype)
    targets[:, :, 0] = target_foot_x
    targets[:, :, 1] = y_targets
    targets[:, :, 2] = target_z

    distances = torch.linalg.norm(foot_ladder[:, :, None, :] - targets[:, None, :, :], dim=-1)
    best_distance = torch.amin(distances.reshape(distances.shape[0], -1), dim=1)
    return (root_height >= minimum_base_height) & (best_distance <= tolerance)
