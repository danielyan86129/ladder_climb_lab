# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
import warp as wp

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import math as math_utils

from .geometry import ladder_top_height, points_to_ladder_frame, resolve_ladder_geometry


def approach_target_exp(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_x: float = 0.55,
    target_y: float = 0.0,
    zone_x: float = 0.0,
    zone_y: float = 0.0,
    x_std: float = 0.35,
    y_std: float = 0.25,
) -> torch.Tensor:
    """Reward moving the base into the near-side ladder approach zone."""
    asset = env.scene[asset_cfg.name]
    root_pos = wp.to_torch(asset.data.root_pos_w) - env.scene.env_origins
    x_error = torch.clamp(torch.abs(root_pos[:, 0] - target_x) - zone_x, min=0.0) / x_std
    y_error = torch.clamp(torch.abs(root_pos[:, 1] - target_y) - zone_y, min=0.0) / y_std
    return torch.exp(-(x_error.square() + y_error.square()))


def face_ladder_exp(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ladder_base_x: float = 0.9,
    ladder_center_y: float = 0.0,
    std: float = 0.45,
) -> torch.Tensor:
    """Reward yawing the base toward the ladder."""
    from isaaclab.utils.math import wrap_to_pi

    asset = env.scene[asset_cfg.name]
    root_pos = wp.to_torch(asset.data.root_pos_w) - env.scene.env_origins
    target_heading = torch.atan2(
        torch.full_like(root_pos[:, 1], ladder_center_y) - root_pos[:, 1],
        torch.full_like(root_pos[:, 0], ladder_base_x) - root_pos[:, 0],
    )
    heading_error = wrap_to_pi(target_heading - wp.to_torch(asset.data.heading_w))
    return torch.exp(-heading_error.square() / std**2)


def body_forward_to_target_exp(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    goal_pos: tuple[float, float, float] = (2.45, 0.0, 3.15),
    std: float = 0.65,
) -> torch.Tensor:
    """Reward the robot body forward axis for pointing toward the current target."""
    asset = env.scene[asset_cfg.name]
    root_pos_env = wp.to_torch(asset.data.root_pos_w) - env.scene.env_origins
    root_quat_w = wp.to_torch(asset.data.root_quat_w)
    goal = resolve_ladder_geometry(env, goal_pos=goal_pos)["goal_pos"]

    forward_b = torch.zeros_like(root_pos_env)
    forward_b[:, 0] = 1.0
    forward_w = math_utils.quat_apply(root_quat_w, forward_b)
    target_w = goal - root_pos_env

    forward_w = torch.nn.functional.normalize(forward_w, dim=1, eps=1.0e-6)
    target_w = torch.nn.functional.normalize(target_w, dim=1, eps=1.0e-6)
    alignment = torch.sum(forward_w * target_w, dim=1).clamp(-1.0, 1.0)
    return torch.exp(-((1.0 - alignment) / std).square())


def track_climb_velocity_exp(
    env,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    std: float = 0.12,
) -> torch.Tensor:
    """Reward tracking the commanded upward velocity during climb phase."""
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    phase_climb = command[:, 6]
    climb_error = command[:, 3] - wp.to_torch(asset.data.root_lin_vel_w)[:, 2]
    return phase_climb * torch.exp(-climb_error.square() / std**2)


def ladder_corridor_ladder_frame_exp(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ladder_base_x: float = 0.9,
    ladder_center_y: float = 0.0,
    ladder_inclination_deg: float = 70.0,
    target_front_offset_x: float = -0.15,
    x_std: float = 0.35,
    y_std: float = 0.28,
) -> torch.Tensor:
    """Reward keeping the base near the useful side of the ladder plane."""
    asset = env.scene[asset_cfg.name]
    root_pos_env = wp.to_torch(asset.data.root_pos_w) - env.scene.env_origins
    geometry = resolve_ladder_geometry(env, ladder_base_x, ladder_center_y, ladder_inclination_deg)
    root_ladder = points_to_ladder_frame(
        root_pos_env,
        geometry["ladder_base_x"],
        geometry["ladder_center_y"],
        geometry["ladder_inclination_deg"],
    )
    x_error = (root_ladder[:, 0] - target_front_offset_x) / x_std
    y_error = root_ladder[:, 1] / y_std
    return torch.exp(-(x_error.square() + y_error.square()))


def commanded_height_progress(
    env,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ladder_base_x: float = 0.9,
    ladder_center_y: float = 0.0,
    ladder_inclination_deg: float = 70.0,
    rung_spacing: float = 0.3,
    last_rung_index: int = 11,
) -> torch.Tensor:
    """Reward progress toward the commanded target height along the ladder."""
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    root_pos_env = wp.to_torch(asset.data.root_pos_w) - env.scene.env_origins
    geometry = resolve_ladder_geometry(env, ladder_base_x, ladder_center_y, ladder_inclination_deg, rung_spacing, last_rung_index)
    root_ladder = points_to_ladder_frame(
        root_pos_env,
        geometry["ladder_base_x"],
        geometry["ladder_center_y"],
        geometry["ladder_inclination_deg"],
    )
    top_height = ladder_top_height(
        geometry["ladder_inclination_deg"], geometry["rung_spacing"], geometry["last_rung_index"]
    )
    target_height = torch.clamp(command[:, 7] * top_height, min=rung_spacing)
    return torch.clamp(root_ladder[:, 2] / target_height, min=0.0, max=1.0)


def top_goal_distance_exp(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    goal_pos: tuple[float, float, float] = (2.45, 0.0, 3.15),
    std: float = 1.2,
) -> torch.Tensor:
    """Dense reward for moving the base toward the top landing goal."""
    asset = env.scene[asset_cfg.name]
    root_pos_env = wp.to_torch(asset.data.root_pos_w) - env.scene.env_origins
    goal = resolve_ladder_geometry(env, goal_pos=goal_pos)["goal_pos"]
    distance = torch.linalg.norm(root_pos_env - goal, dim=1)
    return torch.exp(-distance.square() / std**2)


def top_goal_progress(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    goal_pos: tuple[float, float, float] = (2.45, 0.0, 3.15),
    start_pos: tuple[float, float, float] = (-0.65, 0.0, 0.42),
    minimum_base_height: float = 0.0,
    minimum_upright: float = -1.0,
) -> torch.Tensor:
    """Normalized progress from the nominal reset pose toward the top landing goal."""
    asset = env.scene[asset_cfg.name]
    root_pos_env = wp.to_torch(asset.data.root_pos_w) - env.scene.env_origins
    goal = resolve_ladder_geometry(env, goal_pos=goal_pos)["goal_pos"]
    start = torch.tensor(start_pos, device=env.device).repeat(env.num_envs, 1)
    start_distance = torch.linalg.norm(start - goal, dim=1).clamp_min(1.0e-6)
    distance = torch.linalg.norm(root_pos_env - goal, dim=1)
    progress = torch.clamp(1.0 - distance / start_distance, min=0.0, max=1.0)
    height_gate = torch.sigmoid((root_pos_env[:, 2] - minimum_base_height) / 0.04)
    upright = -wp.to_torch(asset.data.projected_gravity_b)[:, 2]
    upright_gate = torch.sigmoid((upright - minimum_upright) / 0.08)
    return progress * height_gate * upright_gate


def ladder_top_progress(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ladder_base_x: float = 0.9,
    ladder_center_y: float = 0.0,
    ladder_inclination_deg: float = 70.0,
    rung_spacing: float = 0.3,
    last_rung_index: int = 11,
    minimum_base_height: float = 0.0,
    minimum_upright: float = -1.0,
) -> torch.Tensor:
    """Reward upward progress along the ladder without selecting a specific rung."""
    asset = env.scene[asset_cfg.name]
    root_pos_env = wp.to_torch(asset.data.root_pos_w) - env.scene.env_origins
    geometry = resolve_ladder_geometry(env, ladder_base_x, ladder_center_y, ladder_inclination_deg, rung_spacing, last_rung_index)
    root_ladder = points_to_ladder_frame(
        root_pos_env,
        geometry["ladder_base_x"],
        geometry["ladder_center_y"],
        geometry["ladder_inclination_deg"],
    )
    top_height = ladder_top_height(
        geometry["ladder_inclination_deg"], geometry["rung_spacing"], geometry["last_rung_index"]
    )
    progress = torch.clamp(root_ladder[:, 2] / top_height, min=0.0, max=1.0)
    height_gate = torch.sigmoid((root_pos_env[:, 2] - minimum_base_height) / 0.04)
    upright = -wp.to_torch(asset.data.projected_gravity_b)[:, 2]
    upright_gate = torch.sigmoid((upright - minimum_upright) / 0.08)
    return progress * height_gate * upright_gate


def feet_on_rungs_exp(
    env,
    asset_cfg: SceneEntityCfg,
    ladder_base_x: float = 0.9,
    ladder_center_y: float = 0.0,
    ladder_inclination_deg: float = 70.0,
    rung_spacing: float = 0.3,
    foot_spacing: float = 0.18,
    target_foot_x: float = 0.0,
    x_std: float = 0.22,
    y_std: float = 0.22,
    z_std: float = 0.12,
) -> torch.Tensor:
    """Dense reward for placing selected feet near any rung line."""
    asset = env.scene[asset_cfg.name]
    foot_pos_env = wp.to_torch(asset.data.body_pos_w)[:, asset_cfg.body_ids, :] - env.scene.env_origins[:, None, :]
    geometry = resolve_ladder_geometry(env, ladder_base_x, ladder_center_y, ladder_inclination_deg, rung_spacing)
    foot_ladder = points_to_ladder_frame(
        foot_pos_env,
        geometry["ladder_base_x"],
        geometry["ladder_center_y"],
        geometry["ladder_inclination_deg"],
    )

    spacing = geometry["rung_spacing"].unsqueeze(1)
    nearest_rung_z = torch.round(foot_ladder[..., 2] / spacing).clamp(min=1.0) * spacing
    y_abs_error = (torch.abs(foot_ladder[..., 1]) - foot_spacing).abs()
    error = ((foot_ladder[..., 0] - target_foot_x) / x_std).square()
    error += (y_abs_error / y_std).square()
    error += ((foot_ladder[..., 2] - nearest_rung_z) / z_std).square()
    return torch.mean(torch.exp(-0.5 * error), dim=1)


def front_feet_commanded_rung_exp(
    env,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    ladder_base_x: float = 0.9,
    ladder_center_y: float = 0.0,
    ladder_inclination_deg: float = 70.0,
    rung_spacing: float = 0.3,
    last_rung_index: int = 11,
    foot_spacing: float = 0.18,
    target_foot_x: float = 0.0,
    x_std: float = 0.28,
    y_std: float = 0.24,
    z_std: float = 0.18,
) -> torch.Tensor:
    """Reward front feet near the rung implied by the commanded target height."""
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    foot_pos_env = wp.to_torch(asset.data.body_pos_w)[:, asset_cfg.body_ids, :] - env.scene.env_origins[:, None, :]
    foot_ladder = points_to_ladder_frame(foot_pos_env, ladder_base_x, ladder_center_y, ladder_inclination_deg)

    target_rung = torch.ceil(command[:, 7] * last_rung_index).clamp(min=1.0)
    target_z = target_rung.unsqueeze(1) * rung_spacing
    y_abs_error = (torch.abs(foot_ladder[..., 1]) - foot_spacing).abs()
    error = ((foot_ladder[..., 0] - target_foot_x) / x_std).square()
    error += (y_abs_error / y_std).square()
    error += ((foot_ladder[..., 2] - target_z) / z_std).square()
    return torch.mean(torch.exp(-0.5 * error), dim=1)


def front_feet_lifted_to_commanded_rung(
    env,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    ladder_base_x: float = 0.9,
    ladder_center_y: float = 0.0,
    ladder_inclination_deg: float = 70.0,
    rung_spacing: float = 0.3,
    last_rung_index: int = 11,
    min_lift_fraction: float = 0.65,
    x_std: float = 0.35,
) -> torch.Tensor:
    """Reward front feet for lifting toward the commanded rung instead of staying on the floor."""
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    foot_pos_env = wp.to_torch(asset.data.body_pos_w)[:, asset_cfg.body_ids, :] - env.scene.env_origins[:, None, :]
    foot_ladder = points_to_ladder_frame(foot_pos_env, ladder_base_x, ladder_center_y, ladder_inclination_deg)

    target_rung = torch.ceil(command[:, 7] * last_rung_index).clamp(min=1.0)
    target_z = target_rung.unsqueeze(1) * rung_spacing
    min_z = min_lift_fraction * target_z
    lift_score = torch.sigmoid((foot_ladder[..., 2] - min_z) / 0.05)
    plane_score = torch.exp(-0.5 * (foot_ladder[..., 0] / x_std).square())
    phase_mount_or_climb = torch.clamp(command[:, 5] + command[:, 6], max=1.0)
    return phase_mount_or_climb * torch.mean(lift_score * plane_score, dim=1)


def best_front_foot_commanded_rung_exp(
    env,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    ladder_base_x: float = 0.9,
    ladder_center_y: float = 0.0,
    ladder_inclination_deg: float = 70.0,
    rung_spacing: float = 0.3,
    last_rung_index: int = 11,
    foot_spacing: float = 0.18,
    target_foot_x: float = 0.0,
    x_std: float = 0.22,
    y_std: float = 0.24,
    z_std: float = 0.12,
) -> torch.Tensor:
    """Reward the best front foot for reaching either side of the command-implied rung."""
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    foot_pos_env = wp.to_torch(asset.data.body_pos_w)[:, asset_cfg.body_ids, :] - env.scene.env_origins[:, None, :]
    foot_ladder = points_to_ladder_frame(foot_pos_env, ladder_base_x, ladder_center_y, ladder_inclination_deg)

    target_rung = torch.ceil(command[:, 7] * last_rung_index).clamp(min=1.0)
    target_z = target_rung.unsqueeze(1) * rung_spacing
    y_abs_error = (torch.abs(foot_ladder[..., 1]) - foot_spacing).abs()
    error = ((foot_ladder[..., 0] - target_foot_x) / x_std).square()
    error += (y_abs_error / y_std).square()
    error += ((foot_ladder[..., 2] - target_z) / z_std).square()
    return torch.amax(torch.exp(-0.5 * error), dim=1)


def best_front_foot_lifted_to_commanded_rung(
    env,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    ladder_base_x: float = 0.9,
    ladder_center_y: float = 0.0,
    ladder_inclination_deg: float = 70.0,
    rung_spacing: float = 0.3,
    last_rung_index: int = 11,
    min_lift_fraction: float = 0.65,
    x_std: float = 0.35,
) -> torch.Tensor:
    """Reward the best front foot for lifting toward the commanded rung."""
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    foot_pos_env = wp.to_torch(asset.data.body_pos_w)[:, asset_cfg.body_ids, :] - env.scene.env_origins[:, None, :]
    foot_ladder = points_to_ladder_frame(foot_pos_env, ladder_base_x, ladder_center_y, ladder_inclination_deg)

    target_rung = torch.ceil(command[:, 7] * last_rung_index).clamp(min=1.0)
    target_z = target_rung.unsqueeze(1) * rung_spacing
    min_z = min_lift_fraction * target_z
    lift_score = torch.sigmoid((foot_ladder[..., 2] - min_z) / 0.05)
    plane_score = torch.exp(-0.5 * (foot_ladder[..., 0] / x_std).square())
    phase_mount_or_climb = torch.clamp(command[:, 5] + command[:, 6], max=1.0)
    return phase_mount_or_climb * torch.amax(lift_score * plane_score, dim=1)


def desired_foot_contact_schedule(
    env,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    minimum_base_height: float = 0.34,
) -> torch.Tensor:
    """Reward matching the command-conditioned WTW-style foot contact schedule."""
    asset = env.scene[asset_cfg.name]
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    command = env.command_manager.get_command(command_name)
    desired_contacts = command[:, 14:18]
    current_contacts = (wp.to_torch(contact_sensor.data.current_contact_time)[:, sensor_cfg.body_ids] > 0.0).float()
    phase_mount_or_climb = torch.clamp(command[:, 5] + command[:, 6], max=1.0)
    height_gate = torch.sigmoid((wp.to_torch(asset.data.root_pos_w)[:, 2] - minimum_base_height) / 0.03)
    return height_gate * phase_mount_or_climb * (1.0 - torch.mean(torch.abs(current_contacts - desired_contacts), dim=1))


def active_front_foot_lift_exp(
    env,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    ladder_base_x: float = 0.9,
    ladder_center_y: float = 0.0,
    ladder_inclination_deg: float = 70.0,
    min_clearance: float = 0.08,
    minimum_base_height: float = 0.34,
    z_std: float = 0.08,
) -> torch.Tensor:
    """Reward the commanded active front foot for lifting above the floor before rung placement."""
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    foot_pos_env = wp.to_torch(asset.data.body_pos_w)[:, asset_cfg.body_ids, :] - env.scene.env_origins[:, None, :]
    foot_ladder = points_to_ladder_frame(foot_pos_env, ladder_base_x, ladder_center_y, ladder_inclination_deg)
    active_fr = command[:, 18].clamp(0.0, 1.0)
    active_weights = torch.stack((1.0 - active_fr, active_fr), dim=1)
    active_z = torch.sum(foot_ladder[..., 2] * active_weights, dim=1)
    target_lift = torch.clamp(command[:, 11], min=min_clearance)
    phase_mount_or_climb = torch.clamp(command[:, 5] + command[:, 6], max=1.0)
    height_gate = torch.sigmoid((wp.to_torch(asset.data.root_pos_w)[:, 2] - minimum_base_height) / 0.03)
    return height_gate * phase_mount_or_climb * torch.exp(-((active_z - target_lift).clamp(max=0.0).square()) / z_std**2)


def active_front_foot_commanded_rung_exp(
    env,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    ladder_base_x: float = 0.9,
    ladder_center_y: float = 0.0,
    ladder_inclination_deg: float = 70.0,
    rung_spacing: float = 0.3,
    last_rung_index: int = 11,
    foot_spacing: float = 0.18,
    target_foot_x: float = 0.0,
    x_std: float = 0.30,
    y_std: float = 0.28,
    z_std: float = 0.18,
    minimum_base_height: float = 0.34,
) -> torch.Tensor:
    """Reward the command-selected front foot near either side of the target rung."""
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    foot_pos_env = wp.to_torch(asset.data.body_pos_w)[:, asset_cfg.body_ids, :] - env.scene.env_origins[:, None, :]
    foot_ladder = points_to_ladder_frame(foot_pos_env, ladder_base_x, ladder_center_y, ladder_inclination_deg)
    active_fr = command[:, 18].clamp(0.0, 1.0)
    active_weights = torch.stack((1.0 - active_fr, active_fr), dim=1)
    active_foot = torch.sum(foot_ladder * active_weights.unsqueeze(-1), dim=1)

    target_rung = torch.ceil(command[:, 7] * last_rung_index).clamp(min=1.0)
    target_z = target_rung * rung_spacing
    y_abs_error = (torch.abs(active_foot[:, 1]) - foot_spacing).abs()
    error = ((active_foot[:, 0] - target_foot_x) / x_std).square()
    error += (y_abs_error / y_std).square()
    error += ((active_foot[:, 2] - target_z) / z_std).square()
    phase_mount_or_climb = torch.clamp(command[:, 5] + command[:, 6], max=1.0)
    height_gate = torch.sigmoid((wp.to_torch(asset.data.root_pos_w)[:, 2] - minimum_base_height) / 0.03)
    return height_gate * phase_mount_or_climb * torch.exp(-0.5 * error)


def front_feet_behind_ladder_plane_l2(
    env,
    asset_cfg: SceneEntityCfg,
    ladder_base_x: float = 0.9,
    ladder_center_y: float = 0.0,
    ladder_inclination_deg: float = 70.0,
    max_front_x: float = 0.02,
) -> torch.Tensor:
    """Penalize front feet that pass through/behind the ladder plane."""
    asset = env.scene[asset_cfg.name]
    foot_pos_env = wp.to_torch(asset.data.body_pos_w)[:, asset_cfg.body_ids, :] - env.scene.env_origins[:, None, :]
    geometry = resolve_ladder_geometry(env, ladder_base_x, ladder_center_y, ladder_inclination_deg)
    foot_ladder = points_to_ladder_frame(
        foot_pos_env,
        geometry["ladder_base_x"],
        geometry["ladder_center_y"],
        geometry["ladder_inclination_deg"],
    )
    return torch.mean(torch.clamp(foot_ladder[..., 0] - max_front_x, min=0.0).square(), dim=1)


def rear_feet_support_lower_rung_exp(
    env,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    ladder_base_x: float = 0.9,
    ladder_center_y: float = 0.0,
    ladder_inclination_deg: float = 70.0,
    rung_spacing: float = 0.3,
    last_rung_index: int = 11,
    foot_spacing: float = 0.18,
    target_foot_x: float = 0.0,
    x_std: float = 0.30,
    y_std: float = 0.26,
    z_std: float = 0.22,
) -> torch.Tensor:
    """Reward rear feet for supporting one rung below the commanded front-foot target."""
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    foot_pos_env = wp.to_torch(asset.data.body_pos_w)[:, asset_cfg.body_ids, :] - env.scene.env_origins[:, None, :]
    foot_ladder = points_to_ladder_frame(foot_pos_env, ladder_base_x, ladder_center_y, ladder_inclination_deg)

    target_rung = (torch.ceil(command[:, 7] * last_rung_index) - 1.0).clamp(min=1.0)
    target_z = target_rung.unsqueeze(1) * rung_spacing
    y_abs_error = (torch.abs(foot_ladder[..., 1]) - foot_spacing).abs()
    error = ((foot_ladder[..., 0] - target_foot_x) / x_std).square()
    error += (y_abs_error / y_std).square()
    error += ((foot_ladder[..., 2] - target_z) / z_std).square()
    return torch.mean(torch.exp(-0.5 * error), dim=1)


def reached_command_height_reward(
    env,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ladder_base_x: float = 0.9,
    ladder_center_y: float = 0.0,
    ladder_inclination_deg: float = 70.0,
    rung_spacing: float = 0.3,
    last_rung_index: int = 11,
    tolerance: float = 0.15,
) -> torch.Tensor:
    """Sparse bonus for reaching the command-conditioned ladder height."""
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    root_pos_env = wp.to_torch(asset.data.root_pos_w) - env.scene.env_origins
    root_ladder = points_to_ladder_frame(root_pos_env, ladder_base_x, ladder_center_y, ladder_inclination_deg)
    target_height = torch.clamp(command[:, 7] * ladder_top_height(ladder_inclination_deg, rung_spacing, last_rung_index), min=rung_spacing)
    return (root_ladder[:, 2] >= target_height - tolerance).float()
