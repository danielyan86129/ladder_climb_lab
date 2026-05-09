# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import warp as wp

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import wrap_to_pi

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv


def joint_pos_target_l2(env: ManagerBasedRLEnv, target: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize joint position deviation from a target value."""
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    # wrap the joint positions to (-pi, pi)
    joint_pos = wrap_to_pi(asset.data.joint_pos[:, asset_cfg.joint_ids])
    # compute the reward
    return torch.sum(torch.square(joint_pos - target), dim=1)


def foot_clearance_exp(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    target_height: float = 0.08,
    std: float = 0.05,
    velocity_scale: float = 2.0,
) -> torch.Tensor:
    """Reward moving feet for clearing a target world height."""
    asset: Articulation = env.scene[asset_cfg.name]
    foot_height_error = torch.square(wp.to_torch(asset.data.body_pos_w)[:, asset_cfg.body_ids, 2] - target_height)
    foot_xy_speed = torch.linalg.norm(wp.to_torch(asset.data.body_lin_vel_w)[:, asset_cfg.body_ids, :2], dim=2)
    moving_foot_weight = torch.tanh(velocity_scale * foot_xy_speed)
    return torch.exp(-torch.sum(foot_height_error * moving_foot_weight, dim=1) / std)


def front_feet_first_rung_exp(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    ladder_base_x: float = 0.9,
    ladder_center_y: float = 0.0,
    ladder_inclination_deg: float = 70.0,
    rung_height: float = 0.3,
    foot_spacing: float = 0.18,
    xz_std: float = 0.35,
    y_std: float = 0.35,
) -> torch.Tensor:
    """Reward front feet for reaching the first usable ladder rung.

    The ladder asset stores rungs along local Z and is leaned around world Y by
    ``90 - ladder_inclination_deg``. This maps two target foot points on the
    first rung into each environment frame and rewards the two selected front
    feet for being close to those points. It is intentionally geometric instead
    of contact-based so the policy gets a dense signal before it learns contact.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    foot_pos = wp.to_torch(asset.data.body_pos_w)[:, asset_cfg.body_ids, :] - env.scene.env_origins[:, None, :]

    lean_rad = math.radians(90.0 - ladder_inclination_deg)
    cos_lean = math.cos(lean_rad)
    sin_lean = math.sin(lean_rad)

    target_y_offsets = torch.tensor([-foot_spacing, foot_spacing], device=foot_pos.device, dtype=foot_pos.dtype)
    target_x = torch.full_like(target_y_offsets, ladder_base_x + rung_height * sin_lean)
    target_y = ladder_center_y + target_y_offsets
    target_z = torch.full_like(target_y_offsets, rung_height * cos_lean)
    targets = torch.stack((target_x, target_y, target_z), dim=1)

    if foot_pos.shape[1] == 1:
        foot_pos = foot_pos.repeat(1, 2, 1)
    elif foot_pos.shape[1] > 2:
        foot_pos = foot_pos[:, :2, :]

    direct_error = torch.square((foot_pos[:, :, 0] - targets[:, 0]) / xz_std)
    direct_error += torch.square((foot_pos[:, :, 1] - targets[:, 1]) / y_std)
    direct_error += torch.square((foot_pos[:, :, 2] - targets[:, 2]) / xz_std)

    swapped_targets = targets.flip(0)
    swapped_error = torch.square((foot_pos[:, :, 0] - swapped_targets[:, 0]) / xz_std)
    swapped_error += torch.square((foot_pos[:, :, 1] - swapped_targets[:, 1]) / y_std)
    swapped_error += torch.square((foot_pos[:, :, 2] - swapped_targets[:, 2]) / xz_std)

    error = torch.minimum(torch.mean(direct_error, dim=1), torch.mean(swapped_error, dim=1))
    return torch.exp(-0.5 * error)


def approach_target_exp(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_x: float = 0.55,
    target_y: float = 0.0,
    x_std: float = 0.35,
    y_std: float = 0.25,
) -> torch.Tensor:
    """Reward reaching the near-side ladder approach target."""
    asset: Articulation = env.scene[asset_cfg.name]
    root_pos = wp.to_torch(asset.data.root_pos_w) - env.scene.env_origins
    x_error = (root_pos[:, 0] - target_x) / x_std
    y_error = (root_pos[:, 1] - target_y) / y_std
    return torch.exp(-(x_error.square() + y_error.square()))


def face_ladder_exp(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_x: float = 0.9,
    target_y: float = 0.0,
    std: float = 0.5,
) -> torch.Tensor:
    """Reward yawing the robot base toward the ladder target."""
    asset: Articulation = env.scene[asset_cfg.name]
    root_pos = wp.to_torch(asset.data.root_pos_w) - env.scene.env_origins
    target_heading = torch.atan2(
        torch.full_like(root_pos[:, 1], target_y) - root_pos[:, 1],
        torch.full_like(root_pos[:, 0], target_x) - root_pos[:, 0],
    )
    heading_error = wrap_to_pi(target_heading - wp.to_torch(asset.data.heading_w))
    return torch.exp(-heading_error.square() / std**2)


def rung_pair_targets(
    foot_pos: torch.Tensor,
    ladder_base_x: float,
    ladder_center_y: float,
    ladder_inclination_deg: float,
    rung_index: int,
    rung_spacing: float,
    foot_spacing: float,
) -> torch.Tensor:
    """Return left/right target points for one rung in env-local coordinates."""
    rung_height = rung_index * rung_spacing
    lean_rad = math.radians(90.0 - ladder_inclination_deg)
    cos_lean = math.cos(lean_rad)
    sin_lean = math.sin(lean_rad)

    target_y_offsets = torch.tensor([-foot_spacing, foot_spacing], device=foot_pos.device, dtype=foot_pos.dtype)
    target_x = torch.full_like(target_y_offsets, ladder_base_x + rung_height * sin_lean)
    target_y = ladder_center_y + target_y_offsets
    target_z = torch.full_like(target_y_offsets, rung_height * cos_lean)
    return torch.stack((target_x, target_y, target_z), dim=1)


def front_feet_rung_exp(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    ladder_base_x: float = 0.9,
    ladder_center_y: float = 0.0,
    ladder_inclination_deg: float = 70.0,
    rung_index: int = 1,
    rung_spacing: float = 0.3,
    foot_spacing: float = 0.18,
    xz_std: float = 0.35,
    y_std: float = 0.35,
) -> torch.Tensor:
    """Dense reward for placing the selected front feet on one rung."""
    asset: Articulation = env.scene[asset_cfg.name]
    foot_pos = wp.to_torch(asset.data.body_pos_w)[:, asset_cfg.body_ids, :] - env.scene.env_origins[:, None, :]
    targets = rung_pair_targets(
        foot_pos, ladder_base_x, ladder_center_y, ladder_inclination_deg, rung_index, rung_spacing, foot_spacing
    )

    if foot_pos.shape[1] == 1:
        foot_pos = foot_pos.repeat(1, 2, 1)
    elif foot_pos.shape[1] > 2:
        foot_pos = foot_pos[:, :2, :]

    direct_error = torch.square((foot_pos[:, :, 0] - targets[:, 0]) / xz_std)
    direct_error += torch.square((foot_pos[:, :, 1] - targets[:, 1]) / y_std)
    direct_error += torch.square((foot_pos[:, :, 2] - targets[:, 2]) / xz_std)

    swapped_targets = targets.flip(0)
    swapped_error = torch.square((foot_pos[:, :, 0] - swapped_targets[:, 0]) / xz_std)
    swapped_error += torch.square((foot_pos[:, :, 1] - swapped_targets[:, 1]) / y_std)
    swapped_error += torch.square((foot_pos[:, :, 2] - swapped_targets[:, 2]) / xz_std)

    error = torch.minimum(torch.mean(direct_error, dim=1), torch.mean(swapped_error, dim=1))
    return torch.exp(-0.5 * error)


def front_feet_any_rung_exp(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    ladder_base_x: float = 0.9,
    ladder_center_y: float = 0.0,
    ladder_inclination_deg: float = 70.0,
    min_rung_index: int = 1,
    max_rung_index: int = 11,
    rung_spacing: float = 0.3,
    foot_spacing: float = 0.18,
    xz_std: float = 0.32,
    y_std: float = 0.35,
) -> torch.Tensor:
    """Reward front feet for reaching any rung, with height progress selecting higher rungs."""
    rewards = []
    for rung_index in range(min_rung_index, max_rung_index + 1):
        rewards.append(
            front_feet_rung_exp(
                env,
                asset_cfg,
                ladder_base_x=ladder_base_x,
                ladder_center_y=ladder_center_y,
                ladder_inclination_deg=ladder_inclination_deg,
                rung_index=rung_index,
                rung_spacing=rung_spacing,
                foot_spacing=foot_spacing,
                xz_std=xz_std,
                y_std=y_std,
            )
        )
    return torch.max(torch.stack(rewards, dim=1), dim=1).values


def rung_height_progress(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ladder_base_x: float = 0.9,
    ladder_center_y: float = 0.0,
    ladder_inclination_deg: float = 70.0,
    rung_spacing: float = 0.3,
    last_rung_index: int = 11,
    approach_offset_x: float = -0.35,
    x_gate_width: float = 0.45,
    y_gate_width: float = 0.35,
) -> torch.Tensor:
    """Reward upward progress while the base stays near the ladder corridor."""
    asset: Articulation = env.scene[asset_cfg.name]
    root_pos = wp.to_torch(asset.data.root_pos_w) - env.scene.env_origins
    lean_rad = math.radians(90.0 - ladder_inclination_deg)
    sin_lean = math.sin(lean_rad)
    cos_lean = math.cos(lean_rad)
    final_height = last_rung_index * rung_spacing * cos_lean

    ladder_x_at_height = ladder_base_x + root_pos[:, 2] * math.tan(lean_rad)
    target_x = ladder_x_at_height + approach_offset_x
    x_gate = torch.exp(-torch.square((root_pos[:, 0] - target_x) / x_gate_width))
    y_gate = torch.exp(-torch.square((root_pos[:, 1] - ladder_center_y) / y_gate_width))
    height_progress = torch.clamp(root_pos[:, 2] / final_height, min=0.0, max=1.0)
    return height_progress * x_gate * y_gate


def reached_ladder_height_reward(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_height: float = 2.9,
    min_x: float = 1.4,
    max_y_abs: float = 0.45,
) -> torch.Tensor:
    """Sparse success bonus for reaching the final rung zone."""
    asset: Articulation = env.scene[asset_cfg.name]
    root_pos = wp.to_torch(asset.data.root_pos_w) - env.scene.env_origins
    reached = (root_pos[:, 2] >= target_height) & (root_pos[:, 0] >= min_x) & (torch.abs(root_pos[:, 1]) <= max_y_abs)
    return reached.float()


def base_height_progress(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    minimum_height: float = 0.25,
    maximum_height: float = 2.5,
) -> torch.Tensor:
    """Reward the robot base for moving upward.

    This is the first coarse ladder-climbing reward. It does not know about
    rungs yet; it simply rewards vertical progress above the starting height.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    root_pos = wp.to_torch(asset.data.root_pos_w) - env.scene.env_origins
    height = root_pos[:, 2] - minimum_height
    return torch.clamp(height, min=0.0, max=maximum_height)


def approach_ladder_progress(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    start_x: float = -0.55,
    target_x: float = 0.35,
) -> torch.Tensor:
    """Reward moving from the reset area into the ladder approach zone."""
    asset: Articulation = env.scene[asset_cfg.name]
    root_pos = wp.to_torch(asset.data.root_pos_w) - env.scene.env_origins
    return torch.clamp((root_pos[:, 0] - start_x) / (target_x - start_x), min=0.0, max=1.0)


def gated_base_height_progress(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    minimum_height: float = 0.25,
    maximum_height: float = 2.5,
    gate_start_x: float = 0.15,
    gate_width: float = 0.25,
) -> torch.Tensor:
    """Reward vertical progress only after the robot has approached the ladder."""
    asset: Articulation = env.scene[asset_cfg.name]
    root_pos = wp.to_torch(asset.data.root_pos_w) - env.scene.env_origins
    height = torch.clamp(root_pos[:, 2] - minimum_height, min=0.0, max=maximum_height)
    approach_gate = torch.clamp((root_pos[:, 0] - gate_start_x) / gate_width, min=0.0, max=1.0)
    return height * approach_gate


def ladder_corridor_exp(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ladder_base_x: float = 0.9,
    ladder_center_y: float = 0.0,
    ladder_inclination_deg: float = 70.0,
    approach_offset_x: float = -0.45,
    x_std: float = 0.45,
    y_std: float = 0.35,
) -> torch.Tensor:
    """Reward staying in a useful corridor in front of the ladder.

    The ladder asset is spawned with its bottom at ``ladder_base_x`` and leaned
    by ``90 - ladder_inclination_deg`` around Y. For a given base height, this
    computes the ladder's approximate X coordinate and rewards the robot for
    staying slightly in front of it.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    root_pos = wp.to_torch(asset.data.root_pos_w) - env.scene.env_origins

    ladder_lean = math.cos(math.radians(ladder_inclination_deg))
    ladder_x_at_height = ladder_base_x + root_pos[:, 2] * ladder_lean
    target_x = ladder_x_at_height + approach_offset_x

    x_error = (root_pos[:, 0] - target_x) / x_std
    y_error = (root_pos[:, 1] - ladder_center_y) / y_std
    return torch.exp(-(x_error.square() + y_error.square()))


def upright_exp(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    std: float = 0.5,
) -> torch.Tensor:
    """Reward keeping the base upright."""
    asset: Articulation = env.scene[asset_cfg.name]
    tilt = wp.to_torch(asset.data.projected_gravity_b)[:, :2]
    return torch.exp(-torch.sum(tilt.square(), dim=1) / std**2)
