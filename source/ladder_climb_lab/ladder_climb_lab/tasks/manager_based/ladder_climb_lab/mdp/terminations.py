# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import warp as wp

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv


def reached_ladder_height(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_height: float = 2.9,
    min_x: float = 1.4,
    max_y_abs: float = 0.45,
) -> torch.Tensor:
    """Terminate successfully once the robot reaches the last-rung zone."""
    asset: Articulation = env.scene[asset_cfg.name]
    root_pos = wp.to_torch(asset.data.root_pos_w) - env.scene.env_origins
    return (root_pos[:, 2] >= target_height) & (root_pos[:, 0] >= min_x) & (torch.abs(root_pos[:, 1]) <= max_y_abs)


def reached_approach_target(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_x: float = 0.55,
    target_y: float = 0.0,
    tolerance: float = 0.18,
) -> torch.Tensor:
    """Terminate once the robot reaches the near-side ladder approach target."""
    asset: Articulation = env.scene[asset_cfg.name]
    root_pos = wp.to_torch(asset.data.root_pos_w) - env.scene.env_origins
    distance = torch.linalg.norm(root_pos[:, :2] - torch.tensor((target_x, target_y), device=root_pos.device), dim=1)
    return distance <= tolerance


def front_feet_near_rung(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    ladder_base_x: float = 0.9,
    ladder_center_y: float = 0.0,
    ladder_inclination_deg: float = 70.0,
    rung_index: int = 1,
    rung_spacing: float = 0.3,
    foot_spacing: float = 0.18,
    tolerance: float = 0.22,
) -> torch.Tensor:
    """Terminate when the selected front feet are close to a rung target pair."""
    asset: Articulation = env.scene[asset_cfg.name]
    foot_pos = wp.to_torch(asset.data.body_pos_w)[:, asset_cfg.body_ids, :] - env.scene.env_origins[:, None, :]
    if foot_pos.shape[1] == 1:
        foot_pos = foot_pos.repeat(1, 2, 1)
    elif foot_pos.shape[1] > 2:
        foot_pos = foot_pos[:, :2, :]

    rung_height = rung_index * rung_spacing
    lean_rad = math.radians(90.0 - ladder_inclination_deg)
    target_y_offsets = torch.tensor([-foot_spacing, foot_spacing], device=foot_pos.device, dtype=foot_pos.dtype)
    target_x = torch.full_like(target_y_offsets, ladder_base_x + rung_height * math.sin(lean_rad))
    target_y = ladder_center_y + target_y_offsets
    target_z = torch.full_like(target_y_offsets, rung_height * math.cos(lean_rad))
    targets = torch.stack((target_x, target_y, target_z), dim=1)

    direct_dist = torch.linalg.norm(foot_pos[:, :, :] - targets[None, :, :], dim=2)
    swapped_dist = torch.linalg.norm(foot_pos[:, :, :] - targets.flip(0)[None, :, :], dim=2)
    best_pair_dist = torch.minimum(torch.mean(direct_dist, dim=1), torch.mean(swapped_dist, dim=1))
    return best_pair_dist <= tolerance
