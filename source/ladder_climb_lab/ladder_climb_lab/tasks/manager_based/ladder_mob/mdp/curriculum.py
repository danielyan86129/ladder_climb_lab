# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Curriculum terms for ladder teacher tasks."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
import warp as wp

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.sensors import ContactSensor
    from isaaclab.terrains import TerrainImporter


def ladder_terrain_levels(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    advance_x: float = 1.85,
    advance_z: float = 0.62,
    regress_x: float = 0.65,
    regress_z: float = 0.46,
) -> torch.Tensor:
    """Update generated-ladder terrain levels using task progress.

    This replaces the stock velocity-command terrain curriculum for the paper
    teacher stage, where there is no velocity command. Environments that get the
    robot meaningfully onto/up the ladder move to harder terrain rows; episodes
    that end near the base move down.
    """

    terrain: TerrainImporter = env.scene.terrain
    if getattr(terrain, "terrain_origins", None) is None:
        return torch.tensor(0.0, device=env.device)

    asset: Articulation = env.scene[asset_cfg.name]
    root_pos_rel = wp.to_torch(asset.data.root_pos_w)[env_ids] - env.scene.env_origins[env_ids]

    move_up = (root_pos_rel[:, 0] > advance_x) & (root_pos_rel[:, 2] > advance_z)
    move_down = (root_pos_rel[:, 0] < regress_x) & (root_pos_rel[:, 2] < regress_z)
    move_down &= ~move_up

    terrain.update_env_origins(env_ids, move_up, move_down)
    return torch.mean(terrain.terrain_levels.float())


def contact_diagnostics(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    base_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces", body_names="base"),
    body_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces", body_names=["base", ".*_thigh", ".*_calf"]),
    low_base_height: float = 0.30,
    contact_threshold_time: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Log contact diagnostics without using them as termination criteria."""

    asset: Articulation = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[base_sensor_cfg.name]
    contact_time = wp.to_torch(contact_sensor.data.current_contact_time)
    root_pos_w = wp.to_torch(asset.data.root_pos_w)

    base_contact = (contact_time[env_ids][:, base_sensor_cfg.body_ids] > contact_threshold_time).any(dim=1).float()
    body_contact = (contact_time[env_ids][:, body_sensor_cfg.body_ids] > contact_threshold_time).any(dim=1).float()
    low_base = (root_pos_w[env_ids, 2] < low_base_height).float()

    return {
        "base_contact_rate": torch.mean(base_contact),
        "body_contact_rate": torch.mean(body_contact),
        "low_base_rate": torch.mean(low_base),
    }
