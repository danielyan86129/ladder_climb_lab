# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import warp as wp

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import wrap_to_pi

from .geometry import points_to_ladder_frame, resolve_ladder_geometry

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.sensors import ContactSensor


def base_pos_ladder_frame(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ladder_base_x: float = 0.9,
    ladder_center_y: float = 0.0,
    ladder_inclination_deg: float = 70.0,
) -> torch.Tensor:
    """Robot base position in ladder coordinates."""
    asset: Articulation = env.scene[asset_cfg.name]
    root_pos_env = wp.to_torch(asset.data.root_pos_w) - env.scene.env_origins
    geometry = resolve_ladder_geometry(env, ladder_base_x, ladder_center_y, ladder_inclination_deg)
    return points_to_ladder_frame(
        root_pos_env,
        geometry["ladder_base_x"],
        geometry["ladder_center_y"],
        geometry["ladder_inclination_deg"],
    )


def foot_pos_ladder_frame(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    ladder_base_x: float = 0.9,
    ladder_center_y: float = 0.0,
    ladder_inclination_deg: float = 70.0,
) -> torch.Tensor:
    """Selected foot positions in ladder coordinates, flattened."""
    asset: Articulation = env.scene[asset_cfg.name]
    foot_pos_env = wp.to_torch(asset.data.body_pos_w)[:, asset_cfg.body_ids, :] - env.scene.env_origins[:, None, :]
    geometry = resolve_ladder_geometry(env, ladder_base_x, ladder_center_y, ladder_inclination_deg)
    foot_pos_ladder = points_to_ladder_frame(
        foot_pos_env,
        geometry["ladder_base_x"],
        geometry["ladder_center_y"],
        geometry["ladder_inclination_deg"],
    )
    return foot_pos_ladder.reshape(env.num_envs, -1)


def ladder_heading_error_sin_cos(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ladder_base_x: float = 0.9,
    ladder_center_y: float = 0.0,
) -> torch.Tensor:
    """Sin/cos of yaw error from robot heading to the ladder."""
    asset: Articulation = env.scene[asset_cfg.name]
    root_pos = wp.to_torch(asset.data.root_pos_w) - env.scene.env_origins
    target_heading = torch.atan2(
        torch.full_like(root_pos[:, 1], ladder_center_y) - root_pos[:, 1],
        torch.full_like(root_pos[:, 0], ladder_base_x) - root_pos[:, 0],
    )
    heading_error = wrap_to_pi(target_heading - wp.to_torch(asset.data.heading_w))
    return torch.stack((torch.sin(heading_error), torch.cos(heading_error)), dim=1)


def nearest_rung_phase_sin_cos(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ladder_base_x: float = 0.9,
    ladder_center_y: float = 0.0,
    ladder_inclination_deg: float = 70.0,
    rung_spacing: float = 0.3,
) -> torch.Tensor:
    """Sin/cos phase of base height between neighboring rungs."""
    geometry = resolve_ladder_geometry(env, ladder_base_x, ladder_center_y, ladder_inclination_deg, rung_spacing)
    root_ladder = base_pos_ladder_frame(env, asset_cfg, ladder_base_x, ladder_center_y, ladder_inclination_deg)
    phase = torch.remainder(root_ladder[:, 2] / geometry["rung_spacing"], 1.0) * 2.0 * math.pi
    return torch.stack((torch.sin(phase), torch.cos(phase)), dim=1)


def foot_contact_states(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Binary contact state for selected feet."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact_time = wp.to_torch(contact_sensor.data.current_contact_time)[:, sensor_cfg.body_ids]
    return (contact_time > 0.0).float()


def base_lin_acc(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names="base")
) -> torch.Tensor:
    """Base linear acceleration in the robot base frame."""
    asset: Articulation = env.scene[asset_cfg.name]
    lin_acc_w = wp.to_torch(asset.data.body_lin_acc_w)[:, asset_cfg.body_ids[0], :]
    root_quat_w = wp.to_torch(asset.data.root_quat_w)
    return math_utils.quat_apply_inverse(root_quat_w, lin_acc_w)


def body_contact_states(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Binary contact state for selected bodies."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact_time = wp.to_torch(contact_sensor.data.current_contact_time)[:, sensor_cfg.body_ids]
    return (contact_time > 0.0).float()


def feet_contact_forces(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Selected foot contact forces in world frame, flattened."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = wp.to_torch(contact_sensor.data.net_forces_w)[:, sensor_cfg.body_ids, :]
    return forces.reshape(env.num_envs, -1)


def foot_air_times(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Current air time for selected feet."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    return wp.to_torch(contact_sensor.data.current_air_time)[:, sensor_cfg.body_ids]


def feet_pos_base_frame(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Selected foot positions in the robot base frame, flattened."""
    asset: Articulation = env.scene[asset_cfg.name]
    root_pos_w = wp.to_torch(asset.data.root_pos_w)
    root_quat_w = wp.to_torch(asset.data.root_quat_w)
    foot_pos_w = wp.to_torch(asset.data.body_pos_w)[:, asset_cfg.body_ids, :]
    foot_delta_w = foot_pos_w - root_pos_w[:, None, :]
    flat_delta_w = foot_delta_w.reshape(-1, 3)
    flat_root_quat_w = root_quat_w.repeat_interleave(len(asset_cfg.body_ids), dim=0)
    foot_pos_b = math_utils.quat_apply_inverse(flat_root_quat_w, flat_delta_w).reshape(env.num_envs, -1, 3)
    return foot_pos_b.reshape(env.num_envs, -1)


def ladder_state_vector(
    env: ManagerBasedRLEnv,
    ladder_present: float = 1.0,
    ladder_inclination_deg: float = 70.0,
    ladder_width: float = 0.6,
    rung_radius: float = 0.025,
    rung_spacing: float = 0.3,
    num_rungs: int = 12,
) -> torch.Tensor:
    """Noiseless teacher ladder state ``[present, theta, width, radius, spacing, num_rungs]``."""
    geometry = resolve_ladder_geometry(
        env,
        ladder_inclination_deg=ladder_inclination_deg,
        rung_spacing=rung_spacing,
        last_rung_index=num_rungs - 1,
        ladder_width=ladder_width,
        rung_radius=rung_radius,
    )
    return torch.stack(
        (
            torch.full((env.num_envs,), ladder_present, device=env.device),
            torch.deg2rad(geometry["ladder_inclination_deg"]),
            geometry["ladder_width"],
            geometry["rung_radius"],
            geometry["rung_spacing"],
            geometry["last_rung_index"] + 1.0,
        ),
        dim=1,
    )


def ladder_pose_base_frame(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ladder_base_x: float = 0.9,
    ladder_center_y: float = 0.0,
    ladder_yaw: float = 0.0,
) -> torch.Tensor:
    """Bottom-rung position and yaw in the robot base frame: ``[x, y, z, yaw]``."""
    asset: Articulation = env.scene[asset_cfg.name]
    root_pos_w = wp.to_torch(asset.data.root_pos_w)
    root_quat_w = wp.to_torch(asset.data.root_quat_w)
    geometry = resolve_ladder_geometry(env, ladder_base_x, ladder_center_y)
    ladder_pos_env = torch.stack(
        (geometry["ladder_base_x"], geometry["ladder_center_y"], torch.zeros(env.num_envs, device=env.device)), dim=1
    )
    ladder_pos_w = env.scene.env_origins + ladder_pos_env
    ladder_pos_b = math_utils.quat_apply_inverse(root_quat_w, ladder_pos_w - root_pos_w)
    yaw_b = wrap_to_pi(torch.full((env.num_envs,), ladder_yaw, device=env.device) - wp.to_torch(asset.data.heading_w))
    return torch.cat((ladder_pos_b, yaw_b.unsqueeze(1)), dim=1)


def top_goal_base_frame(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    goal_pos: tuple[float, float, float] = (2.45, 0.0, 3.15),
) -> torch.Tensor:
    """Top landing goal position in the robot base frame, plus distance."""
    asset: Articulation = env.scene[asset_cfg.name]
    root_pos_w = wp.to_torch(asset.data.root_pos_w)
    root_quat_w = wp.to_torch(asset.data.root_quat_w)
    geometry = resolve_ladder_geometry(env, goal_pos=goal_pos)
    goal_pos_env = geometry["goal_pos"]
    goal_pos_w = env.scene.env_origins + goal_pos_env
    goal_pos_b = math_utils.quat_apply_inverse(root_quat_w, goal_pos_w - root_pos_w)
    goal_dist = torch.linalg.norm(goal_pos_b, dim=1, keepdim=True)
    return torch.cat((goal_pos_b, goal_dist), dim=1)


def procedural_ladder_height_scan(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    scan_size: tuple[float, float] = (2.0, 1.0),
    scan_center_x: float = 0.0,
    scan_center_y: float = 0.0,
    resolution: float = 0.1,
    offset: float = 0.5,
    ladder_base_x: float = 0.9,
    ladder_center_y: float = 0.0,
    ladder_inclination_deg: float = 50.0,
    support_s_min: float = 0.0,
    support_length: float = 3.3,
    support_width: float = 0.52,
    support_surface_ladder_x: float = -0.03,
) -> torch.Tensor:
    """Robot-yaw-aligned height scan that includes the curriculum support/ladder plane.

    The built-in ray caster in this task currently hits only ``/World/ground``.
    This term preserves the same 2 m x 1 m, 10 cm grid shape while adding the
    simple sloped support surface used by the easy top-goal curriculum.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    root_pos_env = wp.to_torch(asset.data.root_pos_w) - env.scene.env_origins
    heading = wp.to_torch(asset.data.heading_w)

    num_x = int(round(scan_size[0] / resolution)) + 1
    num_y = int(round(scan_size[1] / resolution)) + 1
    x_offsets = torch.linspace(-0.5 * scan_size[0], 0.5 * scan_size[0], num_x, device=env.device) + scan_center_x
    y_offsets = torch.linspace(-0.5 * scan_size[1], 0.5 * scan_size[1], num_y, device=env.device) + scan_center_y
    grid_x, grid_y = torch.meshgrid(x_offsets, y_offsets, indexing="ij")
    local_x = grid_x.reshape(1, -1)
    local_y = grid_y.reshape(1, -1)

    cos_yaw = torch.cos(heading).unsqueeze(1)
    sin_yaw = torch.sin(heading).unsqueeze(1)
    sample_x = root_pos_env[:, 0:1] + cos_yaw * local_x - sin_yaw * local_y
    sample_y = root_pos_env[:, 1:2] + sin_yaw * local_x + cos_yaw * local_y

    geometry = resolve_ladder_geometry(
        env,
        ladder_base_x,
        ladder_center_y,
        ladder_inclination_deg,
        ladder_width=support_width,
    )
    lean_rad = torch.deg2rad(90.0 - geometry["ladder_inclination_deg"]).unsqueeze(1)
    sin_lean = torch.sin(lean_rad).clamp_min(1.0e-4)
    cos_lean = torch.cos(lean_rad)
    dx = sample_x - geometry["ladder_base_x"].unsqueeze(1)

    # Vertical ray intersection with a sloped surface parallel to the ladder plane.
    surface_z = (cos_lean * dx - support_surface_ladder_x) / sin_lean
    ladder_z = sin_lean * dx + cos_lean * surface_z
    on_support = (
        (surface_z > 0.0)
        & (ladder_z >= support_s_min)
        & (ladder_z <= support_s_min + support_length)
        & (torch.abs(sample_y - geometry["ladder_center_y"].unsqueeze(1)) <= 0.5 * geometry["ladder_width"].unsqueeze(1))
    )
    hit_z = torch.where(on_support, surface_z, torch.zeros_like(surface_z))
    return root_pos_env[:, 2:3] - hit_z - offset


def generated_ladder_height_scan(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    scan_size: tuple[float, float] = (2.0, 1.0),
    scan_center_x: float = 0.0,
    scan_center_y: float = 0.0,
    resolution: float = 0.1,
    offset: float = 0.5,
    ladder_base_x: float = 0.9,
    ladder_center_y: float = 0.0,
    ladder_inclination_deg: float = 50.0,
    support_s_min: float = -0.15,
    support_length: float = 3.3,
    support_width: float = 0.9,
    support_surface_ladder_x: float = -0.03,
    rail_thickness: float = 0.06,
    platform_length: float = 1.0,
    platform_width_margin: float = 0.28,
    platform_height: float = 0.22,
    platform_goal_margin: float = 0.38,
) -> torch.Tensor:
    """Robot-yaw-aligned height scan for generated ladder terrain.

    Unlike :func:`procedural_ladder_height_scan`, this term does not fill the
    ladder with an imaginary support plane. Samples hit only the rails, rungs,
    top platform, or the ground through the rung gaps.
    """
    hit_z = generated_ladder_height_scan_hit_z(
        env,
        asset_cfg=asset_cfg,
        scan_size=scan_size,
        scan_center_x=scan_center_x,
        scan_center_y=scan_center_y,
        resolution=resolution,
        ladder_base_x=ladder_base_x,
        ladder_center_y=ladder_center_y,
        ladder_inclination_deg=ladder_inclination_deg,
        support_s_min=support_s_min,
        support_length=support_length,
        support_width=support_width,
        support_surface_ladder_x=support_surface_ladder_x,
        rail_thickness=rail_thickness,
        platform_length=platform_length,
        platform_width_margin=platform_width_margin,
        platform_height=platform_height,
        platform_goal_margin=platform_goal_margin,
    )
    asset: Articulation = env.scene[asset_cfg.name]
    root_pos_env = wp.to_torch(asset.data.root_pos_w) - env.scene.env_origins
    return root_pos_env[:, 2:3] - hit_z - offset


def generated_ladder_lidar_depth_semantic_scan(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    scan_size: tuple[float, float] = (2.0, 1.0),
    scan_center_x: float = 0.0,
    scan_center_y: float = 0.0,
    resolution: float = 0.05,
    sensor_offset_b: tuple[float, float, float] = (0.25, 0.0, 0.12),
    max_depth: float = 5.0,
    ladder_base_x: float = 0.9,
    ladder_center_y: float = 0.0,
    ladder_inclination_deg: float = 50.0,
    support_s_min: float = -0.15,
    support_length: float = 3.3,
    support_width: float = 0.9,
    support_surface_ladder_x: float = -0.03,
    rail_thickness: float = 0.06,
    platform_length: float = 1.0,
    platform_width_margin: float = 0.28,
    platform_height: float = 0.22,
    platform_goal_margin: float = 0.38,
) -> torch.Tensor:
    """Flattened two-channel generated-ladder scan: depth then semantic mask.

    Conceptually this is a ``[H, W, 2]`` scan centered on a body-mounted
    sensor. The first flattened channel is distance from the sensor origin to
    the first analytic terrain hit. The second channel is semantic class:
    ``0`` undefined/out of range, ``1`` floor, ``2`` ladder/platform.
    """
    del support_surface_ladder_x
    sample_x, sample_y = _height_scan_sample_xy(
        env,
        asset_cfg,
        scan_size,
        scan_center_x,
        scan_center_y,
        resolution,
    )
    hit_z, semantic = _generated_ladder_hit_z_and_semantic_from_xy(
        env,
        sample_x,
        sample_y,
        ladder_base_x=ladder_base_x,
        ladder_center_y=ladder_center_y,
        ladder_inclination_deg=ladder_inclination_deg,
        support_s_min=support_s_min,
        support_length=support_length,
        support_width=support_width,
        rail_thickness=rail_thickness,
        platform_length=platform_length,
        platform_width_margin=platform_width_margin,
        platform_height=platform_height,
        platform_goal_margin=platform_goal_margin,
    )

    asset: Articulation = env.scene[asset_cfg.name]
    root_pos_w = wp.to_torch(asset.data.root_pos_w)
    root_quat_w = wp.to_torch(asset.data.root_quat_w)
    sensor_offset = torch.tensor(sensor_offset_b, device=env.device, dtype=root_pos_w.dtype).repeat(env.num_envs, 1)
    sensor_pos_w = root_pos_w + math_utils.quat_apply(root_quat_w, sensor_offset)
    sample_z_w = hit_z + env.scene.env_origins[:, 2:3]
    sample_x_w = sample_x + env.scene.env_origins[:, 0:1]
    sample_y_w = sample_y + env.scene.env_origins[:, 1:2]
    hit_points_w = torch.stack((sample_x_w, sample_y_w, sample_z_w), dim=-1)
    depth = torch.linalg.norm(hit_points_w - sensor_pos_w[:, None, :], dim=-1)
    valid = depth <= max_depth
    depth = torch.where(valid, depth.clamp(max=max_depth), torch.full_like(depth, max_depth))
    semantic = torch.where(valid, semantic, torch.zeros_like(semantic))
    return torch.cat((depth, semantic), dim=1)


def generated_ladder_height_scan_points_w(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    scan_size: tuple[float, float] = (2.0, 1.0),
    scan_center_x: float = 0.0,
    scan_center_y: float = 0.0,
    resolution: float = 0.1,
    ladder_base_x: float = 0.9,
    ladder_center_y: float = 0.0,
    ladder_inclination_deg: float = 50.0,
    support_s_min: float = -0.15,
    support_length: float = 3.3,
    support_width: float = 0.9,
    support_surface_ladder_x: float = -0.03,
    rail_thickness: float = 0.06,
    platform_length: float = 1.0,
    platform_width_margin: float = 0.28,
    platform_height: float = 0.22,
    platform_goal_margin: float = 0.38,
) -> torch.Tensor:
    """First-env generated-ladder height-scan hit points in world frame."""
    sample_x, sample_y = _height_scan_sample_xy(
        env,
        asset_cfg,
        scan_size,
        scan_center_x,
        scan_center_y,
        resolution,
    )
    hit_z = generated_ladder_height_scan_hit_z(
        env,
        asset_cfg=asset_cfg,
        scan_size=scan_size,
        scan_center_x=scan_center_x,
        scan_center_y=scan_center_y,
        resolution=resolution,
        ladder_base_x=ladder_base_x,
        ladder_center_y=ladder_center_y,
        ladder_inclination_deg=ladder_inclination_deg,
        support_s_min=support_s_min,
        support_length=support_length,
        support_width=support_width,
        support_surface_ladder_x=support_surface_ladder_x,
        rail_thickness=rail_thickness,
        platform_length=platform_length,
        platform_width_margin=platform_width_margin,
        platform_height=platform_height,
        platform_goal_margin=platform_goal_margin,
    )
    points_env = torch.stack((sample_x[0], sample_y[0], hit_z[0]), dim=1)
    return points_env + env.scene.env_origins[0:1]


def generated_ladder_lidar_scan_points_w(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    scan_size: tuple[float, float] = (2.0, 1.0),
    scan_center_x: float = 0.0,
    scan_center_y: float = 0.0,
    resolution: float = 0.05,
    sensor_offset_b: tuple[float, float, float] = (0.25, 0.0, 0.12),
    max_depth: float = 5.0,
    ladder_base_x: float = 0.9,
    ladder_center_y: float = 0.0,
    ladder_inclination_deg: float = 50.0,
    support_s_min: float = -0.15,
    support_length: float = 3.3,
    support_width: float = 0.9,
    support_surface_ladder_x: float = -0.03,
    rail_thickness: float = 0.06,
    platform_length: float = 1.0,
    platform_width_margin: float = 0.28,
    platform_height: float = 0.22,
    platform_goal_margin: float = 0.38,
) -> torch.Tensor:
    """First-env generated-ladder LiDAR-style scan hit points in world frame."""
    del sensor_offset_b, support_surface_ladder_x
    sample_x, sample_y = _height_scan_sample_xy(
        env,
        asset_cfg,
        scan_size,
        scan_center_x,
        scan_center_y,
        resolution,
    )
    hit_z, _ = _generated_ladder_hit_z_and_semantic_from_xy(
        env,
        sample_x,
        sample_y,
        ladder_base_x=ladder_base_x,
        ladder_center_y=ladder_center_y,
        ladder_inclination_deg=ladder_inclination_deg,
        support_s_min=support_s_min,
        support_length=support_length,
        support_width=support_width,
        rail_thickness=rail_thickness,
        platform_length=platform_length,
        platform_width_margin=platform_width_margin,
        platform_height=platform_height,
        platform_goal_margin=platform_goal_margin,
    )
    points_env = torch.stack((sample_x[0], sample_y[0], hit_z[0]), dim=1)
    return points_env + env.scene.env_origins[0:1]


def generated_ladder_height_scan_hit_z(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    scan_size: tuple[float, float],
    scan_center_x: float,
    scan_center_y: float,
    resolution: float,
    ladder_base_x: float,
    ladder_center_y: float,
    ladder_inclination_deg: float,
    support_s_min: float,
    support_length: float,
    support_width: float,
    support_surface_ladder_x: float,
    rail_thickness: float,
    platform_length: float,
    platform_width_margin: float,
    platform_height: float,
    platform_goal_margin: float,
) -> torch.Tensor:
    """Approximate vertical ray hits on the generated ladder primitives."""
    del support_surface_ladder_x
    sample_x, sample_y = _height_scan_sample_xy(
        env,
        asset_cfg,
        scan_size,
        scan_center_x,
        scan_center_y,
        resolution,
    )
    hit_z, _ = _generated_ladder_hit_z_and_semantic_from_xy(
        env,
        sample_x,
        sample_y,
        ladder_base_x=ladder_base_x,
        ladder_center_y=ladder_center_y,
        ladder_inclination_deg=ladder_inclination_deg,
        support_s_min=support_s_min,
        support_length=support_length,
        support_width=support_width,
        rail_thickness=rail_thickness,
        platform_length=platform_length,
        platform_width_margin=platform_width_margin,
        platform_height=platform_height,
        platform_goal_margin=platform_goal_margin,
    )
    return hit_z


def _generated_ladder_hit_z_and_semantic_from_xy(
    env: ManagerBasedRLEnv,
    sample_x: torch.Tensor,
    sample_y: torch.Tensor,
    *,
    ladder_base_x: float,
    ladder_center_y: float,
    ladder_inclination_deg: float,
    support_s_min: float,
    support_length: float,
    support_width: float,
    rail_thickness: float,
    platform_length: float,
    platform_width_margin: float,
    platform_height: float,
    platform_goal_margin: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Analytic vertical hits and semantic class for generated ladder terrain."""
    geometry = resolve_ladder_geometry(
        env,
        ladder_base_x,
        ladder_center_y,
        ladder_inclination_deg,
        ladder_width=support_width,
    )
    lean_rad = torch.deg2rad(90.0 - geometry["ladder_inclination_deg"]).unsqueeze(1)
    sin_lean = torch.sin(lean_rad).clamp_min(1.0e-4)
    cos_lean = torch.cos(lean_rad)
    base_x = geometry["ladder_base_x"].unsqueeze(1)
    center_y = geometry["ladder_center_y"].unsqueeze(1)
    width = geometry["ladder_width"].unsqueeze(1)
    rung_spacing = geometry["rung_spacing"].unsqueeze(1)
    rung_radius = geometry["rung_radius"].unsqueeze(1)
    last_rung = geometry["last_rung_index"].unsqueeze(1)

    # Coordinates of the vertical ray intersection with the ladder center plane.
    dx = sample_x - base_x
    ladder_s = dx / sin_lean
    y_ladder = sample_y - center_y

    ladder_length = rung_spacing * last_rung
    rail_half_width = 0.5 * float(rail_thickness)
    rail_s_min = support_s_min
    rail_s_max = torch.maximum(
        torch.full_like(ladder_length, support_length + support_s_min),
        ladder_length + rung_spacing,
    )
    on_rail_s = (ladder_s >= rail_s_min) & (ladder_s <= rail_s_max)
    on_left_rail = torch.abs(y_ladder + 0.5 * width) <= rail_half_width
    on_right_rail = torch.abs(y_ladder - 0.5 * width) <= rail_half_width
    on_rail = on_rail_s & (on_left_rail | on_right_rail)
    rail_z = torch.clamp(ladder_s, min=0.0) * cos_lean + rail_half_width

    rung_index = torch.round(ladder_s / rung_spacing).clamp(min=0.0)
    rung_s = rung_index * rung_spacing
    on_rung = (
        (rung_index <= last_rung)
        & (torch.abs(ladder_s - rung_s) <= rung_radius)
        & (torch.abs(y_ladder) <= 0.5 * width + rail_half_width)
    )
    rung_z = rung_s * cos_lean + rung_radius

    platform_center_x = base_x + sin_lean * (ladder_length + platform_goal_margin) + 0.5 * platform_length
    platform_half_width = 0.5 * (width + platform_width_margin)
    on_platform = (
        (torch.abs(sample_x - platform_center_x) <= 0.5 * platform_length)
        & (torch.abs(y_ladder) <= platform_half_width)
    )
    platform_z = ladder_length * cos_lean + platform_height

    hit_z = torch.zeros_like(sample_x)
    hit_z = torch.where(on_rail, torch.maximum(hit_z, rail_z), hit_z)
    hit_z = torch.where(on_rung, torch.maximum(hit_z, rung_z), hit_z)
    hit_z = torch.where(on_platform, torch.maximum(hit_z, platform_z), hit_z)
    ladder_hit = on_rail | on_rung | on_platform
    semantic = torch.where(ladder_hit, torch.full_like(hit_z, 2.0), torch.ones_like(hit_z))
    return hit_z, semantic


def _height_scan_sample_xy(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    scan_size: tuple[float, float],
    scan_center_x: float,
    scan_center_y: float,
    resolution: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return env-local yaw-aligned height-scan sample XY points."""
    asset: Articulation = env.scene[asset_cfg.name]
    root_pos_env = wp.to_torch(asset.data.root_pos_w) - env.scene.env_origins
    heading = wp.to_torch(asset.data.heading_w)
    num_x = int(round(scan_size[0] / resolution)) + 1
    num_y = int(round(scan_size[1] / resolution)) + 1
    x_offsets = torch.linspace(-0.5 * scan_size[0], 0.5 * scan_size[0], num_x, device=env.device) + scan_center_x
    y_offsets = torch.linspace(-0.5 * scan_size[1], 0.5 * scan_size[1], num_y, device=env.device) + scan_center_y
    grid_x, grid_y = torch.meshgrid(x_offsets, y_offsets, indexing="ij")
    local_x = grid_x.reshape(1, -1)
    local_y = grid_y.reshape(1, -1)
    cos_yaw = torch.cos(heading).unsqueeze(1)
    sin_yaw = torch.sin(heading).unsqueeze(1)
    sample_x = root_pos_env[:, 0:1] + cos_yaw * local_x - sin_yaw * local_y
    sample_y = root_pos_env[:, 1:2] + sin_yaw * local_x + cos_yaw * local_y
    return sample_x, sample_y


def constant_foot_friction(
    env: ManagerBasedRLEnv,
    num_feet: int = 4,
    static_friction: float = 1.0,
    dynamic_friction: float = 1.0,
) -> torch.Tensor:
    """Teacher friction placeholder until per-foot randomized material telemetry is wired."""
    values = torch.tensor([static_friction, dynamic_friction], device=env.device).repeat(num_feet)
    return values.repeat(env.num_envs, 1)


def zero_external_wrenches(env: ManagerBasedRLEnv, num_bodies: int = 5) -> torch.Tensor:
    """Teacher disturbance placeholder: base plus feet force/torque vectors."""
    return torch.zeros(env.num_envs, num_bodies * 6, device=env.device)


def zero_added_base_mass(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Teacher domain-randomization placeholder for base mass delta."""
    return torch.zeros(env.num_envs, 1, device=env.device)
