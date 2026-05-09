# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Generated ladder terrain meshes for ladder teacher curricula."""

from __future__ import annotations

import math

import numpy as np
import trimesh
from isaaclab.terrains.sub_terrain_cfg import SubTerrainBaseCfg
from isaaclab.utils import configclass


@configclass
class MeshLadderTerrainCfg(SubTerrainBaseCfg):
    """Mesh terrain containing a physical ladder and a top platform.

    Isaac Lab terrain functions build meshes in the local tile coordinates
    ``[0, size[0]] x [0, size[1]]``. The terrain generator later recenters the
    mesh so the returned origin is the robot spawn origin for that tile.
    """

    function: str = (
        "ladder_climb_lab.tasks.manager_based.ladder_mob.mdp.ladder_terrain:ladder_terrain"
    )

    inclination_range: tuple[float, float] = (30.0, 90.0)
    """Ladder inclination above the ground, in degrees."""

    ladder_base_x_range: tuple[float, float] = (0.72, 0.92)
    ladder_center_y_range: tuple[float, float] = (-0.10, 0.10)
    ladder_width_range: tuple[float, float] = (0.82, 1.12)
    rung_spacing_range: tuple[float, float] = (0.30, 0.36)
    rung_radius_range: tuple[float, float] = (0.030, 0.045)
    rail_thickness_range: tuple[float, float] = (0.045, 0.070)
    num_rungs_range: tuple[int, int] = (8, 11)

    platform_length: float = 1.0
    platform_width_margin: float = 0.28
    platform_height: float = 0.22
    platform_goal_margin: float = 0.38
    ground_thickness: float = 0.03


def _lerp_range(difficulty: float, value_range: tuple[float, float]) -> float:
    return float(value_range[0] + difficulty * (value_range[1] - value_range[0]))


def _lerp_int_range(difficulty: float, value_range: tuple[int, int]) -> int:
    value = int(round(value_range[0] + difficulty * (value_range[1] - value_range[0])))
    return max(value_range[0], min(value, value_range[1]))


def _translation(x: float, y: float, z: float) -> np.ndarray:
    transform = np.eye(4)
    transform[:3, 3] = (x, y, z)
    return transform


def _local_ladder_transform(
    cfg: MeshLadderTerrainCfg,
    inclination_deg: float,
    base_x: float,
    center_y: float,
    local_xyz: tuple[float, float, float],
) -> np.ndarray:
    """Transform from ladder-local coordinates to tile coordinates."""

    tile_center_x = cfg.size[0] * 0.5
    tile_center_y = cfg.size[1] * 0.5
    lean_rad = math.radians(90.0 - inclination_deg)
    rot = trimesh.transformations.rotation_matrix(lean_rad, (0.0, 1.0, 0.0))
    return _translation(tile_center_x + base_x, tile_center_y + center_y, 0.0) @ rot @ _translation(*local_xyz)


def _box(extents: tuple[float, float, float], transform: np.ndarray) -> trimesh.Trimesh:
    mesh = trimesh.creation.box(extents=extents)
    mesh.apply_transform(transform)
    return mesh


def ladder_terrain(difficulty: float, cfg: MeshLadderTerrainCfg) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """Generate one physical ladder terrain tile."""

    difficulty = max(0.0, min(float(difficulty), 1.0))
    inclination_deg = _lerp_range(difficulty, cfg.inclination_range)
    base_x = _lerp_range(difficulty, cfg.ladder_base_x_range)
    center_y = _lerp_range(difficulty, cfg.ladder_center_y_range)
    ladder_width = _lerp_range(difficulty, cfg.ladder_width_range)
    rung_spacing = _lerp_range(difficulty, cfg.rung_spacing_range)
    rung_radius = _lerp_range(difficulty, cfg.rung_radius_range)
    rail_thickness = _lerp_range(difficulty, cfg.rail_thickness_range)
    num_rungs = _lerp_int_range(difficulty, cfg.num_rungs_range)

    ladder_length = rung_spacing * float(max(num_rungs - 1, 1))
    rail_length = ladder_length + rung_spacing
    rail_center_s = 0.5 * ladder_length

    meshes: list[trimesh.Trimesh] = []
    meshes.append(
        _box(
            (cfg.size[0], cfg.size[1], cfg.ground_thickness),
            _translation(cfg.size[0] * 0.5, cfg.size[1] * 0.5, -0.5 * cfg.ground_thickness),
        )
    )

    for side in (-1.0, 1.0):
        meshes.append(
            _box(
                (rail_thickness, rail_thickness, rail_length),
                _local_ladder_transform(
                    cfg,
                    inclination_deg,
                    base_x,
                    center_y,
                    (0.0, side * 0.5 * ladder_width, rail_center_s),
                ),
            )
        )

    rung_extent = 2.0 * rung_radius
    for rung_index in range(num_rungs):
        rung_s = rung_spacing * float(rung_index)
        meshes.append(
            _box(
                (rung_extent, ladder_width + rail_thickness, rung_extent),
                _local_ladder_transform(cfg, inclination_deg, base_x, center_y, (0.0, 0.0, rung_s)),
            )
        )

    lean_rad = math.radians(90.0 - inclination_deg)
    top_x = base_x + math.sin(lean_rad) * (ladder_length + cfg.platform_goal_margin)
    top_z = math.cos(lean_rad) * ladder_length + 0.5 * cfg.platform_height
    platform_center_x = cfg.size[0] * 0.5 + top_x + 0.5 * cfg.platform_length
    platform_center_y = cfg.size[1] * 0.5 + center_y
    meshes.append(
        _box(
            (cfg.platform_length, ladder_width + cfg.platform_width_margin, cfg.platform_height),
            _translation(platform_center_x, platform_center_y, top_z),
        )
    )

    origin = np.array((cfg.size[0] * 0.5, cfg.size[1] * 0.5, 0.0), dtype=np.float32)
    return meshes, origin
