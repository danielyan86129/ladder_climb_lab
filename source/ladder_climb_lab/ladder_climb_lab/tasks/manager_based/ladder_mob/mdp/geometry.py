# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math

import torch


def _as_env_tensor(value: float | torch.Tensor, num_envs: int, device: str | torch.device) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.to(device=device)
    return torch.full((num_envs,), float(value), device=device)


def _broadcast_like_env(value: float | torch.Tensor, points_env: torch.Tensor) -> torch.Tensor:
    tensor = _as_env_tensor(value, points_env.shape[0], points_env.device)
    while tensor.ndim < points_env.ndim - 1:
        tensor = tensor.unsqueeze(-1)
    return tensor


def resolve_ladder_geometry(
    env,
    ladder_base_x: float = 0.9,
    ladder_center_y: float = 0.0,
    ladder_inclination_deg: float = 70.0,
    rung_spacing: float = 0.3,
    last_rung_index: int = 11,
    ladder_width: float = 0.6,
    rung_radius: float = 0.025,
    goal_pos: tuple[float, float, float] | None = None,
) -> dict[str, torch.Tensor]:
    """Return per-env ladder geometry tensors, falling back to scalar cfg defaults."""
    state = getattr(env, "ladder_mob_geometry", None)
    num_envs = env.num_envs
    device = env.device
    geometry = {
        "ladder_base_x": _as_env_tensor(ladder_base_x, num_envs, device),
        "ladder_center_y": _as_env_tensor(ladder_center_y, num_envs, device),
        "ladder_inclination_deg": _as_env_tensor(ladder_inclination_deg, num_envs, device),
        "rung_spacing": _as_env_tensor(rung_spacing, num_envs, device),
        "last_rung_index": _as_env_tensor(float(last_rung_index), num_envs, device),
        "ladder_width": _as_env_tensor(ladder_width, num_envs, device),
        "rung_radius": _as_env_tensor(rung_radius, num_envs, device),
    }
    if goal_pos is not None:
        geometry["goal_pos"] = torch.tensor(goal_pos, device=device, dtype=torch.float32).repeat(num_envs, 1)
    if state is not None:
        for key in geometry:
            if key in state:
                geometry[key] = state[key].to(device=device)
    return geometry


def points_to_ladder_frame(
    points_env: torch.Tensor,
    ladder_base_x: float | torch.Tensor,
    ladder_center_y: float | torch.Tensor,
    ladder_inclination_deg: float | torch.Tensor,
) -> torch.Tensor:
    """Transform env-local points into a ladder frame.

    Ladder-frame axes:
    - ``x``: normal to the ladder plane; negative is in front of the ladder.
    - ``y``: across the ladder width.
    - ``z``: along the ladder rails/rung index direction.
    """
    inclination = _broadcast_like_env(ladder_inclination_deg, points_env)
    lean_rad = torch.deg2rad(90.0 - inclination)
    cos_lean = torch.cos(lean_rad)
    sin_lean = torch.sin(lean_rad)
    base_x = _broadcast_like_env(ladder_base_x, points_env)
    center_y = _broadcast_like_env(ladder_center_y, points_env)

    dx = points_env[..., 0] - base_x
    dy = points_env[..., 1] - center_y
    dz = points_env[..., 2]
    ladder_x = cos_lean * dx - sin_lean * dz
    ladder_z = sin_lean * dx + cos_lean * dz
    return torch.stack((ladder_x, dy, ladder_z), dim=-1)


def ladder_top_height(
    ladder_inclination_deg: float | torch.Tensor, rung_spacing: float | torch.Tensor, last_rung_index: int | torch.Tensor
) -> float | torch.Tensor:
    """Return top rung height in the ladder frame."""
    return rung_spacing * last_rung_index
