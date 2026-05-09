# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Create a Ladder-MoB checkpoint initialized from another checkpoint.

When the source is a rough walking policy, its observation layout is:

    base_lin_vel(3), base_ang_vel(3), projected_gravity(3), command(3),
    joint_pos(12), joint_vel(12), actions(12), height_scan(187)

The original Ladder-MoB policy used:

    base_ang_vel(3), projected_gravity(3), ladder_command(10), joint_pos(12),
    joint_vel(12), actions(12), ladder extras(23)

The teacher Ladder-MoB policy appends a 20D command and teacher observations.

When the source is already a Ladder-MoB policy, this script copies all
same-shape actor/critic weights. In both cases, the template checkpoint supplies
the optimizer/checkpoint scaffolding so the output can be used as a fresh seed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def copy_common_obs_columns(src_weight: torch.Tensor, dst_weight: torch.Tensor) -> torch.Tensor:
    """Map common observation columns into the Ladder-MoB first layer."""
    mapped = torch.zeros_like(dst_weight)
    src_cols = src_weight.shape[1]
    dst_cols = dst_weight.shape[1]

    if src_cols >= 85 and dst_cols >= 85:
        # Expanded Ladder-MoB teacher policies share a stable prefix:
        # policy obs, height scan, IMU history, then optional extra teacher terms.
        common_cols = min(src_cols, dst_cols)
        mapped[:, :common_cols] = src_weight[:, :common_cols]
        return mapped

    if src_cols in (75, 85):
        # Ladder-MoB source. Preserve the common proprioceptive columns even if the
        # destination has the expanded 20D command and teacher-only observations.
        mapped[:, 0:6] = src_weight[:, 0:6]
        old_command_dim = 10 if src_cols == 75 else 20
        old_joint_start = 6 + old_command_dim
        new_command_dim = 20 if dst_cols >= 85 else 10
        new_joint_start = 6 + new_command_dim
        mapped[:, 6 : 6 + min(old_command_dim, new_command_dim)] = src_weight[
            :, 6 : 6 + min(old_command_dim, new_command_dim)
        ]
        mapped[:, new_joint_start : new_joint_start + 12] = src_weight[:, old_joint_start : old_joint_start + 12]
        mapped[:, new_joint_start + 12 : new_joint_start + 24] = src_weight[:, old_joint_start + 12 : old_joint_start + 24]
        mapped[:, new_joint_start + 24 : new_joint_start + 36] = src_weight[:, old_joint_start + 24 : old_joint_start + 36]
        old_extra_start = old_joint_start + 36
        new_extra_start = new_joint_start + 36
        extra_cols = min(src_cols - old_extra_start, max(dst_cols - new_extra_start, 0), 23)
        if extra_cols > 0:
            mapped[:, new_extra_start : new_extra_start + extra_cols] = src_weight[
                :, old_extra_start : old_extra_start + extra_cols
            ]
        return mapped

    # Old rough obs:
    # base_lin_vel 0:3, base_ang_vel 3:6, projected_gravity 6:9,
    # velocity_command 9:12, joint_pos 12:24, joint_vel 24:36,
    # actions 36:48, height_scan 48:235.
    # Expanded Ladder-MoB policy obs:
    # base_ang_vel 0:3, projected_gravity 3:6, ladder_command 6:26,
    # joint_pos 26:38, joint_vel 38:50, actions 50:62, ladder extras 62:85,
    # teacher height_scan 85:316.
    mapped[:, 0:3] = src_weight[:, 3:6]
    mapped[:, 3:6] = src_weight[:, 6:9]
    mapped[:, 6:9] = src_weight[:, 9:12]
    joint_start = 26 if dst_cols >= 85 else 16
    mapped[:, joint_start : joint_start + 12] = src_weight[:, 12:24]
    mapped[:, joint_start + 12 : joint_start + 24] = src_weight[:, 24:36]
    mapped[:, joint_start + 24 : joint_start + 36] = src_weight[:, 36:48]
    if dst_cols >= 316 and src_cols >= 235:
        scan_cols = min(187, dst_cols - 85)
        mapped[:, 85 : 85 + scan_cols] = src_weight[:, 48 : 48 + scan_cols]
    return mapped


def create_seed(
    walking_checkpoint: Path,
    ladder_template_checkpoint: Path,
    output_checkpoint: Path,
    reset_std: float | None = None,
) -> None:
    """Create the mapped Ladder-MoB seed checkpoint."""
    walking_ckpt = torch.load(walking_checkpoint, map_location="cpu")
    ladder_ckpt = torch.load(ladder_template_checkpoint, map_location="cpu")

    for group in ("actor_state_dict", "critic_state_dict"):
        src = walking_ckpt[group]
        dst = ladder_ckpt[group]
        same_obs_shape = tuple(src["mlp.0.weight"].shape) == tuple(dst["mlp.0.weight"].shape)

        for key, value in src.items():
            if key in dst and tuple(dst[key].shape) == tuple(value.shape) and (same_obs_shape or key != "mlp.0.weight"):
                dst[key] = value.clone()

        if not same_obs_shape:
            dst["mlp.0.weight"] = copy_common_obs_columns(src["mlp.0.weight"], dst["mlp.0.weight"])
            dst["mlp.0.bias"] = src["mlp.0.bias"].clone()

    if reset_std is not None and "distribution.std_param" in ladder_ckpt["actor_state_dict"]:
        ladder_ckpt["actor_state_dict"]["distribution.std_param"].fill_(reset_std)

    ladder_ckpt["iter"] = 0
    ladder_ckpt["infos"] = {
        "source": str(walking_checkpoint),
        "template": str(ladder_template_checkpoint),
        "note": "checkpoint mapped/copied to Ladder-MoB seed",
        "reset_std": reset_std,
    }
    output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ladder_ckpt, output_checkpoint)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--walking_checkpoint", type=Path, required=True)
    parser.add_argument("--ladder_template_checkpoint", type=Path, required=True)
    parser.add_argument("--output_checkpoint", type=Path, required=True)
    parser.add_argument("--reset_std", type=float, default=None)
    args = parser.parse_args()

    create_seed(args.walking_checkpoint, args.ladder_template_checkpoint, args.output_checkpoint, args.reset_std)
    print(args.output_checkpoint)


if __name__ == "__main__":
    main()
