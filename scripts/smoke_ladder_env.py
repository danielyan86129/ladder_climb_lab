# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Short runtime smoke test for the ladder task."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401
import isaaclab.utils.math as math_utils
from isaaclab_tasks.utils import add_launcher_args, launch_simulation, resolve_task_config

parser = argparse.ArgumentParser(description="Run a short ladder environment smoke test.")
parser.add_argument("--task", type=str, default="Isaac-Ladder-Climb-Unitree-Go2-Play-v0")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--num_steps", type=int, default=4)
parser.add_argument("--print_positions", action="store_true", default=False)
parser.add_argument("--positions_output", type=Path, default=Path("outputs") / "ladder_positions.txt")
parser.add_argument("--disable_fabric", action="store_true", default=False)
add_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args

import ladder_climb_lab.tasks  # noqa: E402, F401


def main() -> None:
    env_cfg, _ = resolve_task_config(args_cli.task, "")

    with launch_simulation(env_cfg, args_cli):
        env_cfg.scene.num_envs = args_cli.num_envs
        env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
        if args_cli.disable_fabric:
            env_cfg.sim.use_fabric = False

        env = gym.make(args_cli.task, cfg=env_cfg)
        env.reset()
        actions = torch.zeros(env.action_space.shape, device=env.unwrapped.device)

        if args_cli.print_positions:
            from pxr import UsdGeom
            import omni.usd
            import warp as wp

            robot = env.unwrapped.scene["robot"]
            env_origins = env.unwrapped.scene.env_origins
            root_pos = wp.to_torch(robot.data.root_pos_w) - env_origins
            root_quat = wp.to_torch(robot.data.root_quat_w)
            forward_b = torch.tensor([[1.0, 0.0, 0.0]], device=env.unwrapped.device).repeat(root_quat.shape[0], 1)
            forward_w = math_utils.quat_apply_yaw(root_quat, forward_b)
            command_b = env.unwrapped.command_manager.get_command("base_velocity")
            command_vec_b = torch.cat((command_b[:, :2], torch.zeros_like(command_b[:, :1])), dim=1)
            command_vec_w = math_utils.quat_apply_yaw(root_quat, command_vec_b)
            body_names = list(robot.data.body_names)
            position_lines = [
                f"env0_origin={env_origins[0].detach().cpu().tolist()}",
                f"env0_robot_pos_rel={root_pos[0].detach().cpu().tolist()}",
                f"env0_robot_forward_w={forward_w[0].detach().cpu().tolist()}",
                f"env0_base_velocity_command_b={command_b[0].detach().cpu().tolist()}",
                f"env0_base_velocity_command_w={command_vec_w[0].detach().cpu().tolist()}",
            ]
            for foot_name in ("FL_foot", "FR_foot", "RL_foot", "RR_foot"):
                if foot_name in body_names:
                    body_id = body_names.index(foot_name)
                    foot_pos = wp.to_torch(robot.data.body_pos_w)[0, body_id] - env_origins[0]
                    position_lines.append(f"env0_{foot_name}_pos_rel={foot_pos.detach().cpu().tolist()}")
            stage = omni.usd.get_context().get_stage()
            ladder_prim = stage.GetPrimAtPath("/World/envs/env_0/Ladder")
            if ladder_prim.IsValid():
                ladder_world = UsdGeom.Xformable(ladder_prim).ComputeLocalToWorldTransform(0.0)
                position_lines.append(f"env0_ladder_world_translation={list(ladder_world.ExtractTranslation())}")
                local_x = ladder_world.TransformDir((1.0, 0.0, 0.0))
                local_y = ladder_world.TransformDir((0.0, 1.0, 0.0))
                local_z = ladder_world.TransformDir((0.0, 0.0, 1.0))
                position_lines.append(f"env0_ladder_local_x_world={list(local_x)}")
                position_lines.append(f"env0_ladder_local_y_world={list(local_y)}")
                position_lines.append(f"env0_ladder_local_z_world={list(local_z)}")
                inclination = torch.rad2deg(torch.atan2(torch.tensor(float(local_z[2])), torch.tensor(float(local_z[0]))))
                position_lines.append(f"env0_ladder_inclination_xz_deg={float(inclination):.3f}")
            else:
                position_lines.append("env0_ladder_world_translation=<missing prim>")
            args_cli.positions_output.parent.mkdir(parents=True, exist_ok=True)
            args_cli.positions_output.write_text("\n".join(position_lines) + "\n", encoding="utf-8")
            for line in position_lines:
                print(line, flush=True)

        for step_index in range(args_cli.num_steps):
            _, reward, terminated, truncated, _ = env.step(actions)
            print(
                f"step={step_index} "
                f"reward={reward.detach().cpu().tolist()} "
                f"terminated={terminated.detach().cpu().tolist()} "
                f"truncated={truncated.detach().cpu().tolist()}"
            )

        env.close()


if __name__ == "__main__":
    main()
