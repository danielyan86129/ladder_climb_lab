# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to play a checkpoint if an RL agent from RSL-RL."""

import argparse
import contextlib
import importlib.metadata as metadata
import math
import os
import sys
import time

import gymnasium as gym
import torch
import warp as wp
from packaging import version
from rsl_rl.runners import DistillationRunner, OnPolicyRunner

from isaaclab.envs import DirectMARLEnvCfg, DirectRLEnvCfg, ManagerBasedRLEnvCfg
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict
from isaaclab.utils.string import list_intersection, string_to_callable

from isaaclab_rl.rsl_rl import (
    RslRlBaseRunnerCfg,
    RslRlVecEnvWrapper,
    export_policy_as_jit,
    export_policy_as_onnx,
    handle_deprecated_rsl_rl_cfg,
)
from isaaclab_rl.utils.pretrained_checkpoint import get_published_pretrained_checkpoint

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import add_launcher_args, get_checkpoint_path, launch_simulation
from isaaclab_tasks.utils.hydra import hydra_task_config

# local imports
import cli_args  # isort: skip

import ladder_climb_lab.tasks  # noqa: F401
with contextlib.suppress(ImportError):
    import isaaclab_tasks_experimental  # noqa: F401

# -- argparse ----------------------------------------------------------------
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_dir", type=str, default=None, help="Directory to save play videos.")
parser.add_argument("--video_name", type=str, default="rl-video", help="Prefix for recorded play video files.")
parser.add_argument(
    "--debug_height_scan",
    action="store_true",
    default=False,
    help="Visualize the first environment's height-scan input as cyan dots during play.",
)
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
parser.add_argument("--external_callback", default=None, help="Fully qualified path to an externally defined callback.")
cli_args.add_rsl_rl_args(parser)
add_launcher_args(parser)
args_cli, remaining_args = parser.parse_known_args()

if args_cli.video:
    args_cli.enable_cameras = True


# Call an external callback if requested. This gives opportunity to external code to register the environments
# The function is expected to return a list of arguments that were not consumed by the callback.
remaining_args_env_registration = None
if args_cli.external_callback:
    external_callback_function = string_to_callable(args_cli.external_callback, separator=".")
    remaining_args_env_registration = external_callback_function()

# clear out sys.argv for Hydra
# The remaining arguments are the arguments that were not consumed by both this scripts
# argparser and (optionally) the external callback function.
remaining_args = list_intersection(remaining_args, remaining_args_env_registration)
sys.argv = [sys.argv[0]] + remaining_args

# Check for installed RSL-RL version
installed_version = metadata.version("rsl-rl-lib")


def _procedural_height_scan_points_w(env) -> torch.Tensor | None:
    """Compute the first env's procedural ladder height-scan hit points in world frame."""
    try:
        term_cfg = env.cfg.observations.teacher.height_scan
        func_name = getattr(term_cfg.func, "__name__", str(term_cfg.func))
        if "generated_ladder_lidar_depth_semantic_scan" in func_name:
            from ladder_climb_lab.tasks.manager_based.ladder_mob.mdp.observations import (
                generated_ladder_lidar_scan_points_w,
            )

            return generated_ladder_lidar_scan_points_w(env, **dict(term_cfg.params))
        if "generated_ladder_height_scan" in func_name:
            from ladder_climb_lab.tasks.manager_based.ladder_mob.mdp.observations import (
                generated_ladder_height_scan_points_w,
            )

            return generated_ladder_height_scan_points_w(env, **dict(term_cfg.params))
        if "procedural_ladder_height_scan" not in func_name:
            return None
        params = dict(term_cfg.params)
        asset = env.scene[params.pop("asset_cfg", None).name] if params.get("asset_cfg") is not None else env.scene["robot"]
    except Exception:
        return None

    scan_size = params.get("scan_size", (2.0, 1.0))
    scan_center_x = params.get("scan_center_x", 0.0)
    scan_center_y = params.get("scan_center_y", 0.0)
    resolution = params.get("resolution", 0.1)
    ladder_base_x = params.get("ladder_base_x", 0.9)
    ladder_center_y = params.get("ladder_center_y", 0.0)
    ladder_inclination_deg = params.get("ladder_inclination_deg", 50.0)
    support_s_min = params.get("support_s_min", 0.0)
    support_length = params.get("support_length", 3.3)
    support_width = params.get("support_width", 0.52)
    support_surface_ladder_x = params.get("support_surface_ladder_x", -0.03)

    root_pos_w = wp.to_torch(asset.data.root_pos_w)
    heading = wp.to_torch(asset.data.heading_w)
    root_pos_env = root_pos_w - env.scene.env_origins

    num_x = int(round(scan_size[0] / resolution)) + 1
    num_y = int(round(scan_size[1] / resolution)) + 1
    x_offsets = torch.linspace(-0.5 * scan_size[0], 0.5 * scan_size[0], num_x, device=env.device) + scan_center_x
    y_offsets = torch.linspace(-0.5 * scan_size[1], 0.5 * scan_size[1], num_y, device=env.device) + scan_center_y
    grid_x, grid_y = torch.meshgrid(x_offsets, y_offsets, indexing="ij")
    local_x = grid_x.reshape(1, -1)
    local_y = grid_y.reshape(1, -1)

    cos_yaw = torch.cos(heading[0:1]).unsqueeze(1)
    sin_yaw = torch.sin(heading[0:1]).unsqueeze(1)
    sample_x = root_pos_env[0:1, 0:1] + cos_yaw * local_x - sin_yaw * local_y
    sample_y = root_pos_env[0:1, 1:2] + sin_yaw * local_x + cos_yaw * local_y

    lean_rad = math.radians(90.0 - ladder_inclination_deg)
    sin_lean = max(math.sin(lean_rad), 1.0e-4)
    cos_lean = math.cos(lean_rad)
    dx = sample_x - ladder_base_x
    surface_z = (cos_lean * dx - support_surface_ladder_x) / sin_lean
    ladder_z = sin_lean * dx + cos_lean * surface_z
    on_support = (
        (surface_z > 0.0)
        & (ladder_z >= support_s_min)
        & (ladder_z <= support_s_min + support_length)
        & (torch.abs(sample_y - ladder_center_y) <= 0.5 * support_width)
    )
    hit_z = torch.where(on_support, surface_z, torch.zeros_like(surface_z))
    hit_z = hit_z + torch.where(on_support, torch.full_like(hit_z, 0.04), torch.zeros_like(hit_z))
    points_env = torch.stack((sample_x.squeeze(0), sample_y.squeeze(0), hit_z.squeeze(0)), dim=1)
    return points_env + env.scene.env_origins[0:1]


def _height_scan_points_w(env) -> torch.Tensor | None:
    """Return first-env height scan points matching the active height-scan observation."""
    procedural_points = _procedural_height_scan_points_w(env)
    if procedural_points is not None:
        return procedural_points
    try:
        sensor = env.scene.sensors["height_scanner"]
        if sensor.data.ray_hits_w is not None:
            points = wp.to_torch(sensor.data.ray_hits_w)[0]
            finite = torch.isfinite(points).all(dim=1)
            if torch.any(finite):
                return points[finite]
    except Exception:
        pass
    return _procedural_height_scan_points_w(env)


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    """Play with RSL-RL agent."""
    with launch_simulation(env_cfg, args_cli):
        # grab task name for checkpoint path
        task_name = args_cli.task.split(":")[-1]
        train_task_name = task_name.replace("-Play", "")

        # override configurations with non-hydra CLI arguments
        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs

        # handle deprecated configurations
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)

        # set the environment seed
        # note: certain randomizations occur in the environment initialization so we set the seed here
        env_cfg.seed = agent_cfg.seed
        env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

        # specify directory for logging experiments
        log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
        log_root_path = os.path.abspath(log_root_path)
        print(f"[INFO] Loading experiment from directory: {log_root_path}")
        if args_cli.use_pretrained_checkpoint:
            resume_path = get_published_pretrained_checkpoint("rsl_rl", train_task_name)
            if not resume_path:
                print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
                return
        elif args_cli.checkpoint:
            resume_path = retrieve_file_path(args_cli.checkpoint)
        else:
            resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

        log_dir = os.path.dirname(resume_path)

        # set the log directory for the environment
        env_cfg.log_dir = log_dir

        # create isaac environment
        env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

        # convert to single-agent instance if required by the RL algorithm
        if isinstance(env.unwrapped.cfg, DirectMARLEnvCfg):
            from isaaclab.envs import multi_agent_to_single_agent

            env = multi_agent_to_single_agent(env)

        # wrap for video recording
        if args_cli.video:
            video_kwargs = {
                "video_folder": args_cli.video_dir if args_cli.video_dir is not None else os.path.join(log_dir, "videos", "play"),
                "step_trigger": lambda step: step == 0,
                "video_length": args_cli.video_length,
                "name_prefix": args_cli.video_name,
                "disable_logger": True,
            }
            print("[INFO] Recording videos during training.")
            print_dict(video_kwargs, nesting=4)
            env = gym.wrappers.RecordVideo(env, **video_kwargs)

        height_scan_markers = None
        if args_cli.debug_height_scan:
            from isaaclab import sim as sim_utils
            from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

            marker_cfg = VisualizationMarkersCfg(
                prim_path="/Visuals/HeightScanInput",
                markers={
                    "scan_dot": sim_utils.SphereCfg(
                        radius=0.018,
                        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.8, 1.0)),
                    )
                },
            )
            height_scan_markers = VisualizationMarkers(marker_cfg)
            height_scan_markers.set_visibility(True)
            print("[INFO]: Visualizing first env height-scan input as cyan dots.")

        # wrap around environment for rsl-rl
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        reset_requested = False
        carb = None

        def _on_keyboard_event(event):
            nonlocal reset_requested
            if event.type == carb.input.KeyboardEventType.KEY_PRESS and event.input == carb.input.KeyboardInput.R:
                reset_requested = True
                print("[INFO]: Manual reset requested from keyboard.")
            return True

        keyboard_sub = None
        keyboard_obj = None
        with contextlib.suppress(ImportError, AttributeError):
            import carb as carb_module
            import omni.appwindow

            carb = carb_module
            app_window = omni.appwindow.get_default_app_window()
            if app_window is not None:
                keyboard_obj = app_window.get_keyboard()
                keyboard_sub = carb.input.acquire_input_interface().subscribe_to_keyboard_events(
                    keyboard_obj, _on_keyboard_event
                )
                print("[INFO]: Press R in the Kit viewport to reset the play environment.")

        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        # load previously trained model
        if agent_cfg.class_name == "OnPolicyRunner":
            runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        elif agent_cfg.class_name == "DistillationRunner":
            runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        else:
            raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
        runner.load(resume_path)

        # obtain the trained policy for inference
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        # export the trained policy to JIT and ONNX formats
        export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")

        if version.parse(installed_version) >= version.parse("4.0.0"):
            # use the new export functions for rsl-rl >= 4.0.0
            runner.export_policy_to_jit(path=export_model_dir, filename="policy.pt")
            runner.export_policy_to_onnx(path=export_model_dir, filename="policy.onnx")
            policy_nn = None  # Not needed for rsl-rl >= 4.0.0
        else:
            # extract the neural network for rsl-rl < 4.0.0
            if version.parse(installed_version) >= version.parse("2.3.0"):
                policy_nn = runner.alg.policy
            else:
                policy_nn = runner.alg.actor_critic

            # extract the normalizer
            if hasattr(policy_nn, "actor_obs_normalizer"):
                normalizer = policy_nn.actor_obs_normalizer
            elif hasattr(policy_nn, "student_obs_normalizer"):
                normalizer = policy_nn.student_obs_normalizer
            else:
                normalizer = None

            # export to JIT and ONNX
            export_policy_as_jit(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.pt")
            export_policy_as_onnx(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.onnx")

        dt = env.unwrapped.step_dt

        # reset environment
        obs = env.get_observations()
        timestep = 0
        # simulate environment
        try:
            while True:
                start_time = time.time()
                # run everything in inference mode
                with torch.inference_mode():
                    if reset_requested:
                        obs, _ = env.reset()
                        dones = torch.ones(env.num_envs, device=env.unwrapped.device, dtype=torch.bool)
                        if version.parse(installed_version) >= version.parse("4.0.0"):
                            policy.reset(dones)
                        else:
                            policy_nn.reset(dones)
                        reset_requested = False
                    # agent stepping
                    actions = policy(obs)
                    # env stepping
                    obs, _, dones, _ = env.step(actions)
                    if height_scan_markers is not None:
                        points = _height_scan_points_w(env.unwrapped)
                        if points is not None:
                            height_scan_markers.visualize(translations=points.detach().cpu().numpy())
                    # reset recurrent states for episodes that have terminated
                    if version.parse(installed_version) >= version.parse("4.0.0"):
                        policy.reset(dones)
                    else:
                        policy_nn.reset(dones)
                if args_cli.video:
                    timestep += 1
                    if timestep == args_cli.video_length:
                        break

                sleep_time = dt - (time.time() - start_time)
                if args_cli.real_time and sleep_time > 0:
                    time.sleep(sleep_time)

        except KeyboardInterrupt:
            pass
        finally:
            if keyboard_sub is not None and keyboard_obj is not None:
                with contextlib.suppress(Exception):
                    carb.input.acquire_input_interface().unsubscribe_to_keyboard_events(keyboard_obj, keyboard_sub)
            # close the simulator
            env.close()


if __name__ == "__main__":
    main()
