# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Walk-These-Ways-style command-conditioned ladder tasks."""

import gymnasium as gym

from . import agents


gym.register(
    id="Isaac-Ladder-MoB-Approach-Unitree-Go2-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ladder_mob_env_cfg:LadderMoBApproachGo2EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:LadderMoBApproachGo2PPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Ladder-MoB-Approach-Unitree-Go2-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ladder_mob_env_cfg:LadderMoBApproachGo2EnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:LadderMoBApproachGo2PPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Ladder-MoB-Mount-Unitree-Go2-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ladder_mob_env_cfg:LadderMoBMountGo2EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:LadderMoBMountGo2PPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Ladder-MoB-Mount-Unitree-Go2-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ladder_mob_env_cfg:LadderMoBMountGo2EnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:LadderMoBMountGo2PPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Ladder-MoB-Partial-Climb-Unitree-Go2-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ladder_mob_env_cfg:LadderMoBPartialClimbGo2EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:LadderMoBPartialClimbGo2PPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Ladder-MoB-Partial-Climb-Unitree-Go2-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ladder_mob_env_cfg:LadderMoBPartialClimbGo2EnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:LadderMoBPartialClimbGo2PPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Ladder-MoB-Full-Climb-Unitree-Go2-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ladder_mob_env_cfg:LadderMoBFullClimbGo2EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:LadderMoBFullClimbGo2PPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Ladder-MoB-Full-Climb-Unitree-Go2-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ladder_mob_env_cfg:LadderMoBFullClimbGo2EnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:LadderMoBFullClimbGo2PPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Ladder-MoB-Teacher-Mount-Unitree-Go2-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ladder_mob_env_cfg:LadderMoBTeacherMountGo2EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:LadderMoBTeacherMountGo2PPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Ladder-MoB-Teacher-Mount-Unitree-Go2-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ladder_mob_env_cfg:LadderMoBTeacherMountGo2EnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:LadderMoBTeacherMountGo2PPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Ladder-MoB-Teacher-Full-Climb-Unitree-Go2-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ladder_mob_env_cfg:LadderMoBTeacherFullClimbGo2EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:LadderMoBTeacherFullClimbGo2PPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Ladder-MoB-Teacher-Full-Climb-Unitree-Go2-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ladder_mob_env_cfg:LadderMoBTeacherFullClimbGo2EnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:LadderMoBTeacherFullClimbGo2PPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Ladder-MoB-Teacher-Top-Goal-Unitree-Go2-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ladder_mob_env_cfg:LadderMoBTeacherTopGoalGo2EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:LadderMoBTeacherTopGoalGo2PPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Ladder-MoB-Teacher-Top-Goal-Unitree-Go2-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ladder_mob_env_cfg:LadderMoBTeacherTopGoalGo2EnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:LadderMoBTeacherTopGoalGo2PPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Ladder-MoB-Teacher-Top-Goal-Easy-Unitree-Go2-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ladder_mob_env_cfg:LadderMoBTeacherTopGoalEasyGo2EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:LadderMoBTeacherTopGoalEasyGo2PPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Ladder-MoB-Teacher-Top-Goal-Easy-Unitree-Go2-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ladder_mob_env_cfg:LadderMoBTeacherTopGoalEasyGo2EnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:LadderMoBTeacherTopGoalEasyGo2PPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Ladder-MoB-Teacher-Top-Goal-Ramp-Unitree-Go2-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ladder_mob_env_cfg:LadderMoBTeacherTopGoalRampGo2EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:LadderMoBTeacherTopGoalRampGo2PPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Ladder-MoB-Teacher-Top-Goal-Ramp-Unitree-Go2-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ladder_mob_env_cfg:LadderMoBTeacherTopGoalRampGo2EnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:LadderMoBTeacherTopGoalRampGo2PPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Ladder-Paper-Teacher-Ramp-Unitree-Go2-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ladder_mob_env_cfg:LadderMoBPaperTeacherRampGo2EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:LadderMoBPaperTeacherRampGo2PPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Ladder-Paper-Teacher-Ramp-Unitree-Go2-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ladder_mob_env_cfg:LadderMoBPaperTeacherRampGo2EnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:LadderMoBPaperTeacherRampGo2PPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Ladder-Paper-Teacher-Easy-Unitree-Go2-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ladder_mob_env_cfg:LadderMoBPaperTeacherEasyGo2EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:LadderMoBPaperTeacherEasyGo2PPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Ladder-Paper-Teacher-Easy-Unitree-Go2-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ladder_mob_env_cfg:LadderMoBPaperTeacherEasyGo2EnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:LadderMoBPaperTeacherEasyGo2PPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Ladder-Paper-Teacher-Generated-Ladder-Unitree-Go2-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.ladder_mob_env_cfg:LadderMoBPaperTeacherGeneratedLadderGo2EnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:LadderMoBPaperTeacherGeneratedLadderGo2PPORunnerCfg"
        ),
    },
)

gym.register(
    id="Isaac-Ladder-Paper-Teacher-Generated-Ladder-Unitree-Go2-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.ladder_mob_env_cfg:LadderMoBPaperTeacherGeneratedLadderGo2EnvCfg_PLAY"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:LadderMoBPaperTeacherGeneratedLadderGo2PPORunnerCfg"
        ),
    },
)

gym.register(
    id="Isaac-Ladder-Paper-Teacher-Generated-Ladder-Lidar-Unitree-Go2-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.ladder_mob_env_cfg:LadderMoBPaperTeacherGeneratedLadderLidarGo2EnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:LadderMoBPaperTeacherGeneratedLadderLidarGo2PPORunnerCfg"
        ),
    },
)

gym.register(
    id="Isaac-Ladder-Paper-Teacher-Generated-Ladder-Lidar-Unitree-Go2-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.ladder_mob_env_cfg:LadderMoBPaperTeacherGeneratedLadderLidarGo2EnvCfg_PLAY"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:LadderMoBPaperTeacherGeneratedLadderLidarGo2PPORunnerCfg"
        ),
    },
)
