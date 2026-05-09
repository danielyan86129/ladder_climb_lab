# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

gym.register(
    id="Isaac-Ladder-Approach-Unitree-Go2-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ladder_climb_lab_env_cfg:LadderApproachGo2EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:LadderApproachGo2PPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Ladder-Approach-Unitree-Go2-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ladder_climb_lab_env_cfg:LadderApproachGo2EnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:LadderApproachGo2PPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Ladder-First-Rung-Unitree-Go2-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ladder_climb_lab_env_cfg:LadderFirstRungGo2EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:LadderFirstRungGo2PPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Ladder-First-Rung-Unitree-Go2-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ladder_climb_lab_env_cfg:LadderFirstRungGo2EnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:LadderFirstRungGo2PPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Ladder-Second-Rung-Unitree-Go2-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ladder_climb_lab_env_cfg:LadderSecondRungGo2EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:LadderSecondRungGo2PPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Ladder-Second-Rung-Unitree-Go2-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ladder_climb_lab_env_cfg:LadderSecondRungGo2EnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:LadderSecondRungGo2PPORunnerCfg",
    },
)


gym.register(
    id="Isaac-Ladder-Climb-Unitree-Go2-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ladder_climb_lab_env_cfg:LadderClimbGo2EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:LadderClimbGo2PPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Ladder-Climb-Unitree-Go2-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ladder_climb_lab_env_cfg:LadderClimbGo2EnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:LadderClimbGo2PPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Go2-Better-Walk-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go2_better_walk_env_cfg:Go2BetterWalkEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2BetterWalkPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Go2-Better-Walk-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go2_better_walk_env_cfg:Go2BetterWalkEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2BetterWalkPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Go2-Unitree-Mimic-Plane-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go2_unitree_mimic_env_cfg:Go2UnitreeMimicPlaneEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2UnitreeMimicPlanePPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Go2-Unitree-Mimic-Plane-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go2_unitree_mimic_env_cfg:Go2UnitreeMimicPlaneEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2UnitreeMimicPlanePPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Go2-Unitree-Mimic-Mild-Rough-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go2_unitree_mimic_env_cfg:Go2UnitreeMimicMildRoughEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2UnitreeMimicMildRoughPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Go2-Unitree-Mimic-Mild-Rough-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go2_unitree_mimic_env_cfg:Go2UnitreeMimicMildRoughEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2UnitreeMimicMildRoughPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Go2-Unitree-Mimic-Rough-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go2_unitree_mimic_env_cfg:Go2UnitreeMimicRoughEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2UnitreeMimicRoughPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Go2-Unitree-Mimic-Rough-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go2_unitree_mimic_env_cfg:Go2UnitreeMimicRoughEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2UnitreeMimicRoughPPORunnerCfg",
    },
)
