# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class LadderClimbGo2PPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 16
    max_iterations = 1000
    save_interval = 50
    experiment_name = "ladder_climb_go2"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=2.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.005,
        max_grad_norm=0.5,
    )


@configclass
class LadderApproachGo2PPORunnerCfg(LadderClimbGo2PPORunnerCfg):
    num_steps_per_env = 24
    max_iterations = 500
    save_interval = 50
    experiment_name = "ladder_approach_go2"


@configclass
class LadderFirstRungGo2PPORunnerCfg(LadderClimbGo2PPORunnerCfg):
    num_steps_per_env = 24
    max_iterations = 800
    save_interval = 50
    experiment_name = "ladder_first_rung_go2"


@configclass
class LadderSecondRungGo2PPORunnerCfg(LadderClimbGo2PPORunnerCfg):
    num_steps_per_env = 24
    max_iterations = 800
    save_interval = 50
    experiment_name = "ladder_second_rung_go2"
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.002,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.003,
        max_grad_norm=0.5,
    )


@configclass
class Go2BetterWalkPPORunnerCfg(LadderClimbGo2PPORunnerCfg):
    max_iterations = 1500
    num_steps_per_env = 24
    experiment_name = "unitree_go2_better_walk"


@configclass
class Go2UnitreeMimicPlanePPORunnerCfg(LadderClimbGo2PPORunnerCfg):
    max_iterations = 800
    num_steps_per_env = 24
    experiment_name = "unitree_go2_unitree_mimic_plane"


@configclass
class Go2UnitreeMimicMildRoughPPORunnerCfg(LadderClimbGo2PPORunnerCfg):
    max_iterations = 800
    num_steps_per_env = 24
    experiment_name = "unitree_go2_unitree_mimic_mild_rough"
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=2.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.005,
        max_grad_norm=0.5,
    )


@configclass
class Go2UnitreeMimicRoughPPORunnerCfg(LadderClimbGo2PPORunnerCfg):
    max_iterations = 1000
    num_steps_per_env = 24
    experiment_name = "unitree_go2_unitree_mimic_rough"
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=2.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.005,
        max_grad_norm=0.5,
    )
