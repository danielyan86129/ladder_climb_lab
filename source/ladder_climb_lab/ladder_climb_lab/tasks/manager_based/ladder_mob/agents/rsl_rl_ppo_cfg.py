# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class LadderMoBGo2PPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """PPO runner for the command-conditioned ladder policy."""

    num_steps_per_env = 24
    max_iterations = 1200
    save_interval = 50
    experiment_name = "ladder_mob_go2"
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
class LadderMoBApproachGo2PPORunnerCfg(LadderMoBGo2PPORunnerCfg):
    max_iterations = 500
    experiment_name = "ladder_mob_go2_stage1_approach"


@configclass
class LadderMoBMountGo2PPORunnerCfg(LadderMoBGo2PPORunnerCfg):
    max_iterations = 800
    experiment_name = "ladder_mob_go2_stage2_mount"


@configclass
class LadderMoBPartialClimbGo2PPORunnerCfg(LadderMoBGo2PPORunnerCfg):
    max_iterations = 1000
    experiment_name = "ladder_mob_go2_stage3_partial_climb"
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.004,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.5e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.004,
        max_grad_norm=0.5,
    )


@configclass
class LadderMoBFullClimbGo2PPORunnerCfg(LadderMoBGo2PPORunnerCfg):
    max_iterations = 1500
    experiment_name = "ladder_mob_go2_stage4_full_climb"
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.003,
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
class LadderMoBTeacherGo2PPORunnerCfg(LadderMoBGo2PPORunnerCfg):
    """Teacher PPO: actor sees policy+teacher groups, critic also sees privileged state."""

    num_steps_per_env = 48
    max_iterations = 1500
    save_interval = 50
    experiment_name = "ladder_mob_go2_teacher"
    obs_groups = {
        "actor": ["policy", "teacher", "privileged"],
        "critic": ["policy", "teacher", "privileged"],
    }
    actor = RslRlMLPModelCfg(
        class_name="ladder_climb_lab.tasks.manager_based.ladder_mob.models:LadderTeacherEncoderModel",
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        stochastic=True,
        init_noise_std=1.0,
        noise_std_type="scalar",
    )
    critic = RslRlMLPModelCfg(
        class_name="ladder_climb_lab.tasks.manager_based.ladder_mob.models:LadderTeacherEncoderModel",
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        stochastic=False,
    )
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
        entropy_coef=0.006,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=2.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.006,
        max_grad_norm=0.5,
    )


@configclass
class LadderMoBTeacherMountGo2PPORunnerCfg(LadderMoBTeacherGo2PPORunnerCfg):
    max_iterations = 1000
    experiment_name = "ladder_mob_go2_teacher_stage2_mount"


@configclass
class LadderMoBTeacherFullClimbGo2PPORunnerCfg(LadderMoBTeacherGo2PPORunnerCfg):
    max_iterations = 2500
    experiment_name = "ladder_mob_go2_teacher_full_climb"


@configclass
class LadderMoBTeacherTopGoalGo2PPORunnerCfg(LadderMoBTeacherGo2PPORunnerCfg):
    max_iterations = 2500
    experiment_name = "ladder_mob_go2_teacher_top_goal"


@configclass
class LadderMoBTeacherTopGoalEasyGo2PPORunnerCfg(LadderMoBTeacherGo2PPORunnerCfg):
    max_iterations = 1500
    experiment_name = "ladder_mob_go2_teacher_top_goal_easy"


@configclass
class LadderMoBTeacherTopGoalRampGo2PPORunnerCfg(LadderMoBTeacherGo2PPORunnerCfg):
    max_iterations = 900
    experiment_name = "ladder_mob_go2_teacher_top_goal_ramp"


@configclass
class LadderMoBPaperTeacherRampGo2PPORunnerCfg(LadderMoBTeacherGo2PPORunnerCfg):
    """Paper-style teacher PPO without the old phase/gait command observation."""

    max_iterations = 15000
    experiment_name = "ladder_mob_go2_paper_teacher_ramp"


@configclass
class LadderMoBPaperTeacherEasyGo2PPORunnerCfg(LadderMoBTeacherGo2PPORunnerCfg):
    """Paper-style teacher PPO for the real-ladder easy curriculum stage."""

    max_iterations = 8000
    experiment_name = "ladder_mob_go2_paper_teacher_easy"


@configclass
class LadderMoBPaperTeacherGeneratedLadderGo2PPORunnerCfg(LadderMoBTeacherGo2PPORunnerCfg):
    """Paper-style teacher PPO for generated physical ladder terrain."""

    max_iterations = 10000
    experiment_name = "ladder_mob_go2_paper_teacher_generated_ladder"


@configclass
class LadderMoBPaperTeacherGeneratedLadderLidarGo2PPORunnerCfg(LadderMoBPaperTeacherGeneratedLadderGo2PPORunnerCfg):
    """Robust Ladder Climbing teacher PPO with 5 cm depth + semantic scan."""

    max_iterations = 15000
    experiment_name = "ladder_mob_go2_paper_teacher_generated_ladder_lidar"
    actor = RslRlMLPModelCfg(
        class_name="ladder_climb_lab.tasks.manager_based.ladder_mob.models:LadderTeacherLidarEncoderModel",
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        stochastic=True,
        init_noise_std=1.0,
        noise_std_type="scalar",
    )
    critic = RslRlMLPModelCfg(
        class_name="ladder_climb_lab.tasks.manager_based.ladder_mob.models:LadderTeacherLidarEncoderModel",
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        stochastic=False,
    )
