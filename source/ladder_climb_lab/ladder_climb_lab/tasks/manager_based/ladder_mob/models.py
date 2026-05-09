# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Teacher policy models for ladder climbing."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.modules import MLP, EmpiricalNormalization, HiddenState
from rsl_rl.modules.distribution import Distribution
from rsl_rl.utils import resolve_callable, unpad_trajectories


class LadderTeacherEncoderModel(nn.Module):
    """MLP model with lightweight modality encoders for the ladder teacher.

    The observation groups still come from Isaac Lab/RSL-RL, but this model
    avoids feeding the full teacher vector into a single flat MLP. It encodes
    height scan, IMU history, and privileged state separately before the final
    policy/value head.
    """

    is_recurrent: bool = False

    height_scan_dim: int = 231
    imu_history_dim: int = 60
    height_latent_dim: int = 64
    imu_latent_dim: int = 32
    privileged_latent_dim: int = 64

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
        activation: str = "elu",
        obs_normalization: bool = False,
        distribution_cfg: dict | None = None,
    ) -> None:
        super().__init__()

        self.obs_groups, self.group_dims, self.obs_dim = self._get_obs_dims(obs, obs_groups, obs_set)

        self.obs_normalization = obs_normalization
        if obs_normalization:
            self.obs_normalizer = EmpiricalNormalization(self.obs_dim)
        else:
            self.obs_normalizer = nn.Identity()

        teacher_dim = self.group_dims.get("teacher", 0)
        self.teacher_height_dim = min(self.height_scan_dim, teacher_dim)
        remaining_teacher = max(teacher_dim - self.teacher_height_dim, 0)
        self.teacher_imu_dim = min(self.imu_history_dim, remaining_teacher)
        self.teacher_extra_dim = max(teacher_dim - self.teacher_height_dim - self.teacher_imu_dim, 0)
        self.privileged_dim = self.group_dims.get("privileged", 0)
        self.direct_dim = sum(
            dim for name, dim in self.group_dims.items() if name not in ("teacher", "privileged")
        )

        self.height_encoder = self._make_encoder(self.teacher_height_dim, self.height_latent_dim, [128])
        self.imu_encoder = self._make_encoder(self.teacher_imu_dim, self.imu_latent_dim, [64])
        self.privileged_encoder = self._make_encoder(self.privileged_dim, self.privileged_latent_dim, [128, 64])

        latent_dim = self.direct_dim + self.teacher_extra_dim
        latent_dim += self.height_latent_dim if self.teacher_height_dim > 0 else 0
        latent_dim += self.imu_latent_dim if self.teacher_imu_dim > 0 else 0
        latent_dim += self.privileged_latent_dim if self.privileged_dim > 0 else 0

        if distribution_cfg is not None:
            distribution_cfg = copy.deepcopy(distribution_cfg)
            dist_class: type[Distribution] = resolve_callable(distribution_cfg.pop("class_name"))  # type: ignore
            self.distribution: Distribution | None = dist_class(output_dim, **distribution_cfg)
            mlp_output_dim = self.distribution.input_dim
        else:
            self.distribution = None
            mlp_output_dim = output_dim

        self.mlp = MLP(latent_dim, mlp_output_dim, hidden_dims, activation)
        if self.distribution is not None:
            self.distribution.init_mlp_weights(self.mlp)

    def _make_encoder(self, input_dim: int, output_dim: int, hidden_dims: list[int]) -> nn.Module:
        if input_dim <= 0:
            return nn.Identity()
        return MLP(input_dim, output_dim, hidden_dims, "elu")

    def forward(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: HiddenState = None,
        stochastic_output: bool = False,
    ) -> torch.Tensor:
        obs = unpad_trajectories(obs, masks) if masks is not None and not self.is_recurrent else obs
        latent = self.get_latent(obs, masks, hidden_state)
        mlp_output = self.mlp(latent)
        if self.distribution is not None:
            self._sanitize_distribution_parameters()
            if stochastic_output:
                self.distribution.update(mlp_output)
                return self.distribution.sample()
            return self.distribution.deterministic_output(mlp_output)
        return mlp_output

    def _sanitize_distribution_parameters(self) -> None:
        """Keep resumed Gaussian std parameters numerically valid."""

        with torch.no_grad():
            std_param = getattr(self.distribution, "std_param", None)
            if std_param is not None:
                std_param.nan_to_num_(nan=1.0, posinf=1.0, neginf=1.0)
                std_param.clamp_(min=1.0e-4, max=5.0)
            log_std_param = getattr(self.distribution, "log_std_param", None)
            if log_std_param is not None:
                log_std_param.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
                log_std_param.clamp_(min=-9.0, max=2.0)

    def get_latent(
        self, obs: TensorDict, masks: torch.Tensor | None = None, hidden_state: HiddenState = None
    ) -> torch.Tensor:
        flat_obs = torch.cat([obs[group] for group in self.obs_groups], dim=-1)
        flat_obs = self.obs_normalizer(flat_obs)

        pieces = {}
        cursor = 0
        for group, dim in self.group_dims.items():
            pieces[group] = flat_obs[..., cursor : cursor + dim]
            cursor += dim

        latents = []
        direct = [value for name, value in pieces.items() if name not in ("teacher", "privileged")]
        if direct:
            latents.append(torch.cat(direct, dim=-1))

        teacher = pieces.get("teacher")
        if teacher is not None:
            cursor = 0
            if self.teacher_height_dim > 0:
                height = teacher[..., cursor : cursor + self.teacher_height_dim]
                latents.append(self.height_encoder(height))
                cursor += self.teacher_height_dim
            if self.teacher_imu_dim > 0:
                imu = teacher[..., cursor : cursor + self.teacher_imu_dim]
                latents.append(self.imu_encoder(imu))
                cursor += self.teacher_imu_dim
            if self.teacher_extra_dim > 0:
                latents.append(teacher[..., cursor : cursor + self.teacher_extra_dim])

        privileged = pieces.get("privileged")
        if privileged is not None and self.privileged_dim > 0:
            latents.append(self.privileged_encoder(privileged))

        return torch.cat(latents, dim=-1)

    def reset(self, dones: torch.Tensor | None = None, hidden_state: HiddenState = None) -> None:
        pass

    def get_hidden_state(self) -> HiddenState:
        return None

    def detach_hidden_state(self, dones: torch.Tensor | None = None) -> None:
        pass

    @property
    def output_mean(self) -> torch.Tensor:
        return self.distribution.mean

    @property
    def output_std(self) -> torch.Tensor:
        return self.distribution.std

    @property
    def output_entropy(self) -> torch.Tensor:
        return self.distribution.entropy

    @property
    def output_distribution_params(self) -> tuple[torch.Tensor, ...]:
        return self.distribution.params

    def get_output_log_prob(self, outputs: torch.Tensor) -> torch.Tensor:
        return self.distribution.log_prob(outputs)

    def get_kl_divergence(
        self, old_params: tuple[torch.Tensor, ...], new_params: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        return self.distribution.kl_divergence(old_params, new_params)

    def update_normalization(self, obs: TensorDict) -> None:
        if self.obs_normalization:
            flat_obs = torch.cat([obs[group] for group in self.obs_groups], dim=-1)
            self.obs_normalizer.update(flat_obs)  # type: ignore

    def as_jit(self) -> nn.Module:
        return _TorchLadderTeacherEncoderModel(self)

    def as_onnx(self, verbose: bool) -> nn.Module:
        return _OnnxLadderTeacherEncoderModel(self, verbose)

    def _get_obs_dims(
        self, obs: TensorDict, obs_groups: dict[str, list[str]], obs_set: str
    ) -> tuple[list[str], dict[str, int], int]:
        active_obs_groups = obs_groups[obs_set]
        group_dims = {}
        obs_dim = 0
        for obs_group in active_obs_groups:
            if len(obs[obs_group].shape) != 2:
                raise ValueError(
                    f"LadderTeacherEncoderModel only supports 1D observations, got "
                    f"{obs[obs_group].shape} for '{obs_group}'."
                )
            dim = obs[obs_group].shape[-1]
            group_dims[obs_group] = dim
            obs_dim += dim
        return active_obs_groups, group_dims, obs_dim


class LadderTeacherLidarEncoderModel(LadderTeacherEncoderModel):
    """Teacher encoder variant for the 5 cm two-channel LiDAR-style scan."""

    height_scan_dim: int = 41 * 21 * 2


class _FlatExportWrapper(nn.Module):
    def __init__(self, model: LadderTeacherEncoderModel) -> None:
        super().__init__()
        self.policy_dim = model.group_dims.get("policy", 0)
        self.teacher_dim = model.group_dims.get("teacher", 0)
        self.privileged_dim = model.group_dims.get("privileged", 0)
        self.teacher_height_dim = model.teacher_height_dim
        self.teacher_imu_dim = model.teacher_imu_dim
        self.teacher_extra_dim = model.teacher_extra_dim
        self.input_size = model.obs_dim
        self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
        self.height_encoder = copy.deepcopy(model.height_encoder)
        self.imu_encoder = copy.deepcopy(model.imu_encoder)
        self.privileged_encoder = copy.deepcopy(model.privileged_encoder)
        self.mlp = copy.deepcopy(model.mlp)
        if model.distribution is not None:
            self.deterministic_output = model.distribution.as_deterministic_output_module()
        else:
            self.deterministic_output = nn.Identity()

    def _latent_from_flat(self, x: torch.Tensor) -> torch.Tensor:
        x = self.obs_normalizer(x)
        cursor = 0
        latents = []

        if self.policy_dim > 0:
            latents.append(x[..., cursor : cursor + self.policy_dim])
            cursor += self.policy_dim

        if self.teacher_dim > 0:
            teacher = x[..., cursor : cursor + self.teacher_dim]
            teacher_cursor = 0
            if self.teacher_height_dim > 0:
                latents.append(self.height_encoder(teacher[..., teacher_cursor : teacher_cursor + self.teacher_height_dim]))
                teacher_cursor += self.teacher_height_dim
            if self.teacher_imu_dim > 0:
                latents.append(self.imu_encoder(teacher[..., teacher_cursor : teacher_cursor + self.teacher_imu_dim]))
                teacher_cursor += self.teacher_imu_dim
            if self.teacher_extra_dim > 0:
                latents.append(teacher[..., teacher_cursor : teacher_cursor + self.teacher_extra_dim])
            cursor += self.teacher_dim

        if self.privileged_dim > 0:
            privileged = x[..., cursor : cursor + self.privileged_dim]
            latents.append(self.privileged_encoder(privileged))

        return torch.cat(latents, dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.deterministic_output(self.mlp(self._latent_from_flat(x)))

    @torch.jit.export
    def reset(self) -> None:
        pass


class _TorchLadderTeacherEncoderModel(_FlatExportWrapper):
    pass


class _OnnxLadderTeacherEncoderModel(_FlatExportWrapper):
    is_recurrent: bool = False

    def __init__(self, model: LadderTeacherEncoderModel, verbose: bool) -> None:
        super().__init__(model)
        self.verbose = verbose

    def get_dummy_inputs(self) -> tuple[torch.Tensor]:
        return (torch.zeros(1, self.input_size),)

    @property
    def input_names(self) -> list[str]:
        return ["obs"]

    @property
    def output_names(self) -> list[str]:
        return ["actions"]
