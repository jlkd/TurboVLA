from __future__ import annotations

import torch
from torch import nn

from .components.utils import MLP
from .configuration import ActionHeadConfig, ActionResidualConfig


class ActionResidualAdapter(nn.Module):
    """Small task-gated correction over a frozen base action chunk."""

    def __init__(
        self,
        config: ActionResidualConfig,
        action_config: ActionHeadConfig,
        condition_hidden_dim: int,
    ) -> None:
        super().__init__()
        self.max_residual = float(config.max_residual)
        self.gripper_max_residual = float(config.gripper_max_residual)
        self.scale = float(config.scale)
        self.num_tasks = len(config.target_instructions)
        self.horizon = int(action_config.horizon)
        self.action_dim = int(action_config.action_dim)
        self.condition_norm = nn.LayerNorm(condition_hidden_dim)
        self.condition_projection = nn.Linear(
            condition_hidden_dim,
            config.condition_projection_dim,
        )
        self.state_norm = nn.LayerNorm(action_config.state_dim)
        self.state_projection = nn.Linear(
            action_config.state_dim,
            config.state_projection_dim,
        )
        self.task_embedding = nn.Embedding(self.num_tasks, config.task_embedding_dim)
        self.timestep_embedding = nn.Embedding(self.horizon, config.timestep_embedding_dim)
        input_dim = (
            self.action_dim
            + config.condition_projection_dim
            + config.state_projection_dim
            + config.task_embedding_dim
            + config.timestep_embedding_dim
        )
        self.hidden = nn.Linear(input_dim, config.hidden_dim)
        self.activation = nn.GELU()
        self.output = nn.Linear(config.hidden_dim, self.action_dim)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(
        self,
        condition: torch.Tensor,
        state: torch.Tensor,
        base_actions: torch.Tensor,
        task_indices: torch.Tensor,
        residual_scale: float | None = None,
    ) -> torch.Tensor:
        if condition.ndim != 3:
            raise ValueError(f"condition must be [B,N,D], got {tuple(condition.shape)}")
        if state.ndim == 3:
            state = state[:, -1]
        if state.ndim != 2:
            raise ValueError(f"state must be [B,D] or [B,T,D], got {tuple(state.shape)}")
        expected_actions = (condition.shape[0], self.horizon, self.action_dim)
        if tuple(base_actions.shape) != expected_actions:
            raise ValueError(
                f"base_actions must have shape {expected_actions}, got {tuple(base_actions.shape)}"
            )
        if task_indices.ndim != 1 or task_indices.shape[0] != condition.shape[0]:
            raise ValueError("task_indices must be [B]")
        task_indices = task_indices.to(device=condition.device, dtype=torch.long)
        if torch.any(task_indices >= self.num_tasks):
            raise ValueError(f"task index must be less than {self.num_tasks}")
        target_mask = task_indices >= 0
        if not bool(target_mask.any()):
            # This early return is the retention guarantee: no arithmetic is
            # applied to the released action path for non-target instructions.
            return base_actions
        scale = self.scale if residual_scale is None else float(residual_scale)
        if not 0.0 <= scale <= 1.0:
            raise ValueError("residual_scale must be in [0, 1]")
        if scale == 0.0:
            return base_actions

        target_condition = condition[target_mask].detach()
        target_state = state[target_mask].detach()
        target_base = base_actions[target_mask].detach()
        target_indices = task_indices[target_mask]
        batch_size = target_base.shape[0]

        pooled_condition = self.condition_projection(
            self.condition_norm(target_condition.mean(dim=1))
        )
        state_context = self.state_projection(self.state_norm(target_state))
        task_context = self.task_embedding(target_indices)
        timestep_context = self.timestep_embedding.weight.unsqueeze(0).expand(batch_size, -1, -1)
        repeated_context = torch.cat(
            [pooled_condition, state_context, task_context],
            dim=-1,
        ).unsqueeze(1).expand(-1, self.horizon, -1)
        features = torch.cat([target_base, repeated_context, timestep_context], dim=-1)
        bounds = base_actions.new_full((self.action_dim,), self.max_residual)
        bounds[-1] = self.gripper_max_residual
        residual = scale * bounds * torch.tanh(self.output(self.activation(self.hidden(features))))
        adapted = torch.clamp(target_base + residual, min=-1.0, max=1.0)
        if bool(target_mask.all()):
            return adapted
        result = base_actions.detach().clone()
        result[target_mask] = adapted
        return result


class StateProjection(nn.Module):
    def __init__(self, config: ActionHeadConfig, hidden_dim: int) -> None:
        super().__init__()
        self.num_tokens = int(config.num_state_tokens)
        self.hidden_dim = int(hidden_dim)
        self.net = nn.Sequential(
            nn.LayerNorm(config.state_dim),
            nn.Linear(config.state_dim, config.state_hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.state_hidden_dim, self.num_tokens * self.hidden_dim),
        )
        self.position = nn.Parameter(torch.randn(1, self.num_tokens, self.hidden_dim) * 0.02)
        self.output_norm = nn.LayerNorm(self.hidden_dim)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        if state.ndim == 3:
            state = state[:, -1]
        if state.ndim != 2:
            raise ValueError(f"state must be [B,D] or [B,T,D], got {tuple(state.shape)}")
        tokens = self.net(state).view(state.shape[0], self.num_tokens, self.hidden_dim)
        return self.output_norm(tokens + self.position.to(device=tokens.device, dtype=tokens.dtype))


class ACTDecoder(nn.Module):
    def __init__(self, config: ActionHeadConfig, hidden_dim: int, nheads: int, dim_feedforward: int) -> None:
        super().__init__()
        self.horizon = int(config.horizon)
        self.action_queries = nn.Embedding(self.horizon, hidden_dim)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=nheads,
            dim_feedforward=dim_feedforward,
            dropout=config.dropout,
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=config.num_layers)
        self.action_projection = MLP(hidden_dim, config.mlp_hidden_dim, config.action_dim, 3)

    def forward(self, memory: torch.Tensor) -> torch.Tensor:
        queries = self.action_queries.weight.unsqueeze(0).expand(memory.shape[0], -1, -1)
        hidden = self.decoder(tgt=queries, memory=memory)
        return torch.tanh(self.action_projection(hidden))


class TurboVLAActionHead(nn.Module):
    def __init__(self, config: ActionHeadConfig, hidden_dim: int, nheads: int, dim_feedforward: int) -> None:
        super().__init__()
        self.state_projection = StateProjection(config, hidden_dim)
        self.decoder = ACTDecoder(config, hidden_dim, nheads, dim_feedforward)

    def forward(self, vision_language_tokens: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        state = state.to(device=vision_language_tokens.device, dtype=vision_language_tokens.dtype)
        state_tokens = self.state_projection(state)
        return self.decoder(torch.cat([vision_language_tokens, state_tokens], dim=1))
