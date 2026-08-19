from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Mapping, Sequence

import torch
from torch import nn

from .action_head import ActionResidualAdapter, TurboVLAActionHead
from .components.fusion import BiAttentionBlock
from .components.transformer import TransformerEncoderLayer
from .components.utils import _get_clones
from .configuration import (
    ActionHeadConfig,
    ActionResidualConfig,
    InteractionConfig,
    SubgoalConfig,
    TargetActionHeadConfig,
    TextEncoderConfig,
    TurboVLAConfig,
    VisionEncoderConfig,
)
from .text_encoder import TurboVLATextEncoder
from .vision_encoder import DINOv3VisionEncoder


class VisionProjection(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.input_norm = nn.LayerNorm(in_dim)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )
        self.skip = nn.Linear(in_dim, out_dim, bias=False)
        self.output_norm = nn.LayerNorm(out_dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.output_norm(self.skip(tokens) + self.mlp(self.input_norm(tokens)))


class VisionLanguageInteraction(nn.Module):
    def __init__(self, config: InteractionConfig) -> None:
        super().__init__()
        text_layer = TransformerEncoderLayer(
            d_model=config.hidden_dim,
            nhead=max(1, config.nheads // 2),
            dim_feedforward=config.enhancer_inner_dim,
            dropout=config.text_dropout,
        )
        fusion_layer = BiAttentionBlock(
            v_dim=config.hidden_dim,
            l_dim=config.hidden_dim,
            embed_dim=config.enhancer_inner_dim,
            num_heads=max(1, config.nheads // 2),
            dropout=config.fusion_dropout,
            drop_path=config.fusion_droppath,
            residual_style=config.residual_style,
            attention_backend=config.attention_backend,
        )
        self.text_layers = _get_clones(text_layer, config.num_layers)
        self.fusion_layers = _get_clones(fusion_layer, config.num_layers)
        self.padding_strategy = config.padding_strategy

    def forward(
        self,
        visual_tokens: torch.Tensor,
        text_tokens: torch.Tensor,
        text_key_padding_mask: torch.Tensor,
        text_self_attention_masks: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        zero_fill = self.padding_strategy == "zero_fill"
        if zero_fill:
            text_tokens = text_tokens.masked_fill(text_key_padding_mask.unsqueeze(-1), 0.0)

        for fusion_layer, text_layer in zip(self.fusion_layers, self.text_layers):
            visual_tokens, text_tokens = fusion_layer(
                v=visual_tokens,
                l=text_tokens,
                attention_mask_v=None,
                attention_mask_l=text_key_padding_mask,
            )
            source_mask = None if text_self_attention_masks is None else ~text_self_attention_masks
            text_tokens = text_layer(
                src=text_tokens.transpose(0, 1),
                src_mask=source_mask,
                src_key_padding_mask=None if zero_fill else text_key_padding_mask,
                pos=None,
            ).transpose(0, 1)
            if zero_fill:
                text_tokens = text_tokens.masked_fill(text_key_padding_mask.unsqueeze(-1), 0.0)
        return visual_tokens, text_tokens


class SubgoalFiLM(nn.Module):
    """Zero-initialized residual conditioning from a pooled subgoal embedding."""

    def __init__(self, hidden_dim: int, adapter_hidden_dim: int) -> None:
        super().__init__()
        self.input_norm = nn.LayerNorm(hidden_dim)
        self.hidden = nn.Linear(hidden_dim, adapter_hidden_dim)
        self.activation = nn.GELU()
        self.output = nn.Linear(adapter_hidden_dim, 2 * hidden_dim)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, condition: torch.Tensor, active_subgoal_embedding: torch.Tensor) -> torch.Tensor:
        film = self.output(self.activation(self.hidden(self.input_norm(active_subgoal_embedding))))
        gamma, beta = film.chunk(2, dim=-1)
        return condition * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)


class CompletionHead(nn.Module):
    def __init__(self, hidden_dim: int, completion_hidden_dim: int) -> None:
        super().__init__()
        self.input_norm = nn.LayerNorm(2 * hidden_dim)
        self.hidden = nn.Linear(2 * hidden_dim, completion_hidden_dim)
        self.activation = nn.GELU()
        self.output = nn.Linear(completion_hidden_dim, 1)

    def forward(self, condition: torch.Tensor, active_subgoal_embedding: torch.Tensor) -> torch.Tensor:
        condition_embedding = condition.mean(dim=1)
        features = torch.cat([condition_embedding, active_subgoal_embedding], dim=-1)
        return self.output(self.activation(self.hidden(self.input_norm(features)))).squeeze(-1)


class AttentionCompletionHead(nn.Module):
    """Active-subgoal query attention over the complete cached condition."""

    def __init__(self, hidden_dim: int, completion_hidden_dim: int, nheads: int) -> None:
        super().__init__()
        self.condition_norm = nn.LayerNorm(hidden_dim)
        self.query_norm = nn.LayerNorm(hidden_dim)
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=nheads,
            batch_first=True,
        )
        self.input_norm = nn.LayerNorm(2 * hidden_dim)
        self.hidden = nn.Linear(2 * hidden_dim, completion_hidden_dim)
        self.activation = nn.GELU()
        self.output = nn.Linear(completion_hidden_dim, 1)

    def forward(self, condition: torch.Tensor, active_subgoal_embedding: torch.Tensor) -> torch.Tensor:
        query = self.query_norm(active_subgoal_embedding).unsqueeze(1)
        memory = self.condition_norm(condition)
        context, _ = self.attention(query, memory, memory, need_weights=False)
        features = torch.cat([active_subgoal_embedding, context.squeeze(1)], dim=-1)
        return self.output(self.activation(self.hidden(self.input_norm(features)))).squeeze(-1)


class TurboVLA(nn.Module):
    """Shared TurboVLA architecture for LIBERO and RoboTwin."""

    def __init__(self, config: TurboVLAConfig) -> None:
        super().__init__()
        self.config = config
        hidden_dim = config.interaction.hidden_dim
        self.action_dim = int(config.action.action_dim)
        self.chunk_size = int(config.action.horizon)
        self.state_dim = int(config.action.state_dim)
        self.num_views = int(config.vision.num_views)

        self.text_encoder = TurboVLATextEncoder(config.text, hidden_dim=hidden_dim)
        self.vision_encoder = DINOv3VisionEncoder(config.vision)
        self.vision_projection = VisionProjection(
            in_dim=self.vision_encoder.hidden_size,
            out_dim=hidden_dim,
            hidden_dim=max(hidden_dim * 4, self.vision_encoder.hidden_size // 2),
            dropout=config.vision.dropout,
        )

        if config.vision.position_embedding == "learned_patch":
            self.view_embedding = nn.Parameter(torch.zeros(1, self.num_views, 1, hidden_dim))
            self.patch_position_embedding = nn.Parameter(
                torch.zeros(1, self.num_views, self.vision_encoder.num_patches, hidden_dim)
            )
            self.patch_position_scale = nn.Parameter(
                torch.full((1, self.num_views, 1, 1), float(config.vision.position_scale_init))
            )
            nn.init.trunc_normal_(self.patch_position_embedding, std=config.vision.position_init_std)
        else:
            self.view_embedding = nn.Parameter(torch.zeros(1, self.num_views, hidden_dim))
            self.register_parameter("patch_position_embedding", None)
            self.register_parameter("patch_position_scale", None)
        nn.init.trunc_normal_(self.view_embedding, std=0.02)

        self.vision_language_interaction = VisionLanguageInteraction(config.interaction)
        self.action_head = TurboVLAActionHead(
            config=config.action,
            hidden_dim=hidden_dim,
            nheads=config.interaction.nheads,
            dim_feedforward=config.interaction.dim_feedforward,
        )
        if config.target_action_head.enabled:
            self.target_action_head = TurboVLAActionHead(
                config=config.action,
                hidden_dim=hidden_dim,
                nheads=config.interaction.nheads,
                dim_feedforward=config.interaction.dim_feedforward,
            )
            self._target_action_instructions = frozenset(
                config.target_action_head.target_instructions
            )
        else:
            self.target_action_head = None
            self._target_action_instructions = frozenset()
        if config.action_residual.enabled:
            self.action_residual_adapter = ActionResidualAdapter(
                config=config.action_residual,
                action_config=config.action,
                condition_hidden_dim=hidden_dim,
            )
            self._action_residual_instruction_to_index = {
                instruction: index
                for index, instruction in enumerate(config.action_residual.target_instructions)
            }
        else:
            self.action_residual_adapter = None
            self._action_residual_instruction_to_index = {}
        if config.subgoal.enabled:
            self.subgoal_film = SubgoalFiLM(
                hidden_dim=hidden_dim,
                adapter_hidden_dim=config.subgoal.adapter_hidden_dim,
            )
            if config.subgoal.completion_arch == "mean_mlp":
                self.completion_head = CompletionHead(
                    hidden_dim=hidden_dim,
                    completion_hidden_dim=config.subgoal.completion_hidden_dim,
                )
            else:
                self.completion_head = AttentionCompletionHead(
                    hidden_dim=hidden_dim,
                    completion_hidden_dim=config.subgoal.completion_hidden_dim,
                    nheads=config.subgoal.completion_nheads,
                )
        else:
            self.subgoal_film = None
            self.completion_head = None

    def _normalize_samples(self, samples: torch.Tensor | Mapping[str, torch.Tensor]) -> torch.Tensor:
        if isinstance(samples, Mapping):
            if "dinov3" not in samples:
                raise ValueError("samples mapping must contain 'dinov3'")
            pixel_values = samples["dinov3"]
        else:
            pixel_values = samples
        if pixel_values.ndim == 6:
            pixel_values = pixel_values[:, -1]
        if pixel_values.ndim != 5:
            raise ValueError(f"samples must be [B,V,3,H,W] or [B,T,V,3,H,W], got {tuple(pixel_values.shape)}")
        return pixel_values

    def _position_visual_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        if self.config.vision.position_embedding == "learned_patch":
            if tokens.shape[2] != self.patch_position_embedding.shape[2]:
                raise ValueError(
                    f"configured patch position length {self.patch_position_embedding.shape[2]} "
                    f"does not match encoded length {tokens.shape[2]}"
                )
            position = self.patch_position_embedding.to(device=tokens.device, dtype=tokens.dtype)
            scale = self.patch_position_scale.to(device=tokens.device, dtype=tokens.dtype)
            view = self.view_embedding.to(device=tokens.device, dtype=tokens.dtype)
            return tokens + scale * position + view
        view = self.view_embedding[:, :, None, :].to(device=tokens.device, dtype=tokens.dtype)
        return tokens + view

    def encode_vision(self, pixel_values: torch.Tensor) -> torch.Tensor:
        tokens = self.vision_encoder(pixel_values)
        tokens = tokens.to(dtype=self.vision_projection.skip.weight.dtype)
        tokens = self.vision_projection(tokens)
        return self._position_visual_tokens(tokens).flatten(1, 2)

    def encode_condition(
        self,
        instructions: Sequence[str],
        samples: torch.Tensor | Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        pixel_values = self._normalize_samples(samples)
        device = pixel_values.device
        precision_context = nullcontext()
        if self.config.interaction.compute_precision == "bf16_autocast" and device.type == "cuda":
            precision_context = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        with precision_context:
            text_tokens, text_key_padding_mask, text_self_attention_masks = self.text_encoder(
                instructions,
                device=device,
            )
            if text_tokens.shape[0] != pixel_values.shape[0]:
                raise ValueError("instruction batch size does not match image batch size")
            visual_tokens = self.encode_vision(pixel_values)
            visual_tokens, text_tokens = self.vision_language_interaction(
                visual_tokens=visual_tokens,
                text_tokens=text_tokens,
                text_key_padding_mask=text_key_padding_mask,
                text_self_attention_masks=text_self_attention_masks,
            )
            return torch.cat([visual_tokens, text_tokens], dim=1)

    @staticmethod
    def _validate_condition(condition: torch.Tensor, hidden_dim: int) -> None:
        if condition.ndim != 3:
            raise ValueError(f"condition must be [B,N,D], got {tuple(condition.shape)}")
        if condition.shape[-1] != hidden_dim:
            raise ValueError(
                f"condition hidden dimension must be {hidden_dim}, got {condition.shape[-1]}"
            )

    def _encode_active_subgoals(
        self,
        active_subgoals: Sequence[str],
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if isinstance(active_subgoals, str):
            raise TypeError("active_subgoals must be a sequence of strings, not a single string")
        normalized = [str(item) for item in active_subgoals]
        if len(normalized) != batch_size:
            raise ValueError(
                f"active-subgoal batch size {len(normalized)} does not match condition batch size {batch_size}"
            )
        precision_context = nullcontext()
        if self.config.interaction.compute_precision == "bf16_autocast" and device.type == "cuda":
            precision_context = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        with precision_context:
            subgoal_tokens, subgoal_key_padding_mask, _ = self.text_encoder(normalized, device=device)
        if subgoal_tokens.shape[0] != batch_size:
            raise ValueError("active-subgoal encoder returned the wrong batch size")
        valid_tokens = ~subgoal_key_padding_mask
        valid_counts = valid_tokens.sum(dim=1, keepdim=True)
        if torch.any(valid_counts == 0):
            raise ValueError("each active subgoal must produce at least one valid text token")
        weights = valid_tokens.unsqueeze(-1).to(dtype=subgoal_tokens.dtype)
        pooled = (subgoal_tokens * weights).sum(dim=1) / valid_counts.to(dtype=subgoal_tokens.dtype)
        return pooled.to(dtype=dtype)

    def _condition_and_completion_from_embedding(
        self,
        condition: torch.Tensor,
        active_subgoal_embedding: torch.Tensor,
        apply_subgoal_conditioning: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.subgoal_film is None or self.completion_head is None:
            raise RuntimeError("subgoal conditioning is disabled in this model config")
        conditioned = (
            self.subgoal_film(condition, active_subgoal_embedding)
            if apply_subgoal_conditioning
            else condition
        )
        completion_logits = self.completion_head(condition, active_subgoal_embedding)
        return conditioned, completion_logits

    def predict_completion_from_condition(
        self,
        condition: torch.Tensor,
        active_subgoals: Sequence[str],
    ) -> torch.Tensor:
        if self.completion_head is None:
            raise RuntimeError("completion prediction is disabled in this model config")
        action_dtype = self.action_head.decoder.action_queries.weight.dtype
        condition = condition.to(dtype=action_dtype)
        self._validate_condition(condition, self.config.interaction.hidden_dim)
        active_subgoal_embedding = self._encode_active_subgoals(
            active_subgoals,
            batch_size=condition.shape[0],
            device=condition.device,
            dtype=action_dtype,
        )
        return self.completion_head(condition, active_subgoal_embedding)

    def forward_from_condition(
        self,
        condition: torch.Tensor,
        state: torch.Tensor,
        active_subgoals: Sequence[str] | None = None,
        *,
        apply_subgoal_conditioning: bool = True,
        action_residual_task_indices: torch.Tensor | None = None,
        action_residual_scale: float | None = None,
        target_action_head_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        action_dtype = self.action_head.decoder.action_queries.weight.dtype
        condition = condition.to(dtype=action_dtype)
        self._validate_condition(condition, self.config.interaction.hidden_dim)
        if self.subgoal_film is not None and active_subgoals is not None and apply_subgoal_conditioning:
            active_subgoal_embedding = self._encode_active_subgoals(
                active_subgoals,
                batch_size=condition.shape[0],
                device=condition.device,
                dtype=action_dtype,
            )
            condition = self.subgoal_film(condition, active_subgoal_embedding)
        state = state.to(dtype=action_dtype)
        base_actions = self._decode_action_heads(
            condition,
            state,
            target_action_head_mask=target_action_head_mask,
        )
        if self.action_residual_adapter is None or action_residual_task_indices is None:
            return base_actions
        return self.action_residual_adapter(
            condition,
            state,
            base_actions,
            action_residual_task_indices,
            residual_scale=action_residual_scale,
        )

    def forward_from_condition_with_completion(
        self,
        condition: torch.Tensor,
        state: torch.Tensor,
        active_subgoals: Sequence[str],
        *,
        apply_subgoal_conditioning: bool = True,
        action_residual_task_indices: torch.Tensor | None = None,
        action_residual_scale: float | None = None,
        target_action_head_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        action_dtype = self.action_head.decoder.action_queries.weight.dtype
        condition = condition.to(dtype=action_dtype)
        self._validate_condition(condition, self.config.interaction.hidden_dim)
        active_subgoal_embedding = self._encode_active_subgoals(
            active_subgoals,
            batch_size=condition.shape[0],
            device=condition.device,
            dtype=action_dtype,
        )
        conditioned, completion_logits = self._condition_and_completion_from_embedding(
            condition,
            active_subgoal_embedding,
            apply_subgoal_conditioning=apply_subgoal_conditioning,
        )
        state = state.to(dtype=action_dtype)
        base_actions = self._decode_action_heads(
            conditioned,
            state,
            target_action_head_mask=target_action_head_mask,
        )
        actions = (
            base_actions
            if self.action_residual_adapter is None or action_residual_task_indices is None
            else self.action_residual_adapter(
                conditioned,
                state,
                base_actions,
                action_residual_task_indices,
                residual_scale=action_residual_scale,
            )
        )
        return actions, completion_logits

    def action_residual_task_indices(
        self,
        instructions: Sequence[str],
        *,
        device: torch.device,
    ) -> torch.Tensor | None:
        if self.action_residual_adapter is None:
            return None
        return torch.tensor(
            [self._action_residual_instruction_to_index.get(str(item), -1) for item in instructions],
            device=device,
            dtype=torch.long,
        )

    def target_action_mask(
        self,
        instructions: Sequence[str],
        *,
        device: torch.device,
    ) -> torch.Tensor | None:
        if self.target_action_head is None:
            return None
        return torch.tensor(
            [str(item) in self._target_action_instructions for item in instructions],
            device=device,
            dtype=torch.bool,
        )

    def _decode_action_heads(
        self,
        condition: torch.Tensor,
        state: torch.Tensor,
        *,
        target_action_head_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.target_action_head is None or target_action_head_mask is None:
            return self.action_head(condition, state)
        if target_action_head_mask.ndim != 1 or target_action_head_mask.shape[0] != condition.shape[0]:
            raise ValueError("target_action_head_mask must be [B]")
        target_mask = target_action_head_mask.to(device=condition.device, dtype=torch.bool)
        if not bool(target_mask.any()):
            return self.action_head(condition, state)
        if bool(target_mask.all()):
            return self.target_action_head(condition, state)
        base_actions = self.action_head(condition, state)
        state_target_mask = target_mask.to(device=state.device)
        target_actions = self.target_action_head(
            condition[target_mask],
            state[state_target_mask],
        )
        routed_actions = base_actions.clone()
        routed_actions[target_mask] = target_actions
        return routed_actions

    def forward(
        self,
        instructions: Sequence[str],
        samples: torch.Tensor | Mapping[str, torch.Tensor],
        state: torch.Tensor,
        active_subgoals: Sequence[str] | None = None,
        *,
        apply_subgoal_conditioning: bool = True,
        action_residual_task_indices: torch.Tensor | None = None,
        action_residual_scale: float | None = None,
        target_action_head_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        condition = self.encode_condition(instructions, samples)
        if action_residual_task_indices is None:
            action_residual_task_indices = self.action_residual_task_indices(
                instructions,
                device=condition.device,
            )
        if target_action_head_mask is None:
            target_action_head_mask = self.target_action_mask(
                instructions,
                device=condition.device,
            )
        return self.forward_from_condition(
            condition,
            state,
            active_subgoals=active_subgoals,
            apply_subgoal_conditioning=apply_subgoal_conditioning,
            action_residual_task_indices=action_residual_task_indices,
            action_residual_scale=action_residual_scale,
            target_action_head_mask=target_action_head_mask,
        )

    def forward_with_completion(
        self,
        instructions: Sequence[str],
        samples: torch.Tensor | Mapping[str, torch.Tensor],
        state: torch.Tensor,
        active_subgoals: Sequence[str],
        *,
        apply_subgoal_conditioning: bool = True,
        action_residual_task_indices: torch.Tensor | None = None,
        action_residual_scale: float | None = None,
        target_action_head_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        condition = self.encode_condition(instructions, samples)
        if action_residual_task_indices is None:
            action_residual_task_indices = self.action_residual_task_indices(
                instructions,
                device=condition.device,
            )
        if target_action_head_mask is None:
            target_action_head_mask = self.target_action_mask(
                instructions,
                device=condition.device,
            )
        return self.forward_from_condition_with_completion(
            condition,
            state,
            active_subgoals,
            apply_subgoal_conditioning=apply_subgoal_conditioning,
            action_residual_task_indices=action_residual_task_indices,
            action_residual_scale=action_residual_scale,
            target_action_head_mask=target_action_head_mask,
        )

    # Transitional read-only names used only by legacy checkpoint initialization.
    @property
    def dinov3(self):
        return self.vision_encoder.backbone

    @property
    def text_proj(self):
        return self.text_encoder.text_projection

    @property
    def vision_proj(self):
        return self.vision_projection

    @property
    def feature_enhancer(self):
        return self.vision_language_interaction

    @property
    def state_proj(self):
        return self.action_head.state_projection

    @property
    def action_policy(self):
        return self.action_head.decoder


def _arg(args: Any, name: str, default: Any) -> Any:
    return getattr(args, name, default)


def build_turbovla(args: TurboVLAConfig | Mapping[str, Any] | Any) -> TurboVLA:
    if isinstance(args, TurboVLAConfig):
        config = args
    elif isinstance(args, Mapping):
        config = TurboVLAConfig.from_mapping(args)
    else:
        config = TurboVLAConfig(
            text=TextEncoderConfig(
                model_name_or_path=_arg(args, "bert_path", "bert-base-uncased"),
                max_length=int(_arg(args, "max_text_len", 256)),
                padding_length=_arg(args, "text_padding_length", None),
                padding_length_by_instruction=dict(_arg(args, "text_padding_length_by_instruction", {})),
                sub_sentence_present=bool(_arg(args, "sub_sentence_present", True)),
                frozen=bool(_arg(args, "freeze_text_encoder", True)),
                force_eval_when_frozen=True,
                zero_padded_tokens=bool(_arg(args, "zero_padded_text", False)),
                local_files_only=bool(_arg(args, "local_files_only", True)),
                attention_implementation=_arg(args, "text_attention_implementation", None),
            ),
            vision=VisionEncoderConfig(
                model_name_or_path=_arg(args, "dinov3_path", _arg(args, "LOCAL_DINOV3_PATH", "")),
                image_size=int(_arg(args, "image_size", _arg(args, "expected_image_size", 256))),
                num_views=int(_arg(args, "num_views", 2)),
                position_embedding=str(_arg(args, "position_embedding", "view")),
                encode_views_separately=bool(_arg(args, "encode_views_separately", True)),
                frozen=bool(_arg(args, "freeze_vision_encoder", False)),
                local_files_only=bool(_arg(args, "local_files_only", True)),
                attention_implementation=_arg(args, "vision_attention_implementation", None),
                compute_precision=str(_arg(args, "dinov3_precision", "bf16_autocast")),
                dropout=float(_arg(args, "vision_dropout", 0.1)),
            ),
            interaction=InteractionConfig(
                hidden_dim=int(_arg(args, "hidden_dim", 256)),
                nheads=int(_arg(args, "nheads", 8)),
                num_layers=int(_arg(args, "vla_feature_enhancer_layers", 6)),
                dim_feedforward=int(_arg(args, "dim_feedforward", 2048)),
                enhancer_inner_dim=int(_arg(args, "enhancer_inner_dim", 1024)),
                text_dropout=float(_arg(args, "text_dropout", 0.0)),
                fusion_dropout=float(_arg(args, "fusion_dropout", 0.0)),
                fusion_droppath=float(_arg(args, "fusion_droppath", 0.1)),
                padding_strategy=str(_arg(args, "padding_strategy", "key_padding_mask")),
                residual_style=str(_arg(args, "residual_style", "normalized")),
                attention_backend=str(_arg(args, "attention_backend", "manual")),
                compute_precision=str(_arg(args, "interaction_precision", "fp32")),
            ),
            action=ActionHeadConfig(
                action_dim=int(_arg(args, "action_dim", 7)),
                state_dim=int(_arg(args, "state_dim", 8)),
                horizon=int(_arg(args, "chunk_size", _arg(args, "action_horizon", 12))),
                num_state_tokens=int(_arg(args, "num_state_tokens", 2)),
                num_layers=int(_arg(args, "act_num_layers", 3)),
                mlp_hidden_dim=int(_arg(args, "act_mlp_hidden_dim", 512)),
                state_hidden_dim=int(_arg(args, "act_state_hidden_dim", 256)),
                dropout=float(_arg(args, "act_dropout", 0.1)),
            ),
            action_residual=ActionResidualConfig(
                enabled=bool(_arg(args, "enable_action_residual", False)),
                hidden_dim=int(_arg(args, "action_residual_hidden_dim", 128)),
                condition_projection_dim=int(
                    _arg(args, "action_residual_condition_projection_dim", 64)
                ),
                state_projection_dim=int(
                    _arg(args, "action_residual_state_projection_dim", 32)
                ),
                task_embedding_dim=int(_arg(args, "action_residual_task_embedding_dim", 16)),
                timestep_embedding_dim=int(
                    _arg(args, "action_residual_timestep_embedding_dim", 16)
                ),
                max_residual=float(_arg(args, "action_residual_max", 0.25)),
                gripper_max_residual=float(
                    _arg(args, "action_residual_gripper_max", 2.0)
                ),
                scale=float(_arg(args, "action_residual_scale", 1.0)),
                target_instructions=list(_arg(args, "action_residual_target_instructions", [])),
            ),
            target_action_head=TargetActionHeadConfig(
                enabled=bool(_arg(args, "enable_target_action_head", False)),
                materialized_alpha=float(_arg(args, "target_action_head_alpha", 1.0)),
                target_instructions=list(_arg(args, "target_action_head_instructions", [])),
            ),
            subgoal=SubgoalConfig(
                enabled=bool(
                    _arg(
                        args,
                        "enable_subgoal_conditioning",
                        _arg(args, "subgoal_conditioning", False),
                    )
                ),
                adapter_hidden_dim=int(_arg(args, "subgoal_adapter_hidden_dim", 256)),
                completion_hidden_dim=int(_arg(args, "completion_hidden_dim", 256)),
                completion_arch=str(_arg(args, "completion_arch", "mean_mlp")),
                completion_nheads=int(_arg(args, "completion_nheads", 8)),
            ),
        )
    return TurboVLA(config)
