import time

import torch
import torch.nn.functional as F

from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import (
    Qwen2_5OmniForConditionalGeneration as _Qwen2_5OmniForConditionalGeneration,
    Qwen2_5OmniPreTrainedModel,
    Qwen2_5OmniThinkerCausalLMOutputWithPast,
    Qwen2_5OmniThinkerForConditionalGeneration as _Qwen2_5OmniThinkerForConditionalGeneration,
)

from ..config import (
    DivPruneCompressionSpec,
    DivPruneMergeWeightedCompressionSpec,
    OmniZipCompressionSpec,
    UniformCompressionSpec,
)
from ..compressors.divprune import build_divprune_keep_mask
from ..compressors.divprune_merge_weighted import build_divprune_merge_weighted
from ..compressors.omnizip import build_omnizip
from ..compressors.uniform import build_global_uniform_keep_mask


def _synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def _omnizip_audio_importance(attention, hidden_states):
    seq_length = hidden_states.shape[0]
    query_states = attention.q_proj(hidden_states).reshape(
        seq_length, attention.num_heads, -1
    )
    key_states = attention.k_proj(hidden_states).reshape(
        seq_length, attention.num_heads, -1
    )
    query_states = query_states.permute(1, 0, 2)
    key_states = key_states.permute(1, 0, 2)
    scale = query_states.shape[-1] ** -0.5
    token_importance = torch.zeros(
        seq_length, device=hidden_states.device, dtype=torch.float32
    )
    for head_start in range(0, attention.num_heads, 4):
        query_chunk = query_states[head_start : head_start + 4]
        key_chunk = key_states[head_start : head_start + 4]
        for seq_start in range(0, seq_length, 512):
            weights = torch.matmul(
                query_chunk[:, seq_start : seq_start + 512],
                key_chunk.transpose(-1, -2),
            ) * scale
            token_importance += F.softmax(weights, dim=-1).sum(dim=(0, 1))
    token_importance /= attention.num_heads * seq_length
    if token_importance.shape[0] % 2 == 1:
        token_importance = token_importance[:-1]
    return token_importance.view(-1, 2).mean(dim=-1)


class Qwen2_5OmniThinkerForConditionalGeneration(
    _Qwen2_5OmniThinkerForConditionalGeneration
):
    def __init__(self, config):
        super().__init__(config)
        self.compression = None
        self._token_stats = {}

    def _apply_compression(
        self,
        input_ids,
        inputs_embeds,
        attention_mask,
        position_ids,
        labels,
        omnizip_attn_logits=None,
        video_grid_thw=None,
    ):
        device = inputs_embeds.device
        _synchronize(device)
        start = time.perf_counter()

        if isinstance(self.compression, UniformCompressionSpec):
            keep_mask, stats = build_global_uniform_keep_mask(
                input_ids=input_ids,
                audio_token_id=self.config.audio_token_id,
                video_token_id=self.config.video_token_id,
                retained_ratio=self.compression.retained_ratio,
                attention_mask=attention_mask,
            )
        elif isinstance(self.compression, DivPruneCompressionSpec):
            keep_mask, stats = build_divprune_keep_mask(
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                audio_token_id=self.config.audio_token_id,
                video_token_id=self.config.video_token_id,
                retained_ratio=self.compression.retained_ratio,
                base_audio_retained_ratio=self.compression.base_audio_retained_ratio,
                base_video_retained_ratio=self.compression.base_video_retained_ratio,
                attention_mask=attention_mask,
            )
        elif isinstance(self.compression, DivPruneMergeWeightedCompressionSpec):
            keep_mask, inputs_embeds, stats = build_divprune_merge_weighted(
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                audio_token_id=self.config.audio_token_id,
                video_token_id=self.config.video_token_id,
                retained_ratio=self.compression.retained_ratio,
                base_audio_retained_ratio=self.compression.base_audio_retained_ratio,
                base_video_retained_ratio=self.compression.base_video_retained_ratio,
                merge_anchor_weight=self.compression.merge_anchor_weight,
                attention_mask=attention_mask,
            )
        elif isinstance(self.compression, OmniZipCompressionSpec):
            if omnizip_attn_logits is None or video_grid_thw is None:
                raise RuntimeError("OmniZip requires audio importance and video_grid_thw")
            keep_mask, inputs_embeds, stats = build_omnizip(
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                attn_logits=omnizip_attn_logits,
                audio_token_id=self.config.audio_token_id,
                video_token_id=self.config.video_token_id,
                video_grid_thw=video_grid_thw,
                retained_ratio=self.compression.retained_ratio,
                audio_favored_multiplier=self.compression.audio_favored_multiplier,
                contextual_to_video_ratio=self.compression.contextual_to_video_ratio,
                g=self.compression.g,
                attention_mask=attention_mask,
            )
        else:
            raise TypeError(f"Unsupported compression specification: {type(self.compression)}")

        keep_mask = keep_mask.to(device)
        inputs_embeds = inputs_embeds[:, keep_mask, :]
        if attention_mask is not None:
            attention_mask = attention_mask[..., keep_mask]
        if position_ids is not None:
            position_ids = position_ids[..., keep_mask]
        if labels is not None:
            labels = labels[..., keep_mask]

        _synchronize(device)
        stats["pre_llm_compression_time_ms"] = (time.perf_counter() - start) * 1000
        stats.update(
            {
                "audio_tokens_before_pruning": stats["num_audio_before"],
                "video_tokens_before_pruning": stats["num_video_before"],
                "audio_tokens_after_pruning": stats["num_audio_after"],
                "video_tokens_after_pruning": stats["num_video_after"],
                "multimodal_tokens_before_pruning": stats["num_av_before"],
                "multimodal_tokens_after_pruning": stats["num_av_after"],
                "audio_token_retention_ratio": (
                    stats["num_audio_after"] / stats["num_audio_before"]
                    if stats["num_audio_before"] > 0
                    else None
                ),
                "video_token_retention_ratio": (
                    stats["num_video_after"] / stats["num_video_before"]
                    if stats["num_video_before"] > 0
                    else None
                ),
                "multimodal_token_retention_ratio": stats["actual_retained_ratio"],
            }
        )
        self._token_stats = stats
        return inputs_embeds, attention_mask, position_ids, labels

    def _get_audio_features_for_omnizip(
        self,
        input_features,
        feature_attention_mask,
        audio_feature_lengths,
    ):
        captured = {}

        def capture_last_attention(module, args, kwargs):
            hidden_states = kwargs.get("hidden_states")
            if hidden_states is None:
                hidden_states = args[0]
            captured["importance"] = _omnizip_audio_importance(
                module, hidden_states
            )

        handle = self.audio_tower.layers[-1].self_attn.register_forward_pre_hook(
            capture_last_attention, with_kwargs=True
        )
        try:
            audio_features = self.get_audio_features(
                input_features,
                feature_attention_mask=feature_attention_mask,
                audio_feature_lengths=audio_feature_lengths,
            )
        finally:
            handle.remove()
        if "importance" not in captured:
            raise RuntimeError("Failed to capture OmniZip audio importance")
        if captured["importance"].shape[0] != audio_features.shape[0]:
            raise RuntimeError(
                "OmniZip audio-importance length does not match audio features"
            )
        return audio_features, captured["importance"]

    def forward(
        self,
        input_ids=None,
        input_features=None,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        attention_mask=None,
        feature_attention_mask=None,
        audio_feature_lengths=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        rope_deltas=None,
        labels=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        use_audio_in_video=None,
        cache_position=None,
        video_second_per_grid=None,
        completion_logits_length=None,
        **kwargs,
    ):
        output_attentions = (
            output_attentions
            if output_attentions is not None
            else self.config.output_attentions
        )
        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        omnizip_attn_logits = None
        if input_features is not None:
            if isinstance(self.compression, OmniZipCompressionSpec):
                audio_features, omnizip_attn_logits = (
                    self._get_audio_features_for_omnizip(
                        input_features,
                        feature_attention_mask,
                        audio_feature_lengths,
                    )
                )
            else:
                audio_features = self.get_audio_features(
                    input_features,
                    feature_attention_mask=feature_attention_mask,
                    audio_feature_lengths=audio_feature_lengths,
                )
            audio_features = audio_features.to(inputs_embeds.device, inputs_embeds.dtype)
            _, _, audio_mask = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(audio_mask, audio_features)

        if pixel_values is not None:
            image_embeds = self.get_image_features(pixel_values, image_grid_thw)
            image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            image_mask, _, _ = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        if pixel_values_videos is not None:
            video_embeds = self.get_video_features(pixel_values_videos, video_grid_thw)
            video_embeds = video_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            _, video_mask, _ = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, video_features=video_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

        if feature_attention_mask is not None:
            audio_feature_lengths = torch.sum(feature_attention_mask, dim=1)
        else:
            audio_feature_lengths = None

        if attention_mask is not None and position_ids is None:
            if (
                cache_position is None
                or cache_position[0] == 0
                or self.rope_deltas is None
            ):
                delta0 = (1 - attention_mask).sum(dim=-1).unsqueeze(1)
                position_ids, rope_deltas = self.get_rope_index(
                    input_ids,
                    image_grid_thw,
                    video_grid_thw,
                    attention_mask,
                    use_audio_in_video,
                    audio_feature_lengths,
                    video_second_per_grid,
                )
                rope_deltas = rope_deltas - delta0
                self.rope_deltas = rope_deltas
            else:
                batch_size, seq_length = input_ids.shape
                delta = cache_position[0] + self.rope_deltas if cache_position is not None else 0
                position_ids = torch.arange(seq_length, device=input_ids.device)
                position_ids = position_ids.view(1, -1).expand(batch_size, -1)
                position_ids = position_ids.add(delta)
                position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)

        is_prefill = input_ids is not None and input_ids.shape[1] > 1
        if is_prefill and self.compression is not None:
            inputs_embeds, attention_mask, position_ids, labels = self._apply_compression(
                input_ids,
                inputs_embeds,
                attention_mask,
                position_ids,
                labels,
                omnizip_attn_logits=omnizip_attn_logits,
                video_grid_thw=video_grid_thw,
            )

        outputs = self.model(
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            cache_position=cache_position,
            **kwargs,
        )

        hidden_states = outputs[0]
        if completion_logits_length is not None:
            hidden_states = hidden_states[:, -completion_logits_length:, :]
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.config.get_text_config().vocab_size,
            )

        if not return_dict:
            output = (logits,) + outputs
            return (loss,) + output if loss is not None else output

        return Qwen2_5OmniThinkerCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            rope_deltas=self.rope_deltas,
        )


class Qwen2_5OmniForConditionalGeneration(_Qwen2_5OmniForConditionalGeneration):
    def __init__(self, config):
        Qwen2_5OmniPreTrainedModel.__init__(self, config)
        self.thinker = Qwen2_5OmniThinkerForConditionalGeneration(config.thinker_config)
        self.has_talker = config.enable_audio_output
        self.speaker_map = {}
        if config.enable_audio_output:
            self.enable_talker()
        self.post_init()


__all__ = [
    "Qwen2_5OmniForConditionalGeneration",
    "Qwen2_5OmniThinkerForConditionalGeneration",
]
