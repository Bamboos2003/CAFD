from typing import List, Optional, Tuple, Union
import time
import torch

from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.cache_utils import DynamicCache

from cafd.models.qwen2_5_omni.modeling_qwen2_5_omni import (
    Qwen2_5OmniThinkerCausalLMOutputWithPast,
    Qwen2_5OmniThinkerForConditionalGeneration,
    Qwen2_5OmniThinkerTextModel,
)
from .pre_llm_units import video_windivprune, audio_windivprune
from .inner_llm_units import (
    apply_token_dropping,
    remove_non_textual_tokens,
    top_down_token_selection,
)


def _sync_if_cuda(device):
    if torch.cuda.is_available() and torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def _add_timing_ms(stats, key, device, start_time):
    if stats is None:
        return
    _sync_if_cuda(device)
    stats[key] = stats.get(key, 0.0) + (time.perf_counter() - start_time) * 1000


def _to_tflops(flops):
    return flops / 1e12 if flops is not None else None


def _get_text_flops_dims(config):
    D = int(config.hidden_size)
    I = int(config.intermediate_size)
    num_heads = int(config.num_attention_heads)
    num_kv_heads = int(config.num_key_value_heads)
    head_dim = int(getattr(config, "head_dim", None) or (D // num_heads))
    D_kv = num_kv_heads * head_dim
    V = int(config.vocab_size)
    return D, D_kv, I, V


def _compute_llm_layer_flops(N, D, D_kv, I):
    return int(
        2 * N * D * D
        + 2 * N * D * D_kv
        + 2 * N * N * D
        + 3 * N * D * I
    )


def _cache_seq_length(past_key_values):
    if past_key_values is None:
        return 0
    return int(past_key_values.get_seq_length())


def _record_inner_mask(trace, layer_idx, kind, keep_mask):
    mask = keep_mask.detach().to(device="cpu", dtype=torch.bool).clone()
    trace["inner_masks"].append(
        {
            "layer_idx": int(layer_idx),
            "kind": kind,
            "sequence_length_before": int(mask.numel()),
            "sequence_length_after": int(mask.sum().item()),
            "keep_mask": mask,
        }
    )


def _consume_inner_mask(trace, cursor, layer_idx, kind, sequence_length, device):
    records = trace.get("inner_masks", [])
    if cursor >= len(records):
        raise RuntimeError("SEATS replay trace ended before all pruning layers")
    record = records[cursor]
    if int(record["layer_idx"]) != int(layer_idx) or record["kind"] != kind:
        raise RuntimeError(
            "SEATS replay layer mismatch: "
            f"expected layer={layer_idx}, kind={kind}; "
            f"got layer={record['layer_idx']}, kind={record['kind']}"
        )
    keep_mask = record["keep_mask"].to(device=device, dtype=torch.bool)
    if keep_mask.numel() != sequence_length:
        raise RuntimeError(
            "SEATS replay sequence-length mismatch: "
            f"expected {sequence_length}, got {keep_mask.numel()}"
        )
    if int(keep_mask.sum().item()) != int(record["sequence_length_after"]):
        raise RuntimeError("SEATS replay mask cardinality changed")
    return keep_mask, cursor + 1


def Qwen2_5OmniThinkerTextModel_forward_seats(
    self: Qwen2_5OmniThinkerTextModel,
    input_ids: Optional[torch.LongTensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values: Optional[List[torch.FloatTensor]] = None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    use_cache: Optional[bool] = None,
    output_attentions: Optional[bool] = None,
    output_hidden_states: Optional[bool] = None,
    return_dict: Optional[bool] = None,
    cache_position: Optional[torch.LongTensor] = None,
) -> Union[Tuple, BaseModelOutputWithPast]:
    output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
    output_hidden_states = (
        output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
    )
    use_cache = use_cache if use_cache is not None else self.config.use_cache
    return_dict = return_dict if return_dict is not None else self.config.use_return_dict

    if (input_ids is None) ^ (inputs_embeds is not None):
        raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

    if self.gradient_checkpointing and self.training and use_cache:
        raise RuntimeError(
            "SEATS gradient-connected cache requires gradient checkpointing to be disabled"
        )

    # torch.jit.trace() doesn't support cache objects in the output
    if use_cache and past_key_values is None and not torch.jit.is_tracing():
        past_key_values = DynamicCache()

    if inputs_embeds is None:
        inputs_embeds = self.embed_tokens(input_ids)

    if cache_position is None:
        past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
        cache_position = torch.arange(
            past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
        )

    # the hard coded `3` is for temporal, height and width.
    if position_ids is None:
        position_ids = cache_position.view(1, 1, -1).expand(3, inputs_embeds.shape[0], -1)
    elif position_ids.dim() == 2:
        position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)

    causal_mask = self._update_causal_mask(
        attention_mask, inputs_embeds, cache_position, past_key_values, output_attentions
    )

    hidden_states = inputs_embeds

    # create position embeddings to be shared across the decoder layers
    position_embeddings = self.rotary_emb(hidden_states, position_ids)

    # decoder layers
    all_hidden_states = () if output_hidden_states else None
    all_self_attns = () if output_attentions else None
    next_decoder_cache = None

    runtime_mode = getattr(self, "_seats_runtime_mode", "select")
    is_prompt_prefill = (
        _cache_seq_length(past_key_values) == 0
        and cache_position is not None
        and int(cache_position[0].item()) == 0
    )
    seats_cfg = (
        getattr(self, "seats_global_config", None)
        if runtime_mode != "disabled" and is_prompt_prefill
        else None
    )
    record_trace = getattr(self, "_seats_record_trace", None)
    replay_trace = getattr(self, "_seats_replay_trace", None)
    replay_cursor = 0
    seats_timing_stats = getattr(self, "seats_timing_stats", None)
    seats_flops_stats = getattr(self, "seats_flops_stats", None)
    for layer_idx, decoder_layer in enumerate(self.layers):
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        if (
            seats_cfg is not None
            and seats_flops_stats is not None
            and is_prompt_prefill
        ):
            N = int(hidden_states.shape[1])
            D, D_kv, I, _ = _get_text_flops_dims(self.config)
            layer_flops = _compute_llm_layer_flops(N, D, D_kv, I)
            seats_flops_stats["prefill_llm_layer_flops"].append({
                "layer_idx": layer_idx,
                "layer_num": layer_idx + 1,
                "N": N,
                "D": D,
                "D_kv": D_kv,
                "I": I,
                "flops": layer_flops,
                "tflops": _to_tflops(layer_flops),
            })
            seats_flops_stats["prefill_llm_layers_flops"] += layer_flops
            seats_flops_stats["prefill_llm_layers_tflops"] = _to_tflops(
                seats_flops_stats["prefill_llm_layers_flops"]
            )

        if self.gradient_checkpointing and self.training:
            layer_outputs = self._gradient_checkpointing_func(
                decoder_layer.__call__,
                hidden_states, causal_mask, position_ids, past_key_values,
                output_attentions, use_cache, cache_position, position_embeddings,
            )
        else:
            layer_outputs = decoder_layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                past_key_value=past_key_values,
                output_attentions=output_attentions,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
            )

        hidden_states = layer_outputs[0]

        if use_cache:
            next_decoder_cache = layer_outputs[2 if output_attentions else 1]
        if output_attentions:
            all_self_attns += (layer_outputs[1],)

        # ===== SEATS inner-LLM hooks (prefill only) =====
        if seats_cfg is not None:
            seq_before = hidden_states.shape[1]
            keep_mask = None

            # --- Middle-block: Top-down token budget allocation + Query-guided token selection ---
            if (layer_idx + 1) in seats_cfg.get("drop_layers", []):
                _sync_if_cuda(hidden_states.device)
                timing_t0 = time.perf_counter()
                if runtime_mode == "replay":
                    keep_mask, replay_cursor = _consume_inner_mask(
                        replay_trace,
                        replay_cursor,
                        layer_idx,
                        "progressive",
                        hidden_states.shape[1],
                        hidden_states.device,
                    )
                    (
                        hidden_states,
                        causal_mask,
                        position_ids,
                        position_embeddings,
                        cache_position,
                        past_key_values,
                    ) = apply_token_dropping(
                        hidden_states=hidden_states,
                        keep_mask=keep_mask,
                        causal_mask=causal_mask,
                        position_ids=position_ids,
                        position_embeddings=position_embeddings,
                        cache_position=cache_position,
                        past_key_values=past_key_values,
                        num_layers_to_prune=layer_idx,
                    )
                else:
                    (hidden_states, causal_mask, position_ids, position_embeddings, cache_position, past_key_values, keep_mask) = \
                        top_down_token_selection(
                        hidden_states=hidden_states,
                        causal_mask=causal_mask,
                        position_ids=position_ids,
                        position_embeddings=position_embeddings,
                        cache_position=cache_position,
                        past_key_values=past_key_values,
                        layer_idx=layer_idx,
                        decoder_layers=self.layers,
                        progressive_config=seats_cfg,
                        audio_token_mask=self.seats_audio_token_mask,
                        text_token_mask=self.seats_text_token_mask,
                        video_token_mask=self.seats_video_token_mask,
                    )
                    if runtime_mode == "record":
                        _record_inner_mask(
                            record_trace, layer_idx, "progressive", keep_mask
                        )
                _add_timing_ms(seats_timing_stats, "inner_llm_pruning_time_ms", hidden_states.device, timing_t0)

            # --- Late-block: remove all non-textual tokens (before late_block_layer) ---
            late_block_layer = seats_cfg.get("late_block_layer")
            if late_block_layer is not None and (layer_idx + 1) == late_block_layer - 1:
                _sync_if_cuda(hidden_states.device)
                timing_t0 = time.perf_counter()
                if runtime_mode == "replay":
                    keep_mask, replay_cursor = _consume_inner_mask(
                        replay_trace,
                        replay_cursor,
                        layer_idx,
                        "late",
                        hidden_states.shape[1],
                        hidden_states.device,
                    )
                    (
                        hidden_states,
                        causal_mask,
                        position_ids,
                        position_embeddings,
                        cache_position,
                        past_key_values,
                    ) = apply_token_dropping(
                        hidden_states=hidden_states,
                        keep_mask=keep_mask,
                        causal_mask=causal_mask,
                        position_ids=position_ids,
                        position_embeddings=position_embeddings,
                        cache_position=cache_position,
                        past_key_values=past_key_values,
                        num_layers_to_prune=layer_idx,
                    )
                else:
                    (hidden_states, causal_mask, position_ids, position_embeddings, cache_position, past_key_values, keep_mask) = \
                        remove_non_textual_tokens(
                        hidden_states=hidden_states,
                        causal_mask=causal_mask,
                        position_ids=position_ids,
                        position_embeddings=position_embeddings,
                        cache_position=cache_position,
                        past_key_values=past_key_values,
                        layer_idx=layer_idx,
                        audio_token_mask=self.seats_audio_token_mask,
                        text_token_mask=self.seats_text_token_mask,
                        video_token_mask=self.seats_video_token_mask,
                    )
                    if runtime_mode == "record":
                        _record_inner_mask(record_trace, layer_idx, "late", keep_mask)
                _add_timing_ms(seats_timing_stats, "inner_llm_pruning_time_ms", hidden_states.device, timing_t0)

            # 同步 token masks (任何一次 drop 都要更新)
            if keep_mask is not None and hidden_states.shape[1] < seq_before:
                self.seats_audio_token_mask = self.seats_audio_token_mask[keep_mask]
                self.seats_video_token_mask = self.seats_video_token_mask[keep_mask]
                self.seats_text_token_mask = self.seats_text_token_mask[keep_mask]

    if runtime_mode == "replay" and seats_cfg is not None:
        expected = len(replay_trace.get("inner_masks", []))
        if replay_cursor != expected:
            raise RuntimeError(
                f"SEATS replay left {expected - replay_cursor} pruning masks unused"
            )
    if record_trace is not None and seats_cfg is not None:
        record_trace["final_prompt_sequence_length"] = int(hidden_states.shape[1])
        record_trace["final_audio_tokens"] = int(
            self.seats_audio_token_mask.sum().item()
        )
        record_trace["final_video_tokens"] = int(
            self.seats_video_token_mask.sum().item()
        )

    hidden_states = self.norm(hidden_states)

    # add hidden states from the last decoder layer
    if output_hidden_states:
        all_hidden_states += (hidden_states,)

    next_cache = next_decoder_cache if use_cache else None

    if not return_dict:
        return tuple(v for v in [hidden_states, next_cache, all_hidden_states, all_self_attns] if v is not None)
    return BaseModelOutputWithPast(
        last_hidden_state=hidden_states,
        past_key_values=next_cache,
        hidden_states=all_hidden_states,
        attentions=all_self_attns,
    )



def Qwen2_5OmniThinkerForConditionalGeneration_forward_seats(
    self: Qwen2_5OmniThinkerForConditionalGeneration,
    input_ids: Optional[torch.LongTensor] = None,
    input_features: Optional[torch.FloatTensor] = None,
    pixel_values: Optional[torch.FloatTensor] = None,
    pixel_values_videos: Optional[torch.FloatTensor] = None,
    image_grid_thw: Optional[torch.LongTensor] = None,
    video_grid_thw: Optional[torch.LongTensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    feature_attention_mask: Optional[torch.Tensor] = None,
    audio_feature_lengths: Optional[torch.LongTensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values: Optional[List[torch.FloatTensor]] = None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    rope_deltas: Optional[torch.LongTensor] = None,
    labels: Optional[torch.LongTensor] = None,
    use_cache: Optional[bool] = None,
    output_attentions: Optional[bool] = None,
    output_hidden_states: Optional[bool] = None,
    return_dict: Optional[bool] = None,
    use_audio_in_video: Optional[bool] = None,
    cache_position: Optional[torch.LongTensor] = None,
    video_second_per_grid: Optional[torch.LongTensor] = None,
    completion_logits_length: Optional[int] = None,
    **kwargs,
) -> Union[Tuple, Qwen2_5OmniThinkerCausalLMOutputWithPast]:
    output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
    output_hidden_states = (
        output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
    )
    return_dict = return_dict if return_dict is not None else self.config.use_return_dict

    runtime_mode = getattr(self, "_seats_runtime_mode", "select")
    is_prompt_prefill = (
        input_ids is not None
        and input_ids.shape[1] > 1
        and _cache_seq_length(past_key_values) == 0
        and (cache_position is None or int(cache_position[0].item()) == 0)
    )
    seats_config = (
        getattr(self, "seats_config", None)
        if runtime_mode != "disabled" and is_prompt_prefill
        else None
    )
    original_prompt_length = int(input_ids.shape[1]) if is_prompt_prefill else None

    if inputs_embeds is None:
        # 1. Extract the input embeddings
        inputs_embeds = self.get_input_embeddings()(input_ids)

    # 2. Merge text , audios , image and video
    if is_prompt_prefill:
        if input_features is not None:
            audio_features = self.get_audio_features(
                input_features,
                feature_attention_mask=feature_attention_mask,
                audio_feature_lengths=audio_feature_lengths,
            )
            audio_mask_emb = (
                (input_ids == self.config.audio_token_id)
                .unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
            )
            audio_features = audio_features.to(inputs_embeds.device, inputs_embeds.dtype)
            inputs_embeds = inputs_embeds.masked_scatter(audio_mask_emb, audio_features)

        if pixel_values is not None:
            image_embeds = self.get_image_features(pixel_values, image_grid_thw)
            image_mask_emb = (
                (input_ids == self.config.image_token_id)
                .unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
            )
            image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            inputs_embeds = inputs_embeds.masked_scatter(image_mask_emb, image_embeds)

        if pixel_values_videos is not None:
            video_embeds = self.get_video_features(pixel_values_videos, video_grid_thw)
            video_mask_emb = (
                (input_ids == self.config.video_token_id)
                .unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
            )
            video_embeds = video_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            inputs_embeds = inputs_embeds.masked_scatter(video_mask_emb, video_embeds)

        if attention_mask is not None:
            attention_mask = attention_mask.to(inputs_embeds.device)

    if feature_attention_mask is not None:
        audio_feature_lengths = torch.sum(feature_attention_mask, dim=1)
    else:
        audio_feature_lengths = None

    if attention_mask is not None and position_ids is None:
        if (
            cache_position is None
            or (cache_position is not None and cache_position[0] == 0)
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

    # ===== SEATS Stage I: Pre-LLM winDivPrune =====
    record_trace = None
    replay_trace = None
    if seats_config is not None:
        self._seats_timing_stats = {
            "pre_llm_pruning_time_ms": 0.0,
            "inner_llm_pruning_time_ms": 0.0,
        }
        self._seats_flops_stats = {
            "prefill_llm_layer_flops": [],
            "prefill_llm_layers_flops": 0,
            "prefill_llm_layers_tflops": 0.0,
            "prefill_lm_head_N": None,
            "prefill_lm_head_D": None,
            "prefill_lm_head_V": None,
            "prefill_lm_head_flops": None,
            "prefill_lm_head_tflops": None,
            "prefill_total_flops": None,
            "prefill_total_tflops": None,
        }
        self.model.seats_timing_stats = self._seats_timing_stats
        self.model.seats_flops_stats = self._seats_flops_stats

        if input_ids.shape[0] != 1:
            raise RuntimeError("SEATS currently requires prompt batch size 1")
        if runtime_mode == "record":
            record_trace = {
                "version": 1,
                "original_prompt_sequence_length": original_prompt_length,
                "original_audio_tokens": int(
                    (input_ids[0] == self.config.audio_token_id).sum().item()
                ),
                "original_video_tokens": int(
                    (input_ids[0] == self.config.video_token_id).sum().item()
                ),
                "inner_masks": [],
            }
        elif runtime_mode == "replay":
            replay_trace = getattr(self, "_seats_replay_trace", None)
            if replay_trace is None:
                raise RuntimeError("SEATS replay mode requires a trace")
            if int(replay_trace.get("version", -1)) != 1:
                raise RuntimeError("Unsupported SEATS replay trace version")
            if int(replay_trace["original_prompt_sequence_length"]) != original_prompt_length:
                raise RuntimeError(
                    "SEATS replay prompt-length mismatch: "
                    f"expected {original_prompt_length}, "
                    f"got {replay_trace['original_prompt_sequence_length']}"
                )

        device = inputs_embeds.device
        _sync_if_cuda(device)
        timing_t0 = time.perf_counter()

        if runtime_mode == "replay":
            global_mask = replay_trace["pre_llm_keep_mask"].to(
                device=device, dtype=torch.bool
            )
            if global_mask.numel() != original_prompt_length:
                raise RuntimeError(
                    "SEATS replay Stage-I mask length does not match prompt"
                )
            if int(global_mask.sum().item()) != int(
                replay_trace["pre_llm_sequence_length_after"]
            ):
                raise RuntimeError("SEATS replay Stage-I mask cardinality changed")
        elif (
            seats_config.video_encoder_ratio < 1.0
            or seats_config.audio_encoder_ratio < 1.0
        ):
            spatial_merge_unit = self.config.vision_config.spatial_merge_size ** 2

            # Pre-LLM winDivPrune (video): attention-weighted DivPrune within window-per-modality
            video_attn_mean = getattr(self.visual, "_vz_attn_mean", None)
            assert video_attn_mean is not None, "video attn stats missing for SEATS pre-LLM"
            _, video_mask = video_windivprune(
                inputs_embeds=inputs_embeds,
                input_ids=input_ids,
                video_attn_mean=video_attn_mean,
                video_token_id=self.config.video_token_id,
                video_ratio=seats_config.video_encoder_ratio,
                spatial_merge_unit=spatial_merge_unit,
                video_grid_thw=video_grid_thw,
                grid_in_window=seats_config.grid_in_window,
            )

            # Pre-LLM winDivPrune (audio)
            audio_attn_mean = getattr(self.audio_tower, "_vz_attn_mean", None)
            assert audio_attn_mean is not None, "audio attn stats missing for SEATS pre-LLM"
            _, audio_mask = audio_windivprune(
                inputs_embeds=inputs_embeds,
                input_ids=input_ids,
                audio_attn_mean=audio_attn_mean,
                audio_token_id=self.config.audio_token_id,
                audio_ratio=seats_config.audio_encoder_ratio,
                sec_in_audio_window=seats_config.sec_in_audio_window,
            )
            global_mask = video_mask & audio_mask
        else:
            global_mask = torch.ones(
                original_prompt_length, dtype=torch.bool, device=device
            )

        if runtime_mode == "record":
            record_trace["pre_llm_keep_mask"] = global_mask.detach().to(
                device="cpu", dtype=torch.bool
            ).clone()
            record_trace["pre_llm_sequence_length_before"] = original_prompt_length
            record_trace["pre_llm_sequence_length_after"] = int(
                global_mask.sum().item()
            )
            record_trace["pre_llm_audio_tokens"] = int(
                ((input_ids[0] == self.config.audio_token_id) & global_mask)
                .sum()
                .item()
            )
            record_trace["pre_llm_video_tokens"] = int(
                ((input_ids[0] == self.config.video_token_id) & global_mask)
                .sum()
                .item()
            )

        inputs_embeds = inputs_embeds[:, global_mask, :]
        if attention_mask is not None:
            attention_mask = attention_mask[..., global_mask]
        if position_ids is not None:
            position_ids = position_ids[..., global_mask]
        if cache_position is not None:
            if cache_position.numel() != global_mask.numel():
                raise RuntimeError(
                    "SEATS prompt cache_position length does not match Stage-I mask"
                )
            cache_position = cache_position[global_mask]

        # ===== Stash token masks + inner-LLM config onto self.model for TextModel.forward =====
        kept_ids = input_ids[0][global_mask]
        audio_token_mask = (kept_ids == self.config.audio_token_id)
        video_token_mask = (kept_ids == self.config.video_token_id)
        self.model.seats_audio_token_mask = audio_token_mask
        self.model.seats_video_token_mask = video_token_mask
        self.model.seats_text_token_mask = ~audio_token_mask & ~video_token_mask
        self.model.seats_global_config = {
            "drop_layers": list(seats_config.drop_layers),
            "video_keep_ratio_list": list(seats_config.video_inner_progressive_ratio_list or []),
            "audio_keep_ratio_list": list(seats_config.audio_inner_progressive_ratio_list or []),
            "inter_window_softmax_temp": float(seats_config.inter_window_softmax_temp),
            "late_block_layer": int(seats_config.late_block_layer) if seats_config.late_block_layer else None,
        }
        self.model._seats_runtime_mode = runtime_mode
        self.model._seats_record_trace = record_trace
        self.model._seats_replay_trace = replay_trace
        _add_timing_ms(self._seats_timing_stats, "pre_llm_pruning_time_ms", device, timing_t0)
    else:
        # decode step or no compression: ensure layer hook is inert
        self.model.seats_global_config = None
        self.model._seats_runtime_mode = runtime_mode
        self.model._seats_record_trace = None
        self.model._seats_replay_trace = None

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
    )

    hidden_states = outputs[0]
    if record_trace is not None:
        self._seats_last_trace = record_trace
    if replay_trace is not None:
        expected_final_length = int(replay_trace["final_prompt_sequence_length"])
        if int(hidden_states.shape[1]) != expected_final_length:
            raise RuntimeError(
                "SEATS replay final prompt-length mismatch: "
                f"expected {expected_final_length}, got {hidden_states.shape[1]}"
            )

    if seats_config is not None:
        original_audio_tokens = int(
            (input_ids[0] == self.config.audio_token_id).sum().item()
        )
        original_video_tokens = int(
            (input_ids[0] == self.config.video_token_id).sum().item()
        )
        final_audio_tokens = int(self.model.seats_audio_token_mask.sum().item())
        final_video_tokens = int(self.model.seats_video_token_mask.sum().item())
        pre_llm_audio_tokens = int(audio_token_mask.sum().item())
        pre_llm_video_tokens = int(video_token_mask.sum().item())
        self._token_stats = {
            "num_audio_before": original_audio_tokens,
            "num_video_before": original_video_tokens,
            "num_av_before": original_audio_tokens + original_video_tokens,
            "num_audio_after": final_audio_tokens,
            "num_video_after": final_video_tokens,
            "num_av_after": final_audio_tokens + final_video_tokens,
            "num_audio_after_pre_llm": pre_llm_audio_tokens,
            "num_video_after_pre_llm": pre_llm_video_tokens,
            "num_av_after_pre_llm": pre_llm_audio_tokens + pre_llm_video_tokens,
            "audio_tokens_before_pruning": original_audio_tokens,
            "video_tokens_before_pruning": original_video_tokens,
            "audio_tokens_after_pruning": final_audio_tokens,
            "video_tokens_after_pruning": final_video_tokens,
            "multimodal_tokens_before_pruning": (
                original_audio_tokens + original_video_tokens
            ),
            "multimodal_tokens_after_pruning": (
                final_audio_tokens + final_video_tokens
            ),
            "audio_token_retention_ratio": (
                final_audio_tokens / max(original_audio_tokens, 1)
            ),
            "video_token_retention_ratio": (
                final_video_tokens / max(original_video_tokens, 1)
            ),
            "multimodal_token_retention_ratio": (
                (final_audio_tokens + final_video_tokens)
                / max(original_audio_tokens + original_video_tokens, 1)
            ),
            "actual_retained_ratio": (
                (final_audio_tokens + final_video_tokens)
                / max(original_audio_tokens + original_video_tokens, 1)
            ),
            "pre_llm_compression_time_ms": self._seats_timing_stats[
                "pre_llm_pruning_time_ms"
            ],
            "inner_llm_compression_time_ms": self._seats_timing_stats[
                "inner_llm_pruning_time_ms"
            ],
        }

    if completion_logits_length is not None:
        if completion_logits_length <= 0 or completion_logits_length > hidden_states.shape[1]:
            raise ValueError(
                "completion_logits_length must be in [1, sequence_length]"
            )
        lm_head_hidden_states = hidden_states[:, -completion_logits_length:, :]
    else:
        lm_head_hidden_states = hidden_states
    logits = self.lm_head(lm_head_hidden_states)

    seats_flops_stats = getattr(self, "_seats_flops_stats", None)
    if is_prompt_prefill and seats_config is not None and seats_flops_stats is not None:
        N_last = int(lm_head_hidden_states.shape[1])
        D = int(self.config.text_config.hidden_size)
        V = int(self.config.text_config.vocab_size)
        lm_head_flops = int(N_last * D * V)
        seats_flops_stats["prefill_lm_head_N"] = N_last
        seats_flops_stats["prefill_lm_head_D"] = D
        seats_flops_stats["prefill_lm_head_V"] = V
        seats_flops_stats["prefill_lm_head_flops"] = lm_head_flops
        seats_flops_stats["prefill_lm_head_tflops"] = _to_tflops(lm_head_flops)
        total_flops = seats_flops_stats["prefill_llm_layers_flops"] + lm_head_flops
        seats_flops_stats["prefill_total_flops"] = total_flops
        seats_flops_stats["prefill_total_tflops"] = _to_tflops(total_flops)

    loss = None
    if labels is not None:
        loss = self.loss_function(
            logits=logits, labels=labels, vocab_size=self.config.get_text_config().vocab_size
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
