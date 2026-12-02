# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Native continuation in an explicit model; regular inference source stays unchanged."""
from __future__ import annotations

from typing import Any, Optional

import torch
from easymagpie_vllm_omni.easymagpie import (
    _AUDIO_OUTPUT_REFERENCE,
    _AUDIO_OUTPUT_USER,
    _DEFAULT_CONTEXT_TEXT,
    _DUMMY_TOKEN_ID,
    MULTIMODAL_REGISTRY,
    NO_AUDIO_FRAME,
    EasyMagpieCodecEncoder,
    EasyMagpieCodecEncoderConfig,
    EasyMagpieTTSForConditionalGeneration,
    NemotronHModel,
    VllmConfig,
    _merge_streaming_text_chunk,
    maybe_prefix,
    os,
    patch_mamba_streaming_decode,
    patch_moe_routed_scale,
    patch_shared_expert_activation,
    set_model_tag,
)
from easymagpie_vllm_omni.longform_acoustic_predictor import EasyMagpieLongformAcousticCodesPredictor
from easymagpie_vllm_omni.longform_config import EasyMagpieLongformOmniArch as EasyMagpieOmniArch
from easymagpie_vllm_omni.longform_multimodal import (
    EasyMagpieDummyInputsBuilder,
    EasyMagpieLongformMultiModalProcessor,
    EasyMagpieLongformProcessingInfo,
)
from torch import nn

_AUDIO_OUTPUT_PREVIOUS = 2


@MULTIMODAL_REGISTRY.register_processor(
    EasyMagpieLongformMultiModalProcessor,
    info=EasyMagpieLongformProcessingInfo,
    dummy_inputs=EasyMagpieDummyInputsBuilder,
)
class EasyMagpieLongformTTSForConditionalGeneration(EasyMagpieTTSForConditionalGeneration):
    """Native continuation; initialization is copied to keep the regular constructor unchanged."""

    _TTS_PREFIX_MAP = {
        **EasyMagpieTTSForConditionalGeneration._TTS_PREFIX_MAP,
        "semantic_audio_encoder.": "codec_encoder.semantic_audio_encoder.",
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        nn.Module.__init__(self)
        hf_config = vllm_config.model_config.hf_config
        self.hf_config = hf_config
        self.vllm_config = vllm_config
        self.arch = EasyMagpieOmniArch.from_hf_config(hf_config)
        self.model_path = vllm_config.model_config.model

        arch = self.arch
        if arch.acoustic_predictor_type != "acoustic_codes_predictor":
            raise ValueError("Longform continuation requires a v2 acoustic predictor")
        self.hidden_dim = arch.hidden_dim
        self.embedding_dim = arch.embedding_dim
        self.num_codebooks = arch.num_stacked_codebooks

        # How to surface sampled acoustic codes from ``make_omni_output``, driven
        # by the stage's pipeline-config ``engine_output_type``:
        #
        # * "audio" (single-stage EasyMagpie LM that is also the *final*, client-facing
        #   stage): emit under the ``model_outputs`` key. vLLM-Omni's output
        #   processor remaps ``model_outputs`` -> the drainable ``audio`` modality
        #   key, so DELTA streaming DRAINS the codes every step (the client gets
        #   per-step deltas) instead of re-accumulating and re-sending the whole
        #   cumulative code tensor on every step.
        # * otherwise (two-stage EasyMagpie LM; ``engine_output_type="latent"``): emit
        #   the inter-stage keys (``audio_codes`` + nested ``codes.audio``) that
        #   the Code2Wav connector / async-chunk streamer consume.
        engine_output_type = getattr(vllm_config.model_config, "engine_output_type", None)
        self._single_stage_audio = str(engine_output_type or "").lower() == "audio"

        # ── Backbone (reused vLLM Nemotron-H LM; fed via inputs_embeds) ──
        self.backbone = NemotronHModel(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "backbone"),
        )
        # vLLM 0.24's NemotronHMLP hard-codes ReLU² in shared_experts,
        # ignoring the checkpoint's mlp_hidden_act. Restore the configured
        # activation (no-op when the backbone has no MoE layers).
        patch_shared_expert_activation(self.backbone)
        # vLLM's FusedMoE defers routed_scaling_factor to the decoder layer in
        # FP16, but NemotronH's decoder layer never compensates, so the MoE
        # output is under-scaled by routed_scaling_factor. Restore it (no-op in
        # fp32/bf16 and when there are no MoE layers).
        patch_moe_routed_scale(self.backbone)
        # The streaming-input path keeps extending the prompt, so vLLM's Mamba2
        # metadata builder would classify every single-token decode step as a
        # prefill — breaking the FULL decode cudagraph (stale
        # state_indices_tensor_d). Force single-token extends to classify as
        # decodes so FULL/FULL_DECODE_ONLY cudagraphs read the right Mamba slot.
        patch_mamba_streaming_decode()

        # ── Architecture-selected acoustic predictor ───────────────────
        with set_model_tag(arch.acoustic_predictor_type):
            self.code_predictor = EasyMagpieLongformAcousticCodesPredictor(
                vllm_config=vllm_config,
                prefix=maybe_prefix(prefix, "code_predictor"),
            )

        # Conversion optionally packages the codec and reference-speaker encoders
        # as one raw-audio tower. Multi-turn capability is checked separately.
        self.codec_encoder: EasyMagpieCodecEncoder | None = None
        if arch.codec_encoder_bundled:
            arch.ensure_reference_audio_available()
            self._validate_audio_encoder_artifacts()
            encoder_config_path = os.path.join(self.model_path, "codec_encoder.json")
            encoder_config = EasyMagpieCodecEncoderConfig.from_json_file(encoder_config_path)
            with self._mark_tower_model(vllm_config, "audio"):
                self.codec_encoder = EasyMagpieCodecEncoder(encoder_config).float()

        # ── Text + phoneme embedding heads ──────────────────────────────
        # Precomputed per-subword text embedding (one row per subword id), baked
        # at conversion time and fed additively on every decode step.
        text_vocab_size = int(getattr(hf_config, "text_vocab_size", getattr(hf_config, "vocab_size", 0)))
        self.text_embedding = nn.Embedding(text_vocab_size, self.embedding_dim)

        # Text-stream EOS id. Legacy checkpoints place it at vocab_size - 2;
        # multiturn checkpoints append an interruption token after the existing
        # specials, so their converter pins the unchanged EOS id explicitly.
        self.text_eos_id = arch.resolved_text_eos_id(text_vocab_size)

        # Task ("service token") embedding — a single learned per-mode row
        # prepended to the prefill context for multi-mode checkpoints. Built only
        # when the checkpoint carries one; otherwise ``None``.
        self.num_task_embeddings = int(arch.num_task_embeddings)
        if self.num_task_embeddings > 0:
            self.task_embedding = nn.Embedding(self.num_task_embeddings, self.embedding_dim)
        else:
            self.task_embedding = None

        # Context-text tokenizer, loaded lazily from the model directory. It
        # turns the per-request ``context_text`` string (e.g. ``"[EN]"``) into the
        # subword ids that the baked ``text_embedding`` table consumes — so the
        # caller passes plain text, never pre-tokenized ids.
        self._text_tokenizer: Any = None

        # ── Streaming delays (text leads phoneme by ``phonemes_delay`` and audio
        # by ``speech_delay`` decode steps; 0/0 == lock-step). ──
        self.phonemes_delay = int(getattr(arch, "streaming_phonemes_delay", 0) or 0)
        self.speech_delay = int(getattr(arch, "streaming_speech_delay", 0) or 0)

        # Phoneme channel (optional — only built when the checkpoint has one).
        self.has_phoneme = arch.phoneme_vocab_size > 0 and arch.phoneme_stacking_factor > 0
        if self.has_phoneme:
            self.phoneme_embeddings = nn.ModuleList(
                [
                    nn.Embedding(arch.phoneme_vocab_size, self.embedding_dim)
                    for _ in range(arch.phoneme_stacking_factor)
                ]
            )
            self.phoneme_final_proj = nn.Linear(
                self.hidden_dim, arch.phoneme_vocab_size * arch.phoneme_stacking_factor
            )
            # Phoneme special-token ids + confidence→UNK replacement threshold.
            self.phoneme_bos_id = int(arch.resolved_phoneme_bos_id)
            self.phoneme_eos_id = int(arch.resolved_phoneme_eos_id)
            self.phoneme_unk_id = int(arch.resolved_phoneme_unk_id)
            self.phoneme_confidence_unk_threshold = float(arch.phoneme_confidence_unk_threshold)

        # ── Persistent, address-stable scratch buffers ─────────────────
        max_num_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        dtype = vllm_config.model_config.dtype
        # Combined per-token input embedding fed into the backbone.
        self._combined_embeddings = torch.zeros(max_num_tokens, self.embedding_dim, dtype=dtype)
        # Per-token decode inputs assembled by ``preprocess``.
        self._dec_text_tokens = torch.zeros(max_num_tokens, dtype=torch.long)
        self._dec_text_mask = torch.zeros(max_num_tokens, dtype=torch.long)
        self._dec_audio_codes = torch.zeros(max_num_tokens, self.num_codebooks, dtype=torch.long)
        self._dec_audio_valid = torch.zeros(max_num_tokens, dtype=torch.long)
        if self.has_phoneme:
            self._dec_phoneme_tokens = torch.zeros(max_num_tokens, arch.phoneme_stacking_factor, dtype=torch.long)
            self._dec_phoneme_valid = torch.zeros(max_num_tokens, dtype=torch.long)
        # Batched decode preparation (opt-in): the runner resolves all single-token decode rows once per
        # step and ``prepare_decode_batch`` updates the buffers above with a handful of launches instead of
        # about ten per request. Results are consumed by ``preprocess`` and dropped after every batch.
        self._batched_decode_prepare_enabled = os.environ.get("EASYMAGPIE_BATCHED_DECODE_PREPARE", "0") == "1"
        # Opt-in (needs batched decode prepare): let the runner finish a pure single-token decode batch in one step.
        self._complete_decode_preprocess_enabled = os.environ.get("EASYMAGPIE_COMPLETE_DECODE_PREPROCESS", "0") == "1"
        self._prepared_decode_updates: dict[int, dict[str, Any]] = {}

        self._out_codes = torch.full(
            (max_num_tokens, self.num_codebooks),
            NO_AUDIO_FRAME,
            dtype=torch.long,
        )

        # ── Audio-EOS → engine stop ─────────────────────────────────────
        # The model signals end-of-speech inside the audio codebooks.
        # To make vLLM terminate the request at the EOS frame,
        # we flags decode positions with ``audio_eos_id`` emit designated ``stop_token_id``
        # in ``compute_logits``.
        # Callers must pass ``SamplingParams(stop_token_ids=[stop_id])`` with
        # ``stop_id = audio_eos_stop_token_id(hf_config)``.
        self.audio_eos_id = int(arch.audio_eos_id)
        self._stop_token_id = self.audio_eos_stop_token_id(hf_config)
        # flags frames in which ``_out_codes`` contain ``audio_eos_id``
        self._token_stop = torch.zeros(max_num_tokens, dtype=torch.bool)
        # slice of ``token_stop`` based on ``logit_idx`` that can be used in
        # ``compute_logits``
        self._sample_stop = torch.zeros(max_num_tokens, dtype=torch.bool)

        # ── Assembled prefill context embeddings (the only context cache) ──
        # ``preprocess`` runs on the host, once per request, serially on the
        # runner's critical path, so per-request speaker-tensor transfer + the
        # tokenize/embed/cat dominate TTFT under concurrency. Cache the *whole*
        # assembled context ``[task | speaker | context_text]`` per
        # ``(task_mode_id, speaker_id, context_text, device)`` (see
        # :meth:`_build_prefill_embeds`): for a known speaker it is identical on
        # every request, so the cache subsumes a separate speaker-embedding table
        # — the speaker ``.pt`` is read from disk only on the (first) cache miss
        # for that combo (see :meth:`_load_known_speaker_embedding`), then never
        # again. Raw-reference embeddings are owned by vLLM's multimodal cache.
        self._prefill_cache: dict[tuple, torch.Tensor] = {}
        self._timestamp_observer = None
        if bool(getattr(hf_config, 'easymagpie_timestamps', False)):
            from easymagpie_vllm_omni.timestamp_observer import V2TimestampObserver

            self._timestamp_observer = V2TimestampObserver(self, vllm_config)
        from weakref import WeakMethod

        from easymagpie_vllm_omni.cfg import validate_cfg_scale

        hf_config = vllm_config.model_config.hf_config
        self.cfg_scale = validate_cfg_scale(getattr(hf_config, "easymagpie_cfg_scale", 1.0))
        self.cfg_unk_token_id = int(
            getattr(
                hf_config, "cfg_unk_token_id", self.arch.resolved_text_eos_id(self.text_embedding.num_embeddings) + 1
            )
        )
        if self.cfg_scale > 1 and not self.arch.native_v2_user_audio_prefill:
            raise ValueError("Acoustic CFG requires native_v2_user_audio_prefill=true")
        if self.cfg_scale > 1 and not 0 <= self.cfg_unk_token_id < self.text_embedding.num_embeddings:
            raise ValueError("cfg_unk_token_id is outside the exported text embedding table")
        self._cfg_query_info = {}
        self.code_predictor.cfg_pair_provider = WeakMethod(self._take_cfg_pairs)

    def embed_multimodal(self, **kwargs: object) -> list[torch.Tensor]:
        """Encode batched speaker references and user turns through one codec tower."""

        audio_values = kwargs.get("audio_values")
        audio_lens = kwargs.get("audio_lens")
        if audio_values is None or not isinstance(audio_lens, torch.Tensor):
            return []

        lengths = audio_lens.reshape(-1).long()
        if lengths.numel() == 0:
            return []
        if torch.any(lengths <= 0):
            raise ValueError("audio_lens entries must be positive")

        tensor_batch: Optional[torch.Tensor] = None
        waveform_items: Optional[list[torch.Tensor]] = None
        if isinstance(audio_values, torch.Tensor):
            if audio_values.ndim == 1:
                tensor_batch = audio_values.unsqueeze(0)
            elif audio_values.ndim == 2:
                tensor_batch = audio_values
            else:
                raise ValueError(f"audio_values must be [T], [B, T], or a list of [T], got {audio_values.shape}")
            if tensor_batch.shape[0] != lengths.numel():
                raise ValueError(f"Got {tensor_batch.shape[0]} waveforms but {lengths.numel()} audio lengths")
            if torch.any(lengths > tensor_batch.shape[1]):
                raise ValueError("audio_lens contains a length larger than the corresponding waveform")
            audio_device = tensor_batch.device
        elif isinstance(audio_values, list):
            if len(audio_values) != lengths.numel():
                raise ValueError(f"Got {len(audio_values)} waveforms but {lengths.numel()} audio lengths")
            if not all(isinstance(value, torch.Tensor) and value.ndim == 1 for value in audio_values):
                raise TypeError("audio_values must be a tensor or list of 1-D tensors")
            waveform_items = audio_values
            audio_device = waveform_items[0].device
            for waveform, item_len in zip(audio_values, lengths.tolist(), strict=True):
                if item_len > waveform.numel():
                    raise ValueError("audio_lens contains a length larger than the corresponding waveform")
                if waveform.device != audio_device:
                    raise ValueError("All audio_values tensors must be on the same device")
        else:
            raise TypeError("audio_values must be a tensor or list of tensors")

        lengths = lengths.to(audio_device)

        raw_output_kinds = kwargs.get("audio_output_kinds")
        if raw_output_kinds is None:
            output_kinds = torch.full_like(lengths, _AUDIO_OUTPUT_REFERENCE)
        elif isinstance(raw_output_kinds, torch.Tensor):
            output_kinds = raw_output_kinds.reshape(-1).to(device=lengths.device, dtype=torch.long)
        elif isinstance(raw_output_kinds, list):
            output_kinds = torch.tensor(
                [int(value.item()) if isinstance(value, torch.Tensor) else int(value) for value in raw_output_kinds],
                device=lengths.device,
            )
        else:
            raise TypeError("audio_output_kinds must be a tensor or list")
        if output_kinds.numel() != lengths.numel():
            raise ValueError(f"Got {output_kinds.numel()} audio outputs but {lengths.numel()} audio lengths")
        if torch.any(
            (output_kinds != _AUDIO_OUTPUT_USER)
            & (output_kinds != _AUDIO_OUTPUT_REFERENCE)
            & (output_kinds != _AUDIO_OUTPUT_PREVIOUS)
        ):
            raise ValueError("audio_output_kinds contains an unsupported internal value")
        if torch.any(output_kinds == _AUDIO_OUTPUT_REFERENCE):
            self.arch.ensure_reference_audio_available()
        if torch.any(output_kinds == _AUDIO_OUTPUT_USER):
            self.arch.require_user_audio_prefill()
        if torch.any(output_kinds == _AUDIO_OUTPUT_PREVIOUS):
            self.arch.require_previous_audio_prefill()
        if self.codec_encoder is None:
            raise RuntimeError("The converted EasyMagpie artifact does not contain the configured audio encoders")

        min_samples = self.speech_delay * self.arch.codec_samples_per_row
        short_user_items = (output_kinds == _AUDIO_OUTPUT_USER) & (lengths < min_samples)
        batch_lengths = torch.where(short_user_items, torch.full_like(lengths, min_samples), lengths)
        target_samples = int(batch_lengths.max().item())
        has_short_user = bool(torch.any(short_user_items).item())
        if tensor_batch is not None and not has_short_user:
            # vLLM stacks only equal-shaped items. Cropping to the longest valid
            # item is a view; the codec tower masks every shorter item's tail.
            audio_batch = tensor_batch[:, :target_samples].float()
        else:
            # Variable-shaped vLLM items, and short user turns that need left
            # warmup padding, are materialized exactly once.
            audio_batch = torch.zeros(
                (lengths.numel(), target_samples),
                device=audio_device,
                dtype=torch.float32,
            )
            length_values = lengths.tolist()
            short_user_flags = short_user_items.tolist()
            for item_index, (original_len, is_short_user) in enumerate(zip(length_values, short_user_flags)):
                if tensor_batch is not None:
                    source = tensor_batch[item_index]
                else:
                    assert waveform_items is not None
                    source = waveform_items[item_index]
                start = int(batch_lengths[item_index].item()) - original_len if is_short_user else 0
                audio_batch[item_index, start : start + original_len].copy_(source[:original_len])

        separate_items = bool(getattr(self.arch, "native_v2_user_audio_prefill", False))
        if separate_items:
            # The noncausal codec encoder uses replicate padding. Padding a
            # short item to another item's duration changes its boundary
            # features even with a length mask. Native continuation encodes
            # the silent user clip independently of the previous sentence.
            encoded_items = [
                self.codec_encoder(
                    audio_batch[index : index + 1, : int(length)],
                    batch_lengths[index : index + 1],
                    audio_frame_embedder=self.code_predictor.embed_audio_frame,
                )
                for index, length in enumerate(batch_lengths.tolist())
            ]
            encoded = encoded_items[0]
        else:
            encoded = self.codec_encoder(
                audio_batch,
                batch_lengths,
                audio_frame_embedder=self.code_predictor.embed_audio_frame,
            )
        profile_codes = torch.full(
            (1, self.num_codebooks),
            self.arch.audio_user_speaking_id,
            device=encoded.acoustic_codes.device,
            dtype=torch.long,
        )
        profile_embedding = self.code_predictor.embed_audio_frame(profile_codes)

        if encoded.reference_speaker_embeddings is None or encoded.reference_speaker_embedding_lens is None:
            raise RuntimeError("Codec tower did not return reference-speaker embeddings for every audio item")
        outputs: list[torch.Tensor] = []
        for item_index, output_kind in enumerate(output_kinds.tolist()):
            encoded_index = 0 if separate_items else item_index
            if separate_items:
                encoded = encoded_items[item_index]
            if output_kind == _AUDIO_OUTPUT_REFERENCE:
                num_rows = int(encoded.reference_speaker_embedding_lens[encoded_index].item())
                output = encoded.reference_speaker_embeddings[encoded_index, :num_rows].to(
                    self._combined_embeddings.dtype
                )
            elif output_kind == _AUDIO_OUTPUT_PREVIOUS:
                num_frames = int(encoded.acoustic_lens[encoded_index].item())
                item_codes = encoded.acoustic_codes[encoded_index, :, :num_frames].T.long()
                history = self.code_predictor.embed_audio_frame(item_codes)
                if getattr(self.arch, "native_v2_user_audio_prefill", False):
                    silence = item_codes.new_tensor(self.arch.codec_silence_codes)[None].expand(self.speech_delay, -1)
                    user_rows = self._build_native_user_audio_rows(silence)
                    end_codes = torch.full_like(item_codes[:1], self.arch.audio_user_speaking_end_id)
                    end = self.code_predictor.embed_audio_frame(end_codes)
                    # Native CarryRunner records five initial blank inputs,
                    # the previous silent-user region, USER_SPEAKING_END,
                    # then preceding agent frames. EOS itself is never fed.
                    output = torch.cat((torch.zeros_like(user_rows), user_rows, end, history[:-1]), dim=0)
                    outputs.append(output.to(self._combined_embeddings.dtype))
                    continue
                bos_codes = torch.full_like(item_codes[:1], self.arch.audio_bos_id)
                bos = self.code_predictor.embed_audio_frame(bos_codes)
                # Assistant history uses the generated-audio channel only.
                # It does not replace the speaker reference or carry user-speaking flags.
                output = torch.cat((bos, history), dim=0).to(self._combined_embeddings.dtype)
            else:
                num_frames = int(encoded.acoustic_lens[encoded_index].item())
                item_codes = encoded.acoustic_codes[encoded_index, :, :num_frames].T.long()
                if getattr(self.arch, "native_v2_user_audio_prefill", False):
                    user_rows = self._build_native_user_audio_rows(item_codes)
                    blank = user_rows.new_zeros((self.speech_delay, self.embedding_dim))
                    # Leave the last cropped user row for autoregressive
                    # decoding: it consumes the first predicted phoneme.
                    output = torch.cat((blank, user_rows[:-1]), dim=0)
                    outputs.append(output.to(self._combined_embeddings.dtype))
                    continue
                user_embedding = self.code_predictor.embed_audio_frame(item_codes)
                user_embedding = torch.cat((torch.zeros_like(user_embedding[:1]), user_embedding), dim=0)
                output = (user_embedding + profile_embedding).to(self._combined_embeddings.dtype)
            outputs.append(output)
        return outputs

    def _build_native_user_audio_rows(self, codes: torch.Tensor) -> torch.Tensor:
        """Match v2's raw-user edge crop, restored timeline, and audio input shift."""
        rows = self.code_predictor.embed_audio_frame(codes).clone()
        rows[0].zero_()
        rows[-1].zero_()
        profile = self.code_predictor.embed_audio_frame(torch.full_like(codes[:1], self.arch.audio_user_speaking_id))
        rows += profile
        rows[0] = self.code_predictor.embed_audio_frame(torch.full_like(codes[:1], self.arch.audio_bos_id))[0]
        return rows

    def preprocess(
        self,
        input_ids: torch.Tensor,
        input_embeds: Optional[torch.Tensor],
        *,
        start: int = 0,
        end: int = 0,
        **info_dict: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Build per-request ``(input_ids, inputs_embeds)`` for this step.

        Prefill (as marked by vLLM-Omni): assemble the full context embedding
        (``[task_embedding | speaker_embedding | context_text_embedded]`` from
        the per-request inputs; see :meth:`_build_prefill_embeds`), slice this
        chunk out of it, and return it;
        ``input_ids`` are placeholders. Decode (``span_len == 1``): write the per-token decode
        inputs (previous codes, current text token, previous phoneme) into the
        model buffers at ``start`` and return a zero embedding that
        :meth:`forward` accumulates into.
        """
        nested = info_dict.get("additional_information")
        if isinstance(nested, dict):
            merged = {k: v for k, v in info_dict.items() if k != "additional_information"}
            for k, v in nested.items():
                merged.setdefault(k, v)
            info_dict = merged

        device = input_ids.device
        span_len = int(input_ids.shape[0])
        if span_len <= 0:
            base = input_embeds if input_embeds is not None else self.embed_input_ids(input_ids)
            return input_ids, base, {}

        initial_stream_prompt = info_dict.get("streaming_initial_prompt_len")
        if (
            initial_stream_prompt is not None
            and info_dict["_omni_is_prefill"]
            and int(info_dict["_omni_num_computed_tokens"]) >= int(initial_stream_prompt)
        ):
            # vLLM-Omni 0.24 appends a one-token synthetic prompt on resume.
            # Its runner labels that row prefill, but EasyMagpie must consume
            # it as the next AR step with retained audio/phoneme/cache state.
            if span_len != 1:
                raise ValueError("Incremental EasyMagpie resumes require one synthetic prompt token")
            info_dict = dict(info_dict, _omni_is_prefill=False)

        start = self._batch_slot_offset(input_ids, start)
        role = info_dict.get("cfg_role")
        query_info = getattr(self, "_cfg_query_info", None)
        if query_info is not None:
            for index in list(query_info):
                if start <= index < start + span_len:
                    query_info.pop(index)
            if role is not None:
                from easymagpie_vllm_omni.cfg import validate_cfg_scale

                if role not in {"cond", "uncond"} or not info_dict.get("cfg_pair_id"):
                    raise ValueError("Invalid CFG role or missing pair ID")
                query_info[start] = (info_dict["cfg_pair_id"], role, validate_cfg_scale(info_dict["cfg_scale"]))
        observer = getattr(self, '_timestamp_observer', None)
        if info_dict.get('return_timestamps') and observer is None:
            raise ValueError('Start the V2 server with hf_overrides.easymagpie_timestamps=true for timestamps')
        if bool(info_dict["_omni_is_prefill"]):
            # A one-token prefill has the same query shape as decode. Clear the
            # per-slot decode gates so it cannot inherit stale state when the
            # forward dispatcher intentionally treats that shape uniformly.
            stop = start + span_len
            self._dec_text_mask[start:stop].zero_()
            self._dec_audio_valid[start:stop].zero_()
            if self.has_phoneme:
                self._dec_phoneme_valid[start:stop].zero_()
            result = self._preprocess_prefill(input_ids, input_embeds, span_len, device, info_dict)
        else:
            result = self._preprocess_decode(input_ids, start, device, info_dict)
        if role == "uncond":
            if bool(info_dict["_omni_is_prefill"]):
                result = (result[0], self._unconditional_prefill(result[1], info_dict), result[2])
            else:
                self._dec_text_mask[start] = 0
                if self.has_phoneme:
                    self._dec_phoneme_valid[start] = 0
        if observer is not None:
            observer.register_query(input_ids, info_dict, result[2], start)
        return result

    def _take_cfg_pairs(self, predict, positions):
        """Consume query metadata only for the opt-in acoustic predictor."""
        from easymagpie_vllm_omni.cfg import collect_cfg_pairs

        try:
            if predict is None:
                return []
            pairs = collect_cfg_pairs(self._cfg_query_info, predict.nonzero().flatten().tolist())
            for cond, uncond, _ in pairs:
                if int(positions[cond].item()) != int(positions[uncond].item()):
                    raise RuntimeError("CFG companions have different cache positions")
                if not torch.equal(self._dec_audio_codes[cond], self._dec_audio_codes[uncond]):
                    raise RuntimeError("CFG companions have different previous-audio feedback")
            return pairs
        finally:
            self._cfg_query_info.clear()

    def _unconditional_prefill(self, rows, info):
        """Drop reference/text/phonemes/user waveform, preserving native audio inputs."""
        if not getattr(self.arch, "native_v2_user_audio_prefill", False):
            raise ValueError("Unconditional prefill requires the native v2 user-audio layout")
        conditioning = int(info["conditioning_rows"])
        prompt_len = int(info["_omni_prompt_len"])
        offset = int(info["_omni_num_computed_tokens"])
        current_rows = 2 * self.speech_delay - 1
        previous_rows = prompt_len - conditioning - current_rows
        if conditioning <= 0 or previous_rows < 0:
            raise ValueError("Invalid conditional/unconditional prompt layout")
        result = rows.clone()

        def overlay(source, absolute_start):
            low, high = max(offset, absolute_start), min(offset + len(rows), absolute_start + len(source))
            if high > low:
                result[low - offset : high - offset] = source[low - absolute_start : high - absolute_start].to(
                    result.dtype
                )

        token = torch.tensor([self.cfg_unk_token_id], device=rows.device, dtype=torch.long)
        overlay(self.text_embedding(token).expand(conditioning, -1), 0)
        codes = torch.full(
            (self.speech_delay, self.num_codebooks),
            self.arch.audio_user_speaking_id,
            device=rows.device,
            dtype=torch.long,
        )
        codes[0].fill_(self.arch.audio_bos_id)
        profile = self.code_predictor.embed_audio_frame(codes)
        if previous_rows:
            if previous_rows <= 2 * self.speech_delay:
                raise ValueError("Previous-audio CFG prefix is incomplete")
            overlay(profile, conditioning + self.speech_delay)
        overlay(profile[:-1], prompt_len - (self.speech_delay - 1))
        return result

    def _preprocess_prefill(
        self,
        input_ids: torch.Tensor,
        input_embeds: Optional[torch.Tensor],
        span_len: int,
        device: torch.device,
        info_dict: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        self._maybe_set_code_sampling_params(info_dict)
        # Absolute position within this request's retained Stage-0 state.
        user_prefill_steps = self.speech_delay - int(
            getattr(getattr(self, "arch", None), "native_v2_user_audio_prefill", False)
        )
        offset = int(info_dict["_omni_num_computed_tokens"])
        text_tokens = list(info_dict.get("text_tokens") or [])
        text_tokens_changed = False
        text = info_dict.get("text")
        incoming = info_dict.get("text_token") or []
        if text is not None:
            # Replace the previous turn's target buffer without resetting the
            # backbone/Mamba state.
            text_tokens = self._encode_text_stream(text)
            text_tokens_changed = True
        elif incoming:
            text_token_start = info_dict.get("text_token_start")
            base_tokens = [] if int(text_token_start or 0) == 0 else text_tokens
            text_tokens, text_tokens_changed = _merge_streaming_text_chunk(base_tokens, incoming, text_token_start)

        prompt_len = int(info_dict["_omni_prompt_len"])
        reference_prefilled = bool(info_dict.get("speaker_reference_prefilled", False))
        reference_prompt_len = int(info_dict.get("reference_prefill_prompt_len", 0) or 0)
        continuing_reference_prefill = (
            reference_prefilled and reference_prompt_len > 0 and offset < reference_prompt_len
        )
        uses_raw_reference = not info_dict.get("speaker_id") and (
            not reference_prefilled or continuing_reference_prefill
        )
        reference_rows = 0

        # Select the Stage-0 prefill path for this request. Streaming turns in
        # one generate() call share the request's retained reference state.
        if uses_raw_reference:
            # Process the initial raw-reference prompt, including subsequent
            # scheduler chunks that still belong to that prompt.
            take, conditioning_len, has_user_audio, reference_rows = self._build_reference_audio_prefill_chunk(
                input_embeds=input_embeds,
                info_dict=info_dict,
                text_tokens=text_tokens,
                offset=offset,
                span_len=span_len,
                prompt_len=prompt_len,
                input_ids=input_ids,
            )
            decode_offset = (
                0
                if conditioning_len == 0
                else (user_prefill_steps if has_user_audio else int(info_dict.get("text_prefill_num", 0) or 0))
            )
        elif reference_prefilled:
            # Process a later user-audio turn in the same request. Reference conditioning
            # is already retained, so the stored prefix length is used to align the
            # appended user-audio rows.
            conditioning_len = int(info_dict.get("reference_conditioning_len", 0) or 0)
            if conditioning_len <= 0:
                raise ValueError("speaker_reference_prefilled requires reference_conditioning_len")
            dtype = input_embeds.dtype if input_embeds is not None else self._combined_embeddings.dtype
            conditioning = torch.zeros(
                (conditioning_len, self.embedding_dim),
                device=device,
                dtype=dtype,
            )
            take = self._build_user_audio_prefill_chunk(
                conditioning=conditioning,
                input_embeds=input_embeds,
                text_tokens=text_tokens,
                offset=offset,
                span_len=span_len,
                prompt_len=prompt_len,
            )
            decode_offset = user_prefill_steps
            has_user_audio = True
        else:
            # Load the precomputed speaker embedding selected by speaker_id.
            conditioning = self._build_prefill_embeds(device, info_dict, include_text_prefill=False)
            conditioning_len = int(conditioning.shape[0])
            legacy_prompt_len = conditioning_len + int(info_dict.get("text_prefill_num", 0) or 0)
            has_user_audio = self._is_user_audio_prefill_chunk(
                input_ids=input_ids,
                offset=offset,
                conditioning_len=conditioning_len,
                prompt_len=prompt_len,
                legacy_prompt_len=legacy_prompt_len,
            )

            if has_user_audio:
                take = self._build_user_audio_prefill_chunk(
                    conditioning=conditioning,
                    input_embeds=input_embeds,
                    text_tokens=text_tokens,
                    offset=offset,
                    span_len=span_len,
                    prompt_len=prompt_len,
                )
                decode_offset = user_prefill_steps
            else:
                target_prefill = self._build_text_prefill_embeds(device, conditioning.dtype, info_dict)
                prefill_embeds = (
                    conditioning if target_prefill is None else torch.cat((conditioning, target_prefill), dim=0)
                )
                take = prefill_embeds[offset : offset + span_len]
                total = int(prefill_embeds.shape[0])
                assert int(take.shape[0]) == span_len, (
                    f"EasyMagpieTTS prefill chunk [{offset}:{offset + span_len}] is not fully covered by the "
                    f"assembled context embedding (length {total}). The caller must size prompt_token_ids to "
                    "[task?] + speaker frames + context-text tokens + text_prefill_num."
                )
                decode_offset = int(info_dict.get("text_prefill_num", 0) or 0)

        info_update: dict[str, Any] = {"decode_offset": decode_offset}
        if uses_raw_reference and conditioning_len > 0:
            info_update.update(
                speaker_reference_prefilled=True,
                reference_conditioning_len=conditioning_len,
                reference_audio_num_rows=reference_rows,
                reference_prefill_prompt_len=prompt_len,
            )
        if has_user_audio:
            info_update.update(
                user_audio_prefilled=True,
                phoneme_ended=False,
                # The final prefill row predicts a fresh phoneme for this turn.
                last_phoneme_token=None,
            )
        if text_tokens_changed:
            info_update["text_tokens"] = text_tokens
        input_ids_out = torch.full_like(input_ids, _DUMMY_TOKEN_ID)
        return input_ids_out, take, info_update

    def _build_reference_audio_prefill_chunk(
        self,
        *,
        input_embeds: Optional[torch.Tensor],
        info_dict: dict[str, Any],
        text_tokens: list[int],
        offset: int,
        span_len: int,
        prompt_len: int,
        input_ids: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, int, bool, int]:
        """Overlay deterministic rows around codec-produced speaker conditioning.

        The expanded prompt layout is ``[task? | reference | context text |
        text prefill or user audio]``. Reference and user rows already contain
        codec-tower embeddings, so only the surrounding deterministic streams
        are replaced or added here.
        """
        if input_embeds is None:
            raise RuntimeError("Reference-audio prefill requires vLLM multimodal embeddings")
        if offset + span_len > prompt_len:
            raise ValueError(
                f"Reference-audio chunk [{offset}:{offset + span_len}] exceeds prompt length {prompt_len}"
            )

        device = input_embeds.device
        dtype = input_embeds.dtype
        task_mode_id = self._require_default_task_mode(info_dict)
        task_rows: Optional[torch.Tensor] = None
        if self.task_embedding is not None:
            task_rows = self.task_embedding(torch.tensor([task_mode_id], device=device, dtype=torch.long)).to(dtype)
        task_len = 0 if task_rows is None else int(task_rows.shape[0])

        context_text = info_dict.get("context_text") or _DEFAULT_CONTEXT_TEXT
        context_ids = self._encode_context_text(context_text, device)
        context_rows = self.text_embedding(context_ids).to(dtype)
        take = input_embeds.clone()

        def overlay(rows: Optional[torch.Tensor], absolute_start: int, *, add: bool = False) -> None:
            if rows is None or rows.shape[0] == 0:
                return
            absolute_end = absolute_start + int(rows.shape[0])
            overlap_start = max(offset, absolute_start)
            overlap_end = min(offset + span_len, absolute_end)
            if overlap_end <= overlap_start:
                return
            dst = slice(overlap_start - offset, overlap_end - offset)
            src = slice(overlap_start - absolute_start, overlap_end - absolute_start)
            if add:
                take[dst] += rows[src]
            else:
                take[dst].copy_(rows[src])

        # The task row is deterministic even when a chunk does not yet expose
        # the boundary between variable-length reference and user audio.
        overlay(task_rows, 0)
        reference_start = task_len
        text_prefill_num = int(info_dict.get("text_prefill_num", 0) or 0)
        reference_rows = int(info_dict.get("reference_audio_num_rows", 0) or 0)
        if reference_rows <= 0:
            if input_ids is None:
                raise ValueError("input_ids are required to locate variable-length reference audio")
            scan_start = max(reference_start - offset, 0)
            if offset + span_len > reference_start:
                reference_chunk = input_ids[scan_start:]
                boundary = torch.nonzero(reference_chunk != self.arch.audio_input_token_id, as_tuple=False).flatten()
                if boundary.numel() > 0:
                    reference_rows = offset + scan_start + int(boundary[0].item()) - reference_start
        if reference_rows <= 0:
            if offset + span_len == prompt_len:
                raise ValueError(
                    "A fresh request without speaker_id must place reference audio before context rows; "
                    "a sole final audio marker is valid only for known-speaker or resumed raw-reference turns"
                )
            return take, 0, False, 0
        context_start = reference_start + reference_rows
        conditioning_len = context_start + int(context_rows.shape[0])
        trailing_rows = prompt_len - conditioning_len
        if trailing_rows == text_prefill_num:
            has_user_audio = False
        elif trailing_rows >= self.speech_delay:
            self.arch.require_user_audio_prefill()
            has_user_audio = True
        else:
            raise ValueError(
                f"Raw-reference prompt has {trailing_rows} trailing rows; expected {text_prefill_num} text-prefill "
                f"rows or at least {self.speech_delay} user-audio rows"
            )

        overlay(context_rows, context_start)
        if has_user_audio:
            warmup = self._build_user_audio_warmup_embeds(device, dtype, text_tokens)
            prefilled = self.speech_delay - int(getattr(self.arch, "native_v2_user_audio_prefill", False))
            overlay(warmup[:prefilled], prompt_len - prefilled, add=True)
        else:
            target_prefill = self._build_text_prefill_embeds(device, dtype, info_dict)
            overlay(target_prefill, conditioning_len)
        return take, conditioning_len, has_user_audio, reference_rows

    def _build_user_audio_prefill_chunk(
        self,
        *,
        conditioning: torch.Tensor,
        input_embeds: Optional[torch.Tensor],
        text_tokens: list[int],
        offset: int,
        span_len: int,
        prompt_len: int,
    ) -> torch.Tensor:
        """Compose one chunk of ``[base conditioning | encoded user speech]``."""
        if input_embeds is None:
            raise RuntimeError("Raw user-audio prefill requires vLLM multimodal embeddings")
        conditioning_len = int(conditioning.shape[0])
        if prompt_len - conditioning_len < self.speech_delay:
            raise ValueError("User-audio prefill is shorter than streaming_speech_delay")
        if offset + span_len > prompt_len:
            raise ValueError(
                f"User-audio prefill chunk [{offset}:{offset + span_len}] exceeds prompt length {prompt_len}"
            )

        take = input_embeds.clone()
        prefix_end = min(offset + span_len, conditioning_len)
        if prefix_end > offset:
            count = prefix_end - offset
            take[:count].copy_(conditioning[offset:prefix_end])

        # The native opt-in prefills only the deterministic warmup rows. Its
        # final user row runs through ordinary autoregressive decoding so it
        # consumes the phoneme predicted by the preceding BOS row. The legacy
        # path retains its original all-rows-at-once prefill behavior.
        prefilled = self.speech_delay - int(
            getattr(getattr(self, "arch", None), "native_v2_user_audio_prefill", False)
        )
        warmup_start = prompt_len - prefilled
        overlap_start = max(offset, warmup_start)
        overlap_end = min(offset + span_len, prompt_len)
        if overlap_end > overlap_start:
            warmup = self._build_user_audio_warmup_embeds(take.device, take.dtype, text_tokens)
            dst_start = overlap_start - offset
            dst_end = overlap_end - offset
            src_start = overlap_start - warmup_start
            src_end = overlap_end - warmup_start
            take[dst_start:dst_end] += warmup[src_start:src_end]
        return take

    def _preprocess_decode(
        self,
        input_ids: torch.Tensor,
        start: int,
        device: torch.device,
        info_dict: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        prepared = self._prepared_decode_updates.pop(start, None)
        if prepared is not None:
            return input_ids, self._decode_zero_embedding, prepared
        decode_offset = int(info_dict.get("decode_offset", 0) or 0)
        info_update: dict[str, Any] = {"decode_offset": decode_offset + 1}

        # ── Text channel ── (delay 0: one subword per step from step 0). The text
        # stream leads the phoneme/audio streams by their respective delays. The
        # model always consumes exactly one buffered subword id per decode step,
        # indexed by ``decode_offset`` from a persistent ``text_tokens`` list. That
        # list is populated by one of two mutually exclusive input modes:
        #
        # * **Whole-text (non-streaming)** — the caller passed ``text`` whole at
        #   prefill; it was tokenized in-model and stashed as the ``text_tokens``
        #   list (see :meth:`_preprocess_prefill`). No per-step ``text_token``
        #   arrives, so the buffer never grows here.
        # * **Streamed** — the caller did *not* pass ``text`` at prefill and instead
        #   pushes subword ids during decode via ``additional_information`` under
        #   ``text_token`` (always a ``list[int]``). Each chunk may carry a single id
        #   (``[id]`` with ``max_tokens == 1``, one frame per chunk) or several ids at
        #   once (``max_tokens == N``, so the engine free-runs N frames off one chunk —
        #   fewer round-trips). Those ids are appended to ``text_tokens`` and consumed
        #   one per step.
        #
        # In both modes, once the buffer is exhausted the channel is masked off
        # (adds nothing) rather than repeating the last token, so the caller can keep
        # pumping decode steps (passing an empty ``text_token`` list) while the audio
        # tail finishes.
        #
        # A streamed chunk's ``text_token`` payload stays identical across every
        # decode step of its segment. ``text_token_start`` is its absolute position
        # in the accumulated buffer, which makes repeated metadata and async
        # one-segment lookahead safe.
        text_tokens = info_dict.get("text_tokens") or []
        incoming = info_dict.get("text_token") or []
        text_token_start = info_dict.get("text_token_start")
        if incoming:
            text_tokens, appended = _merge_streaming_text_chunk(text_tokens, incoming, text_token_start)
            if appended:
                info_update["text_tokens"] = text_tokens
        if decode_offset < len(text_tokens):
            self._dec_text_tokens[start] = int(text_tokens[decode_offset])
            self._dec_text_mask[start] = 1
        else:
            self._dec_text_mask[start] = 0

        # ── Phoneme channel ── opens at decode step == ``phonemes_delay`` (seeded
        # with phoneme BOS), then feeds back the previous step's prediction, and
        # closes one step after the model emits the phoneme EOS (sticky flag).
        if self.has_phoneme:
            phoneme_ended = bool(info_dict.get("phoneme_ended", False))
            feed_eos = False
            if phoneme_ended or decode_offset < self.phonemes_delay:
                self._dec_phoneme_valid[start] = 0
            elif decode_offset == self.phonemes_delay:
                self._dec_phoneme_tokens[start].fill_(self.phoneme_bos_id)
                self._dec_phoneme_valid[start] = 1
            else:
                last_phon = info_dict.get("last_phoneme_token")
                if isinstance(last_phon, torch.Tensor) and last_phon.numel() > 0:
                    p = last_phon.to(device=device, dtype=torch.long).reshape(-1)[: self.arch.phoneme_stacking_factor]
                    self._dec_phoneme_tokens[start, : p.shape[0]].copy_(p)
                    self._dec_phoneme_valid[start] = 1
                    feed_eos = bool((p == self.phoneme_eos_id).any())
                else:
                    self._dec_phoneme_valid[start] = 0
            if phoneme_ended or feed_eos:
                info_update["phoneme_ended"] = True

        # ── Audio channel ── opens at decode step == ``speech_delay`` (seeded with
        # audio BOS), then feeds back the previous frame's codes. For the leading
        # ``speech_delay`` steps the channel is masked off (only text/phoneme
        # condition the backbone); the acoustic predictor still runs for CUDA-graph
        # stability but its codes for those frames are discarded by the caller and
        # never fed back here.
        if decode_offset < self.speech_delay:
            self._dec_audio_valid[start] = 0
        elif decode_offset == self.speech_delay:
            if info_dict.get("user_audio_prefilled") and self.arch.use_user_speaking_end_token:
                # Native multiturn inference places USER_SPEAKING_END in the
                # input slot that predicts the first agent acoustic frame.
                self._dec_audio_codes[start].fill_(self.arch.audio_user_speaking_end_id)
            else:
                self._dec_audio_codes[start].fill_(self.arch.audio_bos_id)
            self._dec_audio_valid[start] = 1
        else:
            last_codes = info_dict.get("last_audio_codes")
            if isinstance(last_codes, torch.Tensor) and last_codes.numel() > 0:
                c = last_codes.to(device=device, dtype=torch.long).reshape(-1)[: self.num_codebooks]
                self._dec_audio_codes[start, : c.shape[0]].copy_(c)
                self._dec_audio_valid[start] = 1
            else:
                # Fallback (should not happen once audio has started): seed BOS.
                self._dec_audio_codes[start].fill_(self.arch.audio_bos_id)
                self._dec_audio_valid[start] = 1

        inputs_embeds_out = torch.zeros((1, self.embedding_dim), device=device, dtype=self._combined_embeddings.dtype)
        if (
            getattr(self.arch, "native_v2_user_audio_prefill", False)
            and info_dict.get("user_audio_prefilled")
            and decode_offset == self.speech_delay - 1
        ):
            # Native v2's final user row has zero cropped audio, the learned
            # USER_SPEAKING input, target token 4, and predicted phoneme 1.
            # Keep acoustic output masked until the next USER_SPEAKING_END row.
            profile = torch.full(
                (1, self.num_codebooks), self.arch.audio_user_speaking_id, device=device, dtype=torch.long
            )
            inputs_embeds_out += self.code_predictor.embed_audio_frame(profile).to(inputs_embeds_out.dtype)
        return input_ids, inputs_embeds_out, info_update
