# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Previous generated audio is an explicit, opt-in multimodal role."""
from __future__ import annotations

from easymagpie_vllm_omni.longform_config import EasyMagpieLongformOmniArch
from easymagpie_vllm_omni.multimodal import (
    _AUDIO_OUTPUT_REFERENCE,
    _AUDIO_OUTPUT_USER,
    _AUDIO_OUTPUTS_KWARG,
    Any,
    BaseMultiModalProcessor,
    BatchFeature,
    EasyMagpieDummyInputsBuilder,
    EasyMagpieProcessingInfo,
    Mapping,
    MultiModalDataItems,
    MultiModalFieldConfig,
    MultiModalKwargsItems,
    PromptReplacement,
    Sequence,
    np,
    replace,
    torch,
)

_AUDIO_OUTPUT_PREVIOUS = 2


def _infer_audio_output_kinds(
    prompt: str | list[int], audio_count: int, marker_id: int, audio_roles: Sequence[str] | None = None
) -> list[int]:
    """Classify audio items from their matching markers in the layout-only prompt.

    Each ``marker_id`` occurrence corresponds, in order, to one audio item.
    Non-audio rows use a different dummy token, so a non-final first marker is
    the reference and every remaining marker is user history.
    """
    if audio_roles is not None and (not isinstance(audio_roles, (list, tuple)) or len(audio_roles) != audio_count):
        raise ValueError("audio_roles must contain exactly one role for each audio item")
    if audio_count == 0:
        return []
    if not isinstance(prompt, list):
        raise ValueError("EasyMagpie raw audio requires prompt_token_ids so its layout can be inferred")
    marker_positions = [index for index, token_id in enumerate(prompt) if token_id == marker_id]
    if len(marker_positions) != audio_count:
        raise ValueError(
            f"EasyMagpie prompt contains {len(marker_positions)} audio markers for {audio_count} audio items"
        )
    if audio_roles is not None:
        roles = {"reference": _AUDIO_OUTPUT_REFERENCE, "user": _AUDIO_OUTPUT_USER, "previous": _AUDIO_OUTPUT_PREVIOUS}
        if any(not isinstance(role, str) or role not in roles for role in audio_roles):
            raise ValueError("audio_roles supports only reference, previous, and user")
        if any(audio_roles.count(role) > 1 for role in roles):
            raise ValueError("audio_roles cannot repeat an audio role")
        if "reference" in audio_roles and audio_roles[0] != "reference":
            raise ValueError("reference audio must precede history")
        if "previous" in audio_roles and audio_roles[-1] != "user":
            raise ValueError("previous_audio requires a final user audio item")
        return [roles[role] for role in audio_roles]
    output_kinds = [_AUDIO_OUTPUT_USER] * audio_count
    if marker_positions[0] < len(prompt) - 1:
        output_kinds[0] = _AUDIO_OUTPUT_REFERENCE
    return output_kinds


class EasyMagpieLongformProcessingInfo(EasyMagpieProcessingInfo):
    @property
    def arch(self):
        return EasyMagpieLongformOmniArch.from_hf_config(self.get_hf_config())

    def get_supported_mm_limits(self):
        limits = dict(super().get_supported_mm_limits())
        if "audio" in limits:
            limits["audio"] += int(self.arch.enable_previous_audio)
        return limits

    def get_mm_max_tokens_per_item(self, seq_len, mm_counts):
        limits = dict(super().get_mm_max_tokens_per_item(seq_len, mm_counts))
        if "audio" in limits and self.arch.enable_previous_audio:
            samples = int(self.arch.max_audio_seconds * self.arch.codec_input_sample_rate)
            limits["audio"] = max(limits["audio"], self.arch.previous_audio_num_rows(samples))
        return limits


class EasyMagpieLongformMultiModalProcessor(BaseMultiModalProcessor[EasyMagpieLongformProcessingInfo]):
    """Pass normalized waveforms through and expand their prompt placeholder."""

    def _call_hf_processor(
        self,
        prompt: str,
        mm_data: Mapping[str, object],
        mm_kwargs: Mapping[str, object],
        tok_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        tokenizer = self.info.get_tokenizer()
        input_ids = tokenizer.encode(prompt, add_special_tokens=bool(tok_kwargs.get("add_special_tokens", False)))

        audios = mm_data.get("audios", [])
        audio_values: list[torch.Tensor] = []
        for audio in audios if isinstance(audios, (list, tuple)) else [audios]:
            value = torch.as_tensor(np.asarray(audio), dtype=torch.float32)
            if value.ndim != 1 or value.numel() == 0:
                raise ValueError(f"EasyMagpie raw audio must be a non-empty mono waveform, got {tuple(value.shape)}")
            if value.numel() > self.info.get_max_audio_samples():
                raise ValueError(
                    f"EasyMagpie raw audio has {value.numel()} samples; the configured maximum is "
                    f"{self.info.get_max_audio_samples()} "
                    f"({self.info.arch.max_audio_seconds:g} seconds at "
                    f"{self.info.arch.codec_input_sample_rate} Hz)"
                )
            audio_values.append(value.contiguous())

        raw_output_kinds = mm_kwargs.get(_AUDIO_OUTPUTS_KWARG, [_AUDIO_OUTPUT_REFERENCE] * len(audio_values))
        output_kinds = [int(kind) for kind in raw_output_kinds]
        if len(output_kinds) != len(audio_values):
            raise ValueError(f"Got {len(output_kinds)} audio outputs for {len(audio_values)} audio items")
        if any(
            kind not in {_AUDIO_OUTPUT_USER, _AUDIO_OUTPUT_REFERENCE, _AUDIO_OUTPUT_PREVIOUS} for kind in output_kinds
        ):
            raise ValueError("EasyMagpie received an invalid internal audio output kind")
        if _AUDIO_OUTPUT_REFERENCE in output_kinds:
            self.info.arch.ensure_reference_audio_available()
        if _AUDIO_OUTPUT_USER in output_kinds:
            self.info.arch.require_user_audio_prefill()
        if _AUDIO_OUTPUT_PREVIOUS in output_kinds:
            self.info.arch.require_previous_audio_prefill()

        return BatchFeature(
            {
                "input_ids": [input_ids],
                "audio_values": audio_values,
                "audio_lens": torch.tensor([audio.numel() for audio in audio_values], dtype=torch.long),
                "audio_output_kinds": torch.tensor(output_kinds, dtype=torch.long),
            }
        )

    def _cached_apply_hf_processor(self, inputs, timing_ctx):
        processor_kwargs = dict(inputs.hf_processor_mm_kwargs)
        if _AUDIO_OUTPUTS_KWARG in processor_kwargs:
            raise ValueError(f"{_AUDIO_OUTPUTS_KWARG} is reserved for EasyMagpie's processor")
        audio_count = inputs.mm_data_items["audio"].get_count() if "audio" in inputs.mm_data_items else 0
        output_kinds = _infer_audio_output_kinds(
            inputs.prompt,
            audio_count,
            self.info.arch.audio_input_token_id,
            audio_roles=processor_kwargs.pop("audio_roles", None),
        )
        processor_kwargs[_AUDIO_OUTPUTS_KWARG] = output_kinds
        updated_inputs = replace(inputs, hf_processor_mm_kwargs=processor_kwargs)
        return self._apply_hf_processor(updated_inputs, timing_ctx)

    def _hf_processor_applies_updates(
        self,
        prompt_text: str,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        tokenization_kwargs: Mapping[str, object],
    ) -> bool:
        del prompt_text, mm_items, hf_processor_mm_kwargs, tokenization_kwargs
        return False

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        del hf_inputs, hf_processor_mm_kwargs
        return {
            "audio_values": MultiModalFieldConfig.batched("audio"),
            "audio_lens": MultiModalFieldConfig.batched("audio"),
            "audio_output_kinds": MultiModalFieldConfig.batched("audio"),
        }

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, Any],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptReplacement]:
        del out_mm_kwargs
        audio_items = mm_items["audio"]
        raw_output_kinds = hf_processor_mm_kwargs.get(
            _AUDIO_OUTPUTS_KWARG,
            [_AUDIO_OUTPUT_REFERENCE] * audio_items.get_count(),
        )
        output_kinds = [int(kind) for kind in raw_output_kinds]
        if len(output_kinds) != audio_items.get_count():
            raise ValueError(f"Got {len(output_kinds)} audio outputs for {audio_items.get_count()} audio items")
        if _AUDIO_OUTPUT_REFERENCE in output_kinds:
            self.info.arch.ensure_reference_audio_available()
        if _AUDIO_OUTPUT_USER in output_kinds:
            self.info.arch.require_user_audio_prefill()
        if _AUDIO_OUTPUT_PREVIOUS in output_kinds:
            self.info.arch.require_previous_audio_prefill()

        def get_replacement(item_idx: int) -> list[int]:
            audio_len = audio_items.get_audio_length(item_idx)
            if output_kinds[item_idx] == _AUDIO_OUTPUT_REFERENCE:
                num_rows = self.info.arch.reference_audio_num_rows(audio_len)
            elif output_kinds[item_idx] == _AUDIO_OUTPUT_PREVIOUS:
                num_rows = self.info.arch.previous_audio_num_rows(audio_len)
            else:
                min_samples = self.info.arch.streaming_speech_delay * self.info.arch.codec_samples_per_row
                num_rows = self.info.arch.user_audio_num_rows(max(audio_len, min_samples))
            return [self.info.arch.audio_input_token_id] * num_rows

        return [
            PromptReplacement(
                modality="audio",
                target=[self.info.arch.audio_input_token_id],
                replacement=get_replacement,
            )
        ]
