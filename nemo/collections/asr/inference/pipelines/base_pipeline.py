# SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import json
import os
import re
from abc import abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterable

import torch
from omegaconf import DictConfig
from torch import Tensor

from nemo.collections.asr.inference.model_wrappers.asr_inference_wrapper import ASRInferenceWrapper
from nemo.collections.asr.inference.pipelines.pipeline_interface import PipelineInterface
from nemo.collections.asr.inference.streaming.buffering.cache_feature_bufferer import BatchedCacheFeatureBufferer
from nemo.collections.asr.inference.streaming.buffering.stacked_audio_bufferer import StackedAudioBufferer
from nemo.collections.asr.inference.streaming.framing.multi_stream import ContinuousBatchedFrameStreamer
from nemo.collections.asr.inference.streaming.framing.request import Frame
from nemo.collections.asr.inference.streaming.framing.request_options import ASRRequestOptions
from nemo.collections.asr.inference.streaming.state.state import StreamingState
from nemo.collections.asr.inference.streaming.text.text_processing import StreamingTextProcessor
from nemo.collections.asr.inference.utils.bpe_decoder import BPEDecoder
from nemo.collections.asr.inference.utils.context_manager import CacheAwareContextManager
from nemo.collections.asr.inference.utils.pipeline_utils import (
    check_existance_of_required_attributes,
    get_leading_punctuation_regex_pattern,
    ids_to_text_without_stripping,
)
from nemo.collections.asr.inference.utils.progressbar import ProgressBar
from nemo.collections.asr.inference.utils.text_segment import TextSegment
from nemo.collections.asr.parts.utils.prompt_language_utils import resolve_prompt_index
from nemo.collections.asr.parts.utils.streaming_utils import (
    ContextSize,
    samples_to_frames,
    seconds_to_samples,
    window_stride_to_samples,
)
from nemo.collections.common.tokenizers.tokenizer_spec import TokenizerSpec
from nemo.utils import logging

if TYPE_CHECKING:
    from nemo.collections.asr.inference.itn.inverse_normalizer import AlignmentPreservingInverseNormalizer
    from nemo.collections.asr.inference.nmt.llm_translator import LLMTranslator


@dataclass
class TranscribeStepOutput:
    """
    Stores the output of a single transcribe step.
    """

    stream_id: int
    # Final transcript is the transcript generated started from the previous EoU to the current EoU
    # It is finalized transcript, optionally punctuated and ITN-normalized. It's not subject to further modifications.
    # Final segments contains metadata for each word/segment in the final transcript.
    final_transcript: str = ""
    final_segments: list[TextSegment] | None = None
    final_translation: str = ""
    # Partial transcript is the transcript generated started from the previous EoU up to the current frame
    # It is not finalized transcript, it may be subject to further modifications.
    # It can also contain transcript from future frames.
    partial_transcript: str = ""
    partial_translation: str = ""
    # Current step transcript/translation is the transcript/translation generated from the current frame
    current_step_transcript: str = ""
    current_step_translation: str = ""

    @classmethod
    def from_state(cls, state: StreamingState, request: Frame, sep: str = ' ') -> 'TranscribeStepOutput':
        """
        Create a TranscribeStepOutput from a StreamingState
        Args:
            state (StreamingState): The state to create the output from.
            request (Frame): The request to create the output from.
            sep (str): The separator for the text postprocessor.
        Returns:
            TranscribeStepOutput: The output for the step.
        """
        final_transcript = state.final_transcript.strip()
        final_segments = [seg.copy() for seg in state.final_segments]
        if len(final_segments) > 0:
            final_segments[0].text = final_segments[0].text.lstrip(sep)
            final_segments[-1].text = final_segments[-1].text.rstrip(sep)

        if final_transcript:
            separator = ''
            if not request.is_first and state.concat_with_space:
                separator = sep
            final_transcript = separator + final_transcript
            if len(final_segments) > 0:
                final_segments[0].text = separator + final_segments[0].text
        return cls(
            stream_id=request.stream_id,
            final_transcript=final_transcript,
            final_segments=final_segments,
            partial_transcript=state.partial_transcript,
            current_step_transcript=state.current_step_transcript,
        )

    def __str__(self) -> str:
        """
        Return a string representation of the TranscribeStepOutput
        """
        info = {
            "final_transcript": self.final_transcript,
            "final_translation": self.final_translation,
            "partial_transcript": self.partial_transcript,
            "partial_translation": self.partial_translation,
            "current_step_transcript": self.current_step_transcript,
        }
        return json.dumps(info, indent=4, ensure_ascii=False)


class BasePipeline(PipelineInterface):
    """
    Base class for all pipelines.
    """

    def __init__(self):
        """Initialize state pool to store the state for each stream"""
        self._state_pool: dict[int, StreamingState] = {}

    def get_state(self, stream_id: int) -> StreamingState:
        """Retrieve state for a given stream ID."""
        return self._state_pool.get(stream_id, None)

    def get_states(self, stream_ids: Iterable[int]) -> list[StreamingState]:
        """Retrieve states for a list of stream IDs."""
        return [self.get_state(stream_id) for stream_id in stream_ids]

    def delete_state(self, stream_id: int) -> None:
        """Delete the state of the stream and release its buffer."""
        if stream_id in self._state_pool:
            del self._state_pool[stream_id]
        # a stream that ends without a last frame still holds its buffer
        bufferer = getattr(self, 'bufferer', None)
        if bufferer is not None:
            bufferer.rm_stream(stream_id)

    def delete_states(self, stream_ids: Iterable[int]) -> None:
        """Delete states for a list of stream IDs."""
        for stream_id in stream_ids:
            self.delete_state(stream_id)

    def init_state(self, stream_id: int, options: ASRRequestOptions) -> StreamingState:
        """Initialize the state of the stream"""
        if stream_id not in self._state_pool:
            state = self.create_state(options)
            self._state_pool[stream_id] = state
        return self._state_pool[stream_id]

    def reset_session(self) -> None:
        """Reset the frame buffer and internal state pool"""
        self._state_pool.clear()

    def open_session(self) -> None:
        """Start a new session by resetting the internal state pool"""
        self.reset_session()

    def close_session(self) -> None:
        """Close the session by resetting the internal state pool"""
        self.reset_session()

    @abstractmethod
    def transcribe_step_for_frames(self, frames: list[Frame]) -> None:
        """Transcribe a step for frames"""
        pass

    @abstractmethod
    def get_request_generator(self) -> ContinuousBatchedFrameStreamer:
        """Return the request generator."""
        pass

    @abstractmethod
    def get_sep(self) -> str:
        """Return the separator for the text postprocessor."""
        pass

    def translate_step(self, states: list[StreamingState], step_outputs: list[TranscribeStepOutput]) -> None:
        """
        Translate step
        Args:
            states (list[StreamingState]): List of StreamingState objects.
            step_outputs (list[TranscribeStepOutput]): List of TranscribeStepOutput objects.
        """
        src_langs, tgt_langs = [], []
        asr_transcripts, current_prefixes, previous_translations = [], [], []
        final_transcript_mask = []
        states_to_translate = []

        src_contexts, tgt_contexts = [], []
        for state, step_output in zip(states, step_outputs):
            if not state.options.enable_nmt:
                continue

            src_lang = state.options.source_language
            tgt_lang = state.options.target_language
            if not src_lang or not tgt_lang:
                raise ValueError("Source and target languages must be set when NMT is enabled")

            final = step_output.final_transcript
            partial = step_output.partial_transcript
            if not (final.strip() or partial.strip()):
                # No new transcript to translate this step: keep the previous partial translation
                step_output.partial_translation = state.previous_translation_info[0]
                continue

            transcript = final or partial
            is_final = bool(final)
            prev_translation, prefix = state.previous_translation_info

            states_to_translate.append((state, step_output))
            src_langs.append(src_lang)
            tgt_langs.append(tgt_lang)
            asr_transcripts.append(transcript)
            current_prefixes.append(prefix)
            previous_translations.append(prev_translation)
            final_transcript_mask.append(is_final)

            src_context, tgt_context = state.previous_context
            src_contexts.append(src_context)
            tgt_contexts.append(tgt_context)

        if len(states_to_translate) == 0:
            return

        translations = self.nmt_model.translate(
            asr_transcripts, current_prefixes, src_langs, tgt_langs, src_contexts, tgt_contexts
        )
        new_prefixes = self.nmt_model.get_prefixes(asr_transcripts, translations, previous_translations)

        for (state, step_output), translation, new_prefix, prev_prefix, is_final in zip(
            states_to_translate, translations, new_prefixes, current_prefixes, final_transcript_mask
        ):
            if is_final:
                step_output.final_translation = translation
                step_output.partial_translation = ""
                state.cleanup_translation_info_after_eou()
                state.set_translation_context(step_output.final_transcript, translation)
                new_prefix = translation
            else:
                step_output.partial_translation = translation
                step_output.final_translation = ""
                state.set_translation_info(translation, new_prefix)

            lcp = os.path.commonprefix([prev_prefix, new_prefix])
            step_output.current_step_translation = new_prefix[len(lcp) :]

    def transcribe_step(self, requests: list[Frame]) -> list[TranscribeStepOutput]:
        """
        Transcribe step
        Args:
            requests (list[Frame]): List of Frame objects.
        Returns:
            list[TranscribeStepOutput]: List of TranscribeStepOutput objects.
        """

        # Initialize the state if it is the first request for the stream
        states = []
        for request in requests:
            if request.is_first:
                self.init_state(request.stream_id, request.options)
            states.append(self.get_state(request.stream_id))

        # Perform the transcribe step for the frames
        self.transcribe_step_for_frames(frames=requests)

        # Create current step output for each request
        outputs = []
        sep = self.get_sep()
        for request, state in zip(requests, states):
            step_output = TranscribeStepOutput.from_state(state=state, request=request, sep=sep)
            outputs.append(step_output)

        # Perform the translation step
        if self.nmt_enabled:
            self.translate_step(states=states, step_outputs=outputs)

        # Cleanup the states after the response is sent
        # If last request, delete state from the state pool to free memory
        for state, request in zip(states, requests):
            state.cleanup_after_response()
            if request.is_last:
                self.delete_state(request.stream_id)
        return outputs

    def copy_asr_model_attributes(self, asr_model: ASRInferenceWrapper) -> None:
        """
        Copy the attributes from the ASR model
        Args:
            asr_model (ASRInferenceWrapper): ASR model to copy the attributes from.
        """
        self.asr_model = asr_model
        self.tokenizer = asr_model.tokenizer
        self.device = asr_model.device
        self.supports_punctuation = asr_model.supports_punctuation()
        self.asr_supported_puncts = asr_model.supported_punctuation()
        self.leading_regex_pattern = get_leading_punctuation_regex_pattern(self.asr_supported_puncts)
        self.blank_id = asr_model.get_blank_id()
        self.vocabulary = asr_model.get_vocabulary()
        self.sep = asr_model.word_separator
        self.underscore_id = asr_model.underscore_id
        self.punctuation_ids = asr_model.punctuation_ids
        self.opening_punctuation_ids = asr_model.opening_punctuation_ids
        self.language_token_ids = asr_model.language_token_ids
        self.preprocessor, self.preprocessor_config = asr_model.create_preprocessor()
        self.subsampling_factor = asr_model.get_subsampling_factor()
        self.window_stride = asr_model.get_window_stride()
        self.model_stride_in_secs = asr_model.get_model_stride(in_secs=True)
        self.model_stride_in_milliseconds = asr_model.get_model_stride(in_milliseconds=True)

    def update_partial_transcript(
        self, requests: list[Frame], tokenizer: TokenizerSpec, leading_regex_pattern: str
    ) -> None:
        """
        Update partial and current step transcripts from the state.
        Args:
            requests (list[Frame]): List of Frame objects.
            tokenizer (TokenizerSpec): Used to convert tokens into text
            leading_regex_pattern (str): Regex pattern for the punctuation marks.
        """
        word_separator = self.get_sep()
        for request in requests:
            state = self.get_state(request.stream_id)
            # state tokens represent all tokens accumulated since the EOU
            # incomplete segment tokens are the remaining tokens on the right side of the buffer after EOU
            all_tokens = state.tokens + state.incomplete_segment_tokens
            if len(all_tokens) > 0:
                pt_string = ids_to_text_without_stripping(all_tokens, tokenizer, word_separator)
                if leading_regex_pattern:
                    pt_string = re.sub(leading_regex_pattern, r'\1', pt_string)
                state.partial_transcript = pt_string
            else:
                state.partial_transcript = ""

            current_step_tokens = state.current_step_tokens
            if len(current_step_tokens) > 0:
                step_transcript = ids_to_text_without_stripping(current_step_tokens, tokenizer, word_separator)
                state.current_step_transcript = step_transcript
            else:
                state.current_step_transcript = ""

    def init_bpe_decoder(self) -> None:
        """Initialize the BPE decoder"""
        check_existance_of_required_attributes(
            self,
            [
                'vocabulary',
                'tokenizer',
                'confidence_aggregator',
                'asr_supported_puncts',
                'word_boundary_tolerance',
                'model_stride_in_secs',
            ],
        )

        self.bpe_decoder = BPEDecoder(
            vocabulary=self.vocabulary,
            tokenizer=self.tokenizer,
            confidence_aggregator=self.confidence_aggregator,
            asr_supported_puncts=self.asr_supported_puncts,
            word_boundary_tolerance=self.word_boundary_tolerance,
            token_duration_in_secs=self.model_stride_in_secs,
        )

    def init_text_processor(
        self,
        cfg: DictConfig,
        itn_model: AlignmentPreservingInverseNormalizer | None,
    ) -> None:
        """
        Initialize the text processor.
        Args:
            cfg: (DictConfig) Configuration parameters.
            itn_model: (AlignmentPreservingInverseNormalizer | None) Inverse Text Normalization model.
        """
        check_existance_of_required_attributes(
            self,
            [
                'asr_supported_puncts',
                'supports_punctuation',
                'confidence_aggregator',
                'sep',
            ],
        )

        self.text_processor = StreamingTextProcessor(
            itn_cfg=cfg.itn,
            itn_model=itn_model,
            asr_supported_puncts=self.asr_supported_puncts,
            asr_supports_punctuation=self.supports_punctuation,
            confidence_aggregator=self.confidence_aggregator,
            sep=self.sep,
            enable_itn=cfg.enable_itn,
            prompt_enabled=getattr(self, "prompt_enabled", False),
        )

    def init_nmt_model(self, nmt_model: LLMTranslator | None) -> None:
        """
        Initialize the Translation model.
        Args:
            nmt_model: (LLMTranslator | None) LLM based translation model.
        """
        self.nmt_model = nmt_model
        self.nmt_enabled = nmt_model is not None

    def init_buffered_streaming_sizes(self, whole_frames: bool, left_in_initial_delay: bool) -> None:
        """
        Initialize the context sizes, the delays and the buffer sizes of buffered streaming.
        Every context is converted once to whole samples and everything else is counted from those integers.
        A partial frame is rounded up.
        Args:
            whole_frames: (bool) Whether to round every context up to whole model frames.
            left_in_initial_delay: (bool) Whether the left context counts in the initial delay.
        """
        check_existance_of_required_attributes(
            self,
            [
                'sample_rate',
                'window_stride',
                'subsampling_factor',
                'left_padding_size',
                'chunk_size',
                'right_padding_size',
            ],
        )
        hop_length = window_stride_to_samples(self.window_stride, self.sample_rate)
        self.samples_per_frame = hop_length * self.subsampling_factor
        context_samples = ContextSize(
            *(
                seconds_to_samples(size_in_secs, self.sample_rate)
                for size_in_secs in (self.left_padding_size, self.chunk_size, self.right_padding_size)
            )
        )
        if context_samples.chunk <= 0:
            raise ValueError(
                f"chunk_size={self.chunk_size}s is {context_samples.chunk} samples at {self.sample_rate} Hz. "
                "The chunk must hold at least one sample."
            )
        for name, num_samples in (
            ("left_padding_size", context_samples.left),
            ("chunk_size", context_samples.chunk),
            ("right_padding_size", context_samples.right),
        ):
            if num_samples % self.samples_per_frame != 0:
                frame_secs = self.samples_per_frame / self.sample_rate
                logging.warning(
                    f"{name}={num_samples / self.sample_rate:.3f}s ({num_samples} samples) is not a multiple of "
                    f"the model frame ({frame_secs:.3f}s = {self.samples_per_frame} samples = "
                    f"window_stride * subsampling_factor). Use a multiple of {frame_secs:.3f}s."
                )
        if whole_frames:
            context_samples = ContextSize(
                *(
                    samples_to_frames(num_samples, self.samples_per_frame) * self.samples_per_frame
                    for num_samples in (context_samples.left, context_samples.chunk, context_samples.right)
                )
            )
        self.context_samples = context_samples
        self.context_frames = ContextSize(
            *(
                samples_to_frames(num_samples, self.samples_per_frame)
                for num_samples in (context_samples.left, context_samples.chunk, context_samples.right)
            )
        )
        self.mid_delay = samples_to_frames(context_samples.chunk + context_samples.right, self.samples_per_frame)
        self.tokens_per_frame_float = context_samples.chunk / self.samples_per_frame
        initial_delay_samples = context_samples.right + (context_samples.left if left_in_initial_delay else 0)
        self.initial_delay = initial_delay_samples / self.samples_per_frame

        self.left_padding_size = context_samples.left / self.sample_rate
        self.chunk_size = context_samples.chunk / self.sample_rate
        self.right_padding_size = context_samples.right / self.sample_rate
        self.buffer_size_in_samples = context_samples.total()
        self.buffer_size_in_secs = self.buffer_size_in_samples / self.sample_rate
        self.expected_feature_buffer_len = self.buffer_size_in_samples // hop_length

    def padding_samples_to_frames(self, num_samples: int | Tensor) -> int:
        """
        Convert a number of padding samples to the number of model frames they fill completely.
        Args:
            num_samples: (int | Tensor) Number of padding samples.
        Returns:
            (int) Number of model frames.
        """
        return int(num_samples) // self.samples_per_frame

    def init_bufferer_for_buffered_streaming(self) -> None:
        """Initialize the bufferer."""
        check_existance_of_required_attributes(
            self,
            ['sample_rate', 'buffer_size_in_secs', 'buffer_size_in_samples', 'device', 'batch_size'],
        )
        self.bufferer = StackedAudioBufferer(
            sample_rate=self.sample_rate,
            buffer_size_in_secs=self.buffer_size_in_secs,
            device=self.device,
            num_slots=self.batch_size,
            buffer_size=self.buffer_size_in_samples,
        )

    def align_buffers_for_preprocessing(
        self, frames: list[Frame], raw_signals: Tensor, left_paddings: Tensor
    ) -> tuple[Tensor, Tensor]:
        """
        Get the audio buffers and their valid lengths as the preprocessor expects them.
        With right padding, every buffer is rolled to the left by its left padding, so the audio starts at sample 0.
        Args:
            frames: (list[Frame]) Frames of the buffers.
            raw_signals: (Tensor) Audio buffers, [batch, buffer_size].
            left_paddings: (Tensor) Left paddings of the audio buffers, [batch].
        Returns:
            (tuple[Tensor, Tensor]) Audio buffers [batch, buffer_size] and their valid lengths [batch].
        """
        buffer_len = raw_signals.size(1)
        # Only final frames have right padding
        right_paddings = torch.tensor(
            [frame.size - frame.valid_size for frame in frames], device=raw_signals.device
        ).clamp(min=0)
        buffer_lens = buffer_len - right_paddings
        if self.right_padding:
            # Padding at the beginning of the buffer degrades the accuracy
            positions = torch.arange(buffer_len, device=raw_signals.device) + left_paddings.unsqueeze(1)
            raw_signals = raw_signals.gather(1, positions % buffer_len)
            buffer_lens = buffer_lens - left_paddings
        return raw_signals, buffer_lens

    def init_bufferer_for_cache_aware_streaming(self) -> None:
        """Initialize the bufferer for cache-aware streaming."""
        check_existance_of_required_attributes(
            self,
            [
                'num_slots',
                'use_feat_cache',
                'chunk_size_in_secs',
                'buffer_size_in_secs',
                'sample_rate',
                'preprocessor_config',
                'device',
            ],
        )

        if self.use_feat_cache:
            # Only calculate mel-spec features for last chunk
            chunk_size_for_feature_buffer = self.chunk_size_in_secs
        else:
            # Calculate mel-spec features for the whole buffer
            chunk_size_for_feature_buffer = self.buffer_size_in_secs

        self.bufferer = BatchedCacheFeatureBufferer(
            num_slots=self.num_slots,
            sample_rate=self.sample_rate,
            buffer_size_in_secs=self.buffer_size_in_secs,
            chunk_size_in_secs=chunk_size_for_feature_buffer,
            preprocessor_cfg=self.preprocessor_config,
            device=self.device,
        )

    def init_context_manager(self) -> None:
        """Initialize the context manager."""
        check_existance_of_required_attributes(self, ['asr_model', 'num_slots', 'use_cache'])
        self.context_manager = CacheAwareContextManager(
            cache_aware_model=self.asr_model, num_slots=self.num_slots, use_cache=self.use_cache
        )

    def init_prompt_support(self) -> None:
        """Initialize prompt support for multilingual models."""
        self.prompt_enabled = hasattr(self.asr_model.asr_model, 'concat') and self.asr_model.asr_model.concat

        if self.prompt_enabled:
            self._prompt_config = self._load_prompt_config()

    def _load_prompt_config(self) -> dict:
        """
        Load prompt configuration from model.
        Returns:
            (dict) Prompt configuration containing num_prompts, prompt_dict, and compute_dtype.
        """
        cfg = self.asr_model.asr_model.cfg
        if cfg and hasattr(cfg, 'model_defaults'):
            model_defaults = cfg.model_defaults
            num_prompts = model_defaults.get('num_prompts', None)
            prompt_dict = model_defaults.get('prompt_dictionary', None)

            # Validate and convert types once
            num_prompts_int = int(num_prompts) if num_prompts is not None else 0

            is_dict_like = isinstance(prompt_dict, dict) or (
                hasattr(prompt_dict, 'get') and hasattr(prompt_dict, '__contains__')
            )

            if num_prompts_int > 0 and is_dict_like:
                return {
                    'num_prompts': num_prompts_int,
                    'prompt_dict': prompt_dict,
                    'compute_dtype': getattr(self.asr_model.asr_model, 'dtype', torch.float32),
                }

        return {}

    def _resolve_prompt_index(self, language_code: str | None) -> int:
        """
        Resolve language_code to a prompt index, with the rules shared by the prompt-conditioned models.
        Args:
            language_code: (str | None) Language code to resolve (e.g., "en", "es-ES"), or None for
                the language-agnostic "auto" prompt.
        Returns:
            (int) Prompt index corresponding to the language code.
        Raises:
            RuntimeError: If prompt configuration is missing.
            ValueError: If the language is not supported by the model, or is ambiguous.
        """
        if not hasattr(self, '_prompt_config') or not self._prompt_config:
            raise RuntimeError("Prompt configuration is missing for a prompt-enabled model.")
        return resolve_prompt_index(language_code or None, self._prompt_config['prompt_dict'])

    def _create_one_hot_prompts(self, indices: Tensor) -> Tensor:
        """
        Create one-hot prompt vectors from indices.
        Args:
            indices: (Tensor) Prompt indices of shape [B].
        Returns:
            (Tensor) One-hot prompt vectors of shape [B, num_prompts].
        """
        num_prompts = self._prompt_config['num_prompts']
        return torch.nn.functional.one_hot(indices, num_classes=num_prompts).to(self._prompt_config['compute_dtype'])

    def _build_prompt_indices(self, states: list) -> Tensor:
        """
        Collect the per-stream prompt indices for a batch of states.
        Args:
            states: (list) List of streaming states.
        Returns:
            (Tensor) Prompt indices of shape [B].
        Raises:
            ValueError: If any prompt index is out of range.
        """
        indices = torch.tensor([getattr(s, 'prompt_idx', 0) for s in states], device=self.device, dtype=torch.long)
        num_prompts = self._prompt_config['num_prompts']
        if torch.any((indices < 0) | (indices >= num_prompts)):
            raise ValueError("Found out-of-range prompt index in batch.")
        return indices

    def _build_prompt_vectors(self, states: list) -> Tensor:
        """
        Build prompt vectors for a batch of states using one-hot encoding.
        Args:
            states: (list) List of streaming states.
        Returns:
            (Tensor) Prompt vectors of shape [B, num_prompts].
        Raises:
            ValueError: If any prompt index is out of range.
        """
        return self._create_one_hot_prompts(self._build_prompt_indices(states))

    def run(
        self,
        audio_filepaths: list[str],
        options: list[ASRRequestOptions] | None = None,
        progress_bar: ProgressBar | None = None,
        audio_samples: list[Tensor] | None = None,
    ) -> dict:
        """
        Orchestrates reading from audio_filepaths in a streaming manner,
        transcribes them, and packs the results into a PipelineOutput.
        Args:
            audio_filepaths (list[str]): List of audio filepaths to transcribe.
            options (list[ASRRequestOptions] | None): List of RequestOptions for each stream.
            progress_bar (ProgressBar | None): Progress bar to show the progress. Default is None.
            audio_samples (list[Tensor] | None): Preloaded audio samples, one tensor per filepath, already at
                the pipeline's sample rate. When given, no audio file is read from disk during the run.
        Returns:
            dict: A dictionary containing transcriptions and segments for each stream.
        """
        if progress_bar is not None and not isinstance(progress_bar, ProgressBar):
            raise ValueError("progress_bar must be an instance of ProgressBar.")

        if options is None:
            # Use default options if not provided
            options = [ASRRequestOptions() for _ in audio_filepaths]

        if len(options) != len(audio_filepaths):
            raise ValueError("options must be the same length as audio_filepaths")

        request_generator = self.get_request_generator()
        request_generator.set_audio_filepaths(audio_filepaths, options, audio_samples=audio_samples)
        request_generator.set_progress_bar(progress_bar)

        pipeline_output = {}
        sep = self.get_sep()
        self.open_session()
        for requests in request_generator:
            step_outputs = self.transcribe_step(requests)
            for step_output in step_outputs:
                stream_id = step_output.stream_id
                if stream_id not in pipeline_output:
                    pipeline_output[stream_id] = {
                        "text": "",
                        "translation": "",
                        "segments": [],
                        "audio_filepath": request_generator.get_audio_filepath(stream_id),
                        "translation_segments": [],
                        "asr_segments": [],
                    }

                accumulated_text = pipeline_output[stream_id]["text"]
                accumulated_translation = pipeline_output[stream_id]["translation"]
                final_transcript = step_output.final_transcript
                final_translation = step_output.final_translation
                final_segments = step_output.final_segments
                if not accumulated_text:
                    final_transcript = final_transcript.lstrip(sep)
                    if len(final_segments) > 0:
                        first_segment = final_segments[0]
                        first_segment.text = first_segment.text.lstrip(sep)

                if not accumulated_translation:
                    final_translation = final_translation.lstrip(sep)

                accumulated_text += final_transcript
                accumulated_translation += final_translation
                pipeline_output[stream_id]["text"] = accumulated_text
                pipeline_output[stream_id]["translation"] = accumulated_translation
                pipeline_output[stream_id]["segments"].extend(final_segments)

                # Record the text finalized in this step with the audio elapsed at finalization.
                if final_transcript:
                    delay = request_generator.get_elapsed_duration(stream_id)
                    pipeline_output[stream_id]["asr_segments"].append((final_transcript, delay))

                if self.nmt_enabled:
                    step_translation = step_output.current_step_translation
                    delay = request_generator.get_elapsed_duration(stream_id)
                    pipeline_output[stream_id]["translation_segments"].append((step_translation, delay))

        self.close_session()
        return pipeline_output
