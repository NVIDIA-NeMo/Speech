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

import copy

import numpy as np
import torch
from torch import Tensor

from nemo.collections.asr.inference.model_wrappers.cache_aware_asr_inference_wrapper import (
    CacheAwareASRInferenceWrapper,
)
from nemo.collections.asr.inference.streaming.state.cache_aware_rnnt_state import CacheAwareRNNTBeamStreamingState
from nemo.collections.asr.inference.utils.context_manager import CacheAwareContext
from nemo.collections.asr.inference.utils.per_stream_biasing import multi_biasing_ids_tensor_from_states
from nemo.collections.asr.models import EncDecHybridRNNTCTCModel, EncDecRNNTModel
from nemo.collections.asr.parts.mixins.streaming import StreamingEncoder
from nemo.collections.asr.parts.submodules.rnnt_malsd_batched_computer import ModifiedALSDBatchedRNNTComputer
from nemo.collections.asr.parts.submodules.transducer_decoding import (
    GreedyBatchedRNNTLabelLoopingComputer,
    GreedyBatchedTDTLabelLoopingComputer,
)
from nemo.collections.asr.parts.utils.batched_beam_decoding_utils import export_batched_beam_hyps_to_cpu_lists
from nemo.collections.asr.parts.utils.rnnt_utils import Hypothesis
from nemo.utils import logging

GREEDY_LABEL_LOOPING_COMPUTERS = (GreedyBatchedRNNTLabelLoopingComputer, GreedyBatchedTDTLabelLoopingComputer)


class CacheAwareRNNTInferenceWrapper(CacheAwareASRInferenceWrapper):
    """
    Provides a unified interface to work with Cache-Aware RNNT models.
    """

    decoder_type = 'rnnt'

    def __post_init__(self) -> None:
        """
        Additional post initialization step
        Checks if the model is a rnnt model and sets the decoding strategy to rnnt.
        """
        if not isinstance(self.asr_model, (EncDecRNNTModel, EncDecHybridRNNTCTCModel)):
            raise ValueError(
                "Provided model is not a RNNT type. You are trying to use a RNNT Inference with a non-RNNT model."
            )

        if not isinstance(self.asr_model.encoder, StreamingEncoder):
            raise NotImplementedError("Encoder of this model does not support streaming!")

        decoder_type = 'rnnt'
        if isinstance(self.asr_model, EncDecHybridRNNTCTCModel):
            self.asr_model.cur_decoder = decoder_type

        # reset the decoding strategy
        self.reset_decoding_strategy(decoder_type)
        self.set_decoding_strategy(decoder_type)

        # setup streaming parameters
        if self.asr_model.encoder.streaming_cfg is None:
            self.asr_model.encoder.setup_streaming_params()

        self.drop_extra_pre_encoded = self.get_drop_extra_pre_encoded()

        self._validate_prompt_support()

        # Must run before the model-wide cast so the copy keeps full-precision weights.
        self._setup_prompt_projection()

        self.cast_dtype = torch.float32 if self.use_amp else self.compute_dtype
        self.asr_model.to(self.cast_dtype)

    def get_blank_id(self) -> int:
        """
        Returns id of the blank token.
        Returns:
            (int) blank id for the model.
        """
        blank_id = len(self.asr_model.joint.vocabulary)
        return blank_id

    def get_vocabulary(self) -> list[str]:
        """
        Returns the list of vocabulary tokens.
        Returns:
            (list[str]) list of vocabulary tokens.
        """
        return self.asr_model.joint.vocabulary

    def encoder_step(
        self,
        processed_signal: Tensor,
        processed_signal_length: Tensor,
        context: CacheAwareContext,
        drop_extra_pre_encoded: int | None,
        keep_all_outputs: bool,
        drop_left_context: int | None = None,
        valid_out_len: int | None = None,
        prompt_vectors: Tensor | None = None,
        keep_all_outputs_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, CacheAwareContext]:
        """
        Run the cache-aware encoder for one streaming chunk. Decoder is NOT invoked.
        Args:
            processed_signal: (Tensor) input signal tensor.
            processed_signal_length: (Tensor) input signal length tensor.
            context: (CacheAwareContext) context object.
            drop_extra_pre_encoded: (int | None) number of extra pre-encoded frames to drop.
            keep_all_outputs: (bool) whether to keep all outputs or not.
            drop_left_context: (int | None) number of left context frames to drop.
            valid_out_len: (int | None) number of valid output frames.
            prompt_vectors: (Tensor | None) per-stream one-hot language prompts of shape [B, num_prompts].
            keep_all_outputs_mask: (Tensor | None) bool vector of shape [B] that keeps all outputs per stream, which
                serves a batch mixing last and non-last chunks; keep_all_outputs is ignored when it is given.
        Returns:
            (tuple[Tensor, Tensor, CacheAwareContext]) encoder output, encoder output lengths, and new context.
        """
        # a mask asks for a mixed batch: the encoder keeps every output and the per-stream
        # right context is trimmed afterwards by clamping the lengths, which the decoder honours
        per_sample_keep = keep_all_outputs_mask is not None
        (
            encoded,
            encoded_len,
            cache_last_channel,
            cache_last_time,
            cache_last_channel_len,
        ) = self.asr_model.encoder.cache_aware_stream_step(
            processed_signal=processed_signal,
            processed_signal_length=processed_signal_length,
            cache_last_channel=context.cache_last_channel,
            cache_last_time=context.cache_last_time,
            cache_last_channel_len=context.cache_last_channel_len,
            keep_all_outputs=True if per_sample_keep else keep_all_outputs,
            drop_extra_pre_encoded=drop_extra_pre_encoded,
        )
        new_context = CacheAwareContext(
            cache_last_channel=cache_last_channel,
            cache_last_time=cache_last_time,
            cache_last_channel_len=cache_last_channel_len,
        )

        if drop_left_context:
            # drop left context
            encoded = encoded[:, :, drop_left_context:]
            encoded_len = encoded_len - drop_left_context

        if per_sample_keep:
            # drop right context per stream as the encoder would for a scalar keep_all_outputs=False
            trim_len = valid_out_len or self.asr_model.encoder.streaming_cfg.valid_out_len
            if trim_len > 0:
                encoded_len = torch.where(keep_all_outputs_mask, encoded_len, torch.clamp(encoded_len, max=trim_len))
        elif valid_out_len and not keep_all_outputs:
            # drop right context if any
            encoded = encoded[:, :, :valid_out_len]
            encoded_len = torch.ones_like(encoded_len) * valid_out_len

        if prompt_vectors is not None:
            # Prompt injection is pointwise per time frame, so applying it after left/right-context
            # trimming is equivalent to applying it right after the encoder step, and cheaper.
            encoded = self._apply_prompt_vectors(encoded, prompt_vectors)

        return encoded, encoded_len, new_context

    def execute_step(
        self,
        processed_signal: Tensor,
        processed_signal_length: Tensor,
        context: CacheAwareContext,
        previous_hypotheses: list[Hypothesis] | None,
        drop_extra_pre_encoded: int | None,
        keep_all_outputs: bool,
        drop_left_context: int | None = None,
        valid_out_len: int | None = None,
        prompt_vectors: Tensor | None = None,
        keep_all_outputs_mask: Tensor | None = None,
    ) -> tuple[list[Hypothesis], CacheAwareContext]:
        """
        Executes a single streaming step.
        Args:
            processed_signal: (Tensor) input signal tensor.
            processed_signal_length: (Tensor) input signal length tensor.
            context: (CacheAwareContext) context object.
            previous_hypotheses: (list[Hypothesis] | None) list of previous hypotheses for RNNT decoding.
            drop_extra_pre_encoded: (int | None) number of extra pre-encoded frames to drop.
            keep_all_outputs: (bool) whether to keep all outputs or not.
            drop_left_context: (int | None) number of left context frames to drop.
            valid_out_len: (int | None) number of valid output frames.
            prompt_vectors: (Tensor | None) Optional prompt vectors of shape [B, num_prompts].
            keep_all_outputs_mask: (Tensor | None) bool vector of shape [B] that keeps all outputs per stream, which
                serves a batch mixing last and non-last chunks; keep_all_outputs is ignored when it is given.
        Returns:
            (tuple[list[Hypothesis], CacheAwareContext]) best hypothesis and new context.
        """
        encoded, encoded_len, new_context = self.encoder_step(
            processed_signal=processed_signal,
            processed_signal_length=processed_signal_length,
            context=context,
            drop_extra_pre_encoded=drop_extra_pre_encoded,
            keep_all_outputs=keep_all_outputs,
            drop_left_context=drop_left_context,
            valid_out_len=valid_out_len,
            prompt_vectors=prompt_vectors,
            keep_all_outputs_mask=keep_all_outputs_mask,
        )

        computer = getattr(self.asr_model.decoding.decoding, "decoding_computer", None)
        if isinstance(computer, GREEDY_LABEL_LOOPING_COMPUTERS) and not computer.record_all_steps:
            return self._label_looping_step(computer, encoded, encoded_len, previous_hypotheses), new_context

        # the pipeline reads tokens, timestamps and confidences, so the per-step text of the hypotheses is skipped
        with torch.inference_mode():
            best_hyp = self.asr_model.decoding.decoding(
                encoder_output=encoded, encoded_lengths=encoded_len, partial_hypotheses=previous_hypotheses
            )[0]
        return best_hyp, new_context

    def _label_looping_step(
        self,
        computer: GreedyBatchedRNNTLabelLoopingComputer | GreedyBatchedTDTLabelLoopingComputer,
        encoded: Tensor,
        encoded_len: Tensor,
        previous_hypotheses: list[Hypothesis | None] | None,
    ) -> list[Hypothesis]:
        """
        Decode one chunk with the greedy label-looping computer and extend the hypotheses of the streams in place.
        Args:
            computer: greedy label-looping decoding computer of the model.
            encoded: (Tensor) encoder output of shape [B, D, T].
            encoded_len: (Tensor) encoder output lengths of shape [B].
            previous_hypotheses: (list[Hypothesis | None] | None) hypotheses of the streams so far, None for a new stream.
        Returns:
            (list[Hypothesis]) hypotheses of the streams since their start; tokens and timestamps are lists.
        """
        batch_size = encoded.shape[0]
        if previous_hypotheses is None:
            previous_hypotheses = [None] * batch_size
        carries = [None if hyp is None else hyp.dec_state for hyp in previous_hypotheses]
        batched_state = None if all(c is None for c in carries) else computer.merge_to_batched_state(carries)

        multi_biasing_ids = None
        if computer.per_stream_biasing_enabled:
            multi_biasing_ids = np.full([batch_size], fill_value=-1)
            for i, hyp in enumerate(previous_hypotheses):
                if hyp is None or not hyp.has_biasing_request():
                    continue
                if hyp.biasing_cfg.multi_model_id is None:
                    logging.warning(f"Boosting tree requested in index {i}, not compiled, skipping")
                    continue
                multi_biasing_ids[i] = hyp.biasing_cfg.multi_model_id
            multi_biasing_ids = torch.from_numpy(multi_biasing_ids).to(device=encoded.device)

        with torch.inference_mode():
            batched_hyps, batched_state = computer(
                x=encoded.transpose(1, 2),
                out_len=encoded_len,
                prev_batched_state=batched_state,
                multi_biasing_ids=multi_biasing_ids,
            )
            carries = computer.split_batched_state(batched_state)

        lengths, tokens, timestamps, _, confidences = batched_hyps.get_data_without_blank()
        lengths = lengths[:batch_size].tolist()
        max_length = max(lengths)
        scores = batched_hyps.scores[:batch_size].tolist()
        # one host copy per field for the batch, instead of one tensor slice per stream
        tokens = tokens[:batch_size, :max_length].tolist()
        timestamps = timestamps[:batch_size, :max_length].tolist()
        if confidences is not None:
            confidences = confidences[:batch_size, :max_length].tolist()

        hyps = []
        for i, hyp in enumerate(previous_hypotheses):
            if hyp is None:
                hyp = Hypothesis(score=0.0, y_sequence=[])
            length = lengths[i]
            hyp.score += scores[i]
            hyp.y_sequence.extend(tokens[i][:length])
            hyp.timestamp.extend(timestamps[i][:length])
            if confidences is not None:
                if hyp.non_blank_step_confidence_precomputed is None:
                    hyp.non_blank_step_confidence_precomputed = []
                hyp.non_blank_step_confidence_precomputed.extend(confidences[i][:length])
            hyp.dec_state = carries[i]
            hyps.append(hyp)
        return hyps

    def malsd_stream_step(
        self,
        malsd_computer: ModifiedALSDBatchedRNNTComputer,
        states: list[CacheAwareRNNTBeamStreamingState],
        processed_signal: Tensor,
        processed_signal_length: Tensor,
        context: CacheAwareContext,
        drop_extra_pre_encoded: int | None,
        keep_all_outputs: bool,
        drop_left_context: int | None = None,
        valid_out_len: int | None = None,
        prompt_vectors: Tensor | None = None,
        keep_all_outputs_mask: Tensor | None = None,
    ) -> tuple[list[Hypothesis], CacheAwareContext]:
        """Cache-aware MALSD encode/decode step for one chunk."""
        if processed_signal.device != self.device:
            processed_signal = processed_signal.to(self.device)

        if processed_signal_length.device != self.device:
            processed_signal_length = processed_signal_length.to(self.device)

        carries = [state.hyp_decoding_state for state in states]
        if all(c is None for c in carries):
            batched_state = None
        else:
            batched_state = malsd_computer.merge_to_batched_state(carries)

        multi_biasing_ids = multi_biasing_ids_tensor_from_states(
            states,
            self.device,
            per_stream_biasing_enabled=malsd_computer.per_stream_biasing_enabled,
        )

        with (
            torch.amp.autocast(device_type=self.device_str, dtype=self.compute_dtype, enabled=self.use_amp),
            torch.inference_mode(),
            torch.no_grad(),
        ):
            processed_signal = processed_signal.to(self.cast_dtype)
            encoded, encoded_len, new_context = self.encoder_step(
                processed_signal=processed_signal,
                processed_signal_length=processed_signal_length,
                context=context,
                drop_extra_pre_encoded=drop_extra_pre_encoded,
                keep_all_outputs=keep_all_outputs,
                drop_left_context=drop_left_context,
                valid_out_len=valid_out_len,
                prompt_vectors=prompt_vectors,
                keep_all_outputs_mask=keep_all_outputs_mask,
            )
            encs_dim_last = encoded.transpose(1, 2).contiguous()

            best_batched_hyps, batched_state = malsd_computer(
                encs_dim_last, encoded_len, batched_state, multi_biasing_ids=multi_biasing_ids
            )

            chunk_tokens, chunk_timestamps, chunk_confidences, root_ptrs = export_batched_beam_hyps_to_cpu_lists(
                best_batched_hyps
            )
            beam_indices = best_batched_hyps.scores.argmax(dim=-1).detach().cpu().tolist()
            scores_cpu = best_batched_hyps.scores.detach().cpu()

            carry_items = malsd_computer.split_batched_state(batched_state)
            for b, (state, ct, cts, rp, best_hyp_idx, carry) in enumerate(
                zip(states, chunk_tokens, chunk_timestamps, root_ptrs, beam_indices, carry_items)
            ):
                state.append_chunk_beam_(
                    ct,
                    cts,
                    rp,
                    best_batched_hyps.beam_size,
                    best_hyp_idx,
                    chunk_confidences=(chunk_confidences[b] if chunk_confidences is not None else None),
                )
                state.hyp_decoding_state = carry

        hyps = [state.get_hypothesis(float(scores_cpu[b, beam_indices[b]].item())) for b, state in enumerate(states)]
        return hyps, new_context

    def stream_step(
        self,
        processed_signal: Tensor,
        processed_signal_length: Tensor,
        context: CacheAwareContext = None,
        previous_hypotheses: list[Hypothesis] | None = None,
        drop_extra_pre_encoded: int | None = None,
        keep_all_outputs: bool = False,
        drop_left_context: int | None = None,
        valid_out_len: int | None = None,
        prompt_vectors: Tensor | None = None,
        keep_all_outputs_mask: Tensor | None = None,
    ) -> tuple[list[Hypothesis], CacheAwareContext]:
        """
        Executes a single streaming step.
        Args:
            processed_signal: (Tensor) input signal tensor.
            processed_signal_length: (Tensor) input signal length tensor.
            context: (CacheAwareContext) context object.
            previous_hypotheses: (list[Hypothesis] | None) list of previous hypotheses for RNNT decoding.
            drop_extra_pre_encoded: (int | None) number of extra pre-encoded frames to drop.
            keep_all_outputs: (bool) whether to keep all outputs or not.
            drop_left_context: (int | None) number of left context frames to drop.
            valid_out_len: (int | None) number of valid output frames.
            prompt_vectors: (Tensor | None) Optional prompt vectors of shape [B, num_prompts].
            keep_all_outputs_mask: (Tensor | None) bool vector of shape [B] that keeps all outputs per stream, which
                serves a batch mixing last and non-last chunks; keep_all_outputs is ignored when it is given.
        Returns:
            (tuple[list[Hypothesis], CacheAwareContext]) best hypothesis and new context.
        """

        if processed_signal.device != self.device:
            processed_signal = processed_signal.to(self.device)

        if processed_signal_length.device != self.device:
            processed_signal_length = processed_signal_length.to(self.device)

        processed_signal = processed_signal.to(self.cast_dtype)

        if context is None:
            # create a dummy context
            context = CacheAwareContext()

        with (
            torch.amp.autocast(device_type=self.device_str, dtype=self.compute_dtype, enabled=self.use_amp),
            torch.inference_mode(),
            torch.no_grad(),
        ):

            best_hyp, new_context = self.execute_step(
                processed_signal,
                processed_signal_length,
                context,
                previous_hypotheses,
                drop_extra_pre_encoded,
                keep_all_outputs,
                drop_left_context,
                valid_out_len,
                prompt_vectors,
                keep_all_outputs_mask,
            )

        return best_hyp, new_context

    def _validate_prompt_support(self) -> None:
        """
        Sanity-check the prompt projection of a prompt-conditioned (multilingual) model at load time.

        ``_apply_prompt_vectors`` reimplements the model-side prompt injection so that per-stream
        prompts can be applied during batched cache-aware streaming. This check fails loudly if the
        upstream prompt scheme ever changes shape, instead of silently mis-conditioning the encoder.
        """
        model = self.asr_model
        if not getattr(model, "concat", False):
            return

        num_prompts = getattr(model, "num_prompts", None)
        prompt_kernel = getattr(model, "prompt_kernel", None)
        if not num_prompts or prompt_kernel is None:
            raise ValueError(
                "Model reports prompt conditioning (`concat=True`) but is missing "
                "`num_prompts` and/or `prompt_kernel`."
            )

        enc_hidden = model.cfg.get("model_defaults", {}).get("enc_hidden", None)
        first_linear = next((m for m in prompt_kernel.modules() if isinstance(m, torch.nn.Linear)), None)
        if enc_hidden is None or first_linear is None:
            return

        expected_in_features = int(num_prompts) + int(enc_hidden)
        if first_linear.in_features != expected_in_features:
            raise ValueError(
                f"Unexpected `prompt_kernel` input size: got {first_linear.in_features}, "
                f"expected num_prompts + enc_hidden = {expected_in_features}. The model's prompt "
                "scheme has changed and `_apply_prompt_vectors` needs to be updated to match."
            )

    def _setup_prompt_projection(self) -> None:
        """
        Hold a private float32 copy of the language-prompt projection.

        The one-hot language vector contributes a single unit-magnitude feature alongside
        ``enc_hidden`` encoder activations of much larger magnitude. In bfloat16 that contribution
        falls below the mantissa, the projection output becomes effectively language-independent,
        and decoding silently ignores the requested language. Running just this small MLP in
        float32 restores conditioning at negligible cost.

        A copy is used rather than casting ``asr_model.prompt_kernel`` in place: the model is
        shared, and a float32 submodule inside an otherwise bfloat16 model would break the
        model's own ``conformer_stream_step`` path with a dtype mismatch.
        """
        self._prompt_kernel = None
        if not getattr(self.asr_model, "concat", False):
            return
        self._prompt_kernel = copy.deepcopy(self.asr_model.prompt_kernel).float().to(self.device).eval()

    def _apply_prompt_vectors(self, encoded: Tensor, prompt_vectors: Tensor) -> Tensor:
        """
        Inject per-stream language prompts into the encoder output.

        Batched counterpart of the model-side ``PromptStreamingMixin._apply_prompt_to_encoded``
        (see ``nemo/collections/asr/parts/mixins/mixins.py``), which is the source of truth for this
        math. The mixin conditions a whole batch on one global language; cache-aware streaming
        batches independent streams, so each row needs its own prompt.
        Args:
            encoded: (Tensor) encoder output of shape [B, D, T].
            prompt_vectors: (Tensor) per-stream one-hot language prompts of shape [B, num_prompts].
        Returns:
            (Tensor) prompt-conditioned encoder output of shape [B, D, T].
        """
        model = self.asr_model
        if not getattr(model, "concat", False):
            raise ValueError("prompt_vectors were provided, but the ASR model does not support prompt conditioning.")

        batch_size = encoded.shape[0]
        if prompt_vectors.shape != (batch_size, model.num_prompts):
            raise ValueError(
                f"Expected prompt_vectors of shape {(batch_size, model.num_prompts)}, "
                f"got {tuple(prompt_vectors.shape)}."
            )

        encoded = encoded.transpose(1, 2)  # (B, D, T) -> (B, T, D)
        out_dtype = encoded.dtype

        # Project in float32 with autocast disabled, so the language signal is not
        # rounded away in low precision (see `_setup_prompt_projection`).
        prompt = prompt_vectors.to(dtype=torch.float32, device=encoded.device)
        prompt = prompt.unsqueeze(1).expand(-1, encoded.shape[1], -1)
        with torch.amp.autocast(device_type=self.device_str, enabled=False):
            encoded = self._prompt_kernel(torch.cat([encoded.float(), prompt], dim=-1))
        return encoded.to(out_dtype).transpose(1, 2)  # (B, T, D) -> (B, D, T)
