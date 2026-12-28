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
import math
import re
import socket
import warnings
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from datetime import timedelta
from typing import Any

import torch
import torch.distributed as dist
from lightning import Callback, LightningModule
from omegaconf import DictConfig, OmegaConf
from torch import Tensor
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard, register_fsdp_forward_method
from torch.distributed.tensor import DTensor, Partial, Replicate
from torch.distributed.tensor.parallel import loss_parallel
from transformers import GenerationConfig

from nemo.collections.common.prompts import PromptFormatter
from nemo.collections.common.tokenizers import AutoTokenizer
from nemo.collections.speechlm2.data.salm_dataset import left_collate_vectors
from nemo.collections.speechlm2.models.salm import _resolve_audios_in_prompt, replace_placeholders_and_build_targets
from nemo.collections.speechlm2.one_logger import SALMThroughputPolicy
from nemo.collections.speechlm2.parts.automodel_lora import ensure_lora_trainable, make_peft_config, maybe_install_lora
from nemo.collections.speechlm2.parts.encoder_chunking import encode_audio_with_optional_chunking
from nemo.collections.speechlm2.parts.gc import GarbageCollectionManager
from nemo.collections.speechlm2.parts.hf_hub import HFHubMixin
from nemo.collections.speechlm2.parts.mtp import (
    build_mtp_loss_fn,
    calculate_mtp_loss_with_per_depth,
    calculate_mtp_teacher_forced_agreement,
    compute_mtp_agreement_lengths,
    mtp_validation_forward,
    vocab_parallel_argmax,
)
from nemo.collections.speechlm2.parts.multispeaker import build_speaker_tokens, maybe_init_lss_loss
from nemo.collections.speechlm2.parts.optim_setup import configure_optimizers, is_frozen
from nemo.collections.speechlm2.parts.pretrained import (
    load_pretrained_automodel_llm,
    maybe_load_pretrained_models,
    setup_speech_encoder,
    update_perception_output_dim,
)
from nemo.core.classes.common import safe_instantiate
from nemo.core.neural_types import AudioSignal, LabelsType, LengthsType, MaskType, NeuralType
from nemo.core.utils.lightning_utils import read_batch
from nemo.lightning.callback_group import with_model_init_callbacks
from nemo.lightning.speech_throughput import register_throughput_policy
from nemo.utils import logging, logging_mode


@register_throughput_policy(SALMThroughputPolicy)
@with_model_init_callbacks
class SALMAutomodel(LightningModule, HFHubMixin):
    # Compute dtype of weights stored in another dtype (``trainer.strategy.param_storage_dtype``); None otherwise.
    _weight_compute_dtype: torch.dtype | None = None

    def __init__(self, cfg) -> None:
        assert isinstance(cfg, dict), (
            "You must pass the config to SALMAutomodel as a Python dict to support hyperparameter serialization "
            f"in PTL checkpoints (we got: '{type(cfg)=}')."
        )
        super().__init__()
        self.save_hyperparameters()
        self.cfg = DictConfig(cfg)
        self.audio_locator_tag = self.cfg.audio_locator_tag

        # Importing Automodel registers its config classes with HF AutoConfig, including model types that
        # Transformers lacks; the tokenizer below reads the LLM's config.json through AutoConfig.
        _import_automodel()

        tokenizer_src = self.cfg.get("tokenizer_path", None) or self.cfg.pretrained_llm
        self.tokenizer = AutoTokenizer(
            tokenizer_src,
            use_fast=True,
            trust_remote_code=self.cfg.get("trust_remote_code", False),
            pad_token=self.cfg.get("pad_token", None),
        )
        self.tokenizer.add_special_tokens({"additional_special_tokens": [self.audio_locator_tag]})
        self.speaker_token_ids = build_speaker_tokens(self.cfg.get("speaker_tokens", None), self.tokenizer)
        self.lss_loss = maybe_init_lss_loss(self.cfg.get("lss_loss", None), self.speaker_token_ids)
        self.llm = None  # populated by configure_model
        self.perception = None  # populated by configure_model
        self.ctc_timestamp = None
        if self.cfg.get('ctc_timestamp_artifact') is not None:
            from nemo.collections.speechlm2.parts.ctc_timestamp_checkpoint import CTCTimestampCheckpoint

            self.ctc_timestamp = CTCTimestampCheckpoint(self.cfg.ctc_timestamp_artifact)

        self._asr_chunk_balance = None
        self._asr_chunk_control_group = None
        self._use_fsdp = False
        self._use_tp = False
        self._weight_compute_dtype = None
        self._garbage_collection = GarbageCollectionManager(self.cfg.get("gc_every_steps", None))
        self._llm_num_loops: int | None = None  # this training step's loop count (see _llm_train_step_start)
        self._fused_linear_cross_entropy = None
        cross_entropy_backend = str(self.cfg.get("cross_entropy_backend", "eager"))
        if cross_entropy_backend not in ("eager", "fused_linear"):
            raise ValueError(
                "model.cross_entropy_backend must be 'eager' or 'fused_linear', " f"got {cross_entropy_backend!r}."
            )
        if cross_entropy_backend == "fused_linear":
            if self.lss_loss is not None:
                raise ValueError(
                    "model.cross_entropy_backend='fused_linear' is incompatible with model.lss_loss because "
                    "the training path deliberately does not materialize full logits."
                )
            from nemo_automodel.components.loss.linear_ce import FusedLinearCrossEntropy

            self._fused_linear_cross_entropy = FusedLinearCrossEntropy(ignore_index=-100, reduction="sum")

        if self.cfg.get("init_configure_model", False):
            self.configure_model()

    @property
    def device(self) -> torch.device:
        """Infer device from the LLM's parameters.

        ``LightningModule.device`` is set by the Trainer and defaults to CPU
        during standalone inference (no Trainer).  Override to query the actual
        parameter storage so that ``.to(self.device)`` works correctly for
        both regular and DTensor (FSDP2/distributed) parameters.
        """
        if self.llm is not None:
            p = next(self.llm.parameters(), None)
            if p is not None:
                return p._local_tensor.device if isinstance(p, DTensor) else p.device
        return super().device

    @property
    def _mtp_enabled(self) -> bool:
        """True when the MTP head is attached, regardless of how the model was loaded."""
        return getattr(getattr(self, "llm", None), "mtp", None) is not None

    @property
    def _mtp_num_depths(self) -> int:
        """Return the logical number of MTP prediction depths."""
        if not self._mtp_enabled:
            return 0
        mtp_config = getattr(self.llm, "mtp_config", None)
        if mtp_config is None:
            raise RuntimeError("The attached MTP head does not expose its logical depth through llm.mtp_config")
        return int(mtp_config.num_layers)

    @property
    def _context_parallel_size(self) -> int:
        """Return the configured context-parallel world size."""
        device_mesh = getattr(self, "_device_mesh", None)
        if device_mesh is None or "cp" not in (device_mesh.mesh_dim_names or ()):
            return 1
        return int(device_mesh["cp"].size())

    def _packed_token_alignment(self) -> int:
        """Multiple that packed LLM token counts are padded to.

        Transformer Engine FP8 GEMMs need the token count divisible by 16: the forward GEMM needs 8, and the
        weight-gradient GEMM uses the token count as its leading dimension, which cuBLASLt requires to be a multiple
        of 16.
        """
        te_fp8 = getattr(getattr(self.llm, "backend", None), "te_fp8", None)
        return 16 if te_fp8 is not None else 1

    @property
    def embed_tokens(self):
        """The LLM's input embedding layer (kept inside the LLM)."""
        if self.llm is None:
            return None
        return self.llm.get_input_embeddings()

    def _embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Embed token IDs using the LLM's embedding table.

        Uses ``F.embedding`` instead of calling the ``nn.Embedding`` module to
        avoid triggering FSDP2 pre-forward hooks (which lazily initialize the
        child before the root LLM module, causing a ``RuntimeError``).

        A sharded ``DTensor`` weight (FSDP2, optionally with tensor parallelism) is gathered whole first.
        """
        weight = self._in_compute_dtype(self.embed_tokens.weight)
        if isinstance(weight, DTensor):
            weight = self._gather_embedding_weight(weight)
        return torch.nn.functional.embedding(input_ids, weight)

    def _gather_embedding_weight(self, weight: DTensor) -> torch.Tensor:
        """Gather a sharded embedding weight whole, so that its gradient still reaches every shard correctly.

        FSDP2 does not reduce the gradient of a weight read outside the LLM's forward, so the gather does it:
        the gradient is summed over the data-parallel ranks, which embed different tokens, and averaged as FSDP2
        does. Tensor-parallel ranks embed the same tokens, so each keeps its own shard of the gradient.
        """
        if not (weight.requires_grad and torch.is_grad_enabled()):
            return weight.full_tensor()
        mesh = weight.device_mesh
        names = mesh.mesh_dim_names or (None,) * mesh.ndim
        data_size = math.prod(mesh.size(dim) for dim, name in enumerate(names) if name != "tp")
        dp_group = self._get_moe_dp_group()
        dp_size = dp_group.size() if dp_group is not None else 1
        if dp_size != data_size:
            raise NotImplementedError(
                "Training the LLM's input embedding needs its weight sharded over all data-parallel ranks "
                f"(data-parallel size {dp_size}, the weight's data-parallel shards {data_size}). Freeze the embedding "
                "or use FSDP2 on all data-parallel ranks."
            )
        if data_size == 1:
            return weight.full_tensor()
        full = weight.full_tensor(grad_placements=tuple(Replicate() if name == "tp" else Partial() for name in names))
        full.register_hook(lambda grad: grad / data_size)
        return full

    def _lm_head_weight(self) -> torch.Tensor:
        """The LM head's logit weight ``W`` (``logits = hidden @ W.T``), for fused linear CE.

        A head whose logits are not a plain projection by its ``weight`` (e.g. a learned per-token logit scale)
        provides ``W`` as ``logits_weight()``, with ``logits == hidden @ W.T``.
        """
        lm_head = self.llm.get_output_embeddings() if hasattr(self.llm, "get_output_embeddings") else None
        if lm_head is None:
            lm_head = self.llm.lm_head
        return lm_head.logits_weight() if hasattr(lm_head, "logits_weight") else lm_head.weight

    def _materialize_lm_weights(self, with_mtp: bool, dp_group) -> tuple[Tensor | None, Tensor | None]:
        """LM-head logit weights materialized for the fused main CE and the fused MTP loss: ``(main, mtp)``.

        When both losses are fused they share one materialization, so their gradients accumulate into one
        reduce-scatter. With eager main CE (the LM head is applied inside the forward) a fused MTP loss still gets
        the head's logit weight. With a separate parameter storage dtype, the stored weight is gathered first (its
        gradient is reduced in the storage dtype) and then cast to the compute dtype. ``None`` lets a loss use its
        own default.
        """
        main_materialize = getattr(getattr(self, "_fused_linear_cross_entropy", None), "materialize_lm_weight", None)
        mtp_materialize = getattr(getattr(self, "_mtp_loss_fn", None), "materialize_lm_weight", None)
        if not with_mtp or not callable(mtp_materialize):
            return None, None
        if callable(main_materialize):
            shared = self._in_compute_dtype(main_materialize(self._lm_head_weight(), grad_reduce_group=dp_group))
            return shared, shared
        return None, self._in_compute_dtype(mtp_materialize(self._lm_head_weight(), grad_reduce_group=dp_group))

    def _in_compute_dtype(self, weight: torch.Tensor) -> torch.Tensor:
        """Cast a weight that is read outside its module's forward to the compute dtype.

        With ``trainer.strategy.param_storage_dtype``, parameters are stored in another dtype than the compute dtype
        and cast to it inside their module's forward. The embedding table and the LM head weight used by the fused
        cross-entropy are read directly, so they get the same cast here. The cast keeps a sharded (``DTensor``)
        weight's placements, and gradients flow back to the stored dtype.
        """
        dtype = self._weight_compute_dtype
        return weight if dtype is None or weight.dtype == dtype else weight.to(dtype)

    @property
    def text_vocab_size(self):
        """Return the size of the text tokenizer."""
        return self.embed_tokens.num_embeddings

    @property
    def text_bos_id(self) -> int:
        return self.tokenizer.bos_id

    @property
    def text_eos_id(self) -> int:
        return self.tokenizer.eos_id

    @property
    def text_pad_id(self) -> int:
        pad_id = self.tokenizer.pad
        if pad_id is None:
            pad_id = self.tokenizer.unk_id
        if pad_id is None:
            warnings.warn(
                "the text tokenizer has no <pad> or <unk> tokens available, using id 0 for padding (this may lead to silent bugs)."
            )
            pad_id = 0
        return pad_id

    @property
    def audio_locator_tag_id(self) -> int:
        return self.tokenizer.token_to_id(self.audio_locator_tag)

    @property
    def token_equivalent_duration(self) -> float:
        """
        Returns the audio duration corresponding to a single frame/token at the output of ``self.perception``.
        """
        return self.perception.token_equivalent_duration

    @property
    def sampling_rate(self) -> int:
        return self.perception.preprocessor.featurizer.sample_rate

    def forward(
        self,
        input_embeds: Tensor,
        attention_mask: Tensor = None,
        cache=None,
        **llm_kwargs,
    ) -> dict[str, Tensor]:
        """
        Implements a fully offline forward pass through the entire model.
        The flow is the following:

        |speech and text embeddings| -> |llm| -> |lm_head| -> |token ids|

        ``llm_kwargs`` carries optional THD/packed-sequence metadata
        (``qkv_format``, ``cu_seqlens``, ``position_ids``, ``max_seqlen``)
        and CP-prepared MTP position IDs. ``mtp_embed_inputs`` is removed and
        passed through Automodel's positional per-depth embedding contract.
        These values are absent for the BSHD path.
        """
        # The embeddings already contain the audio and text inputs. Automodel
        # accepts input_ids=None for both padded BSHD and packed THD inputs.
        llm_input_ids = None

        mtp_embed_inputs = tuple(llm_kwargs.pop("mtp_embed_inputs", ()))
        llm_positional_args = (llm_input_ids, *mtp_embed_inputs) if mtp_embed_inputs else ()
        if not mtp_embed_inputs:
            llm_kwargs["input_ids"] = llm_input_ids
        use_fused_linear_ce = (
            self.training and getattr(self, "_fused_linear_cross_entropy", None) is not None and cache is None
        )
        if use_fused_linear_ce:
            llm_kwargs["output_hidden_states"] = True
            llm_kwargs["compute_logits"] = False

        backend = getattr(self.llm, "backend", None)
        te_fp8 = getattr(backend, "te_fp8", None)
        fp8_ctx = te_fp8.maybe_te_autocast() if te_fp8 is not None else nullcontext()
        with fp8_ctx:
            out = self.llm(
                *llm_positional_args,
                inputs_embeds=input_embeds,
                attention_mask=attention_mask,
                past_key_values=cache,
                use_cache=cache is not None,
                return_dict=True,
                **llm_kwargs,
            )
        if not isinstance(out, dict):
            # NeMo Automodel doesn't respect return_dict=True yet
            ans = {"logits": out}
        else:
            ans = {"logits": out['logits']}  # (B, T, text_vocab_size)
            if use_fused_linear_ce:
                hidden_states = out.get("hidden_states", None)
                if hidden_states is None:
                    raise RuntimeError("Fused linear CE requires the LLM to return final hidden states.")
                if isinstance(hidden_states, (list, tuple)):
                    hidden_states = hidden_states[-1]
                ans["hidden_states"] = hidden_states
            if cache is not None:
                ans["cache"] = out["past_key_values"]
            # MTP per-depth hidden states are returned when an MTP head is attached and
            # MTP computation is enabled for this forward (during training or explicitly
            # during validation).
            mtp_h = getattr(out, "mtp_per_depth_h", None)
            if mtp_h is not None:
                ans["mtp_per_depth_h"] = mtp_h
        return ans

    def _uses_parallel_expert_encoder(self) -> bool:
        """Whether the mounted perception encoder is a ``ParallelExpertEncoder``.

        During generation the PE encoder does its own context-preserving long-form
        windowing, so audio must reach it as one long sequence rather than pre-chunked.
        """
        from nemo.collections.asr.modules.parallel_expert_encoder import ParallelExpertEncoder

        return isinstance(getattr(self.perception, "encoder", None), ParallelExpertEncoder)

    @contextmanager
    def _perception_online_inference(self):
        """Let the PE encoder use its windowed long-form path for the enclosed block.

        :meth:`generate` is the only caller, and it always opens this. Training and
        validation reach the encoder through :meth:`prepare_inputs` and never do, because
        the windowed loop emits a number of collectives that tracks each rank's own audio
        length, which would deadlock a distributed step.
        """
        if not self._uses_parallel_expert_encoder():
            yield
            return
        with self.perception.encoder.online_inference():
            yield

    def _warn_parallel_expert_encoder_inference_chunking(self) -> None:
        if not self._uses_parallel_expert_encoder():
            return
        if self.cfg.get("encoder_chunk_size_seconds", None) is not None:
            warnings.warn(
                "SALMAutomodel.generate ignores encoder_chunk_size_seconds for ParallelExpertEncoder because "
                "the encoder owns its context-preserving long-form inference window.",
                stacklevel=2,
            )

    def prepare_inputs(self, batch: dict, *, include_mtp_inputs: bool = True):
        """
        Performs additional processing on the mini-batch collected from dataloader.
        Notably:
        * Convert source audio to speech representations. Long source audio is
          optionally time-chunked and recombined via ``parts.encoder_chunking``.
        * Convert target audio to target audio tokens.
        * Convert target text to embeddings.
        * Combine the input audio and target text embeddings.
        * Take care of any necessary slicing to align the shapes of source audio,
            target audio, and target token ids.

        Shared by training and validation, so a ParallelExpertEncoder always
        stays on its single-pass collective-safe path here. Generation opens the
        explicit online-inference scope. RTTM speaker targets are injected when
        present; missing or sentinel rows use the embedded Sortformer.

        include_mtp_inputs=False avoids constructing future-token tensors when
        validation cannot consume MTP outputs, such as under context parallelism.
        """
        from nemo.collections.speechlm2.parts.cp_helpers import (
            encode_audio_with_cp_distribution,
            get_cp_mesh,
            get_perception_fsdp_group,
        )

        device_mesh = getattr(self, "_device_mesh", None)
        spk_targets = batch.get("spk_targets", None)
        spk_target_lengths = batch.get("spk_target_length", None)
        spk_target_cu_seqlens = batch.get("spk_target_cu_seqlens", None)
        cp_mesh, _, _ = get_cp_mesh(device_mesh)
        fsdp_sync_group = get_perception_fsdp_group(device_mesh)
        packed_encoder_sequences = bool(self.cfg.get("packed_encoder_sequences", False))
        packed_encoder_cp = bool(self.cfg.get("packed_encoder_cp", False))
        audio_lens = batch["audio_lens"]
        audio_cu_seqlens = batch.get("audio_cu_seqlens")
        audios = batch.get("audios")
        if audios is None:
            audios = batch["packed_audio_samples"]

        # Source audio encoding. Input audio: (B, T_samples), audio embeddings: (B, T, H).
        # Routing uses valid targets for RTTM rows, a -1 sentinel for non-RTTM
        # training rows, and None when no batch targets exist.
        # PEE=true,  RTTM exists: Valid RTTM targets use chunking/CP and offline PEE fusion.
        # PEE=true,  RTTM absent: -1 rows use chunking/CP and offline PEE diarization.
        # PEE=false, RTTM absent: The regular encoder runs through optional chunking/CP without speaker targets.
        # PEE=false, RTTM exists: RTTM is ignored and the regular encoder runs through optional chunking/CP.
        # Audio-free batches must take the branch below, whose audio-presence all-reduce keeps FSDP ranks in step.
        uses_parallel_expert_encoder = self._uses_parallel_expert_encoder()
        audio_embs, dummy_audio_loss = encode_audio_with_cp_distribution(
            self.perception,
            audios,
            audio_lens,
            audio_cu_seqlens=audio_cu_seqlens,
            # A ParallelExpertEncoder applies this shared setting to both packed
            # post-stacking branches. Do not split its waveform a second time on
            # that path. Dense PEE execution retains the ordinary outer chunker.
            chunk_size_seconds=(
                None
                if uses_parallel_expert_encoder and packed_encoder_sequences
                else self.cfg.get("encoder_chunk_size_seconds", None)
            ),
            chunk_batch_size=(
                None
                if uses_parallel_expert_encoder and packed_encoder_sequences
                else self.cfg.get("encoder_chunk_batch_size", None)
            ),
            sampling_rate=self.sampling_rate,
            cp_mesh=cp_mesh,
            spk_targets=spk_targets if uses_parallel_expert_encoder else None,
            spk_target_lengths=spk_target_lengths if uses_parallel_expert_encoder else None,
            spk_target_cu_seqlens=spk_target_cu_seqlens if uses_parallel_expert_encoder else None,
            fsdp_sync_group=fsdp_sync_group,
            return_dummy_loss=True,
            sequence_packed=packed_encoder_sequences,
            packed_cp_gather=packed_encoder_cp,
        )
        target_ids_full = batch["input_ids"].where(batch["loss_mask"], -100)  # CrossEntropyLoss().ignore_index

        # Packed-sequence (THD) path — used for both training and validation when enabled.
        # Generate stays on the BSHD path (it doesn't go through prepare_inputs).
        if self.cfg.get("packed_sequences", False):
            from nemo.collections.speechlm2.parts.packed_sequences import prepare_packed_llm_inputs

            text_embs = []

            def embed_tokens(input_ids: torch.Tensor) -> torch.Tensor:
                text_embs.append(self._embed_tokens(input_ids))
                return text_embs[-1]

            ans = prepare_packed_llm_inputs(
                input_ids=batch["input_ids"],
                text_embs=None,
                audio_embs=audio_embs,
                target_ids=target_ids_full,
                padding_id=self.text_pad_id,
                placeholder_id=self.audio_locator_tag_id,
                device_mesh=device_mesh,
                mtp_num_depths=self._mtp_num_depths if include_mtp_inputs else 0,
                embed_tokens=embed_tokens,
                text_cu_seqlens=batch.get("text_cu_seqlens"),
                token_alignment=self._packed_token_alignment(),
            )
            ans["input_embeds"] = _keep_text_embedding_grad(ans["input_embeds"], text_embs)
            if dummy_audio_loss is not None:
                ans["dummy_audio_loss"] = dummy_audio_loss
            return ans

        input_ids_to_embed = torch.where(batch["input_ids"] == self.audio_locator_tag_id, 0, batch["input_ids"])
        text_embs = self._embed_tokens(input_ids_to_embed)
        input_embs, target_ids, attention_mask = replace_placeholders_and_build_targets(
            input_ids=batch["input_ids"],
            embeds=text_embs,
            padding_id=self.text_pad_id,
            placeholder_id=self.audio_locator_tag_id,
            replacements=audio_embs,
            target_ids=target_ids_full,
            # Automodel's padded-batch kernels (TE padding attention, Mamba) assume right padding.
            padding_side="right",
        )
        input_embs = _keep_text_embedding_grad(input_embs, [text_embs])
        input_embs = input_embs[:, :-1]
        # A position is a real input only if it has a next token: this drops each row's last token,
        # which is not always in the last column when rows are right-padded.
        attention_mask = attention_mask[:, :-1] & attention_mask[:, 1:]
        target_ids = target_ids[:, 1:]

        # BSHD path runs only when CP is inactive (the fit-start validator
        # rejects BSHD + CP > 1, see _validate_parallelism_compatibility).
        # Truncate the seq dim to be divisible by tp_size so sequence
        # parallelism doesn't reshape the input under us.
        if self._use_tp:
            tp_size = self.device_mesh["tp"].size()
            if (remainder := (input_embs.shape[1] - 1) % tp_size) != 0:
                input_embs = input_embs[:, :-remainder]
                attention_mask = attention_mask[:, :-remainder]
                target_ids = target_ids[:, :-remainder]

        ans = {
            "input_embeds": input_embs,
            "attention_mask": attention_mask,
            "target_ids": target_ids,
            "llm_kwargs": {},
        }
        if dummy_audio_loss is not None:
            ans["dummy_audio_loss"] = dummy_audio_loss
        return ans

    def on_fit_start(self) -> None:
        """Configure the DP-independent MoE auxiliary-loss backward scale."""
        self._validate_parallelism_compatibility()
        self._configure_moe_aux_loss_scaler()
        self._garbage_collection.on_fit_start()
        if self.cfg.get("balance_asr_encoder_chunks", False):
            self._setup_asr_chunk_balance()

    def configure_callbacks(self):
        callbacks = super().configure_callbacks()
        if self.cfg.get("balance_asr_encoder_chunks", False):
            callbacks.append(_ASRChunkBalanceCleanup())
        return callbacks

    def _setup_asr_chunk_balance(self) -> None:
        from nemo.collections.asr.modules.audio_preprocessing import AudioToMelSpectrogramPreprocessor
        from nemo.collections.asr.modules.parallel_expert_encoder import ParallelExpertEncoder
        from nemo.collections.asr.modules.transformer_encoder import TransformerEncoder
        from nemo.collections.asr.parts.packed_chunk_balance import PackedChunkBalance
        from nemo.collections.asr.parts.submodules.subsampling import FeatureStacking
        from nemo.collections.speechlm2.parts.cp_helpers import get_cp_mesh

        mesh = getattr(self, "_device_mesh", None)
        if mesh is None or "dp_shard" not in (mesh.mesh_dim_names or ()) or not self._use_fsdp:
            raise ValueError("ASR chunk balancing requires a node-local FSDP shard group.")
        if self._use_tp or get_cp_mesh(mesh)[1] != 1:
            raise ValueError("ASR chunk balancing requires tensor and context parallel sizes of one.")
        encoder = self.perception.encoder
        preprocessor = self.perception.preprocessor
        if (
            not self.cfg.get("packed_encoder_sequences", False)
            or not isinstance(encoder, ParallelExpertEncoder)
            or not isinstance(preprocessor, AudioToMelSpectrogramPreprocessor)
        ):
            raise ValueError("ASR chunk balancing requires a packed ParallelExpertEncoder with a log-mel frontend.")
        stack = getattr(encoder.asr_encoder, "pre_encode", None)
        stack = getattr(stack, "_checkpoint_wrapped_module", stack)
        chunk_frames = encoder._chunk_size_tokens(encoder.chunk_size_seconds)
        if (
            type(encoder.asr_encoder) is not getattr(TransformerEncoder, "__wrapped__", TransformerEncoder)
            or not isinstance(stack, FeatureStacking)
            or chunk_frames is None
            or not encoder.asr_encoder.supports_sequence_packed_output
            or encoder.asr_encoder.sync_max_audio_length
        ):
            raise ValueError(
                "ASR chunk balancing requires a packed TransformerEncoder with post-stacking chunking "
                "and sync_max_audio_length=False."
            )

        group = mesh["dp_shard"].get_group()
        ranks = dist.get_process_group_ranks(group)
        placements = [None] * dist.get_world_size()
        dist.all_gather_object(placements, (socket.gethostname(), ranks))
        for rank, (host, peers) in enumerate(placements):
            if len(peers) < 2 or rank not in peers or any(placements[peer] != (host, peers) for peer in peers):
                raise ValueError("ASR chunk balancing requires disjoint FSDP shard groups confined to one host each.")
        control_group = dist.new_group(
            ranks=ranks, backend="gloo", timeout=timedelta(minutes=5), use_local_synchronization=True
        )

        def frames_from_samples(lengths: Tensor) -> Tensor:
            return stack.compute_num_out_frames(preprocessor.featurizer.get_seq_len(lengths))

        try:
            self._asr_chunk_balance = PackedChunkBalance(group, control_group, frames_from_samples, chunk_frames)
        except BaseException:
            dist.destroy_process_group(control_group)
            raise
        self._asr_chunk_control_group = control_group

    def _close_asr_chunk_balance(self) -> None:
        planner, self._asr_chunk_balance = self._asr_chunk_balance, None
        control_group, self._asr_chunk_control_group = self._asr_chunk_control_group, None
        if planner is not None:
            try:
                planner.close()
            finally:
                if dist.is_initialized():
                    dist.destroy_process_group(control_group)

    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure=None) -> None:
        """Run the configured manual GC after each optimizer step."""
        super().optimizer_step(epoch, batch_idx, optimizer, optimizer_closure)
        self._garbage_collection.on_optimizer_step()

    def on_validation_start(self) -> None:
        """Reject unsupported parallel layouts for fit and standalone validation."""
        self._validate_parallelism_compatibility(check_backward=False)

    def on_test_start(self) -> None:
        """Reject unsupported parallel layouts for standalone testing."""
        self._validate_parallelism_compatibility(check_backward=False)

    def _validate_parallelism_compatibility(self, *, check_backward: bool = True) -> None:
        """Raise on known-incompatible THD/CP/backend configurations.

        Delegates to :func:`nemo.collections.speechlm2.parts.parallel.validate_parallelism_compatibility`
        with the runtime-derived values from this model's config and device mesh.
        """
        import os

        from nemo.collections.speechlm2.parts.parallel import installed_version, validate_parallelism_compatibility

        cp_size = 1
        tp_size = 1
        device_mesh = getattr(self, "_device_mesh", None)
        if device_mesh is not None:
            names = device_mesh.mesh_dim_names or ()
            if "cp" in names:
                cp_size = device_mesh["cp"].size()
            if "tp" in names:
                tp_size = device_mesh["tp"].size()

        attn_backend = self.cfg.get("automodel_backend", {}).get("attn", "te")
        nvte_fused_attn = os.environ.get("NVTE_FUSED_ATTN")
        device_capability = torch.cuda.get_device_capability() if torch.cuda.is_available() else None

        validate_parallelism_compatibility(
            packed_sequences=bool(self.cfg.get("packed_sequences", False)),
            cp_size=cp_size,
            attn_backend=attn_backend,
            nvte_fused_attn=nvte_fused_attn,
            device_capability=device_capability,
            check_backward=check_backward,
            te_version=installed_version("transformer-engine"),
            flash_attn_4_version=installed_version("flash-attn-4"),
        )
        mtp_cfg = self.cfg.get("mtp", None)
        mtp_enabled = mtp_cfg is not None and bool(mtp_cfg.get("enabled", False))
        if tp_size > 1 and mtp_enabled:
            raise ValueError(
                "SALMAutomodel MTP currently requires tp_size=1. The MTP head has no tensor-parallel plan, "
                "and fused MTP loss cannot materialize a TP-sharded LM-head weight with a DP-only "
                "gradient-reduction group."
            )

    def training_step(self, dataloader_iter):
        # ``dataloader_iter`` signature → Lightning selects
        # ``_DataLoaderIterDataFetcher`` (no prefetch) which is required for
        # bit-identical checkpoint resumption. See ``read_batch`` docstring.
        planner = self._asr_chunk_balance
        if planner is None:
            batch, batch_idx = read_batch(dataloader_iter, self)
            return self._training_step_batch(batch, batch_idx)

        def stage_chunk_plan(item):
            batch = item[0]
            planner.start(batch.get("audio_lens") if batch is not None else None)
            return item

        with self.perception.encoder.balance_asr_chunks(planner):
            try:
                batch, batch_idx = read_batch(map(stage_chunk_plan, dataloader_iter), self)
                return self._training_step_batch(batch, batch_idx)
            finally:
                planner.clear()

    def _llm_train_step_start(self) -> None:
        """Draw this step's recurrent loop count when the LLM has a loop schedule, and log it as ``num_loops``.

        A looped LLM with a loop schedule (e.g. Dory) runs a different number of recurrent loops at each step.
        Every training forward of the step then gets that count as ``num_loops``.
        """
        from nemo_automodel.components.training.loop_schedule import LoopScheduled

        self._llm_num_loops = None
        llm = _unwrap_compiled(getattr(self, "llm", None))
        if not isinstance(llm, LoopScheduled) or llm.loop_schedule is None:
            return
        if self._trainer is not None:
            step = int(self.trainer.global_step)
        else:  # outside a trainer (e.g. tests): count the calls
            step = getattr(self, "_llm_schedule_step", 0)
            self._llm_schedule_step = step + 1
        # Ranks that share a sequence through context parallelism must run the same number of loops.
        dp_group = self._get_moe_dp_group(include_cp=False)
        dp_rank, dp_size = (dp_group.rank(), dp_group.size()) if dp_group is not None else (0, 1)
        self._llm_num_loops = int(llm.loop_schedule(step, dp_rank, dp_size))
        self.log("num_loops", float(self._llm_num_loops), on_step=True, on_epoch=False, batch_size=1)

    def _compute_training_cross_entropy_sum(
        self,
        forward_outputs: dict[str, Tensor],
        target_ids: Tensor,
        dp_group,
        *,
        lm_weight: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        """Return local summed CE and optional full logits used by auxiliary losses.

        ``lm_weight`` may be a previously materialized regular tensor shared
        with the MTP loss. Supplying it avoids a second FSDP DTensor gather.
        """
        fused_linear_cross_entropy = getattr(self, "_fused_linear_cross_entropy", None)
        if fused_linear_cross_entropy is not None:
            hidden_states = forward_outputs.get("hidden_states", None)
            if hidden_states is None:
                raise RuntimeError("Fused linear CE requires final hidden states from forward().")
            if lm_weight is None:
                lm_weight = self._lm_head_weight()
                if self._weight_compute_dtype is not None:
                    # Gather the stored weight first (gradient reduction in the storage dtype), then cast.
                    materialize = getattr(fused_linear_cross_entropy, "materialize_lm_weight", None)
                    if callable(materialize):
                        lm_weight = materialize(lm_weight, grad_reduce_group=dp_group)
                    lm_weight = self._in_compute_dtype(lm_weight)
            loss_sum = fused_linear_cross_entropy(
                hidden_states,
                target_ids,
                lm_weight,
                grad_reduce_group=dp_group,
            )
            return loss_sum, None

        logits = forward_outputs["logits"]
        loss_sum = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            target_ids.reshape(-1),
            reduction="sum",
            ignore_index=-100,
        )
        return loss_sum, logits

    def _training_step_batch(self, batch: dict | None, batch_idx: int):
        self._current_batch_idx = batch_idx
        for m in (self.perception.preprocessor, self.perception.encoder, self.llm):
            if is_frozen(m):
                m.eval()

        self._log_training_batch_debug(batch, batch_idx)
        self._llm_train_step_start()
        if batch is None:
            batch = self._build_empty_training_batch()
        inputs = self.prepare_inputs(batch)
        self._record_training_stats(batch, inputs)
        llm_kwargs = dict(inputs.get("llm_kwargs", {}))
        if self._llm_num_loops is not None:
            llm_kwargs["num_loops"] = self._llm_num_loops
        forward_outputs = self(inputs["input_embeds"], attention_mask=inputs["attention_mask"], **llm_kwargs)
        num_frames = (inputs["target_ids"] != -100).long().sum()

        # Match Automodel's training recipe: normalize CE by the *global* token count across
        # the DP group rather than each rank's local count. With variable-length speech batches
        # a local normalizer makes every rank contribute a differently-scaled gradient, and
        # FSDP's gradient averaging doesn't recover the true global mean. All-reduce the
        # labeled-token count and scale the per-rank loss by ``dp_size`` so that FSDP's
        # gradient averaging yields ``sum(rank_CE_sum) / num_frames_global``.
        dp_group = self._get_moe_dp_group()
        dp_size = dp_group.size() if dp_group is not None else 1
        if dp_group is not None and dist.is_available() and dist.is_initialized():
            num_frames_global = num_frames.clone()
            dist.all_reduce(num_frames_global, op=dist.ReduceOp.SUM, group=dp_group)
        else:
            num_frames_global = num_frames
        num_frames_global = num_frames_global.clamp(min=1)

        # The main and MTP fused losses both consume the full LM-head weight
        # outside the owning FSDP module. Gather it once and share the regular
        # tensor so their gradients accumulate into one reduce-scatter graph.
        mtp_h = forward_outputs.get("mtp_per_depth_h", None)
        shared_lm_weight, mtp_lm_weight = self._materialize_lm_weights(mtp_h is not None, dp_group)

        with loss_parallel():
            loss_sum, logits = self._compute_training_cross_entropy_sum(
                forward_outputs,
                inputs["target_ids"],
                dp_group,
                lm_weight=shared_lm_weight,
            )
            loss = loss_sum * dp_size / num_frames_global
        if (dummy_audio_loss := inputs.get("dummy_audio_loss")) is not None:
            loss = loss + dummy_audio_loss

        # Latent speaker supervision loss (auxiliary, optional).
        if self.lss_loss is not None and num_frames > 0:
            if isinstance(logits, DTensor):
                logits = logits.full_tensor()
            log_probs = torch.nn.functional.log_softmax(logits.float(), dim=-1)
            loss = loss + self.lss_loss(log_probs=log_probs, labels=inputs["target_ids"])

        # Display the local per-token CE so logged values stay on the same scale as before
        # this fix. The gradient-carrying ``loss`` above is the globally-normalized quantity.
        with torch.no_grad():
            loss_display = loss_sum.detach() / num_frames.clamp(min=1)

        # Multi-Token Prediction auxiliary loss. Compute the aggregate and per-head losses
        # in one pass so WandB can show each MTP depth without repeating the expensive
        # lm_head + CE work. ``mtp_loss`` keeps the same meaning as before: the weighted
        # auxiliary loss added to the training objective after the DP-size correction.
        mtp_metrics = {}
        if mtp_h is not None:
            # Under packed THD multiple utterances share one token stream, so the
            # per-depth label roll must not predict the next sequence's first token
            # from the current sequence's last token. Pass cu_seqlens (empty/None for
            # BSHD, where each row is already a single sequence) so the loss derives
            # seq_idx and masks cross-sequence targets.
            mtp_per_depth_targets = inputs.get("mtp_per_depth_targets")
            mtp_cu_seqlens = (
                None if mtp_per_depth_targets is not None else inputs.get("llm_kwargs", {}).get("cu_seqlens")
            )
            with loss_parallel():
                mtp_loss_output = calculate_mtp_loss_with_per_depth(
                    self._mtp_loss_fn,
                    mtp_per_depth_targets=mtp_per_depth_targets,
                    mtp_per_depth_h=mtp_h,
                    labels=inputs["target_ids"],
                    model=self.llm,
                    scaling_factor=self._mtp_loss_scaling_factor,
                    num_label_tokens=num_frames_global,
                    grad_reduce_group=dp_group,
                    lm_weight=mtp_lm_weight,
                    cu_seqlens=mtp_cu_seqlens,
                    return_per_depth=True,
                )
                mtp_loss = mtp_loss_output.loss
                mtp_raw_loss_by_head = mtp_loss_output.per_depth_losses
            mtp_loss = dp_size * mtp_loss
            mtp_raw_loss_by_head = [dp_size * head_loss for head_loss in mtp_raw_loss_by_head]
            loss = loss + mtp_loss
            mtp_metrics["mtp_loss"] = mtp_loss.detach()
            for head_idx, head_loss in enumerate(mtp_raw_loss_by_head, start=1):
                mtp_metrics[f"mtp_loss_unscaled/head_{head_idx}"] = head_loss.detach()

        # Input embeds shape is (B, T, H) for BSHD or (T, H) for THD packed.
        input_embeds = inputs["input_embeds"]
        if input_embeds.dim() == 2:
            B, T = 1, input_embeds.shape[0]
        else:
            B, T = input_embeds.shape[:2]
        ans = {
            "loss": loss,
            "learning_rate": (
                torch.as_tensor(self.trainer.optimizers[0].param_groups[0]['lr'] if self._trainer is not None else 0)
            ),
            "batch_size": B,
            "sequence_length": T,
            "num_frames": num_frames.to(torch.float32),  # avoid warning
            "num_frames_global": num_frames_global.to(torch.float32),
            "target_to_input_ratio": num_frames / (B * T),
            "padding_ratio": (batch["input_ids"] != self.text_pad_id).long().sum() / batch["input_ids"].numel(),
        }
        # batch_size kwarg is required by Lightning when training_step uses
        # the ``dataloader_iter`` signature (it can't auto-infer otherwise).
        self.log("loss", loss_display, on_step=True, prog_bar=True, batch_size=B)
        if mtp_metrics:
            self.log("mtp_loss", mtp_metrics.pop("mtp_loss"), on_step=True, prog_bar=True, batch_size=B)
            self.log_dict(mtp_metrics, on_step=True, batch_size=B)
        self.log_dict({k: v for k, v in ans.items() if k != "loss"}, on_step=True, batch_size=B)
        if (packing_efficiency := batch.get("packing_efficiency")) is not None:
            self.log("packing_efficiency", packing_efficiency, on_step=True, batch_size=B)
        self.maybe_log_moe_metrics()
        return ans

    def _build_empty_training_batch(self) -> dict:
        """Return a tiny no-label batch for ranks whose local data was entirely skipped."""
        token_id = self.text_eos_id
        if token_id is None:
            token_id = self.text_bos_id
        if token_id is None:
            token_id = self.text_pad_id
        device = self.device
        packed_sequences = bool(self.cfg.get("packed_sequences", False))
        input_shape = (2,) if packed_sequences else (1, 2)
        input_ids = torch.full(input_shape, int(token_id), dtype=torch.long, device=device)
        if packed_sequences:
            return {
                "packed_audio_samples": torch.empty(0, dtype=torch.float32, device=device),
                "audio_cu_seqlens": torch.zeros(1, dtype=torch.long, device=device),
                "audio_lens": torch.empty(0, dtype=torch.long, device=device),
                "input_ids": input_ids,
                "loss_mask": torch.zeros_like(input_ids, dtype=torch.bool),
                "text_cu_seqlens": torch.tensor([0, 2], dtype=torch.long, device=device),
                "conversations": [],
            }
        return {
            "audios": torch.empty(0, dtype=torch.float32, device=device),
            "audio_lens": torch.empty(0, dtype=torch.long, device=device),
            "input_ids": input_ids,
            "loss_mask": torch.zeros_like(input_ids, dtype=torch.bool),
            "conversations": [],
        }

    def _log_training_batch_debug(self, batch: dict | None, batch_idx: int) -> None:
        cfg = getattr(self, "cfg", None)
        if cfg is None:
            return
        max_logged = int(cfg.get("debug_log_training_batches", 2) or 0)
        logged = getattr(self, "_debug_logged_training_batches", 0)
        if logged >= max_logged:
            return
        self._debug_logged_training_batches = logged + 1

        rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        if batch is None:
            logging.warning(
                "training_batch_debug "
                f"rank={rank} batch_idx={batch_idx} batch=None; using empty no-label fallback batch"
            )
            return

        def shape_of(key: str):
            value = batch.get(key)
            return tuple(value.shape) if torch.is_tensor(value) else None

        audio_lens = batch.get("audio_lens")
        if torch.is_tensor(audio_lens) and audio_lens.numel() > 0:
            lens = audio_lens.detach()
            audio_lens_min = int(lens.min().item())
            audio_lens_max = int(lens.max().item())
            audio_sec_max = audio_lens_max / float(self.sampling_rate)
        else:
            audio_lens_min = audio_lens_max = 0
            audio_sec_max = 0.0

        input_ids = batch.get("input_ids")
        nonpad_tokens = None
        if torch.is_tensor(input_ids):
            nonpad_tokens = int((input_ids != self.text_pad_id).long().sum().detach().cpu().item())

        loss_mask = batch.get("loss_mask")
        loss_tokens = None
        if torch.is_tensor(loss_mask):
            loss_tokens = int(loss_mask.long().sum().detach().cpu().item())

        logging.info(
            "training_batch_debug "
            f"rank={rank} batch_idx={batch_idx} "
            f"input_ids_shape={shape_of('input_ids')} audios_shape={shape_of('audios')} "
            f"packed_audio_samples_shape={shape_of('packed_audio_samples')} "
            f"audio_lens_min={audio_lens_min} audio_lens_max={audio_lens_max} "
            f"audio_sec_max={audio_sec_max:.2f} nonpad_tokens={nonpad_tokens} loss_tokens={loss_tokens} "
            f"spk_targets_shape={shape_of('spk_targets')} "
            f"encoder_chunk_size_seconds={self.cfg.get('encoder_chunk_size_seconds', None)} "
            f"encoder_chunk_batch_size={self.cfg.get('encoder_chunk_batch_size', None)}"
        )

    def _record_training_stats(self, batch: dict, inputs: dict) -> None:
        # Exact work counters consumed by training telemetry callbacks. In BSHD, the attention mask
        # counts every real LLM input position. In THD, packed input metadata must
        # come from pre-CP sequence lengths so CP/TP-local tensor shapes do not
        # over- or under-count the global batch.
        if inputs["attention_mask"] is not None:
            num_tokens = inputs["attention_mask"].long().sum()
        else:
            num_tokens = inputs["num_tokens"]
        text_cu_seqlens = batch.get("text_cu_seqlens")
        num_examples = batch["input_ids"].shape[0] if text_cu_seqlens is None else text_cu_seqlens.numel() - 1
        self._last_batch_num_tokens = num_tokens.detach() if torch.is_tensor(num_tokens) else int(num_tokens)
        self._last_batch_num_examples = int(num_examples)

    def on_validation_epoch_start(self) -> None:
        self._partial_val_loss_sums = defaultdict(list)
        self._partial_val_corrects = defaultdict(list)
        self._partial_val_num_frames = defaultdict(list)
        self._partial_val_lss = defaultdict(list)
        self._partial_val_mtp_correct = defaultdict(list)
        self._partial_val_mtp_valid = defaultdict(list)

    def on_validation_epoch_end(self) -> None:
        val_losses = []
        accuracies = []
        reduction_group = self._get_moe_dp_group()
        for name, vals in self._partial_val_loss_sums.items():
            loss_sum = torch.stack(vals).sum()
            correct = torch.stack(self._partial_val_corrects[name]).sum().to(loss_sum.dtype)
            num_frames = torch.stack(self._partial_val_num_frames[name]).sum().to(loss_sum.dtype)
            metric_sums = self._reduce_validation_metric_sums(
                torch.stack([loss_sum, correct, num_frames]), reduction_group
            )
            num_frames = metric_sums[2].clamp(min=1)
            val_loss = metric_sums[0] / num_frames
            val_acc = metric_sums[1] / num_frames

            self.log(f"val_loss_{name}", val_loss, on_epoch=True, sync_dist=True)
            val_losses.append(val_loss)

            self.log(f"val_acc_{name}", val_acc, on_epoch=True, sync_dist=True)
            accuracies.append(val_acc)

        self.log("val_loss", torch.stack(val_losses).mean(), on_epoch=True, sync_dist=True)
        self.log("val_acc", torch.stack(accuracies).mean(), on_epoch=True, sync_dist=True)

        if getattr(self, "lss_loss", None) is not None:
            lss_vals = []
            for name, vals in self._partial_val_lss.items():
                val_lss = torch.stack(vals).mean()
                self.log(f"val_lss_{name}", val_lss, on_epoch=True, sync_dist=True)
                lss_vals.append(val_lss)
            if lss_vals:
                self.log("val_lss", torch.stack(lss_vals).mean(), on_epoch=True, sync_dist=True)

        # Multi-Token Prediction teacher-forced agreement metrics. Each accumulated per-head
        # count is already a prefix count: depth k contributes only when every draft through
        # depth k agrees with verifier logits from the ground-truth-conditioned validation
        # forward. This is a cheap quality proxy, not speculative-decoding acceptance: exact
        # acceptance requires verifier forwards conditioned on each proposed draft prefix.
        if self._partial_val_mtp_correct:
            agreement_lengths = []
            for name in self._partial_val_mtp_correct:
                per_head, agreement_length = compute_mtp_agreement_lengths(
                    self._partial_val_mtp_correct[name],
                    self._partial_val_mtp_valid[name],
                    reduce_sums=lambda values: self._reduce_validation_metric_sums(values, reduction_group),
                )
                for head_idx, p in enumerate(per_head, start=1):
                    self.log(
                        f"val_mtp_teacher_forced_agreement_{name}/head_{head_idx}",
                        p,
                        on_epoch=True,
                        sync_dist=True,
                    )
                self.log(
                    f"val_mtp_teacher_forced_prefix_length_{name}", agreement_length, on_epoch=True, sync_dist=True
                )
                agreement_lengths.append(agreement_length)
            if agreement_lengths:
                self.log(
                    "val_mtp_teacher_forced_prefix_length",
                    torch.stack(agreement_lengths).mean(),
                    on_epoch=True,
                    sync_dist=True,
                )

        self._partial_val_loss_sums.clear()
        self._partial_val_corrects.clear()
        self._partial_val_num_frames.clear()
        self._partial_val_lss.clear()
        self._partial_val_mtp_correct.clear()
        self._partial_val_mtp_valid.clear()

    def _reduce_validation_metric_sums(self, metric_sums: Tensor, group) -> Tensor:
        if group is not None and dist.is_available() and dist.is_initialized():
            metric_sums = metric_sums.clone()
            dist.all_reduce(metric_sums, op=dist.ReduceOp.SUM, group=group)
        return metric_sums

    def validation_step(self, batch: dict, batch_idx: int):
        for name, dataset_batch in batch.items():
            if dataset_batch is None:
                continue  # some dataset is exhausted
            mtp_metrics_disabled_for_cp = self._mtp_enabled and self._context_parallel_size > 1
            inputs = self.prepare_inputs(
                dataset_batch,
                include_mtp_inputs=not mtp_metrics_disabled_for_cp,
            )
            if mtp_metrics_disabled_for_cp:
                logging.warning(
                    "MTP teacher-forced agreement metrics are disabled under context parallelism because "
                    "rank-local verifier predictions cannot be shifted across CP boundaries.",
                    mode=logging_mode.ONCE,
                )
            # Enable MTP only around the validation forward while keeping the model in eval mode.
            with mtp_validation_forward(self.llm, enabled=self._mtp_enabled and not mtp_metrics_disabled_for_cp):
                forward_outputs = self(
                    inputs["input_embeds"],
                    attention_mask=inputs["attention_mask"],
                    **inputs.get("llm_kwargs", {}),
                )
            num_frames = (inputs["target_ids"] != -100).long().sum()
            with loss_parallel():
                logits = forward_outputs["logits"]
                loss_sum = torch.nn.functional.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    inputs["target_ids"].reshape(-1),
                    reduction="sum",
                    ignore_index=-100,
                )

            if self.lss_loss is not None and num_frames > 0:
                lss_logits = logits.full_tensor() if isinstance(logits, DTensor) else logits
                log_probs = torch.nn.functional.log_softmax(lss_logits.float(), dim=-1)
                lss_val = self.lss_loss(log_probs=log_probs, labels=inputs["target_ids"])
                self._partial_val_lss[name].append(lss_val.detach())

            verifier_predictions = vocab_parallel_argmax(logits)
            preds = verifier_predictions.view(-1)
            refs = inputs["target_ids"].reshape(-1)
            preds = preds[refs != -100]
            refs = refs[refs != -100]
            correct = preds.eq(refs).sum()

            self._partial_val_loss_sums[name].append(loss_sum.detach())
            self._partial_val_corrects[name].append(correct.detach().to(loss_sum.dtype))
            self._partial_val_num_frames[name].append(num_frames.detach().to(loss_sum.dtype))

            # Multi-Token Prediction teacher-forced prefix agreement for each depth.
            mtp_h = forward_outputs.get("mtp_per_depth_h", None)
            if mtp_h is not None and not mtp_metrics_disabled_for_cp:
                mtp_cu_seqlens = inputs.get("llm_kwargs", {}).get("cu_seqlens")
                correct_by_head, valid_by_head = calculate_mtp_teacher_forced_agreement(
                    mtp_per_depth_h=mtp_h,
                    labels=inputs["target_ids"],
                    model=self.llm,
                    verifier_predictions=verifier_predictions,
                    cu_seqlens=mtp_cu_seqlens,
                )
                self._partial_val_mtp_correct[name].append(torch.stack(correct_by_head).detach().to(torch.int64))
                self._partial_val_mtp_valid[name].append(torch.stack(valid_by_head).detach().to(torch.int64))

    def on_test_epoch_start(self) -> None:
        return self.on_validation_epoch_start()

    def on_test_epoch_end(self) -> None:
        return self.on_validation_epoch_end()

    def test_step(self, *args: Any, **kwargs: Any):
        return self.validation_step(*args, **kwargs)

    def backward(self, *args, **kwargs):
        self._setup_moe_fsdp_sync()
        # Transformer Engine FP8 autocast is a forward-only context. Backward
        # precision and scaling state come from the recorded forward graph; a
        # fresh context here would update global amax bookkeeping twice.
        with loss_parallel():
            super().backward(*args, **kwargs)

    def _setup_moe_fsdp_sync(self):
        """Configure MoE FSDP gradient sync for gradient accumulation.

        When ``accumulate_grad_batches > 1``, disables gradient all-reduce and
        resharding on intermediate backward passes and re-enables them on the
        final backward before ``optimizer.step()``.  This avoids redundant
        communication during gradient accumulation.

        Delegates to the LLM's ``MoEFSDPSyncMixin`` methods.  No-op when the
        LLM lacks the mixin or gradient accumulation is not active.
        """
        if not self._use_fsdp or not hasattr(self.llm, 'prepare_for_grad_accumulation'):
            return
        acc = self.trainer.accumulate_grad_batches if self._trainer else 1
        if acc <= 1:
            return
        batch_idx = getattr(self, '_current_batch_idx', 0)
        is_final = (batch_idx + 1) % acc == 0 or (batch_idx + 1) == self.trainer.num_training_batches
        if is_final:
            self.llm.prepare_for_final_backward()
        else:
            self.llm.prepare_for_grad_accumulation()

    def configure_gradient_clipping(self, optimizer, gradient_clip_val, gradient_clip_algorithm=None):
        """Override Lightning's gradient clipping to handle mixed FSDP device meshes.

        With FSDP clipping enabled, a non-finite global norm raises a ``RuntimeError``
        before any gradients are rescaled.

        When automodel parallelizes the LLM, some parameters end up as DTensors
        on the ``(dp_replicate, dp_shard_cp)`` mesh while others may be on the
        flattened ``dp`` mesh.  PyTorch's ``clip_grad_norm_`` requires all norms
        to share the same mesh for ``torch.stack``.  We delegate to automodel's
        mesh-aware ``_clip_grad_norm_impl`` which groups parameters by
        ``(mesh_id, placements)`` and combines per-group norms as plain tensors.
        """
        if not self._use_fsdp or gradient_clip_val is None or gradient_clip_val <= 0:
            return super().configure_gradient_clipping(optimizer, gradient_clip_val, gradient_clip_algorithm)
        from nemo_automodel.components.training.utils import _clip_grad_norm_impl

        params = [p for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
        if params:
            _clip_grad_norm_impl(params, max_norm=gradient_clip_val, error_if_nonfinite=True)

    @torch.no_grad()
    def generate_ctc_timestamps(
        self,
        answer_tokens: torch.Tensor,
        audios: torch.Tensor,
        audio_lens: torch.Tensor,
        timestamp_inputs: Any,
    ) -> list[dict[str, Any]]:
        """Generate CTC word timestamps for a generated audio batch.

        Args:
            answer_tokens (torch.Tensor): Generated token IDs shaped ``(B, T_text)``.
            audios (torch.Tensor): Time-domain audio signals shaped ``(B, T_audio)``.
            audio_lens (torch.Tensor): Valid audio sample counts shaped ``(B,)``.
            timestamp_inputs (Any): Detached request-owned PEE encoder states and speaker probabilities.

        Returns:
            list[dict[str, Any]]: Timestamp alignment results for each batch item.
        """
        if not self._uses_parallel_expert_encoder():
            raise RuntimeError("CTC timestamp generation requires a ParallelExpertEncoder perception encoder.")
        if audios is None or audio_lens is None:
            raise ValueError("CTC timestamp generation requires audios and audio_lens.")
        if audios.shape[0] != answer_tokens.shape[0] or audio_lens.shape[0] != answer_tokens.shape[0]:
            raise ValueError("audios, audio_lens, and answer_tokens must have the same batch size.")

        alignment = getattr(self.perception.encoder, 'ctc_timestamp_alignment', None) or {}
        transcripts = [
            _decode_timestamp_transcript(
                self.tokenizer,
                tokens,
                special_token_ignored=alignment.get('special_token_ignored'),
                special_token_added=alignment.get('special_token_added'),
            )
            for tokens in answer_tokens
        ]
        audio_durations = [float(length) / self.sampling_rate for length in audio_lens.detach().cpu()]
        return self.perception.encoder.generate_ctc_timestamps(
            timestamp_inputs=timestamp_inputs,
            sot_transcripts=transcripts,
            audio_durations=audio_durations,
        )

    @torch.no_grad()
    def generate(
        self,
        prompts: list[list[dict[str]]] | torch.Tensor,
        audios: torch.Tensor = None,
        audio_lens: torch.Tensor = None,
        spk_targets: torch.Tensor = None,
        generation_config: GenerationConfig = None,
        enable_thinking: bool | None = None,
        generate_timestamps: bool = False,
        **generation_kwargs,
    ) -> torch.Tensor | dict[str, Any]:
        """
        Generate LLM answers given text or mixed text+audio prompts.

        Example 1. High-level API using ``prompts`` to provide both text and audio::

            >>> answer_ids = model.generate(
            ...    prompts=[
            ...        [
            ...             {
            ...                 "role": "user",
            ...                 "content": f"Transcribe the following: {model.audio_locator_tag}",
            ...                 "audio": ["path/to/audio.wav"],
            ...             }
            ...         ]
            ...    ],
            ...    max_new_tokens=128,
            ... )

        You may also include a ``transformers.GenerationConfig`` object to customize decoding strategy::

            >>> answer_ids = model.generate(..., generation_config=GenerationConfig(do_sample=True, num_beams=5))

        Example 2. Lower-level API, using ``prompts`` for the text part,
        and pre-loaded ``audio`` and ``audio_lens`` tensors::

            >>> answer_ids = model.generate(
            ...    prompts=[
            ...        [{"role": "user", "content": f"Transcribe the following: {model.audio_locator_tag}"}],
            ...        [{"role": "user", "content": f"Transcribe the following in Polish: {model.audio_locator_tag}"}],
            ...    ],
            ...    audios=audios,  # torch.Tensor, float32, of shape (batch, time)
            ...    audio_lens=audio_lens,  # torch.Tensor, int64, of shape (batch,)
            ...    max_new_tokens=128,
            ... )

        Example 3. Lower-level API, using pre-tokenized and pre-formatted ``prompts`` for the text part,
        and pre-loaded ``audio`` and ``audio_lens`` tensors::

            >>> answer_ids = model.generate(
            ...    prompts=prompts,  # torch.Tensor, int64, of shape (batch, num_tokens)
            ...    audios=audios,  # torch.Tensor, float32, of shape (batch, time)
            ...    audio_lens=audio_lens,  # torch.Tensor, int64, of shape (batch,)
            ...    max_new_tokens=128,
            ... )

        Inputs:
            prompts: batch of prompts Tensor or as list[dict] each in the following format
                [
                  # batch example id 0
                  [{"role": "user"}, "slots": {"message": f"Transcribe the following: {model.audio_locator_tag}"}]
                  # batch example id 1
                  [{"role": "user"}, "slots": {"message": f"Transcribe the following in Polish: {model.audio_locator_tag}"}]
                ]
                "role" is LLM-specific, you can pass multiple turns as well.
                If ``prompts`` is a Tensor, we assume it was already formatted in the relevant chat template
                and tokenized with the model's tokenizer.
            audios: Optional. Time-domain audio signal zero-padded batch of shape (B, T).
                The number of audios must correspond to the number of occurrences of <audio_locator_tag> in prompts.
                Each prompt can have multiple audios.
            audio_lens: Optional. Length of each audio example.
            spk_targets: Optional ``(B, T, n_spk)`` speaker-activity tensor (e.g. oracle / RTTM-derived
                diarization) injected into the perception encoder. Only effective when the mounted
                encoder is a ``ParallelExpertEncoder``; rows
                supplied here override its Sortformer prediction. When ``None`` (default), or for a
                row of ``-1``, the encoder predicts speaker activity itself.
            generation_config: Optional HuggingFace GenerationConfig object.
            enable_thinking: Optional prompt-formatter hint forwarded to ``encode_dialog``.
                Relevant for prompt formats that support thinking/reasoning mode.
            generate_timestamps: Return CTC timestamps together with answer IDs when true.
            generation_kwargs: Keyword arguments passed directly to the underlying LLM's ``generate`` method.
        """
        # Encode prompt dicts into int token ids.
        if isinstance(prompts, torch.Tensor):
            tokens = prompts.to(self.device)
        else:
            if (
                maybe_audio := _resolve_audios_in_prompt(prompts, sampling_rate=self.sampling_rate, device=self.device)
            ) is not None:
                assert (
                    audios is None and audio_lens is None
                ), "Audios cannot be provided via ``prompts`` and ``audios``/``audio_lens`` arguments simultaneously."
                audios, audio_lens = maybe_audio
            formatter = PromptFormatter.resolve(self.cfg.prompt_format)(self.tokenizer)
            formatter_kwargs = {}
            if enable_thinking is not None:
                formatter_kwargs["enable_thinking"] = enable_thinking
            tokens = left_collate_vectors(
                [formatter.encode_dialog(turns=prompt, **formatter_kwargs)["input_ids"] for prompt in prompts],
                padding_value=self.text_pad_id,
            ).to(self.device)
        if generation_config is None:
            generation_config = GenerationConfig(
                bos_token_id=self.text_bos_id,
                eos_token_id=self.text_eos_id,
                pad_token_id=self.text_pad_id,
            )
        if generate_timestamps and not self._uses_parallel_expert_encoder():
            raise RuntimeError("CTC timestamp generation requires a ParallelExpertEncoder perception encoder.")
        if generate_timestamps and audios is None:
            raise ValueError("CTC timestamp generation requires audio input.")

        timestamp_inputs = None
        if audios is not None:
            # Audio + text input for generation.
            # Prepare token embeddings and audio embeddings.
            tokens_to_embed = tokens.where(tokens != self.audio_locator_tag_id, 0)
            token_embeds = self._embed_tokens(tokens_to_embed)
            with self._perception_online_inference():
                if self._uses_parallel_expert_encoder():
                    # The PE encoder walks long-form audio window by window itself, so hand it
                    # the whole sequence: chunking here would nest a second windowing inside
                    # every chunk. Rows without RTTM get a streaming Sortformer prediction.
                    self._warn_parallel_expert_encoder_inference_chunking()
                    perception_outputs = self.perception(
                        input_signal=audios,
                        input_signal_length=audio_lens,
                        spk_targets=spk_targets,
                        return_ctc_timestamp_inputs=generate_timestamps,
                    )
                    if generate_timestamps:
                        audio_embeds, audio_embed_lens, timestamp_inputs = perception_outputs
                    else:
                        audio_embeds, audio_embed_lens = perception_outputs
                    audio_embeds = [emb[:emblen] for emb, emblen in zip(audio_embeds, audio_embed_lens)]
                else:
                    audio_embeds = encode_audio_with_optional_chunking(
                        self.perception,
                        audios,
                        audio_lens,
                        chunk_size_seconds=self.cfg.get("encoder_chunk_size_seconds", None),
                        sampling_rate=self.sampling_rate,
                    )
            # Insert audio embeddings into relevant positions in text embeddings.
            input_embeds, _, attention_mask = replace_placeholders_and_build_targets(
                input_ids=tokens,
                embeds=token_embeds,
                padding_id=self.text_pad_id,
                placeholder_id=self.audio_locator_tag_id,
                replacements=audio_embeds,
                target_ids=None,
            )
            answer_tokens = self.llm.generate(
                inputs_embeds=input_embeds,
                attention_mask=attention_mask,
                **generation_kwargs,
                generation_config=generation_config,
            )
        else:
            # Text-only generation — embed_tokens stays in LLM, HF generate uses it natively.
            attention_mask = tokens != self.text_pad_id
            answer_tokens = self.llm.generate(
                input_ids=tokens,
                attention_mask=attention_mask,
                **generation_kwargs,
                generation_config=generation_config,
            )
        if not generate_timestamps:
            return answer_tokens
        return {
            "answer_ids": answer_tokens,
            "timestamps": self.generate_ctc_timestamps(
                answer_tokens,
                audios,
                audio_lens,
                timestamp_inputs,
            ),
        }

    def setup_moe_options(self):
        """Apply MoE config overrides and enable load balance tracking.

        Must be called after ``self.llm`` is created.  Iterates over all Gate
        modules in the LLM and overrides their settings.  Also enables
        load balance tracking when ``moe_metrics.enabled`` is set.

        Safe no-op when the LLM has no Gate modules (non-MoE backbone).
        """
        from nemo_automodel.components.moe.layers import Gate

        aux_loss_coeff = self.cfg.get("aux_loss_coeff", 0.0)
        if aux_loss_coeff > 0:
            for module in self.llm.modules():
                if isinstance(module, Gate):
                    module.aux_loss_coeff = aux_loss_coeff

        train_gate = self.cfg.get("train_gate", False)
        if train_gate:
            for module in self.llm.modules():
                if isinstance(module, Gate):
                    module.train_gate = True
                    # An explicit Automodel freeze policy remains authoritative.
                    if self.cfg.get("automodel_freeze_config") is None:
                        module.weight.requires_grad_(True)
                        if module.bias is not None:
                            module.bias.requires_grad_(True)

        moe_metrics_cfg = self.cfg.get("moe_metrics", None)
        if moe_metrics_cfg is not None and moe_metrics_cfg.get("enabled", False):
            from nemo_automodel.components.moe.load_balance_metrics import enable_load_balance_tracking

            enable_load_balance_tracking(self.llm)

    def maybe_log_moe_metrics(self):
        """Collect and log MoE load balance metrics.

        All ranks must call this method (the all-reduce inside
        ``collect_expert_loads`` is collective).  Metrics are logged via
        Lightning's ``self.log_dict`` which respects ``log_every_n_steps``.
        """
        moe_metrics_cfg = self.cfg.get("moe_metrics", None)
        if moe_metrics_cfg is None or not moe_metrics_cfg.get("enabled", False):
            return

        interval = int(moe_metrics_cfg.get("every_steps", 100))
        if interval < 1:
            raise ValueError("moe_metrics.every_steps must be positive")
        step = int(self.global_step)
        if step % interval:
            return

        from nemo_automodel.components.moe.load_balance_metrics import (
            collect_expert_loads,
            compute_brief_metrics,
            compute_detailed_metrics,
        )

        dp_group = self._get_moe_dp_group()
        layer_loads = collect_expert_loads(self.llm, dp_group=dp_group)
        if not layer_loads:
            return

        # Routing counts are tiny, but the metric helpers perform reductions
        # and dtype conversions on the tensors' current device. At the end of
        # a packed training step the CUDA allocator can have effectively no
        # headroom, so even ``load.mean()`` may fail. The distributed
        # all-reduce above must happen on CUDA; after it completes, move the
        # detached metric payload to CPU before doing any reporting math.
        # Copy to CPU before converting dtype so ``.float()`` in the helper
        # cannot allocate a temporary CUDA tensor.
        layer_loads = {
            name: {
                **data,
                "expert_load": data["expert_load"].detach().to(device="cpu"),
                "aux_loss": (data["aux_loss"].detach().to(device="cpu") if data.get("aux_loss") is not None else None),
            }
            for name, data in layer_loads.items()
        }

        mode = moe_metrics_cfg.get("mode", "brief")
        top_k = moe_metrics_cfg.get("top_k_experts", 5)

        if mode == "detailed":
            detailed_every = moe_metrics_cfg.get("detailed_every_steps", None)
            if detailed_every is not None and step % detailed_every != 0:
                metrics = compute_brief_metrics(layer_loads, top_k=top_k)
            else:
                metrics = compute_detailed_metrics(layer_loads, top_k=top_k)
        else:
            metrics = compute_brief_metrics(layer_loads, top_k=top_k)

        # Lightning converts Python numbers to tensors on ``self.device``.
        # Keep the reporting path CPU-only after the all-reduce by supplying
        # explicit CPU scalar tensors to ``log_dict``.
        metrics = {name: torch.as_tensor(value, device="cpu", dtype=torch.float32) for name, value in metrics.items()}

        # ``batch_size=1`` is required when training_step uses the
        # ``dataloader_iter`` flavor: Lightning cannot infer the batch size
        # from the closure, and these MoE metrics are model-internal
        # aggregates (load fractions, top-k expert utilization), so the
        # per-call batch_size is just a logging-aggregation hint, not a true
        # sample count. Without it Lightning raises
        # ``MisconfigurationException`` on the very first training step.
        self.log_dict(metrics, on_step=True, batch_size=1)

    def _get_moe_dp_group(self, include_cp: bool = True):
        """Return the DP process group for MoE metrics all-reduce.

        Mirrors Automodel's ``_get_dp_group(include_cp=True)`` pattern: prefers
        the ``dp_cp`` submesh (includes context parallelism) for the broadest
        reduction, falling back to ``dp``. ``include_cp=False`` always returns ``dp``. ``dp`` and ``dp_cp`` are flattened
        submeshes registered in ``device_mesh._flatten_mapping`` — they are not
        in ``mesh_dim_names`` of the root mesh, so resolve them via
        ``get_flat_mesh`` (same helper Automodel's ``base_recipe`` uses).

        Returns ``None`` when no device mesh is available (e.g. DDP training),
        causing ``collect_expert_loads`` to skip all-reduce (rank-local view).
        """
        device_mesh = getattr(self, "_device_mesh", None)
        if device_mesh is None:
            return None
        from nemo_automodel.components.distributed.mesh_utils import get_flat_mesh

        try:
            if include_cp and "cp" in device_mesh.mesh_dim_names and device_mesh["cp"].size() > 1:
                return get_flat_mesh(device_mesh, "dp_cp").get_group()
            return get_flat_mesh(device_mesh, "dp").get_group()
        except KeyError:
            return None

    def _configure_moe_aux_loss_scaler(self) -> None:
        """Use Automodel's DP-independent MoE aux-loss backward scale.

        ``MoEAuxLossAutoScaler`` multiplies aux-loss-derived gradients by
        ``main_loss_backward_scale`` during backward. Automodel normalizes this
        scale over model microbatches and no longer compensates for DP size; for
        SALM's one-forward, non-PP training step the correct scale is therefore
        one. Multiplying by DP size over-weights the router loss.

        No-op when ``nemo_automodel`` isn't available (non-MoE builds).
        """
        try:
            from nemo_automodel.components.moe.megatron.moe_utils import MoEAuxLossAutoScaler
        except ImportError:
            return
        MoEAuxLossAutoScaler.main_loss_backward_scale = torch.tensor(1.0)

    def configure_optimizers(self):
        from nemo_automodel.components.optim.hypersphere import UnitHypersphereWeights, register_hypersphere_projection

        ans = configure_optimizers(self)
        llm = _unwrap_compiled(self.llm)
        if isinstance(llm, UnitHypersphereWeights):
            # nGPT-style LLMs keep these weights at unit norm: every optimizer step ends by projecting them back.
            register_hypersphere_projection(ans["optimizer"], llm)
        return ans

    def _apply_mtp_training_mode(self, training_mode: str) -> None:
        """Apply the optimizer-facing parameter policy for an MTP run.

        ``joint`` preserves the recipe's ordinary freeze policy while making
        its documented ``llm.mtp`` keep rule wrapper-aware. ``head_only``
        freezes every parameter outside ``llm.mtp`` and guarantees that the
        head wins over any user-supplied ``freeze_params`` expression. The
        latter is intentionally strict: speech encoder, modality adapter,
        backbone, embeddings, and LM head all remain fixed.

        This runs after model/checkpoint setup so loading is unaffected, and
        before Lightning constructs the optimizer.
        """
        if training_mode not in {"joint", "head_only"}:
            return
        if not self._mtp_enabled:
            if training_mode == "head_only":
                raise RuntimeError("MTP training_mode='head_only' requires an attached MTP head.")
            return

        # freeze_and_subset applies recipe regexes when configure_optimizers is
        # called. Resolve the live module path so wrappers such as torch.compile
        # (``_orig_mod``), DDP, or PEFT cannot cause a broad ``^llm\\..+$`` rule
        # to remove the one parameter namespace that head-only mode promises to train.
        mtp_module = self.llm.mtp
        mtp_module_name = next((name for name, module in self.named_modules() if module is mtp_module), None)
        if not mtp_module_name:
            raise RuntimeError("Could not resolve the attached MTP module's parameter namespace.")
        keep_pattern = rf"^{re.escape(mtp_module_name)}\..+$"
        if "prevent_freeze_params" not in self.cfg:
            self.cfg.prevent_freeze_params = []

        if training_mode == "joint":
            canonical_keep_pattern = r"^llm\.mtp\..+$"
            if canonical_keep_pattern in self.cfg.prevent_freeze_params:
                if keep_pattern not in self.cfg.prevent_freeze_params:
                    self.cfg.prevent_freeze_params.append(keep_pattern)
            return

        mtp_param_ids = {id(param) for param in mtp_module.parameters()}
        if not mtp_param_ids:
            raise RuntimeError("MTP training_mode='head_only' found an MTP module with no parameters.")
        for param in self.parameters():
            param.requires_grad_(id(param) in mtp_param_ids)

        if keep_pattern not in self.cfg.prevent_freeze_params:
            self.cfg.prevent_freeze_params.append(keep_pattern)

        trainable = sum(param.numel() for param in self.llm.mtp.parameters() if param.requires_grad)
        logging.info(f"MTP training mode=head_only: trainable MTP parameters={trainable}; all others frozen")

    def configure_model(
        self,
        distributed_setup=None,
        activation_checkpointing_perception: bool | None = None,
        perception_fsdp_wrap_asr_layers: bool | None = None,
        perception_mixed_precision=None,
    ) -> None:
        if distributed_setup is None and self._trainer is not None:
            distributed_setup = getattr(self._trainer.strategy, "distributed_setup", None)
        if distributed_setup is None:
            distributed_setup = getattr(self, "_distributed_setup", None)

        device_mesh = None
        if distributed_setup is not None:
            self._distributed_setup = distributed_setup
            device_mesh = distributed_setup.mesh_context.device_mesh
            self._device_mesh = device_mesh
            self._moe_mesh = distributed_setup.mesh_context.moe_mesh
        else:
            device_mesh = getattr(self, "_device_mesh", None)

        # Derive dtype from trainer precision (e.g. "bf16-flash" -> bfloat16).
        dtype = torch.float32
        if self._trainer is not None:
            precision = str(self._trainer.precision)
            if "bf16" in precision:
                dtype = torch.bfloat16
            elif "16" in precision:
                dtype = torch.float16
        elif hasattr(self.cfg, 'torch_dtype') and self.cfg.torch_dtype is not None:
            td = self.cfg.torch_dtype
            dtype = getattr(torch, td) if isinstance(td, str) else td
        # ``trainer.strategy.param_storage_dtype`` (e.g. float32) stores the parameters in another dtype than the
        # compute dtype above; FSDP2's mixed-precision policies cast them for computation. The strategy validates
        # the precision and FSDP2 settings this requires. Without a trainer (inference, export) it does not apply.
        storage_dtype = dtype
        if self._trainer is not None:
            storage_dtype = getattr(self._trainer.strategy, "param_storage_dtype", None) or dtype
        separate_storage = storage_dtype != dtype
        if separate_storage and (device_mesh is None or not _llm_is_fsdp2_sharded(device_mesh)):
            # Without FSDP2 sharding (e.g. one rank) Automodel applies no mixed-precision policy to the LLM, so its
            # parameters would compute in the storage dtype.
            raise ValueError(
                "trainer.strategy.param_storage_dtype needs the LLM sharded by FSDP2 (more than one data-parallel "
                "rank under AutomodelParallelStrategy); it is not supported on a single rank."
            )
        if separate_storage:
            if perception_mixed_precision is None:
                llm_policy = getattr(getattr(self._trainer.strategy, "distributed_config", None), "mp_policy", None)
                perception_mixed_precision = MixedPrecisionPolicy(
                    param_dtype=dtype,
                    reduce_dtype=getattr(llm_policy, "reduce_dtype", None) or torch.float32,
                    cast_forward_inputs=False,
                )
            self._weight_compute_dtype = dtype

        if activation_checkpointing_perception is None and self._trainer is not None:
            activation_checkpointing_perception = getattr(
                self._trainer.strategy, "activation_checkpointing_perception", None
            )
        if activation_checkpointing_perception is None:
            activation_checkpointing_perception = False
        if perception_fsdp_wrap_asr_layers is None and self._trainer is not None:
            perception_fsdp_wrap_asr_layers = getattr(self._trainer.strategy, "perception_fsdp_wrap_asr_layers", None)
        if perception_fsdp_wrap_asr_layers is None:
            perception_fsdp_wrap_asr_layers = False
        if distributed_setup is not None and distributed_setup.mesh_context.pp_size > 1:
            raise NotImplementedError("SALMAutomodel does not support pipeline parallelism yet.")

        automodel_kwargs = {}
        if distributed_setup is not None:
            automodel_kwargs["distributed_setup"] = distributed_setup

        # When LoRA is configured and we have a device_mesh, pass peft_config
        # through automodel so LoRA is applied before FSDP2 sharding (handles
        # meta-device init correctly).
        peft_config = make_peft_config(self.cfg.lora) if "lora" in self.cfg else None
        if peft_config is not None and device_mesh is not None:
            automodel_kwargs["peft_config"] = peft_config

        # Pass compile_config through to automodel for torch.compile support.
        compile_cfg = self.cfg.get("compile", None)
        if compile_cfg is not None:
            from nemo_automodel.components.utils.compile_utils import CompileConfig

            compile_dict = dict(compile_cfg)
            automodel_kwargs["compile_config"] = CompileConfig(**compile_dict)

        pretrained_weights = self.cfg.get("pretrained_weights", True)
        pretrained_llm_weights = self.cfg.get("pretrained_llm_weights", pretrained_weights)
        pretrained_asr_weights = self.cfg.get("pretrained_asr_weights", pretrained_weights)
        # Pass backend through to automodel — lets YAML pick attn/linear/rms_norm/MoE
        # dispatcher backends (e.g. set attn=sdpa to bypass TransformerEngine).
        backend_cfg = self.cfg.get("automodel_backend", None)
        if backend_cfg is not None:
            from nemo_automodel.components.models.common import BackendConfig

            automodel_kwargs["backend"] = BackendConfig(**OmegaConf.to_container(backend_cfg, resolve=True))

        # Pin the SDPA kernel used by attn=sdpa (e.g. [flash_attention] to force FA2
        # and error out if unavailable). Accepts strings; resolved by automodel.
        sdpa_method = self.cfg.get("sdpa_method", None)
        if sdpa_method is not None:
            automodel_kwargs["sdpa_method"] = list(OmegaConf.to_container(sdpa_method, resolve=True))

        # Multi-Token Prediction (MTP): load the checkpoint config first and add a
        # missing/replacement head definition before model construction. Automodel can
        # then initialize, EP/FSDP-shard, activation-checkpoint, and compile the MTP
        # sublayers together with the backbone. Native checkpoint MTP config is kept by
        # default; set replace_existing_head=true to use the recipe's head definition.
        mtp_cfg = self.cfg.get("mtp", None) or {}
        mtp_requested = mtp_cfg.get("enabled", False)
        retain_native_mtp = bool(self.cfg.get("retain_native_mtp", False))
        if retain_native_mtp and mtp_requested:
            raise ValueError("retain_native_mtp cannot be combined with auxiliary MTP training")
        mtp_training_mode = str(mtp_cfg.get("training_mode", "joint")) if mtp_requested else "disabled"
        if mtp_requested and mtp_training_mode not in {"joint", "head_only"}:
            raise ValueError(
                f"Unknown mtp.training_mode {mtp_training_mode!r}; expected 'joint' or 'head_only' when MTP is enabled"
            )
        logging.info(f"MTP training mode={mtp_training_mode}")
        mtp_construct = mtp_requested or retain_native_mtp
        if mtp_construct:
            # MTP supports both BSHD and packed THD. For THD the MTP loss must
            # receive cu_seqlens so target rolling is masked at packed sequence
            # boundaries (see training_step); the MTP sublayers already get the
            # THD context (qkv_format/cu_seqlens/seq_idx) from the model forward.
            self._mtp_loss_scaling_factor = float(mtp_cfg.get("loss_scaling_factor", 0.1)) if mtp_requested else 0.0
            if mtp_requested:
                self._mtp_loss_fn = build_mtp_loss_fn()
            requested_depth = int(mtp_cfg.get("num_nextn_predict_layers", 1))
            use_repeated_layer = bool(mtp_cfg.get("use_repeated_layer", False))
            # HF/vLLM exports describe physical layers. A repeated MTP head has one
            # physical layer even when it performs multiple logical prediction steps.
            physical_depth = 1 if use_repeated_layer else requested_depth
            if mtp_requested:
                # Retention preserves the checkpoint's head or its absence; only
                # auxiliary MTP training may create or replace a head.
                automodel_kwargs["mtp_config_overrides"] = {
                    "num_nextn_predict_layers": physical_depth,
                    "mtp_hybrid_override_pattern": str(mtp_cfg.get("hybrid_override_pattern", "*")),
                    "mtp_layers_block_type": None,
                }
                automodel_kwargs["replace_mtp_config"] = bool(mtp_cfg.get("replace_existing_head", False))
            automodel_kwargs["mtp_loss_scaling_factor"] = self._mtp_loss_scaling_factor
            if use_repeated_layer:
                # HF exports contain the physical depth so their state dict has the
                # same number of layers on reload. Restore the logical iteration count
                # from the SpeechLM config when constructing that physical head.
                automodel_kwargs["num_nextn_predict_layers"] = requested_depth
                automodel_kwargs["mtp_use_repeated_layer"] = True
        elif not retain_native_mtp:
            # Some checkpoints (including Nemotron-3.5 Lightning) ship a native
            # MTP head in config.json. Explicitly override its depth to zero so
            # users who omit the block or set ``mtp.enabled: false`` do not pay
            # the MTP memory/compute cost during SpeechLM fine-tuning.
            automodel_kwargs["num_nextn_predict_layers"] = 0

        if self.cfg.get("automodel_freeze_config") is not None:
            from nemo_automodel.components.utils.model_utils import parse_freeze_config

            automodel_kwargs["freeze_config"] = parse_freeze_config(
                OmegaConf.to_container(self.cfg.automodel_freeze_config, resolve=True)
            )

        extra_automodel_kwargs = self.cfg.get("automodel_kwargs", None)
        if extra_automodel_kwargs:
            # Extra NeMoAutoModelForCausalLM arguments, e.g. a native Automodel LLM's constructor options or HF config
            # fields; Automodel routes each key. Keys this class sets from its own config cannot be overridden here.
            # A value with `_target_` is built into that object. Automodel must be imported first so its classes
            # can be found.
            _import_automodel()
            extra_automodel_kwargs = safe_instantiate(extra_automodel_kwargs, _convert_="all")
            reserved = set(automodel_kwargs) | {"pretrained_weights", "dtype", "trust_remote_code"}
            clash = sorted(reserved & set(extra_automodel_kwargs))
            if clash:
                raise ValueError(f"model.automodel_kwargs cannot set {clash}: SALMAutomodel sets them itself.")
            automodel_kwargs.update(extra_automodel_kwargs)

        self.llm = load_pretrained_automodel_llm(
            self.cfg.pretrained_llm,
            pretrained_weights=pretrained_llm_weights,
            dtype=storage_dtype,
            trust_remote_code=self.cfg.get("trust_remote_code", False),
            **automodel_kwargs,
        )
        if mtp_construct and use_repeated_layer:
            # Automodel consumes constructor kwargs that match HF config fields,
            # so the logical iteration count above temporarily overwrites the
            # serialized depth. The built MTPConfig retains that logical count;
            # restore the HF config to the one physical layer saved in the state dict.
            self.llm.config.num_nextn_predict_layers = physical_depth
        if not mtp_requested and not retain_native_mtp:
            # The constructor override suppresses a checkpoint-native MTP module but does
            # not mutate the HF config. Keep the serialized config consistent with the
            # actual state dict so conversion/reload does not recreate a missing head.
            self.llm.config.num_nextn_predict_layers = 0

        if mtp_requested and not self._mtp_enabled:
            raise RuntimeError("MTP is enabled but Automodel did not construct an MTP head from the configured model.")
        if not mtp_requested and not retain_native_mtp and self._mtp_enabled:
            raise RuntimeError("MTP is disabled but the loaded LLM still has an MTP head attached.")

        # Apply MoE options (aux_loss_coeff override, load balance tracking)
        self.setup_moe_options()

        # Create perception module (must happen after LLM so output_dim matches)
        setup_speech_encoder(self, pretrained_weights=pretrained_asr_weights)

        # Fix projection dim for pretrained_weights=False (config output_dim may not match LLM)
        update_perception_output_dim(self)

        # Apply LoRA adapters to the LLM.
        # When device_mesh is set, LoRA was already applied inside automodel's
        # from_pretrained (before sharding).  Otherwise, apply it now.
        if peft_config is not None and device_mesh is None:
            maybe_install_lora(self)
        elif peft_config is not None:
            # LoRA was applied by automodel; still need to ensure the
            # prevent_freeze_params pattern is set for configure_optimizers.
            ensure_lora_trainable(self)

        # Select storage dtypes before FSDP2 captures parameter identities.
        # Without an explicit freeze policy, preserve the existing SFT defaults.
        perception_freeze_config = self.cfg.get("perception_freeze_config")
        if perception_freeze_config is None:
            if separate_storage:
                # Parameters keep the storage dtype; floating buffers (e.g. mel filterbanks) are not cast by FSDP2,
                # so they take the compute dtype directly.
                self.perception.to(dtype=storage_dtype)
                for module in self.perception.modules():
                    for name, buffer in module._buffers.items():
                        if buffer is not None and buffer.is_floating_point():
                            module._buffers[name] = buffer.to(dtype=dtype)
            elif dtype != torch.float32 and device_mesh is not None:
                self.perception.to(dtype=dtype)
        else:
            from nemo_automodel.components.models.common.utils import prepare_frozen_parameters_for_sharding
            from nemo_automodel.components.utils.model_utils import apply_parameter_freezing

            # The perception constructor uses FP32. Apply the same storage/compute
            # separation as the backbone before FSDP captures parameter identities.
            self.perception.to(dtype=storage_dtype)
            apply_parameter_freezing(self.perception, OmegaConf.to_container(perception_freeze_config, resolve=True))
            compute_dtype = perception_mixed_precision.param_dtype if perception_mixed_precision is not None else None
            prepare_frozen_parameters_for_sharding(self.perception, compute_dtype)
            if compute_dtype is not None:
                for module in self.perception.modules():
                    for name, buffer in module._buffers.items():
                        if buffer is not None and buffer.is_floating_point():
                            module._buffers[name] = buffer.to(dtype=compute_dtype)
            perception_fsdp_wrap_asr_layers = True

        # Select/cast pristine parameter names before checkpoint wrappers add
        # nested module prefixes; wrap before FSDP2 indexes the final structure.
        self.perception.set_activation_checkpointing(activation_checkpointing_perception)

        if device_mesh is None:
            maybe_load_pretrained_models(self)
            self._apply_mtp_training_mode(mtp_training_mode)
            return

        if device_mesh["tp"].size() > 1:
            self._use_tp = True

        # Use the same FSDP mesh as automodel uses for the LLM so that
        # gradient clipping can torch.stack norms from all parameters.
        dim_names = device_mesh.mesh_dim_names
        if "dp_replicate" in dim_names and "dp_shard_cp" in dim_names:
            fsdp_mesh = device_mesh["dp_replicate", "dp_shard_cp"]
        elif "dp_shard_cp" in dim_names:
            fsdp_mesh = device_mesh["dp_shard_cp"]
        else:
            fsdp_mesh = device_mesh["dp"]

        # With a separate storage dtype the perception is FSDP2-wrapped even on one rank: its mixed-precision policy
        # casts the stored parameters to the compute dtype.
        if fsdp_mesh.size() > 1 or separate_storage:
            self._use_fsdp = True
            self.perception = _fully_shard_perception(
                self.perception,
                fsdp_mesh,
                wrap_asr_layers=perception_fsdp_wrap_asr_layers,
                mixed_precision=perception_mixed_precision,
                wrap_projection=perception_freeze_config is not None,
            )

        # Enable MoE FSDP gradient accumulation optimization.
        # The MoEFSDPSyncMixin on the LLM defers gradient sync/resharding on
        # intermediate backward passes — _setup_moe_fsdp_sync() drives it.
        # TODO(pzelasko): causes issue in torch's FSDP backward, investigate later:
        # AttributeError: 'FSDPParam' object has no attribute '_unsharded_param'. Did you mean: 'unsharded_param'?
        # if self._use_fsdp and hasattr(self.llm, 'prepare_for_grad_accumulation'):
        #     self.llm.backend.enable_fsdp_optimizations = True

        # Optionally initialize weights from a previous training checkpoint
        # (fresh optimizer/scheduler). Must happen after FSDP wrapping so that
        # DCP loading can fill DTensor parameters with correct shards.
        maybe_load_pretrained_models(self)

        self._apply_mtp_training_mode(mtp_training_mode)

    @property
    def oomptimizer_schema(self) -> dict:
        """
        Return a typing schema for optimal batch size calibration for various
        sequence lengths using OOMptimizer.
        """
        embed_tokens = self.embed_tokens
        vocab_size = embed_tokens.num_embeddings if embed_tokens is not None else self.tokenizer.vocab_size
        return {
            "cls": dict,
            "inputs": [
                {"name": "audios", "type": NeuralType(("B", "T"), AudioSignal()), "seq_length": "input"},
                {"name": "audio_lens", "type": NeuralType(("B",), LengthsType()), "seq_length": "input"},
                {
                    "name": "input_ids",
                    "type": NeuralType(("B", "T"), LabelsType()),
                    "seq_length": "output",
                    "vocab_size": vocab_size,
                    "excluded_token_ids": [self.audio_locator_tag_id],
                    "excluded_token_replacement_id": self.text_pad_id,
                    "forced_token_ids": {0: self.audio_locator_tag_id},
                },
                {"name": "loss_mask", "type": NeuralType(("B", "T"), MaskType()), "seq_length": "output"},
            ],
        }


def _decode_timestamp_transcript(
    tokenizer: Any,
    answer_tokens: torch.Tensor,
    *,
    special_token_ignored: list[str] | None = None,
    special_token_added: list[str] | None = None,
) -> str:
    """Decode generated text while retaining speaker routing and configured acoustic tags.

    Args:
        tokenizer (Any): SALM decoding tokenizer.
        answer_tokens (torch.Tensor): Generated token IDs for one sample.
        special_token_ignored (list[str] | None): Excluded tag patterns; None selects aligner defaults.
        special_token_added (list[str] | None): Acoustic tag patterns; None selects aligner defaults.

    Returns:
        str: Cleaned text for CTC word alignment.
    """
    from nemo.collections.speechlm2.parts.ctc_timestamp_utils import MultiSpeakerSOTWordTimestampAligner

    token_ids = answer_tokens.detach().cpu().tolist()
    text = tokenizer.ids_to_text(token_ids, remove_special_tokens=False)
    special_tokens = getattr(getattr(tokenizer, "tokenizer", None), "all_special_tokens", ())
    text = MultiSpeakerSOTWordTimestampAligner.clean_sot_transcript(
        text, special_tokens, special_token_ignored=special_token_ignored, special_token_added=special_token_added
    )
    if not text:
        raise ValueError("The generated ASR answer is empty after removing non-speaker special tokens.")
    return text


class _ASRChunkBalanceCleanup(Callback):
    """Release the planner before the strategy tears down distributed state."""

    def on_train_end(self, trainer, pl_module):
        pl_module._close_asr_chunk_balance()

    def on_fit_end(self, trainer, pl_module):
        pl_module._close_asr_chunk_balance()

    def on_exception(self, trainer, pl_module, exception):
        pl_module._close_asr_chunk_balance()


def _fully_shard_perception(
    perception,
    mesh,
    *,
    wrap_asr_layers: bool = False,
    mixed_precision=None,
    wrap_projection: bool = False,
):
    """FSDP2-shard perception and register its packed custom root forward.

    When ``wrap_asr_layers`` is enabled, each layer in the selected ASR
    encoder is wrapped first. The subsequent perception-root wrap owns only
    parameters outside those nested units, so feature extraction does not
    begin under one monolithic ASR-encoder all-gather. FSDP2 preserves fully
    qualified parameter names, keeping DCP model/optimizer restore compatible.
    """
    if not isinstance(wrap_asr_layers, bool):
        raise TypeError(f"wrap_asr_layers must be a bool, got {type(wrap_asr_layers).__name__}.")
    if wrap_asr_layers:
        mounted_encoder = getattr(perception, "encoder", None)
        asr_encoder = getattr(mounted_encoder, "asr_encoder", mounted_encoder)
        layers = getattr(asr_encoder, "layers", None)
        if layers is None or not isinstance(layers, torch.nn.ModuleList) or not layers:
            raise ValueError(
                "perception_fsdp_wrap_asr_layers=true requires perception.encoder.layers "
                "or perception.encoder.asr_encoder.layers to be a non-empty torch.nn.ModuleList."
            )
        logging.info(
            "FSDP2-sharding %d perception ASR encoder layers before the perception root.",
            len(layers),
        )
        layer_forward_methods = []
        for layer in layers:
            checkpoint_wrapped = getattr(layer, "_checkpoint_wrapped_module", None)
            if checkpoint_wrapped is None:
                method_name = "_forward_sequence_packed"
                packed_forward = getattr(layer, method_name, None)
            else:
                method_name = "checkpoint_fn"
                packed_forward = getattr(checkpoint_wrapped, "_forward_sequence_packed", None)
            if not callable(packed_forward) or not callable(getattr(layer, method_name, None)):
                raise ValueError(
                    "A perception ASR encoder FSDP layer cannot execute its packed forward "
                    f"through {method_name!r}: {type(layer).__name__}."
                )
            layer_forward_methods.append(method_name)
        for layer, method_name in zip(layers, layer_forward_methods):
            fully_shard(
                layer,
                mesh=mesh,
                **({"mp_policy": mixed_precision} if mixed_precision is not None else {}),
            )
            # Packed encoder execution deliberately bypasses ``layer.forward``.
            # Register the actual entry point so FSDP unshards parameters before
            # LayerNorm. With activation checkpointing, the entry point invoked
            # by ``_forward_sequence_packed_layer`` is ``checkpoint_fn``.
            register_fsdp_forward_method(layer, method_name)
    kwargs = {"mp_policy": mixed_precision} if mixed_precision is not None else {}
    if wrap_projection:
        fully_shard(perception.proj, mesh=mesh, **kwargs)
    perception = fully_shard(perception, mesh=mesh, **kwargs)
    register_fsdp_forward_method(perception, "forward_sequence_packed")
    return perception


def _llm_is_fsdp2_sharded(device_mesh) -> bool:
    """Whether Automodel shards the LLM with FSDP2 (and so applies its mixed-precision policy) on this mesh."""
    from nemo_automodel.components.distributed.fsdp2 import fsdp2_sharding_enabled

    return fsdp2_sharding_enabled(device_mesh)


def _keep_text_embedding_grad(input_embeds: torch.Tensor, text_embeds: list[torch.Tensor]) -> torch.Tensor:
    """Return ``input_embeds`` with a zero-weight dependency on every tensor in ``text_embeds``.

    A trainable FSDP2 text embedding reduces its gradient across data-parallel ranks in the backward pass, so every
    rank's backward must reach its text embeddings. A batch of audio placeholders only replaces all of them, and
    without this dependency that rank would skip the reduction and stall the other ranks.
    """
    for embeds in text_embeds:
        if embeds.requires_grad:
            input_embeds = input_embeds + embeds.sum() * 0
    return input_embeds


def _unwrap_compiled(module):
    """Return the module inside a ``torch.compile`` wrapper, or ``module`` itself."""
    return getattr(module, "_orig_mod", module)


def _import_automodel() -> None:
    """Import NeMo Automodel, or explain how to install the version SALMAutomodel needs."""
    try:
        from nemo_automodel import NeMoAutoModelForCausalLM  # noqa: F401
        from nemo_automodel.components.optim.hypersphere import UnitHypersphereWeights  # noqa: F401
        from nemo_automodel.components.training.loop_schedule import LoopScheduled  # noqa: F401
    except ImportError as e:
        raise ImportError(
            "SALMAutomodel needs a newer NeMo Automodel than the installed one (PyPI releases up to 0.7.0 are too "
            "old). Install the pinned Automodel commit as shown in "
            "https://docs.nvidia.com/nemo/speech/nightly/starthere/install.html#install-from-pypi, "
            "or install NeMo Speech with `uv sync`."
        ) from e
