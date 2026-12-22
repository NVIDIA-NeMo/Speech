# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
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
"""Training and validation telemetry for SALMAutomodel."""

from collections import defaultdict
from typing import Any, Protocol

import torch
import torch.distributed as dist
from lightning import Trainer
from omegaconf import DictConfig
from torch import Tensor
from torch.distributed.tensor import DTensor
from torch.distributed.tensor.parallel import loss_parallel

from nemo.collections.speechlm2.parts.mtp import (
    calculate_mtp_teacher_forced_agreement,
    compute_mtp_agreement_lengths,
    vocab_parallel_argmax,
)
from nemo.utils import logging


class _MetricSource(Protocol):
    """Model attributes and Lightning hooks consumed by SALM telemetry."""

    cfg: DictConfig
    llm: torch.nn.Module
    lss_loss: torch.nn.Module | None
    _trainer: Trainer | None
    _last_batch_num_tokens: Tensor | int
    _last_batch_num_examples: int

    @property
    def trainer(self) -> Trainer: ...

    @property
    def global_step(self) -> int: ...

    @property
    def text_pad_id(self) -> int: ...

    @property
    def sampling_rate(self) -> int: ...

    def _get_moe_dp_group(self) -> dist.ProcessGroup | None: ...

    def log(
        self,
        name: str,
        value: Any,
        *,
        on_step: bool = ...,
        on_epoch: bool = ...,
        prog_bar: bool = ...,
        sync_dist: bool = ...,
        batch_size: int = ...,
    ) -> None: ...

    def log_dict(self, dictionary: dict, *, on_step: bool, batch_size: int) -> None: ...


class TrainingMetrics:
    """Track detached loss totals per update and clipping frequency per logging interval."""

    def __init__(self):
        self._totals: Tensor | None = None
        self._clip_count: Tensor | None = None
        self._clip_updates = 0
        self._debug_batches = 0

    def discard_window(self) -> None:
        self._totals = None

    def record_batch(
        self,
        model: _MetricSource,
        batch: dict,
        inputs: dict,
        loss_sum: Tensor,
        num_targets: Tensor,
        *,
        mtp_output: Any,
        dp_size: int,
    ) -> dict:
        self._accumulate_loss(loss_sum, num_targets)
        embeds = inputs["input_embeds"]
        size, length = (1, embeds.shape[0]) if embeds.dim() == 2 else embeds.shape[:2]
        ids = batch["input_ids"]
        metrics = {
            "learning_rate": torch.as_tensor(
                model.trainer.optimizers[0].param_groups[0]["lr"] if model._trainer is not None else 0
            ),
            "batch_size": size,
            "sequence_length": length,
            "target_to_input_ratio": num_targets / (size * length),
            "padding_ratio": (ids != model.text_pad_id).long().sum() / ids.numel(),
        }
        # Lightning cannot infer batch size from the dataloader_iter signature.
        if mtp_output is not None:
            model.log("mtp_loss", dp_size * mtp_output.loss.detach(), on_step=True, prog_bar=True, batch_size=size)
            model.log_dict(
                {
                    f"mtp_loss_unscaled/head_{i}": dp_size * head.detach()
                    for i, head in enumerate(mtp_output.per_depth_losses, start=1)
                },
                on_step=True,
                batch_size=size,
            )
        model.log_dict(metrics, on_step=True, batch_size=size)
        if (efficiency := batch.get("packing_efficiency")) is not None:
            model.log("packing_efficiency", efficiency, on_step=True, batch_size=size)
        maybe_log_moe_metrics(model)
        return metrics

    def _accumulate_loss(self, loss_sum: Tensor, num_targets: Tensor) -> None:
        # Count supervised tokens across all microbatches, including empty ranks.
        # A TP loss is replicated across the vocabulary mesh after loss_parallel.
        ce = loss_sum.detach()
        if isinstance(ce, DTensor):
            ce = ce.full_tensor()
        # FP64 keeps the count exact even for updates with more than 2**24 tokens.
        totals = torch.stack((ce.reshape(()).double(), num_targets))
        self._totals = totals if self._totals is None else self._totals + totals

    def log_update(self, model: _MetricSource) -> None:
        if self._totals is None:
            return
        group = model._get_moe_dp_group()
        if group is None and getattr(model, "_device_mesh", None) is None and dist.is_initialized():
            group = dist.group.WORLD  # DDP without a device mesh
        ce, targets = _reduce_sums(self._totals, group)
        self.discard_window()
        loss = (ce / targets.clamp_min(1)).float()
        model.log("loss", loss, on_step=True, on_epoch=False, prog_bar=True, batch_size=1)
        # Lightning increments global_step after optimizer_step returns.
        model.log("optimizer_step", model.global_step + 1, on_step=True, on_epoch=False, batch_size=1)

    def log_clipping(self, model: _MetricSource, norm: Tensor, gradient_clip_val: float) -> None:
        norm = norm.detach()
        # clip_grads_with_norm_ includes epsilon in its denominator.
        clipped = (norm + 1e-6 > gradient_clip_val).float()
        self._clip_count = clipped if self._clip_count is None else self._clip_count + clipped
        self._clip_updates += 1
        model.log("grad_norm", norm.float(), on_step=True, on_epoch=False, batch_size=1)
        model.log(
            "grad_clip_fraction", self._clip_count / self._clip_updates, on_step=True, on_epoch=False, batch_size=1
        )
        interval = model.trainer.log_every_n_steps
        if interval and (model.global_step + 1) % interval == 0:
            self._clip_count = None
            self._clip_updates = 0

    def log_batch_debug(self, model: _MetricSource, batch: dict | None, batch_idx: int) -> None:
        cfg = getattr(model, "cfg", None)
        if cfg is None:
            return
        max_logged = int(cfg.get("debug_log_training_batches", 2) or 0)
        if self._debug_batches >= max_logged:
            return
        self._debug_batches += 1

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
            audio_sec_max = audio_lens_max / float(model.sampling_rate)
        else:
            audio_lens_min = audio_lens_max = 0
            audio_sec_max = 0.0

        input_ids = batch.get("input_ids")
        nonpad_tokens = None
        if torch.is_tensor(input_ids):
            nonpad_tokens = int((input_ids != model.text_pad_id).long().sum().detach().cpu().item())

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
            f"encoder_chunk_size_seconds={model.cfg.get('encoder_chunk_size_seconds', None)} "
            f"encoder_chunk_batch_size={model.cfg.get('encoder_chunk_batch_size', None)}"
        )


class ValidationMetrics:
    """Accumulate per-dataset metrics for a single validation or test epoch."""

    def __init__(self):
        self.loss_sums = defaultdict(list)
        self.corrects = defaultdict(list)
        self.num_targets = defaultdict(list)
        self.lss = defaultdict(list)
        self.mtp_correct = defaultdict(list)
        self.mtp_valid = defaultdict(list)

    def record_batch(
        self, model: _MetricSource, name: str, inputs: dict, forward_outputs: dict, *, include_mtp: bool
    ) -> None:
        num_targets = (inputs["target_ids"] != -100).long().sum()
        with loss_parallel():
            logits = forward_outputs["logits"]
            loss_sum = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                inputs["target_ids"].reshape(-1),
                reduction="sum",
                ignore_index=-100,
            )

        if model.lss_loss is not None and num_targets > 0:
            lss_logits = logits.full_tensor() if isinstance(logits, DTensor) else logits
            log_probs = torch.nn.functional.log_softmax(lss_logits.float(), dim=-1)
            lss_val = model.lss_loss(log_probs=log_probs, labels=inputs["target_ids"])
            self.lss[name].append(lss_val.detach())

        verifier_predictions = vocab_parallel_argmax(logits)
        preds = verifier_predictions.view(-1)
        refs = inputs["target_ids"].reshape(-1)
        preds = preds[refs != -100]
        refs = refs[refs != -100]
        correct = preds.eq(refs).sum()

        self.loss_sums[name].append(loss_sum.detach())
        self.corrects[name].append(correct.detach().to(loss_sum.dtype))
        self.num_targets[name].append(num_targets.detach().to(loss_sum.dtype))

        # Multi-Token Prediction teacher-forced prefix agreement for each depth.
        mtp_h = forward_outputs.get("mtp_per_depth_h", None)
        if mtp_h is not None and include_mtp:
            mtp_cu_seqlens = inputs.get("llm_kwargs", {}).get("cu_seqlens")
            correct_by_head, valid_by_head = calculate_mtp_teacher_forced_agreement(
                mtp_per_depth_h=mtp_h,
                labels=inputs["target_ids"],
                model=model.llm,
                verifier_predictions=verifier_predictions,
                cu_seqlens=mtp_cu_seqlens,
            )
            self.mtp_correct[name].append(torch.stack(correct_by_head).detach().to(torch.int64))
            self.mtp_valid[name].append(torch.stack(valid_by_head).detach().to(torch.int64))

    def log_epoch(self, model: _MetricSource) -> None:
        val_losses = []
        accuracies = []
        reduction_group = model._get_moe_dp_group()
        for name, vals in self.loss_sums.items():
            loss_sum = torch.stack(vals).sum()
            correct = torch.stack(self.corrects[name]).sum().to(loss_sum.dtype)
            num_targets = torch.stack(self.num_targets[name]).sum().to(loss_sum.dtype)
            metric_sums = _reduce_sums(torch.stack([loss_sum, correct, num_targets]), reduction_group)
            num_targets = metric_sums[2].clamp(min=1)
            val_loss = metric_sums[0] / num_targets
            val_acc = metric_sums[1] / num_targets

            model.log(f"val_loss_{name}", val_loss, on_epoch=True, sync_dist=True)
            val_losses.append(val_loss)

            model.log(f"val_acc_{name}", val_acc, on_epoch=True, sync_dist=True)
            accuracies.append(val_acc)

        model.log("val_loss", torch.stack(val_losses).mean(), on_epoch=True, sync_dist=True)
        model.log("val_acc", torch.stack(accuracies).mean(), on_epoch=True, sync_dist=True)

        if self.lss:
            lss_vals = []
            for name, vals in self.lss.items():
                val_lss = torch.stack(vals).mean()
                model.log(f"val_lss_{name}", val_lss, on_epoch=True, sync_dist=True)
                lss_vals.append(val_lss)
            if lss_vals:
                model.log("val_lss", torch.stack(lss_vals).mean(), on_epoch=True, sync_dist=True)

        # Multi-Token Prediction teacher-forced agreement metrics. Each accumulated per-head
        # count is already a prefix count: depth k contributes only when every draft through
        # depth k agrees with verifier logits from the ground-truth-conditioned validation
        # forward. This is a cheap quality proxy, not speculative-decoding acceptance: exact
        # acceptance requires verifier forwards conditioned on each proposed draft prefix.
        if self.mtp_correct:
            agreement_lengths = []
            for name in self.mtp_correct:
                per_head, agreement_length = compute_mtp_agreement_lengths(
                    self.mtp_correct[name],
                    self.mtp_valid[name],
                    reduce_sums=lambda values: _reduce_sums(values, reduction_group),
                )
                for head_idx, p in enumerate(per_head, start=1):
                    model.log(
                        f"val_mtp_teacher_forced_agreement_{name}/head_{head_idx}",
                        p,
                        on_epoch=True,
                        sync_dist=True,
                    )
                model.log(
                    f"val_mtp_teacher_forced_prefix_length_{name}", agreement_length, on_epoch=True, sync_dist=True
                )
                agreement_lengths.append(agreement_length)
            if agreement_lengths:
                model.log(
                    "val_mtp_teacher_forced_prefix_length",
                    torch.stack(agreement_lengths).mean(),
                    on_epoch=True,
                    sync_dist=True,
                )


def log_loop_count(model: _MetricSource, count: int) -> None:
    model.log("num_loops", float(count), on_step=True, on_epoch=False, batch_size=1)


def record_training_stats(model: _MetricSource, batch: dict, inputs: dict) -> None:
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
    model._last_batch_num_tokens = num_tokens.detach() if torch.is_tensor(num_tokens) else int(num_tokens)
    model._last_batch_num_examples = int(num_examples)


def setup_moe_metrics(model: _MetricSource) -> None:
    moe_metrics_cfg = model.cfg.get("moe_metrics", None)
    if moe_metrics_cfg is not None and moe_metrics_cfg.get("enabled", False):
        from nemo_automodel.components.moe.load_balance_metrics import enable_load_balance_tracking

        enable_load_balance_tracking(model.llm)


def maybe_log_moe_metrics(model: _MetricSource) -> None:
    """Collect and log MoE load balance metrics.

    All ranks must call this method (the all-reduce inside
    ``collect_expert_loads`` is collective).  Metrics are logged via
    Lightning's ``model.log_dict`` which respects ``log_every_n_steps``.
    """
    moe_metrics_cfg = model.cfg.get("moe_metrics", None)
    if moe_metrics_cfg is None or not moe_metrics_cfg.get("enabled", False):
        return

    interval = int(moe_metrics_cfg.get("every_steps", 100))
    if interval < 1:
        raise ValueError("moe_metrics.every_steps must be positive")
    step = int(model.global_step)
    if step % interval:
        return

    from nemo_automodel.components.moe.load_balance_metrics import (
        collect_expert_loads,
        compute_brief_metrics,
        compute_detailed_metrics,
    )

    dp_group = model._get_moe_dp_group()
    layer_loads = collect_expert_loads(model.llm, dp_group=dp_group)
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

    # Lightning converts Python numbers to tensors on ``model.device``.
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
    model.log_dict(metrics, on_step=True, batch_size=1)


def _reduce_sums(metric_sums: Tensor, group) -> Tensor:
    if group is not None and dist.is_available() and dist.is_initialized():
        metric_sums = metric_sums.clone()
        dist.all_reduce(metric_sums, op=dist.ReduceOp.SUM, group=group)
    return metric_sums
