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

from __future__ import annotations

import importlib.metadata
import os
import warnings
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, Optional, Union

import torch
import torch.distributed as dist
from lightning.fabric.plugins.collectives.torch_collective import default_pg_timeout
from lightning.pytorch.strategies.model_parallel import ModelParallelStrategy
from packaging.version import Version
from typing_extensions import override

# Transformer Engine before 2.21 passes causal masks to flash-attn-4 as window_size=(-1, 0), which flash-attn-4
# reads as a window that admits no keys (attention output and gradients are zero).
_MIN_TE_VERSION_FOR_FLASH_ATTN_4 = Version("2.21")

# Blackwell sm_120, where TE's cuDNN fused-attention backward kernel (observed
# with TE 2.14 and 2.15) silently amplifies THD/padding_causal gradients 8x-960x per layer.
_SM120 = (12, 0)

# Module-name parts that wrappers insert but canonical state-dict keys omit.
_WRAPPER_NAME_PARTS = frozenset({"_checkpoint_wrapped_module", "_orig_mod"})


def _validate_missing_optimizer_state(
    *,
    target_keys: set[str],
    checkpoint_keys: set[str],
    parameter_names: set[str],
    optimizer_key: str,
) -> list[str]:
    """Allow only wholly absent per-parameter optimizer state.

    PyTorch optimizers create state lazily. A parameter that has never received
    a gradient therefore has no checkpoint entries, while
    ``get_optimizer_state_dict`` initializes placeholders for every parameter
    when preparing a fresh restore target. DCP's strict planner treats that
    expected asymmetry as a missing-key error.

    Missing *complete* parameter states are safe to leave initialized locally.
    A partially present state (for example ``step`` without ``exp_avg``), or a
    missing key outside ``optimizer.<state>.<parameter>``, still indicates an
    incompatible/corrupt checkpoint and is rejected.
    """
    missing_keys = target_keys - checkpoint_keys
    if not missing_keys:
        return []

    prefixes = {name: f"{optimizer_key}.state.{name}" for name in parameter_names}
    owned_target_keys: dict[str, set[str]] = {name: set() for name in parameter_names}
    for key in target_keys:
        owners = [name for name, prefix in prefixes.items() if key == prefix or key.startswith(f"{prefix}.")]
        if owners:
            # Parameter FQNs are normally not prefixes of each other. Choosing
            # the longest match also handles that edge case deterministically.
            owned_target_keys[max(owners, key=len)].add(key)

    missing_parameters = []
    classified_missing_keys = set()
    for name, expected_keys in owned_target_keys.items():
        missing_for_parameter = expected_keys - checkpoint_keys
        if not missing_for_parameter:
            continue
        if missing_for_parameter != expected_keys:
            present = sorted(expected_keys & checkpoint_keys)
            missing = sorted(missing_for_parameter)
            raise RuntimeError(
                f"Checkpoint contains partial optimizer state for parameter {name!r}: "
                f"present={present[:3]} missing={missing[:3]}"
            )
        missing_parameters.append(name)
        classified_missing_keys.update(missing_for_parameter)

    unexpected_missing = missing_keys - classified_missing_keys
    if unexpected_missing:
        raise RuntimeError(
            "Checkpoint is missing optimizer metadata or unrecognized state keys: " f"{sorted(unexpected_missing)[:5]}"
        )
    return sorted(missing_parameters)


def _optimizer_load_planner(optimizer_state: dict, metadata, optimizer_key: str):
    """Return a DCP planner that tolerates only never-initialized parameters."""
    from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner

    strict_planner = DefaultLoadPlanner()
    strict_planner.set_up_planner(optimizer_state, metadata, is_coordinator=False)
    parameter_state = optimizer_state[optimizer_key].get("state", {})
    missing_parameters = _validate_missing_optimizer_state(
        target_keys=set(strict_planner.state_dict),
        checkpoint_keys=set(metadata.state_dict_metadata),
        parameter_names=set(parameter_state),
        optimizer_key=optimizer_key,
    )
    if not missing_parameters:
        return strict_planner, missing_parameters
    return DefaultLoadPlanner(allow_partial_load=True), missing_parameters


def _transformer_engine_extra_state_keys(model: torch.nn.Module) -> set[str]:
    """Return the state-dict keys of the ``_extra_state`` owned by Transformer Engine modules in ``model``.

    Only modules whose ``get_extra_state`` is Transformer Engine's own qualify; other extra state is not matched.
    Keys use the canonical names of ``get_model_state_dict`` (no activation-checkpoint or compile wrappers).
    """
    keys = set()
    for name, module in model.named_modules():
        owner = next((cls for cls in type(module).__mro__ if "get_extra_state" in vars(cls)), None)
        if owner is None or not owner.__module__.startswith("transformer_engine."):
            continue
        parts = [part for part in name.split(".") if part not in _WRAPPER_NAME_PARTS] if name else []
        keys.add(".".join(parts + [torch.nn.modules.module._EXTRA_STATE_KEY_SUFFIX]))
    return keys


def _size_transformer_engine_extra_state_like_checkpoint(model_state: dict, te_keys: set[str], metadata) -> None:
    """Replace Transformer Engine extra-state load targets with buffers of the size saved in the checkpoint.

    Transformer Engine serializes FP8 metadata into a byte tensor whose length depends on whether FP8 has run in the
    process, so a fresh model's target cannot hold the saved bytes. Only 1-D byte tensors in the checkpoint qualify;
    any other mismatch is left for the strict load to report. ``model_state`` is updated in place.
    """
    from torch.distributed.checkpoint.metadata import TensorStorageMetadata

    for key in te_keys & model_state.keys():
        saved = metadata.state_dict_metadata.get(f"state_dict.{key}")
        current = model_state[key]
        if (
            isinstance(saved, TensorStorageMetadata)
            and saved.properties.dtype == torch.uint8
            and len(saved.size) == 1
            and isinstance(current, torch.Tensor)
            and current.dtype == torch.uint8
            and current.shape != saved.size
        ):
            model_state[key] = torch.empty(saved.size, dtype=torch.uint8, device=current.device)


def validate_parallelism_compatibility(
    *,
    packed_sequences: bool,
    cp_size: int,
    attn_backend: str,
    nvte_fused_attn: Optional[str],
    device_capability: Optional[tuple[int, int]],
    check_backward: bool = True,
    te_version: Optional[str] = None,
    flash_attn_4_version: Optional[str] = None,
) -> None:
    """Raise on known-incompatible SALMAutomodel configurations.

    Catches four combinations that produce incorrect forward execution,
    silent NaN gradients, or hangs at training time:

    1. ``packed_sequences=False`` (BSHD) under ``cp_size > 1``: TE's
       fused-attention CP path rejects ``padding_causal``, so the
       right-pad mask must be dropped. With the mask dropped pad K/V
       leak into real-token attention through the causal-only mask and
       gradients become NaN after step 1. No supported workaround;
       must use the THD path.
    2. ``packed_sequences=True`` (THD) with ``attn != "te"``: the THD
       packing emits a 2D ``[T_total, H]`` layout via TE's
       ``thd_get_partitioned_indices`` and feeds TE varlen
       FlashAttention. SDPA's 3D-THD path is broken in the Automodel
       branch we depend on (transpose assumes 4D BSHD).
    3. ``packed_sequences=True`` + ``attn="te"`` +
       ``NVTE_FUSED_ATTN != "0"``: TE's cuDNN fused-attention backward
       kernel (observed with TE 2.14 and 2.15) produces forward outputs that match FA bit-for-bit
       but a backward that amplifies gradients 8x-960x per layer on
       Blackwell sm_120. Compounded across the LLM's attention stack
       this drives gradients to ``inf`` and the optimizer to NaN. Set
       ``NVTE_FUSED_ATTN=0`` in the launcher environment to force
       FlashAttention dispatch. On sm_120 that dispatches to
       flash-attn-4, which needs TE >= 2.21 for causal masks.

    4. ``packed_sequences=True`` + ``attn="te"`` + ``NVTE_FUSED_ATTN="0"``
       with flash-attn-4 installed and TE < 2.21: TE dispatches the THD
       causal attention to flash-attn-4 and passes the causal mask as
       ``window_size=(-1, 0)``, which flash-attn-4 reads as a window that
       admits no keys. Attention outputs and q/k/v gradients are zero and
       nothing fails.

    ``te_version`` and ``flash_attn_4_version`` are the installed package
    versions (``None`` when not installed), see :func:`installed_version`.

    Hard error on (1), (2) and (4). When ``check_backward`` is true, hard error
    on (3)-on-sm_120 and ``warnings.warn`` on (3) for other architectures
    (the bug may not apply but we have no way to be certain).

    Pure function — no side effects on globals or environment, so it
    can be unit-tested with synthetic inputs. ``check_backward=False``
    skips only case (3) for validation/test forwards that do not run a
    backward pass.
    """
    # Case 1: BSHD + CP > 1 — hard incompatibility.
    if not packed_sequences and cp_size > 1:
        raise ValueError(
            "SALMAutomodel: BSHD (model.packed_sequences=false) is incompatible "
            f"with cp_size > 1 (got cp_size={cp_size}). TE's fused-attention CP path "
            "rejects ``padding_causal``, so the right-pad mask is dropped before the "
            "LLM, which lets pad K/V leak into real-token attention through the "
            "causal mask and produces NaN gradients after step 1. "
            "Set ``model.packed_sequences: true`` to use the THD path under CP "
            "(see docs/source/speechlm2/training_and_scaling.rst)."
        )

    if packed_sequences:
        # Case 2: THD path requires TE attention (SDPA THD is broken upstream).
        if attn_backend != "te":
            raise ValueError(
                "SALMAutomodel: THD (model.packed_sequences=true) requires "
                "``model.automodel_backend.attn=te``; "
                f"got ``attn={attn_backend!r}``. SDPA's THD code path in the "
                "Automodel branch transposes assuming 4D BSHD inputs and breaks "
                "for the 2D [T_total, H] THD layout."
            )

        # Case 4: THD causal attention routed to flash-attn-4 by TE < 2.21 attends to no keys.
        if (
            nvte_fused_attn == "0"
            and flash_attn_4_version is not None
            and te_version is not None
            and Version(te_version) < _MIN_TE_VERSION_FOR_FLASH_ATTN_4
        ):
            raise ValueError(
                "SALMAutomodel: ``packed_sequences=true`` with ``attn=te`` and ``NVTE_FUSED_ATTN=0`` makes "
                f"Transformer Engine {te_version} use flash-attn-4 ({flash_attn_4_version}) for causal THD "
                "attention. Transformer Engine before 2.21 passes the causal mask to flash-attn-4 as a window "
                "that admits no keys, so every attention output and q/k/v gradient is zero. Install "
                f"transformer-engine>={_MIN_TE_VERSION_FOR_FLASH_ATTN_4} (or uninstall flash-attn-4)."
            )

        # Case 3: THD + TE attention without NVTE_FUSED_ATTN=0.
        if check_backward and nvte_fused_attn != "0":
            msg = (
                "SALMAutomodel: ``packed_sequences=true`` with ``attn=te`` and "
                '``NVTE_FUSED_ATTN`` not set to ``"0"`` (got '
                f"{nvte_fused_attn!r}). TE's cuDNN fused-attention "
                "backward kernel (observed with TE 2.14 and 2.15) amplifies THD/padding_causal gradients "
                "8x-960x per layer on Blackwell sm_120; the resulting ``inf`` "
                "gradients drive the optimizer to NaN. Set "
                "``NVTE_FUSED_ATTN=0`` in the launcher environment to force "
                "FlashAttention dispatch (requires ``flash-attn`` installed "
                "for your GPU arch)."
            )
            if packed_attention_requires_flash_attention(
                packed_sequences=packed_sequences, attn_backend=attn_backend, device_capability=device_capability
            ):
                raise ValueError(msg)
            warnings.warn(msg, stacklevel=2)


def packed_attention_requires_flash_attention(
    *, packed_sequences: bool, attn_backend: str, device_capability: Optional[tuple[int, int]]
) -> bool:
    """Whether training must run with ``NVTE_FUSED_ATTN=0`` (case 3 of :func:`validate_parallelism_compatibility`).

    True for packed (THD) sequences with TE attention on Blackwell sm_120, where TE's cuDNN fused-attention backward
    is wrong for THD/``padding_causal``. Launchers use this to set ``NVTE_FUSED_ATTN=0`` for the training process.
    """
    return bool(packed_sequences) and attn_backend == "te" and tuple(device_capability or ()) == _SM120


def installed_version(distribution: str) -> Optional[str]:
    """Installed version of ``distribution`` (e.g. ``"transformer-engine"``), or ``None`` if it is not installed."""
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def setup_distributed(
    tp_size: int = 1,
    pp_size: int = 1,
    cp_size: int = 1,
    ep_size: int = 1,
    dp_size: int | None = None,
    dp_replicate_size: int | None = None,
    distributed_config=None,
    moe_config=None,
    activation_checkpointing_llm: bool = False,
    activation_checkpointing_perception: bool = False,
    backend: str = "nccl",
) -> AutomodelParallelStrategy:
    """Initialize torch.distributed, set CUDA device, and create a device mesh.

    This is a convenience function for inference scripts that need distributed
    model-parallel loading without a Lightning Trainer.

    Returns an :class:`AutomodelParallelStrategy` with its resolved
    ``distributed_setup`` ready to pass to a model.
    """
    if not dist.is_initialized():
        dist.init_process_group(backend=backend)

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)

    strategy = AutomodelParallelStrategy(
        tp_size=tp_size,
        pp_size=pp_size,
        cp_size=cp_size,
        ep_size=ep_size,
        dp_size=dp_size,
        dp_replicate_size=dp_replicate_size,
        distributed_config=distributed_config,
        moe_config=moe_config,
        activation_checkpointing_llm=activation_checkpointing_llm,
        activation_checkpointing_perception=activation_checkpointing_perception,
    )
    strategy.create_device_mesh()
    return strategy


class AutomodelParallelStrategy(ModelParallelStrategy):
    """A Lightning strategy using nemo_automodel for topology resolution,
    supporting extended parallelism: FSDP2, TP, PP, CP, EP, and HSDP.

    This is a drop-in replacement for ``ModelParallelStrategy`` that delegates
    topology resolution to Automodel's public ``DistributedSetup`` builder.

    The resulting device mesh has dimensions ``(pp, dp_replicate, dp_shard, cp, tp)``
    with flattened submeshes ``dp``, ``dp_shard_cp``, and ``dp_cp``.

    Models using this strategy receive ``self.distributed_setup`` in
    ``configure_model()`` and can access its mesh dimensions through
    ``distributed_setup.mesh_context.device_mesh``.

    Args:
        dp_size: Data parallel size. If None, inferred from world_size and
            other parallelism sizes.
        dp_replicate_size: HSDP replication group size. If None, defaults to 1.
        tp_size: Tensor parallel size.
        pp_size: Pipeline parallel size.
        cp_size: Context parallel size.
        ep_size: Expert parallel size (for MoE models).
        distributed_config: An ``FSDP2Config`` (or ``MegatronFSDPConfig``/``DDPConfig``)
            from nemo_automodel. If None, a default ``FSDP2Config()`` is created.
        moe_config: An ``MoEParallelizerConfig`` from nemo_automodel. Optional.
        activation_checkpointing_llm: Enable activation checkpointing for LLM
            transformer blocks. When True, this single knob covers both paths:
            FSDP2 AC (by forcing ``FSDP2Config.activation_checkpointing=True``)
            and the EP/MoE parallelizer AC (``MoEParallelizerConfig`` has no
            such field; the EP parallelizer reads it as a separate runtime arg).
        activation_checkpointing_perception: Enable activation checkpointing
            for the perception encoder's transformer layers (applied with
            ``checkpoint_wrapper`` before FSDP2 sharding).
        perception_fsdp_wrap_asr_layers: Wrap each ASR encoder transformer
            layer as its own FSDP2 unit before wrapping the perception root.
            This reduces the perception root's peak all-gather footprint while
            preserving the same data-parallel mesh. Disabled by default.
        param_storage_dtype: Dtype in which the model's parameters (and their
            gradients) are stored, e.g. ``"float32"``, while forward and
            backward run in the compute dtype of the FSDP2 mixed-precision
            policy (``distributed_config.mp_policy.param_dtype``, bfloat16 by
            default). Optimizers then update parameters of this dtype, which
            matters for optimizers without a separate higher-precision master
            copy. Requires ``trainer.precision: bf16-automodel``, an FSDP2
            ``distributed_config`` whose ``mp_policy.param_dtype`` is bfloat16 and
            more than one data-parallel rank; other settings raise an error.
            Unknown dtype names raise as well. ``None`` (default) stores the
            parameters in the compute dtype.
        save_distributed_checkpoint: If True, each rank saves its shard of weights
            and optimizer states. If False, full state is assembled on rank 0.
        process_group_backend: Distributed backend (e.g. ``"nccl"``).
        timeout: Process group initialization timeout.
    """

    @override
    def load_checkpoint(self, checkpoint_path, weights_only: Optional[bool] = None):
        """Load DCP optimizer state while preserving lazy-state semantics.

        Model tensors remain strict; Transformer Engine FP8 metadata is restored
        even when this process has not run FP8 yet. Optimizer loading alone
        permits a complete per-parameter state to be absent when the parameter never received a
        gradient before the save; partial states and missing optimizer metadata
        remain hard errors.
        """
        from lightning.pytorch.strategies.model_parallel import _METADATA_FILENAME, _is_sharded_checkpoint

        path = Path(self.broadcast(checkpoint_path))
        if not _is_sharded_checkpoint(path):
            return super().load_checkpoint(path, weights_only=weights_only)

        from torch.distributed.checkpoint import FileSystemReader, load
        from torch.distributed.checkpoint.state_dict import (
            get_model_state_dict,
            get_optimizer_state_dict,
            set_optimizer_state_dict,
        )

        from nemo.collections.speechlm2.parts.fused_adam_checkpoint import get_fused_adam_restore_optimizer

        assert self.model is not None
        assert self.lightning_module is not None
        metadata = FileSystemReader(path).read_metadata()
        model_state = get_model_state_dict(self.model)
        _size_transformer_engine_extra_state_like_checkpoint(
            model_state, _transformer_engine_extra_state_keys(self.model), metadata
        )
        module_state = {"state_dict": model_state}
        load(module_state, checkpoint_id=path)
        self.model.load_state_dict(module_state["state_dict"], strict=self.lightning_module.strict_loading)

        for idx, optimizer in enumerate(self.optimizers):
            optimizer_key = f"optimizer_{idx}"
            restore_optimizer = get_fused_adam_restore_optimizer(optimizer) or optimizer
            optimizer_state = {optimizer_key: get_optimizer_state_dict(self.model, restore_optimizer)}
            planner, missing_parameters = _optimizer_load_planner(optimizer_state, metadata, optimizer_key)
            load(optimizer_state, checkpoint_id=path, planner=planner)
            set_optimizer_state_dict(
                self.model,
                restore_optimizer,
                optim_state_dict=optimizer_state[optimizer_key],
            )
            if missing_parameters and self.global_rank == 0:
                warnings.warn(
                    f"Initialized empty optimizer state for {len(missing_parameters)} parameter(s) that had no "
                    "state in the checkpoint because they had not received a gradient. "
                    f"Examples: {missing_parameters[:3]}",
                    stacklevel=2,
                )

        # Lightning drops its temporary loaded-checkpoint reference at the end
        # of resume. Keep this metadata-only payload alive for consumers whose
        # restored state can outlive that connector reference; model and
        # optimizer tensors were loaded separately through DCP above.
        checkpoint = torch.load(path / _METADATA_FILENAME, weights_only=weights_only)
        self._checkpoint_keepalive = checkpoint
        return checkpoint

    def __init__(
        self,
        dp_size: Optional[int] = None,
        dp_replicate_size: Optional[int] = None,
        tp_size: int = 1,
        pp_size: int = 1,
        cp_size: int = 1,
        ep_size: int = 1,
        distributed_config=None,
        moe_config=None,
        activation_checkpointing_llm: bool = False,
        activation_checkpointing_perception: bool = False,
        perception_fsdp_wrap_asr_layers: bool = False,
        save_distributed_checkpoint: bool = True,
        process_group_backend: Optional[str] = None,
        timeout: Optional[timedelta] = default_pg_timeout,
        timeout_minutes: Optional[float] = None,
        param_storage_dtype: Optional[Union[str, torch.dtype]] = None,
    ) -> None:
        # YAML-friendly override that avoids NeMo's _target_ allowlist blocking
        # datetime.timedelta. Pass `timeout_minutes: <N>` in the strategy config
        # to extend the c10d/PG init timeout (default ~10-30 min depending on
        # Lightning/PyTorch version), useful when rank-0 model loading from
        # Lustre exceeds the default before reaching init_process_group.
        if timeout_minutes is not None:
            timeout = timedelta(minutes=timeout_minutes)
        super().__init__(
            # These are unused because we override setup_environment(),
            # but the base class requires them.
            data_parallel_size=1,
            tensor_parallel_size=1,
            save_distributed_checkpoint=save_distributed_checkpoint,
            process_group_backend=process_group_backend,
            timeout=timeout,
        )
        self._dp_size = dp_size
        self._dp_replicate_size = dp_replicate_size
        self._tp_size = tp_size
        self._pp_size = pp_size
        self._cp_size = cp_size
        self._ep_size = ep_size
        self._distributed_config = distributed_config
        self._moe_config = moe_config
        self._activation_checkpointing_llm = activation_checkpointing_llm
        self._activation_checkpointing_perception = activation_checkpointing_perception
        if not isinstance(perception_fsdp_wrap_asr_layers, bool):
            raise TypeError(
                "perception_fsdp_wrap_asr_layers must be a bool, "
                f"got {type(perception_fsdp_wrap_asr_layers).__name__}."
            )
        self._perception_fsdp_wrap_asr_layers = perception_fsdp_wrap_asr_layers
        if param_storage_dtype is not None:
            from nemo.utils.dtype import str_to_dtype

            param_storage_dtype = str_to_dtype(param_storage_dtype)  # unknown names raise
        if param_storage_dtype not in (None, torch.float32, torch.bfloat16):
            raise ValueError(f"param_storage_dtype must be float32, bfloat16 or None, got {param_storage_dtype!r}.")
        self._param_storage_dtype = param_storage_dtype
        self._moe_mesh = None
        self._distributed_setup = None
        self._checkpoint_keepalive = None

    @property
    def moe_mesh(self):
        """The MoE device mesh, or None if expert parallelism is not used."""
        return self._moe_mesh

    @property
    def distributed_config(self):
        """The nemo_automodel distributed configuration."""
        return self._distributed_config

    @property
    def moe_config(self):
        """The nemo_automodel MoE configuration."""
        return self._moe_config

    @property
    def activation_checkpointing_llm(self) -> bool:
        """Whether activation checkpointing is enabled for the LLM.

        Covers both FSDP2 AC and EP/MoE AC paths.
        """
        return self._activation_checkpointing_llm

    @property
    def activation_checkpointing_perception(self) -> bool:
        """Whether activation checkpointing is enabled for the perception encoder."""
        return self._activation_checkpointing_perception

    @property
    def perception_fsdp_wrap_asr_layers(self) -> bool:
        """Whether perception ASR layers are separate FSDP2 units."""
        return self._perception_fsdp_wrap_asr_layers

    @property
    def param_storage_dtype(self) -> Optional[torch.dtype]:
        """Dtype in which parameters are stored, or None to store them in the compute dtype."""
        return self._param_storage_dtype

    def _validate_param_storage_dtype(self) -> None:
        """Reject settings under which ``param_storage_dtype`` would not take effect or would be cast away."""
        if self._param_storage_dtype is None:
            return
        from nemo_automodel.components.distributed.config import FSDP2Config

        from nemo.utils.trainer_utils import AutomodelBF16Precision

        if not isinstance(self.precision_plugin, AutomodelBF16Precision):
            # Other precision plugins either cast the whole model to one dtype (bf16-true, bf16-flash) or add an
            # autocast on top of FSDP2's casts (bf16-mixed); the storage dtype would be lost or not honored.
            raise ValueError(
                "trainer.strategy.param_storage_dtype requires trainer.precision: bf16-automodel, "
                f"got {type(self.precision_plugin).__name__}."
            )
        if not isinstance(self._distributed_config, FSDP2Config):
            raise ValueError(
                "trainer.strategy.param_storage_dtype requires an FSDP2 distributed_config: the compute-dtype cast is "
                f"FSDP2's mixed-precision policy. Got {type(self._distributed_config).__name__}."
            )
        compute_dtype = getattr(self._distributed_config.mp_policy, "param_dtype", None)
        if compute_dtype != torch.bfloat16:
            raise ValueError(
                "trainer.strategy.param_storage_dtype requires distributed_config.mp_policy.param_dtype=bfloat16 "
                f"(the bf16-automodel compute dtype), got {compute_dtype}."
            )

    @property
    def process_group_timeout(self) -> Optional[timedelta]:
        """Timeout for process groups created by the strategy."""
        return self._timeout

    @property
    def distributed_setup(self):
        """The resolved Automodel distributed setup, after mesh creation."""
        return self._distributed_setup

    def create_device_mesh(self):
        """Create the device mesh from the configured parallelism sizes.

        Requires ``torch.distributed`` to already be initialized.  This is
        called automatically by :meth:`setup_environment`, but can also be
        called standalone (e.g. in checkpoint-conversion scripts) after
        manual ``dist.init_process_group``.

        Returns:
            Tuple of ``(device_mesh, moe_mesh)``.
        """
        from nemo_automodel.components.distributed import DistributedSetup, FSDP2Config, ParallelismSizes

        if self._distributed_config is None:
            self._distributed_config = FSDP2Config()

        self._distributed_setup = DistributedSetup.build(
            strategy=self._distributed_config,
            parallelism_sizes=ParallelismSizes(
                dp_size=self._dp_size,
                dp_replicate_size=self._dp_replicate_size,
                tp_size=self._tp_size,
                pp_size=self._pp_size,
                cp_size=self._cp_size,
                ep_size=self._ep_size,
            ),
            moe_parallel_config=self._moe_config,
            activation_checkpointing=self._activation_checkpointing_llm,
            world_size=dist.get_world_size(),
        )
        self._distributed_config = self._distributed_setup.strategy_config
        self._moe_config = self._distributed_setup.moe_parallel_config
        self._device_mesh = self._distributed_setup.mesh_context.device_mesh
        self._moe_mesh = self._distributed_setup.mesh_context.moe_mesh
        return self._device_mesh, self._moe_mesh

    @override
    def setup_environment(self) -> None:
        # Initialize accelerator device and distributed process group.
        self._setup_distributed()

        self.create_device_mesh()
        self._validate_param_storage_dtype()

        # Make device mesh accessible to the LightningModule via self.device_mesh
        assert self.lightning_module is not None
        self.lightning_module._device_mesh = self._device_mesh
        self.lightning_module._moe_mesh = self._moe_mesh
        self.lightning_module._distributed_setup = self._distributed_setup

    @property
    @override
    def distributed_sampler_kwargs(self) -> Dict[str, Any]:
        if self._device_mesh is None:
            raise RuntimeError("Accessing distributed_sampler_kwargs before setup_environment() is not allowed.")
        # automodel's flattened "dp" submesh covers dp_replicate * dp_shard
        dp_mesh = self._device_mesh["dp"]
        return {"num_replicas": dp_mesh.size(), "rank": dp_mesh.get_local_rank()}
