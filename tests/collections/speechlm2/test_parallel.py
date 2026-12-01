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

import gc
import weakref
from types import SimpleNamespace

import pytest
import torch
import torch.distributed.checkpoint as dcp
import torch.distributed.checkpoint.state_dict as dcp_state_dict
from lightning.pytorch.strategies import model_parallel as lightning_model_parallel
from lightning.pytorch.strategies.model_parallel import ModelParallelStrategy
from nemo_automodel.components.distributed.config import FSDP2Config, MoEParallelizerConfig
from omegaconf import DictConfig
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.distributed.checkpoint.api import CheckpointException

from nemo.collections.speechlm2.parts.parallel import AutomodelParallelStrategy, _validate_missing_optimizer_state
from nemo.utils.trainer_utils import _resolve_automodel_configs, resolve_trainer_cfg

# ---------------------------------------------------------------------------
# AutomodelParallelStrategy
# ---------------------------------------------------------------------------


class TestAutomodelParallelStrategy:
    def test_is_subclass_of_model_parallel_strategy(self):
        assert issubclass(AutomodelParallelStrategy, ModelParallelStrategy)

    def test_default_init(self):
        strategy = AutomodelParallelStrategy()
        assert strategy._dp_size is None
        assert strategy._dp_replicate_size is None
        assert strategy._tp_size == 1
        assert strategy._pp_size == 1
        assert strategy._cp_size == 1
        assert strategy._ep_size == 1
        assert strategy._distributed_config is None
        assert strategy._moe_config is None
        assert strategy._moe_mesh is None
        assert strategy._checkpoint_keepalive is None
        assert strategy.activation_checkpointing_llm is False
        assert strategy.activation_checkpointing_perception is False

    @pytest.mark.parametrize('weights_only', [None, False, True])
    def test_sharded_checkpoint_metadata_is_retained_after_return(self, monkeypatch, tmp_path, weights_only):
        class CheckpointMetadata:
            pass

        class Model(torch.nn.Module):
            def load_state_dict(self, state_dict, strict):
                assert state_dict == {}
                assert strict is True

        class Reader:
            def __init__(self, path):
                assert path == tmp_path

            def read_metadata(self):
                return object()

        strategy = AutomodelParallelStrategy()
        strategy._model = Model()
        strategy._lightning_module = SimpleNamespace(strict_loading=True)
        strategy._optimizers = []
        strategy.broadcast = lambda path: path
        monkeypatch.setattr(lightning_model_parallel, "_is_sharded_checkpoint", lambda path: path == tmp_path)
        monkeypatch.setattr(dcp, "FileSystemReader", Reader)
        monkeypatch.setattr(dcp, "load", lambda state, checkpoint_id: None)
        monkeypatch.setattr(dcp_state_dict, "get_model_state_dict", lambda model: {})

        def load_metadata(path, *, weights_only=None):
            assert weights_only is policy
            return CheckpointMetadata()

        policy = weights_only
        monkeypatch.setattr("torch.load", load_metadata)

        checkpoint = strategy.load_checkpoint(tmp_path, weights_only=weights_only)
        checkpoint_ref = weakref.ref(checkpoint)
        del checkpoint
        gc.collect()

        assert checkpoint_ref() is strategy._checkpoint_keepalive
        strategy._checkpoint_keepalive = None
        gc.collect()
        assert checkpoint_ref() is None

    def test_accepts_activation_checkpointing_flags(self):
        strategy = AutomodelParallelStrategy(
            activation_checkpointing_llm=True,
            activation_checkpointing_perception=True,
        )
        assert strategy.activation_checkpointing_llm is True
        assert strategy.activation_checkpointing_perception is True

    def test_activation_checkpointing_flags_are_independent(self):
        """Each AC flag can be set without the other."""
        llm_only = AutomodelParallelStrategy(activation_checkpointing_llm=True)
        assert llm_only.activation_checkpointing_llm is True
        assert llm_only.activation_checkpointing_perception is False

        perception_only = AutomodelParallelStrategy(activation_checkpointing_perception=True)
        assert perception_only.activation_checkpointing_llm is False
        assert perception_only.activation_checkpointing_perception is True

    def test_custom_parallelism_sizes(self):
        strategy = AutomodelParallelStrategy(
            dp_size=4,
            dp_replicate_size=2,
            tp_size=2,
            pp_size=2,
            cp_size=2,
            ep_size=4,
        )
        assert strategy._dp_size == 4
        assert strategy._dp_replicate_size == 2
        assert strategy._tp_size == 2
        assert strategy._pp_size == 2
        assert strategy._cp_size == 2
        assert strategy._ep_size == 4

    def test_accepts_distributed_config(self):
        cfg = FSDP2Config(sequence_parallel=True, defer_fsdp_grad_sync=False)
        strategy = AutomodelParallelStrategy(distributed_config=cfg)
        assert strategy.distributed_config is cfg
        assert strategy.distributed_config.sequence_parallel is True
        assert strategy.distributed_config.defer_fsdp_grad_sync is False

    def test_accepts_moe_config(self):
        cfg = MoEParallelizerConfig()
        strategy = AutomodelParallelStrategy(moe_config=cfg)
        assert strategy.moe_config is cfg

    def test_save_distributed_checkpoint_forwarded(self):
        strategy = AutomodelParallelStrategy(save_distributed_checkpoint=False)
        assert strategy._save_distributed_checkpoint is False

    def test_moe_mesh_initially_none(self):
        strategy = AutomodelParallelStrategy()
        assert strategy.moe_mesh is None

    def test_device_mesh_raises_before_setup(self):
        strategy = AutomodelParallelStrategy()
        with pytest.raises(RuntimeError):
            _ = strategy.device_mesh

    def test_distributed_sampler_kwargs_raises_before_setup(self):
        strategy = AutomodelParallelStrategy()
        with pytest.raises(RuntimeError):
            _ = strategy.distributed_sampler_kwargs

    def test_allows_wholly_absent_lazy_optimizer_parameter_state(self):
        active = "optimizer_0.state.llm.model.layer.weight"
        unused = "optimizer_0.state.llm.mtp.layer.weight"
        fields = {"step", "exp_avg", "exp_avg_sq"}
        target = {f"{prefix}.{field}" for prefix in (active, unused) for field in fields}
        checkpoint = {f"{active}.{field}" for field in fields}
        assert _validate_missing_optimizer_state(
            target_keys=target,
            checkpoint_keys=checkpoint,
            parameter_names={"llm.model.layer.weight", "llm.mtp.layer.weight"},
            optimizer_key="optimizer_0",
        ) == ["llm.mtp.layer.weight"]

    def test_rejects_partial_optimizer_parameter_state(self):
        prefix = "optimizer_0.state.llm.mtp.layer.weight"
        with pytest.raises(RuntimeError, match="partial optimizer state"):
            _validate_missing_optimizer_state(
                target_keys={
                    f"{prefix}.step",
                    f"{prefix}.exp_avg",
                    f"{prefix}.exp_avg_sq",
                },
                checkpoint_keys={f"{prefix}.step"},
                parameter_names={"llm.mtp.layer.weight"},
                optimizer_key="optimizer_0",
            )

    def test_rejects_missing_optimizer_metadata(self):
        with pytest.raises(RuntimeError, match="missing optimizer metadata"):
            _validate_missing_optimizer_state(
                target_keys={"optimizer_0.param_groups.0.lr"},
                checkpoint_keys=set(),
                parameter_names=set(),
                optimizer_key="optimizer_0",
            )


# ---------------------------------------------------------------------------
# AutomodelParallelStrategy.load_checkpoint: real DCP round trips
# ---------------------------------------------------------------------------


class TransformerEngineBaseModule(torch.nn.Module):
    """Mimics a Transformer Engine module: its FP8 metadata is empty until FP8 runs in the process."""

    def __init__(self, fp8_ran: bool):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(2))
        self.fp8_meta = torch.arange(4, dtype=torch.uint8) if fp8_ran else torch.empty(0, dtype=torch.uint8)
        self.restored = []

    def get_extra_state(self):
        return self.fp8_meta.clone()

    def set_extra_state(self, state):
        self.restored.append(state)


TransformerEngineBaseModule.__module__ = "transformer_engine.pytorch.module.base"


class FP8Linear(TransformerEngineBaseModule):
    pass


class ExtraStateModule(torch.nn.Module):
    def __init__(self, value: float):
        super().__init__()
        self.value = torch.tensor([value])

    def get_extra_state(self):
        return self.value.clone()

    def set_extra_state(self, state):
        self.value = state.clone()


class ResumeModel(torch.nn.Module):
    def __init__(self, value: float = 0.0, fp8_ran: bool = False, proj_size: int = 2, proj_bias: bool = True):
        super().__init__()
        self.proj = torch.nn.Linear(proj_size, proj_size, bias=proj_bias)
        self.fp8_linear = checkpoint_wrapper(FP8Linear(fp8_ran))  # state-dict keys omit the wrapper name
        self.custom = ExtraStateModule(value)
        self.register_buffer("cached_extra_state", torch.tensor([value]))


def _strategy_for(model):
    strategy = AutomodelParallelStrategy()
    strategy._model = model
    strategy._lightning_module = SimpleNamespace(strict_loading=True)
    strategy._optimizers = []
    strategy.broadcast = lambda obj, src=0: obj
    return strategy


def _save(model, path):
    _strategy_for(model).save_checkpoint({"state_dict": dcp_state_dict.get_model_state_dict(model), "epoch": 3}, path)


class TestLoadCheckpointRoundTrip:
    def test_restores_everything_except_transformer_engine_fp8_metadata(self, tmp_path):
        source = ResumeModel(value=7.0, fp8_ran=True)
        torch.nn.init.normal_(source.proj.weight)
        _save(source, tmp_path)
        target = ResumeModel()

        checkpoint = _strategy_for(target).load_checkpoint(tmp_path)

        assert checkpoint["epoch"] == 3
        torch.testing.assert_close(target.proj.weight, source.proj.weight)
        assert target.custom.value.tolist() == [7.0]
        assert target.cached_extra_state.tolist() == [7.0]
        (restored,) = target.fp8_linear._checkpoint_wrapped_module.restored
        assert restored.numel() == 0  # the fresh process's metadata, not the checkpoint's

    def test_missing_ordinary_tensor_fails(self, tmp_path):
        _save(ResumeModel(proj_bias=False), tmp_path)
        with pytest.raises(CheckpointException, match=r"Missing key .*proj\.bias"):
            _strategy_for(ResumeModel()).load_checkpoint(tmp_path)

    def test_wrong_shaped_ordinary_tensor_fails(self, tmp_path):
        _save(ResumeModel(proj_size=3), tmp_path)
        with pytest.raises(CheckpointException, match=r"Size mismatch .*proj\.weight"):
            _strategy_for(ResumeModel()).load_checkpoint(tmp_path)

    @pytest.mark.gpu
    def test_resumes_after_real_transformer_engine_fp8_step(self, tmp_path):
        if not torch.cuda.is_available():
            pytest.skip("Transformer Engine FP8 requires CUDA")
        te = pytest.importorskip("transformer_engine.pytorch")
        from transformer_engine.common.recipe import DelayedScaling

        if not te.is_fp8_available():
            pytest.skip("this GPU does not support FP8")

        def make_model():
            model = torch.nn.Module()
            model.linear = te.Linear(16, 16, device="cuda")
            return model

        source = make_model()
        with te.fp8_autocast(enabled=True, fp8_recipe=DelayedScaling()):
            source.linear(torch.randn(16, 16, device="cuda"))
        assert source.linear.get_extra_state().numel() > 0
        _save(source, tmp_path)
        target = make_model()

        _strategy_for(target).load_checkpoint(tmp_path)

        torch.testing.assert_close(target.linear.weight, source.linear.weight)


# ---------------------------------------------------------------------------
# _resolve_automodel_configs
# ---------------------------------------------------------------------------


class TestResolveAutomodelConfigs:
    """Tests for _resolve_automodel_configs which operates on an instantiated strategy object."""

    def test_plain_dict_to_fsdp2_config(self):
        strategy = AutomodelParallelStrategy(
            distributed_config={
                "defer_fsdp_grad_sync": False,
                "sequence_parallel": True,
            },
        )
        _resolve_automodel_configs(strategy)
        assert isinstance(strategy.distributed_config, FSDP2Config)
        assert strategy.distributed_config.defer_fsdp_grad_sync is False
        assert strategy.distributed_config.sequence_parallel is True
        # Check that __post_init__ created the default mp_policy
        assert strategy.distributed_config.mp_policy is not None

    def test_plain_dict_to_moe_config(self):
        strategy = AutomodelParallelStrategy(
            moe_config={"reshard_after_forward": True},
        )
        _resolve_automodel_configs(strategy)
        assert isinstance(strategy.moe_config, MoEParallelizerConfig)
        assert strategy.moe_config.reshard_after_forward is True

    def test_noop_when_no_configs(self):
        """Strategy without configs (e.g. DDPStrategy) is untouched."""
        from lightning.pytorch.strategies import DDPStrategy

        strategy = DDPStrategy()
        _resolve_automodel_configs(strategy)  # should not raise

    def test_noop_when_already_objects(self):
        original_cfg = FSDP2Config()
        original_moe = MoEParallelizerConfig()
        strategy = AutomodelParallelStrategy(
            distributed_config=original_cfg,
            moe_config=original_moe,
        )
        _resolve_automodel_configs(strategy)
        assert strategy.distributed_config is original_cfg
        assert strategy.moe_config is original_moe

    def test_noop_when_configs_are_none(self):
        strategy = AutomodelParallelStrategy()
        _resolve_automodel_configs(strategy)
        assert strategy.distributed_config is None
        assert strategy.moe_config is None

    def test_empty_dict_creates_default_configs(self):
        strategy = AutomodelParallelStrategy(distributed_config={}, moe_config={})
        _resolve_automodel_configs(strategy)
        assert isinstance(strategy.distributed_config, FSDP2Config)
        assert isinstance(strategy.moe_config, MoEParallelizerConfig)
        # All defaults should apply
        assert strategy.distributed_config.defer_fsdp_grad_sync is True
        assert strategy.distributed_config.sequence_parallel is False

    def test_nested_target_in_distributed_config(self):
        """A sub-field like mp_policy can use _target_ for Hydra instantiation."""
        strategy = AutomodelParallelStrategy(
            distributed_config={
                "sequence_parallel": True,
                "mp_policy": {
                    "_target_": "torch.distributed.fsdp.MixedPrecisionPolicy",
                    "param_dtype": "torch.bfloat16",
                },
            },
        )
        _resolve_automodel_configs(strategy)
        assert isinstance(strategy.distributed_config, FSDP2Config)
        assert strategy.distributed_config.sequence_parallel is True
        from torch.distributed.fsdp import MixedPrecisionPolicy

        assert isinstance(strategy.distributed_config.mp_policy, MixedPrecisionPolicy)

    def test_both_configs_resolved_together(self):
        strategy = AutomodelParallelStrategy(
            distributed_config={"sequence_parallel": False},
            moe_config={},
        )
        _resolve_automodel_configs(strategy)
        assert isinstance(strategy.distributed_config, FSDP2Config)
        assert isinstance(strategy.moe_config, MoEParallelizerConfig)


# ---------------------------------------------------------------------------
# resolve_trainer_cfg (end-to-end with AutomodelParallelStrategy)
# ---------------------------------------------------------------------------


class TestResolveTrainerCfg:
    def test_automodel_strategy_from_yaml(self):
        """End-to-end: YAML dict config -> instantiated AutomodelParallelStrategy."""
        trainer_cfg = DictConfig(
            {
                "devices": 1,
                "accelerator": "cpu",
                "strategy": {
                    "_target_": "nemo.collections.speechlm2.parts.parallel.AutomodelParallelStrategy",
                    "tp_size": 2,
                    "pp_size": 1,
                    "distributed_config": {
                        "sequence_parallel": True,
                        "defer_fsdp_grad_sync": False,
                    },
                    "moe_config": {},
                },
            }
        )
        resolved = resolve_trainer_cfg(trainer_cfg)
        strategy = resolved["strategy"]
        assert isinstance(strategy, AutomodelParallelStrategy)
        assert strategy._tp_size == 2
        assert strategy._pp_size == 1
        assert isinstance(strategy.distributed_config, FSDP2Config)
        assert strategy.distributed_config.sequence_parallel is True
        assert strategy.distributed_config.defer_fsdp_grad_sync is False
        assert isinstance(strategy.moe_config, MoEParallelizerConfig)

    def test_non_automodel_strategy_unaffected(self):
        """Other strategies (e.g. DDPStrategy) should pass through unchanged."""
        trainer_cfg = DictConfig(
            {
                "devices": 1,
                "accelerator": "cpu",
                "strategy": {
                    "_target_": "lightning.pytorch.strategies.DDPStrategy",
                    "gradient_as_bucket_view": True,
                    "find_unused_parameters": True,
                },
            }
        )
        resolved = resolve_trainer_cfg(trainer_cfg)
        from lightning.pytorch.strategies import DDPStrategy

        assert isinstance(resolved["strategy"], DDPStrategy)

    def test_string_strategy_unaffected(self):
        """A plain string strategy (e.g. 'ddp') should pass through."""
        trainer_cfg = DictConfig(
            {
                "devices": 1,
                "accelerator": "cpu",
                "strategy": "ddp",
            }
        )
        resolved = resolve_trainer_cfg(trainer_cfg)
        assert resolved["strategy"] == "ddp"

    def test_automodel_strategy_with_ac_flags_from_yaml(self):
        """Both AC flags can be set via YAML and survive Hydra instantiation."""
        trainer_cfg = DictConfig(
            {
                "devices": 1,
                "accelerator": "cpu",
                "strategy": {
                    "_target_": "nemo.collections.speechlm2.parts.parallel.AutomodelParallelStrategy",
                    "ep_size": 4,
                    "activation_checkpointing_llm": True,
                    "activation_checkpointing_perception": True,
                },
            }
        )
        resolved = resolve_trainer_cfg(trainer_cfg)
        strategy = resolved["strategy"]
        assert isinstance(strategy, AutomodelParallelStrategy)
        assert strategy.activation_checkpointing_llm is True
        assert strategy.activation_checkpointing_perception is True

    def test_automodel_strategy_without_configs(self):
        """AutomodelParallelStrategy can be specified without distributed_config/moe_config."""
        trainer_cfg = DictConfig(
            {
                "devices": 1,
                "accelerator": "cpu",
                "strategy": {
                    "_target_": "nemo.collections.speechlm2.parts.parallel.AutomodelParallelStrategy",
                    "tp_size": 4,
                    "ep_size": 8,
                },
            }
        )
        resolved = resolve_trainer_cfg(trainer_cfg)
        strategy = resolved["strategy"]
        assert isinstance(strategy, AutomodelParallelStrategy)
        assert strategy._tp_size == 4
        assert strategy._ep_size == 8
        # No configs passed → still None (will be defaulted in setup_environment)
        assert strategy._distributed_config is None
        assert strategy._moe_config is None
