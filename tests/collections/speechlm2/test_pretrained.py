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
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from omegaconf import DictConfig, OmegaConf
from safetensors.torch import save_file

from nemo.collections.speechlm2.modules.perception import IdentityConnector
from nemo.collections.speechlm2.parts import pretrained
from nemo.core.classes.common import UnsafeTargetError
from tests.collections.asr.test_parallel_expert_encoder import (
    _ASR_D_MODEL,
    _MEL_FEATURES,
    build_toy_pe_encoder,
    bundle_config,
    write_bundle,
)
from tests.collections.speechlm2.test_independent_dual_encoder import make_encoder


def test_setup_speech_encoder_hydrates_missing_config_without_weights():
    model = SimpleNamespace(
        cfg=DictConfig(
            {
                "pretrained_asr": "fake-asr",
                "perception": {
                    "target": "nemo.collections.speechlm2.modules.perception.AudioPerceptionModule",
                    "output_dim": 1,
                    "modality_adapter": {"output_dim": 1},
                },
            }
        ),
        llm=SimpleNamespace(config=SimpleNamespace(hidden_size=8)),
    )
    asr_cfg = DictConfig(
        {
            "preprocessor": {"_target_": "fake.Preprocessor"},
            "encoder": {"d_model": 4, "n_layers": 2},
        }
    )

    perception = MagicMock()
    with (
        patch.object(pretrained, "load_pretrained_nemo_config", return_value=asr_cfg) as load_config,
        patch.object(pretrained, "resolve_target_class", return_value=perception),
    ):
        pretrained.setup_speech_encoder(model, pretrained_weights=False)

    load_config.assert_called_once_with(pretrained.ASRModel, "fake-asr")
    perception.assert_called_once()
    assert model.cfg.perception.preprocessor._target_ == "fake.Preprocessor"
    assert model.cfg.perception.encoder.n_layers == 2
    assert model.cfg.perception.output_dim == 8
    assert model.cfg.perception.modality_adapter.output_dim == 8


class _MarkedPerception(pretrained.AudioPerceptionModule):
    """A perception class of the test's own, to see which class `perception.target` instantiates."""


@pytest.mark.parametrize("target", [None, f"{__name__}._MarkedPerception"])
def test_setup_speech_encoder_instantiates_the_configured_target(target):
    perception_cfg = {
        "preprocessor": {
            "_target_": "nemo.collections.asr.modules.AudioToMelSpectrogramPreprocessor",
            "features": 80,
        },
        "encoder": {
            "_target_": "nemo.collections.asr.modules.ConformerEncoder",
            "feat_in": 80,
            "d_model": 16,
            "n_heads": 2,
            "n_layers": 1,
            "subsampling_factor": 4,
            "ff_expansion_factor": 2,
            "conv_kernel_size": 5,
        },
        "modality_adapter": {
            "_target_": "nemo.collections.speechlm2.modules.perception.IdentityConnector",
            "d_model": 16,
        },
        "output_dim": 8,
    }
    if target is not None:
        perception_cfg["target"] = target
    model = SimpleNamespace(cfg=DictConfig({"pretrained_asr": "unused", "perception": perception_cfg}), llm=None)

    pretrained.setup_speech_encoder(model, pretrained_weights=False)

    expected = pretrained.AudioPerceptionModule if target is None else _MarkedPerception
    assert type(model.perception) is expected


def test_resolve_target_class_rejects_unlisted_and_foreign_targets():
    """The key goes through the target allowlist, and the class must derive from the model's base."""
    from nemo.collections.speechlm2.parts.model_loading import resolve_target_class

    with pytest.raises(UnsafeTargetError):
        resolve_target_class("os.path.join", pretrained.AudioPerceptionModule, "perception.target")
    with pytest.raises(TypeError, match="perception.target"):
        resolve_target_class(
            "nemo.collections.speechlm2.modules.perception.IdentityConnector",
            pretrained.AudioPerceptionModule,
            "perception.target",
        )


@pytest.mark.parametrize(
    ("chunk_size_seconds", "packed_encoder_sequences"),
    [(None, False), (30, False), (30, True)],
)
def test_setup_parallel_expert_encoder_maps_shared_chunk_size(chunk_size_seconds, packed_encoder_sequences):
    pe_encoder_overrides = {
        "speaker_feature_config_version": 1,
        "speaker_feature_mode": "continuous",
        "speaker_activity_threshold": None,
        "diar_normalize_type": "per_feature",
    }
    pe_encoder = SimpleNamespace(
        d_model=4,
        n_spk=8,
        _feat_in=80,
        freeze_asr=False,
        freeze_diar=True,
        spk_kernel_scale=1.0,
        chunk_size_seconds=45.0,
        _bundle_config=DictConfig({"chunk_size_seconds": 45.0}),
        online_inference_enabled=False,
    )
    model = SimpleNamespace(
        cfg=DictConfig(
            {
                "pe_encoder_path": "/tmp/placeholderParallelExpertEncoder.nemo",
                "pe_encoder_overrides": pe_encoder_overrides,
                "encoder_chunk_size_seconds": chunk_size_seconds,
                "packed_encoder_sequences": packed_encoder_sequences,
                "perception": {
                    "preprocessor": {"features": 80, "normalize": "per_feature"},
                    "modality_adapter": {"d_model": 4},
                },
            }
        ),
        perception=SimpleNamespace(
            encoder=SimpleNamespace(d_model=4),
            modality_adapter=object(),
            proj=torch.nn.Linear(4, 8),
            preprocessor=SimpleNamespace(featurizer=SimpleNamespace(normalize="per_feature")),
        ),
    )

    with patch.object(pretrained.ParallelExpertEncoderPT, "load_from_nemo", return_value=pe_encoder) as load:
        pretrained.setup_parallel_expert_encoder(model)

    load.assert_called_once_with(
        "/tmp/placeholderParallelExpertEncoder.nemo",
        map_location="cpu",
        strict=True,
        config_overrides=pe_encoder_overrides,
    )
    assert pe_encoder.chunk_size_seconds == chunk_size_seconds
    assert pe_encoder._bundle_config.chunk_size_seconds == chunk_size_seconds
    assert model.perception.preprocessor.featurizer.normalize is None
    assert model.cfg.perception.preprocessor.normalize is None


def test_setup_parallel_expert_encoder_mounts_a_bundle_with_the_diarization_backend_override(tmp_path):
    """The recipe's ``pe_encoder_overrides.diar_packed_rel_pos_attention`` reaches the diarization encoder of a
    bundle mounted through ``pe_encoder_path``, with the bundle's weights loaded strictly."""
    source = build_toy_pe_encoder().eval()
    archive = tmp_path / "pee.nemo"
    write_bundle(archive, bundle_config(), {f"encoder.{key}": value for key, value in source.state_dict().items()})
    model = SimpleNamespace(
        cfg=DictConfig(
            {
                "pe_encoder_path": str(archive),
                "pe_encoder_overrides": {"diar_packed_rel_pos_attention": "flex"},
                "perception": {
                    "preprocessor": {"features": _MEL_FEATURES, "normalize": "per_feature"},
                    "modality_adapter": {"d_model": _ASR_D_MODEL},
                },
            }
        ),
        perception=SimpleNamespace(
            encoder=SimpleNamespace(d_model=_ASR_D_MODEL),
            modality_adapter=object(),
            proj=torch.nn.Linear(_ASR_D_MODEL, 8),
            preprocessor=SimpleNamespace(featurizer=SimpleNamespace(normalize="per_feature")),
        ),
    )

    pretrained.setup_parallel_expert_encoder(model)

    mounted = model.perception.encoder
    assert mounted.diarization_model.encoder.packed_rel_pos_attention == "flex"
    assert mounted.asr_encoder.packed_rel_pos_attention == "triton"
    assert set(mounted.state_dict()) == set(source.state_dict())
    for key, value in source.state_dict().items():
        torch.testing.assert_close(mounted.state_dict()[key], value)
    assert model.perception.preprocessor.featurizer.normalize is None


def test_setup_parallel_expert_encoder_constructs_inline_export_architecture():
    inline_config = {"target": "ParallelExpertEncoderPT", "asr_encoder_cfg": {}, "diarization_model_cfg": {}}
    pe_encoder = SimpleNamespace(
        d_model=4,
        n_spk=8,
        _feat_in=80,
        freeze_asr=False,
        freeze_diar=True,
        spk_kernel_scale=1.0,
        chunk_size_seconds=45.0,
        _bundle_config=DictConfig({"chunk_size_seconds": 45.0}),
        online_inference_enabled=False,
    )
    model = SimpleNamespace(
        cfg=DictConfig(
            {
                "pe_encoder_path": None,
                "pe_encoder_config": inline_config,
                "encoder_chunk_size_seconds": 30.0,
                "perception": {
                    "preprocessor": {"features": 80, "normalize": "per_feature"},
                    "modality_adapter": {"d_model": 4},
                },
            }
        ),
        perception=SimpleNamespace(
            encoder=SimpleNamespace(d_model=4),
            modality_adapter=object(),
            proj=torch.nn.Linear(4, 8),
            preprocessor=SimpleNamespace(featurizer=SimpleNamespace(normalize="per_feature")),
        ),
    )

    with patch.object(pretrained.ParallelExpertEncoderPT, "from_inline_config", return_value=pe_encoder) as build:
        pretrained.setup_parallel_expert_encoder(model)

    build.assert_called_once_with(model.cfg.pe_encoder_config, map_location="cpu")
    assert model.perception.encoder is pe_encoder
    assert pe_encoder.chunk_size_seconds == 30.0
    assert model.perception.preprocessor.featurizer.normalize is None


def test_setup_parallel_expert_encoder_rejects_path_and_inline_config_together():
    model = SimpleNamespace(
        cfg=DictConfig(
            {
                "pe_encoder_path": "/tmp/encoder.nemo",
                "pe_encoder_config": {"target": "ParallelExpertEncoderPT"},
            }
        )
    )

    with pytest.raises(ValueError, match="mutually exclusive"):
        pretrained.setup_parallel_expert_encoder(model)


@pytest.mark.parametrize(
    ("cfg_update", "match"),
    [
        (
            {
                "encoder_chunk_size_seconds": 30.0,
                "packed_encoder_sequences": True,
                "encoder_chunk_batch_size": 2,
            },
            "encoder_chunk_batch_size is not supported",
        ),
        (
            {"encoder_chunk_size_seconds": -1.0, "packed_encoder_sequences": True},
            "encoder_chunk_size_seconds must be positive or null",
        ),
        (
            {"pe_asr_chunk_size_seconds": 30.0},
            "use model.encoder_chunk_size_seconds",
        ),
    ],
)
def test_setup_parallel_expert_encoder_validates_shared_chunking_config(cfg_update, match):
    pe_encoder = SimpleNamespace(chunk_size_seconds=None)
    cfg = {
        "pe_encoder_path": "/tmp/placeholderParallelExpertEncoder.nemo",
        "perception": {},
    }
    cfg.update(cfg_update)
    model = SimpleNamespace(
        cfg=DictConfig(cfg),
        perception=SimpleNamespace(encoder=object()),
    )

    with (
        patch.object(pretrained.ParallelExpertEncoderPT, "load_from_nemo", return_value=pe_encoder),
        pytest.raises(ValueError, match=match),
    ):
        pretrained.setup_parallel_expert_encoder(model)


def _mock_automodel_loader(config):
    automodel = SimpleNamespace(from_config=MagicMock(return_value=object()), from_pretrained=MagicMock())
    return (
        automodel,
        patch.object(pretrained.AutoConfig, "from_pretrained", return_value=config),
        patch.dict(
            "sys.modules",
            {"nemo_automodel": SimpleNamespace(NeMoAutoModelForCausalLM=automodel)},
        ),
        patch("nemo.collections.speechlm2.parts.automodel_compat.remove_automodel_backend_for_hf_fallback"),
    )


def test_load_pretrained_automodel_llm_builds_missing_mtp_before_loading_weights():
    config = SimpleNamespace(num_nextn_predict_layers=0, name_or_path="base-checkpoint")
    automodel, config_patch, module_patch, compat_patch = _mock_automodel_loader(config)

    with (
        config_patch,
        module_patch,
        compat_patch,
        patch.object(
            pretrained,
            "_resolve_automodel_checkpoint_path",
            return_value="base-checkpoint",
        ),
        patch.object(pretrained, "_load_automodel_base_checkpoint_without_mtp", create=True) as base_load,
    ):
        result = pretrained.load_pretrained_automodel_llm(
            "base-checkpoint",
            pretrained_weights=True,
            dtype=torch.bfloat16,
            mtp_config_overrides={
                "num_nextn_predict_layers": 1,
                "mtp_hybrid_override_pattern": "*",
                "mtp_layers_block_type": None,
            },
        )

    assert result is automodel.from_config.return_value
    assert config.num_nextn_predict_layers == 1
    assert config.mtp_hybrid_override_pattern == "*"
    assert config.mtp_layers_block_type is None
    automodel.from_config.assert_called_once_with(
        config,
        torch_dtype=torch.bfloat16,
        load_base_model=False,
        trust_remote_code=False,
    )
    base_load.assert_called_once_with(result, "base-checkpoint", {})
    automodel.from_pretrained.assert_not_called()


def test_load_pretrained_automodel_llm_points_to_trust_remote_code_for_read_only_mtp_config():
    class ReadOnlyMTPConfig(SimpleNamespace):
        @property
        def mtp_hybrid_override_pattern(self):
            return None

    config = ReadOnlyMTPConfig(num_nextn_predict_layers=0, name_or_path="base-checkpoint")
    automodel, config_patch, module_patch, compat_patch = _mock_automodel_loader(config)

    with (
        config_patch,
        module_patch,
        compat_patch,
        patch.object(pretrained, "_resolve_automodel_checkpoint_path", return_value="base-checkpoint"),
        pytest.raises(AttributeError, match=r"\+\+model\.trust_remote_code=true"),
    ):
        pretrained.load_pretrained_automodel_llm(
            "base-checkpoint",
            mtp_config_overrides={"num_nextn_predict_layers": 1, "mtp_hybrid_override_pattern": "*"},
        )
    automodel.from_config.assert_not_called()


def test_load_pretrained_automodel_llm_preserves_native_mtp_config_by_default():
    config = SimpleNamespace(
        num_nextn_predict_layers=1,
        mtp_hybrid_override_pattern="*E",
        name_or_path="native-mtp-checkpoint",
    )
    automodel, config_patch, module_patch, compat_patch = _mock_automodel_loader(config)

    with (
        config_patch,
        module_patch,
        compat_patch,
        patch.object(
            pretrained,
            "_resolve_automodel_checkpoint_path",
            return_value="native-mtp-checkpoint",
        ),
        patch.object(pretrained, "_load_automodel_base_checkpoint_without_mtp", create=True) as base_load,
    ):
        pretrained.load_pretrained_automodel_llm(
            "native-mtp-checkpoint",
            mtp_config_overrides={
                "num_nextn_predict_layers": 2,
                "mtp_hybrid_override_pattern": "**",
            },
        )

    assert config.num_nextn_predict_layers == 1
    assert config.mtp_hybrid_override_pattern == "*E"
    automodel.from_pretrained.assert_called_once_with(
        "native-mtp-checkpoint",
        torch_dtype=torch.float32,
        trust_remote_code=False,
    )
    automodel.from_config.assert_not_called()
    base_load.assert_not_called()


def test_load_pretrained_automodel_llm_can_replace_native_mtp_config():
    config = SimpleNamespace(
        num_nextn_predict_layers=1,
        mtp_hybrid_override_pattern="*E",
        name_or_path="native-mtp-checkpoint",
    )
    automodel, config_patch, module_patch, compat_patch = _mock_automodel_loader(config)

    with (
        config_patch,
        module_patch,
        compat_patch,
        patch.object(
            pretrained,
            "_resolve_automodel_checkpoint_path",
            return_value="native-mtp-checkpoint",
        ),
        patch.object(pretrained, "_load_automodel_base_checkpoint_without_mtp", create=True) as base_load,
    ):
        result = pretrained.load_pretrained_automodel_llm(
            "native-mtp-checkpoint",
            mtp_config_overrides={
                "num_nextn_predict_layers": 2,
                "mtp_hybrid_override_pattern": "**",
                "mtp_layers_block_type": None,
            },
            replace_mtp_config=True,
        )

    assert config.num_nextn_predict_layers == 2
    assert config.mtp_hybrid_override_pattern == "**"
    assert config.mtp_layers_block_type is None
    automodel.from_config.assert_called_once_with(
        config,
        torch_dtype=torch.float32,
        load_base_model=False,
        trust_remote_code=False,
    )
    base_load.assert_called_once_with(result, "native-mtp-checkpoint", {})


_REPEATED_MTP_OVERRIDES = {
    "num_nextn_predict_layers": 1,
    "mtp_hybrid_override_pattern": "*",
}


@pytest.mark.parametrize(
    "mtp_config_overrides",
    [
        pytest.param(None, id="native-config-only"),
        pytest.param(_REPEATED_MTP_OVERRIDES, id="fallback-config-present"),
    ],
)
def test_load_pretrained_automodel_llm_accepts_one_depth_native_head_as_repeated(
    mtp_config_overrides,
):
    config = SimpleNamespace(
        num_nextn_predict_layers=1,
        mtp_hybrid_override_pattern="*E",
        name_or_path="one-depth-mtp-checkpoint",
    )
    automodel, config_patch, module_patch, compat_patch = _mock_automodel_loader(config)
    loader_kwargs = {
        "num_nextn_predict_layers": 4,
        "mtp_use_repeated_layer": True,
    }
    if mtp_config_overrides is not None:
        loader_kwargs["mtp_config_overrides"] = mtp_config_overrides

    with (
        config_patch as config_loader,
        module_patch,
        compat_patch,
        patch.object(
            pretrained,
            "_resolve_automodel_checkpoint_path",
            return_value="one-depth-mtp-checkpoint",
        ) as resolve_checkpoint,
    ):
        pretrained.load_pretrained_automodel_llm("one-depth-mtp-checkpoint", **loader_kwargs)

    resolve_checkpoint.assert_called_once_with("one-depth-mtp-checkpoint", {})
    config_loader.assert_called_once_with(
        "one-depth-mtp-checkpoint",
        trust_remote_code=False,
        local_files_only=True,
    )
    automodel.from_pretrained.assert_called_once_with(
        "one-depth-mtp-checkpoint",
        torch_dtype=torch.float32,
        trust_remote_code=False,
        num_nextn_predict_layers=4,
        mtp_use_repeated_layer=True,
    )
    automodel.from_config.assert_not_called()


@pytest.mark.parametrize(
    "mtp_config_overrides",
    [
        pytest.param(None, id="native-config-only"),
        pytest.param(_REPEATED_MTP_OVERRIDES, id="fallback-config-present"),
    ],
)
def test_load_pretrained_automodel_llm_rejects_multi_depth_native_head_as_repeated(
    mtp_config_overrides,
):
    config = SimpleNamespace(
        num_nextn_predict_layers=4,
        mtp_hybrid_override_pattern="*E",
        name_or_path="independent-mtp-checkpoint",
    )
    automodel, config_patch, module_patch, compat_patch = _mock_automodel_loader(config)
    loader_kwargs = {
        "num_nextn_predict_layers": 4,
        "mtp_use_repeated_layer": True,
    }
    if mtp_config_overrides is not None:
        loader_kwargs["mtp_config_overrides"] = mtp_config_overrides

    with (
        config_patch,
        module_patch,
        compat_patch,
        patch.object(
            pretrained,
            "_resolve_automodel_checkpoint_path",
            return_value="independent-mtp-checkpoint",
        ),
        pytest.raises(ValueError, match="one physical MTP depth"),
    ):
        pretrained.load_pretrained_automodel_llm("independent-mtp-checkpoint", **loader_kwargs)

    automodel.from_pretrained.assert_not_called()
    automodel.from_config.assert_not_called()


def test_load_pretrained_automodel_llm_builds_repeated_head_for_checkpoint_without_mtp():
    config = SimpleNamespace(num_nextn_predict_layers=0, name_or_path="base-checkpoint")
    automodel, config_patch, module_patch, compat_patch = _mock_automodel_loader(config)

    with (
        config_patch,
        module_patch,
        compat_patch,
        patch.object(
            pretrained,
            "_resolve_automodel_checkpoint_path",
            return_value="base-checkpoint",
        ),
        patch.object(pretrained, "_load_automodel_base_checkpoint_without_mtp", create=True) as base_load,
    ):
        result = pretrained.load_pretrained_automodel_llm(
            "base-checkpoint",
            mtp_config_overrides=_REPEATED_MTP_OVERRIDES,
            num_nextn_predict_layers=4,
            mtp_use_repeated_layer=True,
        )

    assert config.num_nextn_predict_layers == 1
    automodel.from_config.assert_called_once_with(
        config,
        torch_dtype=torch.float32,
        load_base_model=False,
        trust_remote_code=False,
        num_nextn_predict_layers=4,
        mtp_use_repeated_layer=True,
    )
    base_load.assert_called_once_with(
        result,
        "base-checkpoint",
        {"num_nextn_predict_layers": 4, "mtp_use_repeated_layer": True},
    )
    automodel.from_pretrained.assert_not_called()


@pytest.mark.parametrize(
    ("checkpoint_depth", "mtp_config_overrides"),
    [
        pytest.param(0, _REPEATED_MTP_OVERRIDES, id="fresh-head"),
        pytest.param(1, None, id="native-head"),
    ],
)
def test_load_pretrained_automodel_llm_builds_repeated_model_without_checkpoint_weights(
    checkpoint_depth, mtp_config_overrides
):
    config = SimpleNamespace(num_nextn_predict_layers=checkpoint_depth, name_or_path="config-only-checkpoint")
    automodel, config_patch, module_patch, compat_patch = _mock_automodel_loader(config)
    loader_kwargs = {
        "num_nextn_predict_layers": 4,
        "mtp_use_repeated_layer": True,
    }
    if mtp_config_overrides is not None:
        loader_kwargs["mtp_config_overrides"] = mtp_config_overrides

    with (
        config_patch,
        module_patch,
        compat_patch,
        patch.object(
            pretrained,
            "_resolve_automodel_checkpoint_path",
            return_value="config-only-checkpoint",
        ) as resolve_checkpoint,
        patch.object(pretrained, "_load_automodel_base_checkpoint_without_mtp", create=True) as base_load,
    ):
        result = pretrained.load_pretrained_automodel_llm(
            "config-only-checkpoint",
            pretrained_weights=False,
            **loader_kwargs,
        )

    assert result is automodel.from_config.return_value
    assert config.num_nextn_predict_layers == 1
    resolve_checkpoint.assert_called_once_with("config-only-checkpoint", {}, include_weights=False)
    automodel.from_config.assert_called_once_with(
        config,
        torch_dtype=torch.float32,
        load_base_model=False,
        trust_remote_code=False,
        num_nextn_predict_layers=4,
        mtp_use_repeated_layer=True,
    )
    automodel.from_pretrained.assert_not_called()
    base_load.assert_not_called()


def test_load_pretrained_automodel_llm_rejects_repeated_mode_without_head_definition():
    config = SimpleNamespace(num_nextn_predict_layers=0, name_or_path="base-checkpoint")
    automodel, config_patch, module_patch, compat_patch = _mock_automodel_loader(config)

    with (
        config_patch,
        module_patch,
        compat_patch,
        patch.object(
            pretrained,
            "_resolve_automodel_checkpoint_path",
            return_value="base-checkpoint",
        ),
        pytest.raises(ValueError, match="requires either a checkpoint with a native MTP head"),
    ):
        pretrained.load_pretrained_automodel_llm(
            "base-checkpoint",
            num_nextn_predict_layers=4,
            mtp_use_repeated_layer=True,
        )

    automodel.from_pretrained.assert_not_called()
    automodel.from_config.assert_not_called()


def test_load_pretrained_automodel_llm_rejects_replace_without_config_overrides():
    with pytest.raises(ValueError, match="requires mtp_config_overrides"):
        pretrained.load_pretrained_automodel_llm(
            "native-mtp-checkpoint",
            replace_mtp_config=True,
        )


def test_load_pretrained_automodel_llm_forwards_hf_resolution_kwargs():
    config = SimpleNamespace(num_nextn_predict_layers=0, name_or_path="private-checkpoint")
    automodel, config_patch, module_patch, compat_patch = _mock_automodel_loader(config)

    with (
        config_patch as config_loader,
        module_patch,
        compat_patch,
        patch.object(
            pretrained,
            "_resolve_automodel_checkpoint_path",
            return_value="/cache/exact-snapshot/subdir",
            create=True,
        ) as resolve_checkpoint,
        patch.object(pretrained, "_load_automodel_base_checkpoint_without_mtp", create=True) as base_load,
    ):
        result = pretrained.load_pretrained_automodel_llm(
            "private-checkpoint",
            trust_remote_code=True,
            mtp_config_overrides={
                "num_nextn_predict_layers": 1,
                "mtp_hybrid_override_pattern": "*",
            },
            token="secret-token",
            revision="exact-revision",
            cache_dir="/cache",
            local_files_only=True,
            subfolder="subdir",
        )

    config_loader.assert_called_once_with(
        "/cache/exact-snapshot/subdir",
        trust_remote_code=True,
        local_files_only=True,
    )
    resolve_checkpoint.assert_called_once_with(
        "private-checkpoint",
        {
            "token": "secret-token",
            "revision": "exact-revision",
            "cache_dir": "/cache",
            "local_files_only": True,
            "subfolder": "subdir",
        },
    )
    automodel.from_config.assert_called_once_with(
        config,
        torch_dtype=torch.float32,
        load_base_model=False,
        trust_remote_code=True,
        cache_dir="/cache",
    )
    base_load.assert_called_once_with(result, "/cache/exact-snapshot/subdir", {"cache_dir": "/cache"})


@pytest.mark.parametrize("pretrained_weights", [False, True])
def test_load_pretrained_automodel_llm_hf_fallback_accepts_disabled_mtp(tmp_path, pretrained_weights):
    automodel = _install_cpu_hf_fallback_automodel()
    checkpoint = _save_tiny_gpt2_config(tmp_path)

    # SALMAutomodel passes num_nextn_predict_layers=0 whenever MTP is disabled.
    with patch.object(automodel, "NeMoAutoModelForCausalLM", _CpuHFFallbackAutoModel):
        llm = pretrained.load_pretrained_automodel_llm(
            checkpoint, pretrained_weights=pretrained_weights, num_nextn_predict_layers=0
        )

    assert type(llm).__name__ == "GPT2LMHeadModel"


@pytest.mark.parametrize(
    "mtp_kwargs",
    [
        {"num_nextn_predict_layers": 1},
        {"num_nextn_predict_layers": 0, "mtp_loss_scaling_factor": 0.1},
        {"mtp_config_overrides": {"num_nextn_predict_layers": 1}},
    ],
)
@pytest.mark.parametrize("pretrained_weights", [False, True])
def test_load_pretrained_automodel_llm_hf_fallback_rejects_mtp(tmp_path, mtp_kwargs, pretrained_weights):
    automodel = _install_cpu_hf_fallback_automodel()
    checkpoint = _save_tiny_gpt2_config(tmp_path)

    with (
        patch.object(automodel, "NeMoAutoModelForCausalLM", _CpuHFFallbackAutoModel),
        pytest.raises(ValueError, match="does not support Multi-Token Prediction"),
    ):
        pretrained.load_pretrained_automodel_llm(checkpoint, pretrained_weights=pretrained_weights, **mtp_kwargs)


@pytest.mark.parametrize(
    ("include_weights", "expected_extra_kwargs"),
    [(True, {}), (False, {"allow_patterns": ["*.json", "*.py"]})],
)
def test_resolve_automodel_checkpoint_path_uses_exact_snapshot(tmp_path, include_weights, expected_extra_kwargs):
    snapshot_root = tmp_path / "snapshot"
    expected_path = snapshot_root / "weights"
    expected_path.mkdir(parents=True)

    with patch("huggingface_hub.snapshot_download", return_value=str(snapshot_root)) as snapshot_download:
        result = pretrained._resolve_automodel_checkpoint_path(
            "private-checkpoint",
            {
                "cache_dir": str(tmp_path / "cache"),
                "local_files_only": True,
                "revision": "exact-revision",
                "subfolder": "weights",
                "token": "secret-token",
            },
            include_weights=include_weights,
        )

    assert result == str(expected_path)
    snapshot_download.assert_called_once_with(
        repo_id="private-checkpoint",
        cache_dir=str(tmp_path / "cache"),
        local_files_only=True,
        revision="exact-revision",
        token="secret-token",
        **expected_extra_kwargs,
    )


def test_automodel_mtp_depth_supports_non_nemotron_config_fields():
    assert (
        pretrained._automodel_config_mtp_depth(
            SimpleNamespace(
                num_nextn_predict_layers=2,
                mtp_hybrid_override_pattern=None,
                mtp_layers_block_type=None,
            )
        )
        == 2
    )
    assert (
        pretrained._automodel_config_mtp_depth(SimpleNamespace(num_nextn_predict_layers=None, mtp_num_hidden_layers=2))
        == 2
    )


def test_automodel_base_load_skips_checkpoint_mtp_for_fresh_head(tmp_path):
    model = SimpleNamespace(config=SimpleNamespace(model_type="nemotron_h"), backbone=object())

    with (
        patch("nemo_automodel.components.checkpoint.checkpointing.Checkpointer") as checkpointer_cls,
        patch.object(torch.cuda, "is_available", return_value=False),
    ):
        pretrained._load_automodel_base_checkpoint_without_mtp(
            model,
            str(tmp_path),
            {},
        )

    checkpoint_config = checkpointer_cls.call_args.args[0]
    assert checkpoint_config.skip_task_head_prefixes_for_base_model == ["mtp."]
    checkpointer_cls.return_value.load_base_model.assert_called_once_with(
        model,
        torch.device("cpu"),
        None,
        str(tmp_path),
        load_base_model=True,
    )
    checkpointer_cls.return_value.load_model.assert_not_called()


@pytest.mark.parametrize("checkpoint_format", ["bin", "safetensors"])
def test_automodel_base_load_keeps_fresh_mtp_on_direct_fast_paths(tmp_path, checkpoint_format):
    class IdentityStateDictAdapter:
        def __init__(self):
            self.loaded_keys = None

        def from_hf(self, state_dict, **_kwargs):
            self.loaded_keys = set(state_dict)
            return state_dict

        def to_hf(self, state_dict, **_kwargs):
            return state_dict

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.base = torch.nn.Linear(2, 2, bias=False)
            self.mtp = torch.nn.Linear(2, 2, bias=False)
            self.config = SimpleNamespace(model_type="tiny_test", tie_word_embeddings=False)
            self.state_dict_adapter = IdentityStateDictAdapter()

    model = TinyModel()
    fresh_mtp = model.mtp.weight.detach().clone()
    checkpoint_state = {
        "base.weight": torch.full_like(model.base.weight, 3.0),
        "mtp.weight": torch.full_like(model.mtp.weight, 9.0),
    }
    if checkpoint_format == "bin":
        torch.save(checkpoint_state, tmp_path / "pytorch_model.bin")
    else:
        # Exercise Automodel's single-device custom-model safetensors branch.
        TinyModel.__module__ = "nemo_automodel.components.models.test"
        save_file(checkpoint_state, tmp_path / "model.safetensors")

    pretrained._load_automodel_base_checkpoint_without_mtp(model, str(tmp_path), {})

    torch.testing.assert_close(model.base.weight, torch.full_like(model.base.weight, 3.0))
    torch.testing.assert_close(model.mtp.weight, fresh_mtp)
    assert model.state_dict_adapter.loaded_keys == {"base.weight"}


def test_exclude_mtp_checkpoint_state_restores_hook_and_adapter_after_error():
    class IdentityStateDictAdapter:
        def from_hf(self, state_dict, **_kwargs):
            return state_dict

    def fail_checkpoint_load():
        raise RuntimeError("checkpoint load failed")

    model = torch.nn.Linear(2, 2)
    model.state_dict_adapter = IdentityStateDictAdapter()

    with pytest.raises(RuntimeError, match="checkpoint load failed"):
        with pretrained._exclude_mtp_checkpoint_state(model):
            assert model._load_state_dict_pre_hooks
            assert "from_hf" in model.state_dict_adapter.__dict__
            fail_checkpoint_load()

    assert not model._load_state_dict_pre_hooks
    assert "from_hf" not in model.state_dict_adapter.__dict__
    assert model.state_dict_adapter.from_hf.__func__ is IdentityStateDictAdapter.from_hf


def _pe_model(cfg_update):
    pe_cfg = {
        "perception": {
            "preprocessor": {"features": 80, "normalize": "per_feature"},
            "modality_adapter": {"d_model": 4},
        },
    }
    pe_cfg.update(cfg_update)
    return SimpleNamespace(
        cfg=DictConfig(pe_cfg),
        perception=SimpleNamespace(
            encoder=SimpleNamespace(d_model=4),
            modality_adapter=object(),
            proj=torch.nn.Linear(4, 8),
            preprocessor=SimpleNamespace(featurizer=SimpleNamespace(normalize="per_feature")),
        ),
    )


def test_setup_parallel_expert_encoder_builds_from_inline_config():
    pe_encoder = SimpleNamespace(
        d_model=4,
        n_spk=8,
        _feat_in=80,
        freeze_asr=False,
        freeze_diar=True,
        spk_kernel_scale=1.0,
        chunk_size_seconds=45.0,
        _bundle_config=DictConfig({"chunk_size_seconds": 45.0}),
        online_inference_enabled=False,
    )
    inline = {"encoder": {"d_model": 4}}
    model = _pe_model({"pe_encoder_config": inline})
    with (
        patch.object(pretrained.ParallelExpertEncoderPT, "from_inline_config", return_value=pe_encoder) as build,
        patch.object(pretrained.ParallelExpertEncoderPT, "load_from_nemo") as load,
    ):
        pretrained.setup_parallel_expert_encoder(model)
    build.assert_called_once()
    assert dict(build.call_args.args[0]) == inline
    load.assert_not_called()


@pytest.mark.parametrize(
    ("cfg_update", "match"),
    [
        (
            {"pe_encoder_path": "/tmp/placeholder.nemo", "pe_encoder_config": {"encoder": {}}},
            "mutually exclusive",
        ),
        (
            {"pe_encoder_config": {"encoder": {}}, "pe_encoder_overrides": {"diar_normalize_type": "none"}},
            "pe_encoder_overrides",
        ),
    ],
)
def test_setup_parallel_expert_encoder_inline_config_validation(cfg_update, match):
    model = _pe_model(cfg_update)
    with (
        patch.object(pretrained.ParallelExpertEncoderPT, "from_inline_config"),
        patch.object(pretrained.ParallelExpertEncoderPT, "load_from_nemo"),
        pytest.raises(ValueError, match=match),
    ):
        pretrained.setup_parallel_expert_encoder(model)


def test_set_model_dict_for_partial_init_warns_about_unmatched_checkpoint_tensors():
    model_dict = {"a.weight": torch.zeros(2), "b.weight": torch.zeros(3)}
    pretrained_dict = {"a.weight": torch.ones(2), "renamed.weight": torch.ones(3)}
    with patch.object(pretrained.logging, "warning") as warn:
        out = pretrained.set_model_dict_for_partial_init(pretrained_dict, model_dict)
    assert torch.equal(out["a.weight"], torch.ones(2))
    assert torch.equal(out["b.weight"], torch.zeros(3))
    assert warn.call_count == 1
    assert "renamed.weight" in warn.call_args.args[0]


def test_set_model_dict_for_partial_init_is_silent_when_all_tensors_match():
    model_dict = {"a.weight": torch.zeros(2)}
    with patch.object(pretrained.logging, "warning") as warn:
        pretrained.set_model_dict_for_partial_init({"a.weight": torch.ones(2)}, model_dict)
    warn.assert_not_called()


class _TinyPerception(torch.nn.Module):
    """Stand-in for AudioPerceptionModule: a real nn.Module whose encoder the PE mount replaces."""

    def __init__(self, d_model: int):
        super().__init__()
        self.encoder = torch.nn.Linear(1, 1)
        self.encoder.d_model = 1
        self.modality_adapter = torch.nn.Identity()
        self.proj = torch.nn.Linear(d_model, 8)
        self.preprocessor = SimpleNamespace(featurizer=SimpleNamespace(normalize="per_feature"))


def test_inline_pe_encoder_config_mounts_through_setup_speech_encoder_and_restores_weights(tmp_path):
    from nemo.collections.asr.modules.parallel_expert_encoder import ParallelExpertEncoderPT
    from tests.collections.asr.test_parallel_expert_encoder import bundle_config

    inline = OmegaConf.to_container(bundle_config(), resolve=True)
    reference = ParallelExpertEncoderPT.from_inline_config(inline)
    d_model = int(reference.d_model)
    # Known, non-default tensors to restore through the regular checkpoint path.
    expected = {k: torch.full_like(v, 0.25) if v.is_floating_point() else v for k, v in reference.state_dict().items()}
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    save_file(
        {f"perception.encoder.{k}": v.contiguous() for k, v in expected.items()}, str(ckpt_dir / "model.safetensors")
    )

    model = SimpleNamespace(
        cfg=DictConfig(
            {
                "pretrained_asr": "unused-asr",
                "pe_encoder_config": inline,
                "perception": {
                    "preprocessor": {"features": int(reference._feat_in), "normalize": "per_feature"},
                    "encoder": {"d_model": 1},
                    "modality_adapter": {"d_model": d_model},
                },
            }
        ),
        llm=None,
    )
    with (
        patch.object(pretrained, "AudioPerceptionModule", side_effect=lambda cfg: _TinyPerception(d_model)),
        patch.object(pretrained.ParallelExpertEncoderPT, "load_from_nemo") as load_from_nemo,
    ):
        pretrained.setup_speech_encoder(model, pretrained_weights=False)
    load_from_nemo.assert_not_called()
    assert type(model.perception.encoder).__name__ == type(reference).__name__

    with patch.object(pretrained.logging, "warning") as warn:
        pretrained.init_perception_from_checkpoint(model, str(ckpt_dir))
    warn.assert_not_called()  # every checkpoint tensor found its parameter
    restored = model.perception.encoder.state_dict()
    assert set(restored) == set(expected)
    for key, value in expected.items():
        torch.testing.assert_close(restored[key], value)


def _install_cpu_hf_fallback_automodel():
    """Import Automodel for its real HF-fallback model selection; skip when unavailable."""
    return pytest.importorskip("nemo_automodel")


def _save_tiny_gpt2_config(path) -> str:
    """Save a tiny local GPT-2 config, which Automodel serves through its Hugging Face fallback."""
    from transformers import GPT2Config

    GPT2Config(vocab_size=16, n_positions=16, n_embd=8, n_layer=1, n_head=2).save_pretrained(path)
    return str(path)


class _CpuHFFallbackAutoModel:
    """CPU stand-in for Automodel's HF fallback: forwards extra kwargs to the HF model constructor."""

    @staticmethod
    def from_config(config, torch_dtype=None, trust_remote_code=False, **kwargs):
        from transformers import AutoModelForCausalLM

        return AutoModelForCausalLM.from_config(config, torch_dtype=torch_dtype, **kwargs)

    @classmethod
    def from_pretrained(cls, model_path_or_name, torch_dtype=None, trust_remote_code=False, **kwargs):
        config = pretrained.AutoConfig.from_pretrained(model_path_or_name, local_files_only=True)
        return cls.from_config(config, torch_dtype=torch_dtype, **kwargs)


@pytest.mark.parametrize(
    "option, expected",
    [({}, False), ({"allow_padded_fallback": True}, True), ({"allow_padded_fallback": False}, False)],
    ids=["default", "allowed", "refused"],
)
def test_setup_independent_speaker_encoder_keeps_the_fallback_option(tmp_path, option, expected):
    (tmp_path / "model_config.yaml").write_text("{}")
    (tmp_path / "model.safetensors").touch()
    speaker = make_encoder(32)
    perception = torch.nn.Module()
    perception.encoder = make_encoder(32)
    perception.modality_adapter = IdentityConnector()
    perception.rote = None
    perception.proj = torch.nn.Linear(32, 7)
    perception.preprocessor = SimpleNamespace(featurizer=SimpleNamespace(hop_length=160, sample_rate=16000))
    perception.from_config_dict = lambda config: speaker
    model = SimpleNamespace(
        cfg=DictConfig(
            {
                "speaker_encoder": {"path": str(tmp_path), "frozen": True, "chunk_size_seconds": 120.0, **option},
                "perception": {"modality_adapter": {"d_model": 32}},
            }
        ),
        perception=perception,
    )
    with patch.object(pretrained, "load_file", return_value=speaker.state_dict()):
        pretrained.setup_independent_speaker_encoder(model)

    dual = model.perception.encoder
    assert dual.allow_padded_fallback is expected
    assert dual.asr_chunk_size_seconds is None
    assert dual.auxiliary_chunk_size_seconds == 120.0
    assert all(not parameter.requires_grad for parameter in speaker.parameters())
    assert model.perception.proj.in_features == 64
    assert model.perception.proj.out_features == 7
