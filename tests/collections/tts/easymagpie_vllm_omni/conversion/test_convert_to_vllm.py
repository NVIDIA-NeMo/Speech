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

import hashlib
import json
import subprocess
import sys
import types
from pathlib import Path

import convert_to_vllm as converter  # noqa: E402
import pytest
import torch
from easymagpie_vllm_omni.timestamps import bundle_timestamp_runtime, load_attention_readout, load_timestamp_runtime
from omegaconf import OmegaConf


class _FakeEmbeddingModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.text_embedding = None
        self.cfg_unk_token_id = 12
        self.interruption_token_id = 13
        self.cfg = types.SimpleNamespace(embedding_dim=2)

    def embed_text_tokens(self, ids, text_lens, is_multiturn=False):
        del text_lens, is_multiturn
        return ids.unsqueeze(-1).expand(-1, -1, self.cfg.embedding_dim).float()


def test_export_readout_is_optional_and_does_not_create_weights(tmp_path):
    assert converter.export_attention_readout(types.SimpleNamespace(), tmp_path) == {}
    assert not (tmp_path / 'attention_readout.safetensors').exists()


def test_export_enabled_readout_requires_a_trained_module(tmp_path):
    with pytest.raises(ValueError, match='no trained readout'):
        converter.export_attention_readout(types.SimpleNamespace(use_attention_readout=True), tmp_path)


def test_export_readout_roundtrip_preserves_fp32_weights_and_native_constructor(tmp_path):
    from safetensors.torch import load_file

    repo = Path(__file__).resolve().parents[5]
    config = bundle_timestamp_runtime(tmp_path, repo / 'nemo/collections/tts/modules/attention_alignment.py')
    (tmp_path / 'config.json').write_text(json.dumps(config))
    settings = dict(
        hidden_size=8,
        readout_type='causal_encoder',
        encoder_layers=2,
        encoder_kernel_size=3,
        use_attention_composition=True,
        composition_num_routes=4,
        use_context_conditioning=True,
        context_hidden_size=4,
        languages=OmegaConf.create(['en', 'pt']),
        detach_inputs=True,
        freeze_tts=False,
        loss_weight=0.1,
    )
    constructor = {
        name: value for name, value in settings.items() if name not in ('detach_inputs', 'freeze_tts', 'loss_weight')
    }
    head = load_timestamp_runtime(tmp_path).AttentionReadout(3, 2, context_dim=6, **constructor).bfloat16()
    model = types.SimpleNamespace(
        use_attention_readout=True,
        attention_readout=head,
        attention_readout_config=settings,
        decoder=types.SimpleNamespace(config=types.SimpleNamespace(head_dim=4)),
    )
    original = {name: value.detach().clone() for name, value in head.state_dict().items()}
    metadata = converter.export_attention_readout(model, tmp_path)
    config.update(metadata)
    (tmp_path / 'config.json').write_text(json.dumps(config))
    assert metadata['attention_readout_file'] == 'attention_readout.safetensors'
    path = tmp_path / metadata['attention_readout_file']
    assert metadata['attention_readout_sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
    arguments = metadata['attention_readout_config']
    assert arguments['num_layers'] == 3 and arguments['num_heads'] == 2
    assert arguments['head_dim'] == 4 and arguments['context_dim'] == 6
    assert arguments['readout_type'] == 'causal_encoder' and arguments['composition_num_routes'] == 4
    assert arguments['languages'] == ['en', 'pt'] and isinstance(arguments['languages'], list)
    assert not any(name in arguments for name in ('detach_inputs', 'freeze_tts', 'loss_weight'))
    stored = load_file(str(path))
    restored = load_attention_readout(tmp_path, 'cpu')
    assert stored.keys() == original.keys() == restored.state_dict().keys()
    for name, value in original.items():
        assert stored[name].dtype == torch.float32
        torch.testing.assert_close(stored[name], value.float(), rtol=0, atol=0)
        torch.testing.assert_close(restored.state_dict()[name], value.float(), rtol=0, atol=0)
        torch.testing.assert_close(head.state_dict()[name], value, rtol=0, atol=0)


def test_boundary_readout_export_runs_without_nemo_and_preserves_features_and_bce(tmp_path):
    from nemo.collections.tts.modules.attention_alignment import AttentionReadout

    repo = Path(__file__).resolve().parents[5]
    config = bundle_timestamp_runtime(
        tmp_path,
        repo / 'nemo/collections/tts/modules/attention_alignment.py',
        timestamp_head_source=repo / 'nemo/collections/tts/modules/nemotron_tts/v2/timestamp_head.py',
    )
    settings = dict(
        hidden_size=8,
        readout_type='causal_encoder',
        boundary_head=dict(enabled=True, projection_size=4, pos_weight=3.0, loss_weight=0.1),
    )
    head = AttentionReadout(1, 2, **settings).float().eval()
    model = types.SimpleNamespace(
        use_attention_readout=True,
        attention_readout=head,
        attention_readout_config=settings,
        decoder=types.SimpleNamespace(config=types.SimpleNamespace(head_dim=4)),
    )
    config.update(converter.export_attention_readout(model, tmp_path))
    (tmp_path / 'config.json').write_text(json.dumps(config))
    evidence = torch.arange(70, dtype=torch.float32).reshape(2, 7, 5).softmax(-1)
    labels = torch.tensor([1, 0, 0, 1, 0, 1, 0])
    with torch.inference_mode():
        probabilities, pooled = head((evidence,), return_features=True)
        logits = head.boundary_head(pooled[0])
        loss = head.boundary_head.compute_loss(logits, labels)
    torch.save(dict(evidence=evidence, labels=labels), tmp_path / 'inputs.pt')
    script = """
import builtins, sys, torch
original_import = builtins.__import__
def guarded_import(name, *args, **kwargs):
    if name == 'nemo' or name.startswith('nemo.'):
        raise AssertionError('Serving must not import NeMo')
    return original_import(name, *args, **kwargs)
builtins.__import__ = guarded_import
sys.path.insert(0, sys.argv[2])
from easymagpie_vllm_omni.timestamps import load_attention_readout
head = load_attention_readout(sys.argv[1], 'cpu')
inputs = torch.load(sys.argv[1] + '/inputs.pt', weights_only=True)
with torch.inference_mode():
    probabilities, pooled = head((inputs['evidence'],), return_features=True)
    logits = head.boundary_head(pooled[0])
    loss = head.boundary_head.compute_loss(logits, inputs['labels'])
torch.save(dict(probabilities=probabilities[0], pooled=pooled[0], logits=logits, loss=loss),
           sys.argv[1] + '/observed.pt')
"""
    completed = subprocess.run(
        [sys.executable, '-c', script, str(tmp_path), str(repo / 'tools/easymagpie_vllm_omni')],
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    observed = torch.load(tmp_path / 'observed.pt', weights_only=True)
    for name, expected in dict(probabilities=probabilities[0], pooled=pooled[0], logits=logits, loss=loss).items():
        assert observed[name].dtype == torch.float32
        torch.testing.assert_close(observed[name], expected, rtol=0, atol=0)


def test_timestamp_bundle_without_boundary_source_preserves_original_bytes(tmp_path):
    source = Path(__file__).resolve().parents[5] / 'nemo/collections/tts/modules/attention_alignment.py'
    metadata = bundle_timestamp_runtime(tmp_path, source)
    assert (tmp_path / metadata['timestamp_runtime_file']).read_bytes() == source.read_bytes()


def _fake_reference_speaker_encoder():
    layer = types.SimpleNamespace(
        pos_ff=types.SimpleNamespace(
            proj=types.SimpleNamespace(conv=types.SimpleNamespace(out_channels=8, kernel_size=(1,)))
        ),
        self_attention=types.SimpleNamespace(n_heads=2),
    )
    return types.SimpleNamespace(
        layers=[layer],
        position_embeddings=types.SimpleNamespace(num_embeddings=128),
    )


def test_precompute_text_embeddings_includes_multiturn_interruption_token():
    table = converter.precompute_text_embeddings(_FakeEmbeddingModel(), batch_size=8)

    assert table.shape == (14, 2)
    torch.testing.assert_close(table[-1], torch.tensor([13.0, 13.0]))


def test_precompute_text_embeddings_uses_explicit_cas_only_vocabulary_size():
    model = _FakeEmbeddingModel()
    model.text_vocab_size = 20

    table = converter.precompute_text_embeddings(model, batch_size=8)

    assert table.shape == (20, 2)
    torch.testing.assert_close(table[-1], torch.tensor([19.0, 19.0]))


def test_audio_encoder_bundling_is_explicit_opt_in(monkeypatch):
    required = [
        "convert_to_vllm.py",
        "--nemo_file",
        "model.nemo",
        "--codec_model_path",
        "codec.nemo",
        "--outdir",
        "converted",
    ]

    monkeypatch.setattr(sys, "argv", required)
    assert converter.parse_args().bundle_audio_encoders is False
    assert converter.parse_args().max_audio_seconds == 30.0

    monkeypatch.setattr(sys, "argv", [*required, "--bundle-audio-encoders", "--max-audio-seconds", "12.5"])
    args = converter.parse_args()
    assert args.bundle_audio_encoders is True
    assert args.max_audio_seconds == 12.5

    monkeypatch.setattr(sys, "argv", [*required, "--bundle_audio_encoders"])
    with pytest.raises(SystemExit):
        converter.parse_args()


def test_extract_speaker_embedding_without_reference_transformer(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "nemo.collections.tts.modules.magpietts_modules",
        types.SimpleNamespace(add_special_tokens=lambda codes, codes_len, **kwargs: (codes, codes_len)),
    )

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(1))
            self.sample_rate = 16000
            self.codec_model_samples_per_frame = 640
            self._codec_helper = types.SimpleNamespace(
                audio_to_codes=lambda audio, audio_lens: (
                    torch.ones(1, 2, 2, dtype=torch.long),
                    torch.tensor([2]),
                )
            )
            self._codec_converter = None
            self.context_audio_bos_id = 34
            self.context_audio_eos_id = 35
            self.frame_stacking_factor = 1
            self.num_audio_codebooks = 2
            self.use_speaker_encoder = False

        def _load_audio_for_inference(self, path, sample_rate):
            return torch.ones(1, 4)

        def _adjust_audio_to_duration_for_inference(self, audio, *args):
            return audio

        def stack_codes(self, codes, codes_len, *args):
            return codes, codes_len

        def embed_audio_tokens(self, codes):
            return torch.arange(6, dtype=torch.float32).view(1, 2, 3)

        def encode_context_audio_embeddings(self, **kwargs):
            raise AssertionError("reference-speaker Transformer must remain optional")

    result = converter.extract_speaker_embedding(_Model(), "voice.wav", 5.0)

    torch.testing.assert_close(result, torch.arange(6, dtype=torch.float32).view(2, 3))


def test_build_config_exports_multiturn_text_metadata(monkeypatch):
    class _FakeNemotronHConfig:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    monkeypatch.setitem(
        sys.modules,
        "nemo.collections.tts.modules.nemotron_h_decoder",
        types.SimpleNamespace(NemotronHConfig=_FakeNemotronHConfig),
    )
    mode = types.SimpleNamespace(
        text_input_mode="streaming",
        streaming_phonemes_delay=3,
        streaming_speech_delay=5,
    )
    speaker_encoder = _fake_reference_speaker_encoder()
    model = types.SimpleNamespace(
        cfg=OmegaConf.create(
            {
                "decoder_type": "nemotron_h",
                "hidden_dim": 4,
                "embedding_dim": 4,
                "nemotron_h_config": {"hidden_size": 4},
                "local_transformer_type": "ar",
                "use_multiturn_dataset": True,
                "condition_on_user_speech": True,
                "use_user_speaking_token": True,
                "use_user_speaking_end_token": True,
            }
        ),
        eos_id=101,
        interruption_token_id=103,
        num_audio_codebooks=2,
        codebook_size=32,
        frame_stacking_factor=2,
        phoneme_tokenizer=None,
        mode_name_to_mode={"default": mode},
        default_inference_mode="default",
        training_modes=[],
        task_embedding=None,
        audio_bos_id=32,
        audio_eos_id=33,
        audio_user_speaking_id=37,
        audio_user_speaking_end_id=38,
        mask_token_id=36,
    )

    config = converter.build_config(model, vocab_size=104, torch_dtype="float32")

    assert config["text_eos_id"] == 101
    assert config["text_interruption_id"] == 103
    assert config["use_multiturn_dataset"] is True
    assert config["enable_phoneme_text_input"] is False
    assert config["codec_encoder_bundled"] is False
    assert config["condition_on_user_speech"] is True
    assert config["use_user_speaking_token"] is True
    assert config["use_user_speaking_end_token"] is True
    assert config["forced_audio_user_speaking_id"] == 37
    assert config["forced_audio_user_speaking_end_id"] == 38
    assert "audio_input_token_id" not in config
    assert "max_audio_seconds" not in config
    # Precomputed USER/history tokens still need their sample/frame clock even
    # when serving omits the waveform encoder.
    assert config["codec_input_sample_rate"] == converter.EasyMagpieOmniArch.codec_input_sample_rate
    assert config["codec_samples_per_frame"] == converter.EasyMagpieOmniArch.codec_samples_per_frame
    assert "reference_speaker_encoder_n_layers" not in config

    with pytest.raises(ValueError, match="use_speaker_encoder=True"):
        converter.build_config(model, vocab_size=104, torch_dtype="float32", bundle_audio_encoders=True)

    model.speaker_encoder = speaker_encoder
    model.use_speaker_encoder = True
    model.sample_rate = 16000
    model.codec_model_samples_per_frame = 640
    bundled_config = converter.build_config(
        model,
        vocab_size=104,
        torch_dtype="float32",
        bundle_audio_encoders=True,
    )

    assert bundled_config["codec_encoder_bundled"] is True
    assert bundled_config["audio_input_token_id"] == 1
    assert bundled_config["max_audio_seconds"] == 30.0
    assert bundled_config["codec_input_sample_rate"] == 16000
    assert bundled_config["codec_samples_per_frame"] == 640
    assert bundled_config["reference_speaker_encoder_n_layers"] == 1
    assert bundled_config["reference_speaker_encoder_d_ffn"] == 8
    assert bundled_config["reference_speaker_encoder_n_heads"] == 2
    assert bundled_config["reference_speaker_encoder_kernel_size"] == 1
    assert bundled_config["reference_speaker_encoder_max_length"] == 128


def test_build_config_exports_pronunciation_control_metadata(monkeypatch):
    class _FakeNemotronHConfig:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    monkeypatch.setitem(
        sys.modules,
        "nemo.collections.tts.modules.nemotron_h_decoder",
        types.SimpleNamespace(NemotronHConfig=_FakeNemotronHConfig),
    )
    mode = types.SimpleNamespace(
        text_input_mode="streaming",
        streaming_phonemes_delay=3,
        streaming_speech_delay=5,
    )
    phoneme_tokenizer = types.SimpleNamespace(bos_token_id=5, eos_token_id=6, unk_token_id=7)
    model = types.SimpleNamespace(
        cfg=OmegaConf.create(
            {
                "decoder_type": "nemotron_h",
                "hidden_dim": 4,
                "embedding_dim": 4,
                "nemotron_h_config": {"hidden_size": 4},
                "local_transformer_type": "ar",
            }
        ),
        eos_id=101,
        num_audio_codebooks=2,
        codebook_size=32,
        frame_stacking_factor=1,
        speaker_encoder=_fake_reference_speaker_encoder(),
        sample_rate=16000,
        codec_model_samples_per_frame=640,
        phoneme_tokenizer=phoneme_tokenizer,
        phoneme_stacking_factor=1,
        phoneme_vocab_size=8,
        phoneme_confidence_unk_threshold=0.0,
        mode_name_to_mode={"default": mode},
        default_inference_mode="default",
        training_modes=[],
        task_embedding=None,
        audio_bos_id=32,
        audio_eos_id=33,
        mask_token_id=36,
        enable_phoneme_text_input=True,
        text_phoneme_token_offset=104,
        text_phoneme_vocab_size=8,
        phoneme_text_bop_marker="<bop>",
        phoneme_text_eop_marker="<eop>",
    )

    config = converter.build_config(model, vocab_size=112, torch_dtype="float32")

    assert config["enable_phoneme_text_input"] is True
    assert config["text_phoneme_token_offset"] == 104
    assert config["text_phoneme_vocab_size"] == 8
    assert config["phoneme_text_bop_marker"] == "<bop>"
    assert config["phoneme_text_eop_marker"] == "<eop>"
    assert config["text_phoneme_tokenizer_file"] == "phoneme_text_tokenizer/tokenizer.json"


def test_save_phoneme_text_tokenizer_exports_raw_tokenizer(tmp_path):
    class _FakeRawTokenizer:
        def get_vocab(self):
            return {f"p{i}": i for i in range(5)}

        def save(self, path):
            Path(path).write_text("{}")

    model = types.SimpleNamespace(
        enable_phoneme_text_input=True,
        text_phoneme_vocab_size=8,
        phoneme_tokenizer=types.SimpleNamespace(_tokenizer=_FakeRawTokenizer()),
    )

    converter.save_phoneme_text_tokenizer(model, str(tmp_path))

    assert (tmp_path / "phoneme_text_tokenizer" / "tokenizer.json").is_file()


def _group_fsq(num_codebooks=6, levels=(5, 5, 5, 5)):
    return types.SimpleNamespace(
        num_codebooks=num_codebooks,
        fsqs=[
            types.SimpleNamespace(num_levels=torch.tensor(levels, dtype=torch.int32).view(1, -1, 1))
            for _ in range(num_codebooks)
        ],
    )


@pytest.mark.parametrize("uses_codec_converter", [False, True])
def test_resolve_codec_layout_uses_the_effective_checkpoint_quantizer(uses_codec_converter):
    quantizer = _group_fsq()
    model = types.SimpleNamespace(
        _codec_converter=types.SimpleNamespace(vector_quantizer_new=quantizer) if uses_codec_converter else None,
        _codec_model=types.SimpleNamespace(vector_quantizer=quantizer),
        num_audio_codebooks=6,
        codebook_size=625,
        frame_stacking_factor=3,
    )

    assert converter.resolve_codec_layout(model) == (6, [5, 5, 5, 5], 3)


def test_resolve_codec_layout_rejects_unsupported_quantizer():
    model = types.SimpleNamespace(
        _codec_converter=None,
        _codec_model=types.SimpleNamespace(vector_quantizer=types.SimpleNamespace()),
        num_audio_codebooks=6,
        codebook_size=625,
        frame_stacking_factor=3,
    )

    with pytest.raises(ValueError, match="only GroupFiniteScalarQuantizer"):
        converter.resolve_codec_layout(model)


def test_resolve_codec_layout_rejects_different_fsq_groups():
    quantizer = _group_fsq(num_codebooks=2, levels=(4, 4))
    quantizer.fsqs[1].num_levels = torch.tensor([2, 8], dtype=torch.int32).view(1, -1, 1)
    model = types.SimpleNamespace(
        _codec_converter=types.SimpleNamespace(vector_quantizer_new=quantizer),
        _codec_model=None,
        num_audio_codebooks=2,
        codebook_size=16,
        frame_stacking_factor=1,
    )

    with pytest.raises(ValueError, match="one shared num_levels_per_group"):
        converter.resolve_codec_layout(model)


def test_convert_codec_artifacts_always_exports_decoder_and_guards_audio_encoders(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(converter.subprocess, "run", lambda command, **kwargs: calls.append((command, kwargs)))

    layout = {
        "num_codebooks": 6,
        "frame_stacking_factor": 3,
        "num_levels_per_group": [5, 5, 5, 5],
    }
    encoder_path = converter.convert_codec_artifacts("codec.nemo", str(tmp_path), **layout)

    assert encoder_path is None
    assert "--encoder-output" not in calls[0][0]
    assert calls[0][0][4:] == [
        "--num-codebooks",
        "6",
        "--frame-stacking-factor",
        "3",
        "--num-levels-per-group",
        "5",
        "5",
        "5",
        "5",
    ]
    assert calls[0][1]["check"] is True

    encoder_path = converter.convert_codec_artifacts(
        "codec.nemo",
        str(tmp_path),
        **layout,
        bundle_audio_encoders=True,
    )

    assert encoder_path == str(tmp_path / "codec_encoder.safetensors")
    assert calls[1][0][-2:] == ["--encoder-output", encoder_path]
    assert calls[1][1]["check"] is True


def test_configure_codec_reference_speaker_encoder_updates_separate_tower_config(tmp_path):
    (tmp_path / "codec_encoder.json").write_text('{"sample_rate": 16000}')
    config = {
        "codebook_size": 32,
        "embedding_dim": 4,
        "reference_speaker_encoder_n_layers": 1,
        "reference_speaker_encoder_d_ffn": 8,
        "reference_speaker_encoder_n_heads": 2,
        "reference_speaker_encoder_kernel_size": 1,
        "reference_speaker_encoder_max_length": 16,
    }

    converter.configure_codec_reference_speaker_encoder(str(tmp_path), config)

    updated = json.loads((tmp_path / "codec_encoder.json").read_text())
    assert "use_speaker_encoder" not in updated
    assert updated["reference_speaker_encoder_d_ffn"] == 8
    assert updated["context_audio_bos_id"] == 34
    assert updated["context_audio_eos_id"] == 35


def test_append_reference_speaker_encoder_weights_keeps_them_in_codec_tower_shard(tmp_path):
    encoder_path = tmp_path / "codec_encoder.safetensors"
    converter.save_file({"audio_encoder.anchor": torch.ones(1)}, str(encoder_path))
    state = {
        "speaker_encoder.layers.0.norm_self.weight": torch.ones(4, dtype=torch.float16),
        "speaker_encoder.layers.0.self_attention.causal_mask": torch.ones(1),
        "decoder.weight": torch.zeros(1),
    }

    converter.append_reference_speaker_encoder_weights(str(encoder_path), state)

    loaded = converter.load_file(str(encoder_path), device="cpu")
    assert set(loaded) == {
        "audio_encoder.anchor",
        "reference_speaker_encoder.layers.0.norm_self.weight",
    }
    assert loaded["reference_speaker_encoder.layers.0.norm_self.weight"].dtype == torch.float32


def _validation_model():
    mode = types.SimpleNamespace(
        text_input_mode="streaming",
        streaming_phonemes_delay=3,
        streaming_speech_delay=5,
    )
    return types.SimpleNamespace(
        cfg=OmegaConf.create(
            {
                "decoder_type": "nemotron_h",
                "hidden_dim": 4,
                "embedding_dim": 4,
                "nemotron_h_config": {"hidden_size": 4},
                "local_transformer_type": "ar",
            }
        ),
        mode_name_to_mode={"default": mode},
        default_inference_mode="default",
    )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("decoder_type", "huggingface", "Nemotron-H"),
        ("local_transformer_type", "none", "local_transformer_type='ar'/'autoregressive'"),
        ("hidden_dim", 8, "hidden_dim.*embedding_dim"),
    ],
)
def test_validate_model_config_rejects_unsupported_model(field, value, message):
    model = _validation_model()
    model.cfg[field] = value

    with pytest.raises(ValueError, match=message):
        converter.validate_model_config(model)


def test_validate_model_config_accepts_autoregressive_local_transformer():
    model = _validation_model()
    model.cfg.local_transformer_type = "autoregressive"

    converter.validate_model_config(model)


def test_validate_model_config_rejects_non_streaming_default_mode():
    model = _validation_model()
    model.mode_name_to_mode["default"].text_input_mode = "full"

    with pytest.raises(ValueError, match="text_input_mode='streaming'"):
        converter.validate_model_config(model)


def test_validate_model_config_accepts_v2_acoustic_predictor():
    model = _validation_model()
    model.cfg.local_transformer_type = "none"
    model.cfg.use_codec_latent_audio_embedding = True
    model.num_audio_codebooks = 2
    model.frame_stacking_factor = 1
    model.acoustic_codes_predictor = types.SimpleNamespace(prediction_schedule=(1, 1))

    converter.validate_model_config(model)
    assert converter.acoustic_predictor_type(model) == "acoustic_codes_predictor"


@pytest.mark.parametrize("intermediate_size", [None, 12])
def test_build_config_preserves_separate_acoustic_ffn_width(monkeypatch, intermediate_size):
    class _FakeNemotronHConfig:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    monkeypatch.setitem(
        sys.modules,
        "nemo.collections.tts.modules.nemotron_h_decoder",
        types.SimpleNamespace(NemotronHConfig=_FakeNemotronHConfig),
    )
    model = _validation_model()
    model.cfg.nemotron_h_config.intermediate_size = 8
    model.cfg.use_codec_latent_audio_embedding = True
    model.cfg.acoustic_codes_predictor_intermediate_size = intermediate_size
    model.__dict__.update(
        acoustic_codes_predictor=types.SimpleNamespace(prediction_schedule=(1, 1)),
        num_audio_codebooks=2,
        codebook_size=32,
        frame_stacking_factor=1,
        eos_id=101,
        task_embedding=None,
        training_modes=[],
        audio_bos_id=32,
        audio_eos_id=33,
        mask_token_id=36,
    )

    config = converter.build_config(
        model, vocab_size=104, torch_dtype="float32", codec_num_levels_per_group=[2, 2, 2, 2, 2]
    )

    assert config["intermediate_size"] == 8
    assert model.cfg.nemotron_h_config.intermediate_size == 8
    if intermediate_size is None:
        assert "acoustic_codes_predictor_intermediate_size" not in config
    else:
        assert config["acoustic_codes_predictor_intermediate_size"] == intermediate_size


@pytest.mark.parametrize(
    ("schedule", "n_layers", "message"),
    [
        ((2,), 1, "one predictor block per stacked codebook"),
        ((1, 1), 2, "one attention/FFN pair per codebook"),
    ],
)
def test_validate_model_config_rejects_unsupported_v2_predictor_layout(schedule, n_layers, message):
    model = _validation_model()
    model.cfg.local_transformer_type = "none"
    model.cfg.use_codec_latent_audio_embedding = True
    model.cfg.acoustic_codes_predictor_n_layers = n_layers
    model.num_audio_codebooks = 2
    model.frame_stacking_factor = 1
    model.acoustic_codes_predictor = types.SimpleNamespace(prediction_schedule=schedule)

    with pytest.raises(ValueError, match=message):
        converter.validate_model_config(model)


def test_select_weights_keeps_v2_predictor_and_audio_embedding():
    state = {
        "audio_code_projection.weight": torch.ones(4, 2),
        "audio_special_embeddings.weight": torch.ones(16, 4),
        "acoustic_codes_predictor.blocks.0.layers.0.mixer.q_proj.weight": torch.ones(4, 4),
        "final_proj.weight": torch.ones(4, 4),
    }

    weights = converter.select_weights(state, hidden_dim=4, dtype=torch.float16)

    assert "audio_code_projection.weight" in weights
    assert "audio_special_embeddings.weight" in weights
    assert "acoustic_codes_predictor.blocks.0.layers.0.mixer.q_proj.weight" in weights
    assert "final_proj.weight" not in weights
