# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Native CFG must preserve two independent histories and share every sampled code."""
from types import SimpleNamespace

import pytest
import torch
from easymagpie_vllm_omni.acoustic_predictor import EasyMagpieAcousticCodesPredictor
from easymagpie_vllm_omni.cfg import (
    blend_cfg_logits,
    collect_cfg_pairs,
    expand_cfg_prompts,
    synchronize_cfg_codes,
    validate_cfg_scale,
)
from easymagpie_vllm_omni.easymagpie import EasyMagpieTTSForConditionalGeneration
from torch import nn


def test_cfg_blends_each_code_head_and_copies_conditional_choices():
    logits = torch.tensor([[[0.0, 2.0, 1.0]], [[0.0, 1.0, -1.0]]])
    guided = blend_cfg_logits(logits, [(0, 1, 2.5)])
    expected = logits[1] + 2.5 * (logits[0] - logits[1])
    torch.testing.assert_close(guided[0], expected)
    torch.testing.assert_close(guided[1], expected)
    assert synchronize_cfg_codes(torch.tensor([[1, 2], [3, 4]]), [(0, 1, 2.5)]).tolist() == [[1, 2], [1, 2]]


@pytest.mark.parametrize("scale", [0, -1, float("nan"), float("inf")])
def test_invalid_cfg_scale_is_rejected(scale):
    with pytest.raises(ValueError, match="cfg_scale"):
        validate_cfg_scale(scale)


def test_pair_collection_checks_roles_and_matches_identity():
    metadata = {0: ("a", "uncond", 2.5), 1: ("a", "cond", 2.5)}
    assert collect_cfg_pairs(metadata, [0, 1]) == [(1, 0, 2.5)]
    assert collect_cfg_pairs(metadata, []) == []
    with pytest.raises(RuntimeError, match="same model step"):
        collect_cfg_pairs(metadata, [1])
    with pytest.raises(RuntimeError, match="same model step"):
        collect_cfg_pairs({0: ("a", "cond", 2.5), 1: ("b", "uncond", 2.5)}, [0, 1])


@pytest.mark.parametrize("prefill", [False, True])
def test_longform_predictor_consumes_query_metadata_once(prefill):
    model = EasyMagpieTTSForConditionalGeneration.__new__(EasyMagpieTTSForConditionalGeneration)
    nn.Module.__init__(model)
    model._cfg_query_info = {0: ("pair", "cond", 2.5), 1: ("pair", "uncond", 2.5)}
    model._dec_audio_codes = torch.zeros(2, 16, dtype=torch.long)
    predict = None if prefill else torch.ones(2, dtype=torch.bool)
    assert model._take_cfg_pairs(predict, torch.tensor([3, 3])) == ([] if prefill else [(0, 1, 2.5)])
    assert model._cfg_query_info == {}


def test_longform_predictor_skips_tensor_reads_without_cfg_metadata():
    class CaptureTensor:
        def nonzero(self):
            raise AssertionError("CFG-free CUDA capture must not read the prediction mask")

        def __getitem__(self, index):
            raise AssertionError("CFG-free CUDA capture must not read cache positions")

    model = EasyMagpieTTSForConditionalGeneration.__new__(EasyMagpieTTSForConditionalGeneration)
    nn.Module.__init__(model)
    model._cfg_query_info = {}
    assert model._take_cfg_pairs(CaptureTensor(), CaptureTensor()) == []
    assert model._cfg_query_info == {}


def test_cfg_companion_preserves_token_and_audio_lengths_without_mutating_parent():
    prompt = dict(
        prompt_token_ids=[0, 0, 1],
        multi_modal_data={"audio": ["same audio"]},
        additional_information=dict(cfg_role="cond", cfg_pair_id="pair", conditioning_rows=2),
    )
    params = SimpleNamespace(extra_args=dict(cfg_scale=2.5, cfg_role="cond", cfg_pair_id="pair"))
    (companion,) = expand_cfg_prompts(prompt, params)
    assert companion.prompt["prompt_token_ids"] == prompt["prompt_token_ids"]
    assert companion.prompt["multi_modal_data"] == prompt["multi_modal_data"]
    assert companion.prompt["additional_information"]["cfg_role"] == "uncond"
    assert prompt["additional_information"]["cfg_role"] == "cond"
    assert expand_cfg_prompts(prompt, SimpleNamespace(extra_args=None)) == []


def test_companion_input_processing_preserves_omni_additional_information(monkeypatch):
    from vllm.v1.engine.input_processor import InputProcessor
    from vllm_omni.engine import async_engine_utils
    from vllm_plugin_easymagpie_omni import _register_streaming_compatibility

    ordinary = SimpleNamespace(prompt_embeds=None)
    monkeypatch.setattr(InputProcessor, "process_inputs", lambda self, **kwargs: ordinary)
    monkeypatch.setattr(
        async_engine_utils,
        "upgrade_to_omni_request",
        lambda request, prompt: SimpleNamespace(restored=prompt["additional_information"]),
    )
    monkeypatch.setenv("EASYMAGPIE_ENABLE_LONGFORM", "1")
    _register_streaming_compatibility()
    processor = InputProcessor.__new__(InputProcessor)
    info = dict(cfg_role="uncond", speaker_id="megan", context_text="[EN]", text="Hello.")
    result = processor.process_inputs(prompt=dict(additional_information=info))
    assert getattr(result, "restored", None) == info
    assert processor.process_inputs(prompt=dict(prompt_token_ids=[0])) is ordinary


def test_regular_plugin_registration_does_not_install_cfg_hooks(monkeypatch):
    from easymagpie_vllm_omni import cfg
    from vllm.v1.engine.input_processor import InputProcessor
    from vllm_plugin_easymagpie_omni import _register_streaming_compatibility

    monkeypatch.delenv("EASYMAGPIE_ENABLE_LONGFORM", raising=False)
    calls = []
    monkeypatch.setattr(cfg, "install_cfg_support", lambda: calls.append("CFG installed"))
    original = InputProcessor.process_inputs
    _register_streaming_compatibility()
    assert InputProcessor.process_inputs is original
    assert calls == []


def test_hidden_cfg_companions_still_receive_model_feedback(monkeypatch):
    from easymagpie_vllm_omni.runner import EasyMagpieGPUARModelRunner
    from vllm_omni.worker.gpu_ar_model_runner import GPUARModelRunner

    seen = []
    monkeypatch.setattr(
        GPUARModelRunner,
        "_process_additional_information_updates",
        lambda self, *args, **kwargs: seen.append(kwargs["req_ids_filter"]),
    )
    runner = EasyMagpieGPUARModelRunner.__new__(EasyMagpieGPUARModelRunner)
    runner.input_batch = SimpleNamespace(req_ids=["cond", "uncond"])
    runner.requests = {
        "cond": SimpleNamespace(sampling_params=SimpleNamespace(extra_args=dict(cfg_role="cond"))),
        "uncond": SimpleNamespace(sampling_params=SimpleNamespace(extra_args=dict(cfg_role="uncond"))),
    }
    runner._process_additional_information_updates(None, None, None, None, req_ids_filter={"cond"})
    assert seen == [{"cond", "uncond"}]


def test_regular_runner_preserves_feedback_filter_without_cfg(monkeypatch):
    from easymagpie_vllm_omni.runner import EasyMagpieGPUARModelRunner
    from vllm_omni.worker.gpu_ar_model_runner import GPUARModelRunner

    seen = []
    monkeypatch.setattr(
        GPUARModelRunner,
        "_process_additional_information_updates",
        lambda self, *args, **kw: seen.append(kw["req_ids_filter"]),
    )
    runner = EasyMagpieGPUARModelRunner.__new__(EasyMagpieGPUARModelRunner)
    runner.input_batch = SimpleNamespace(req_ids=["regular"])
    runner.requests = {"regular": SimpleNamespace(sampling_params=SimpleNamespace(extra_args={}))}
    selected = {"regular"}
    runner._process_additional_information_updates(None, None, None, None, req_ids_filter=selected)
    assert seen[0] is selected


def test_unconditional_prefill_drops_native_conditioning_and_user_waveform_only():
    model = EasyMagpieTTSForConditionalGeneration.__new__(EasyMagpieTTSForConditionalGeneration)
    nn.Module.__init__(model)
    model.arch = SimpleNamespace(longform=True, audio_user_speaking_id=21, audio_bos_id=16)
    model.speech_delay = 5
    model.num_codebooks = 2
    model.cfg_unk_token_id = 29
    model.text_embedding = nn.Embedding(32, 2)
    with torch.no_grad():
        model.text_embedding.weight[29] = torch.tensor([0.25, 0.75])
    model.code_predictor = SimpleNamespace(embed_audio_frame=lambda codes: codes.float())
    rows = torch.zeros(24, 2)
    rows[:2] = 42
    rows[7:12] = 123
    rows[12:15] = 9
    rows[20:] = 89
    saved = rows.clone()
    info = dict(conditioning_rows=2, _omni_prompt_len=24, _omni_num_computed_tokens=0)
    actual = model._unconditional_prefill(rows, info)
    expected = torch.zeros_like(rows)
    expected[:2] = torch.tensor([0.25, 0.75])
    expected[7] = 16
    expected[8:12] = 21
    expected[12:15] = 9
    expected[20] = 16
    expected[21:] = 21
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(rows, saved)
    pieces = [
        model._unconditional_prefill(rows[:13], info),
        model._unconditional_prefill(rows[13:], dict(info, _omni_num_computed_tokens=13)),
    ]
    torch.testing.assert_close(torch.cat(pieces), expected)


def test_guidance_is_applied_inside_the_acoustic_predictor_before_majority_eos():
    class Block(nn.Module):
        num_codes = 1

        def __init__(self, index):
            super().__init__()
            self.codebook_indices = (index,)

        def forward(self, hidden, positions):
            return hidden

        def compute_logits(self, hidden):
            return torch.tensor([[[0.0, 2.0, 0.0, 1.0]], [[0.0, 1.8, 0.0, -1.0]]])

    model = EasyMagpieAcousticCodesPredictor.__new__(EasyMagpieAcousticCodesPredictor)
    nn.Module.__init__(model)
    model.arch = SimpleNamespace(codebook_size=3, audio_eos_id=4, mask_token_id=5)
    model.audio_eos_policy = "majority"
    model.eos_resample_count = 0
    model.num_codebooks = 4
    model.temperature = 0
    model._sample_top_k = 4
    model._gumbel_buf = torch.zeros(2, 4, 4)
    model.blocks = nn.ModuleList([Block(i) for i in range(4)])
    model.audio_embedder = SimpleNamespace(embed_codebooks=lambda codes, indices: torch.zeros(2, 2))
    model.cfg_pairs = [(0, 1, 2.5)]
    assert model.generate_codes(torch.ones(2, 2), positions=torch.tensor([1, 1])).tolist() == [[4] * 4, [4] * 4]
