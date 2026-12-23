# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fixed-shape CFG metadata and captured predictor replay contracts."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
from easymagpie_vllm_omni.cfg_graph import CFGGraphBuffers
from easymagpie_vllm_omni.cfg_pairing import CFGPairingLayout
from test_cfg_synthesis import _predictor


def test_graph_mapping_updates_in_place_and_clears_reused_and_padded_rows() -> None:
    """Verify graph mapping updates in place and clears reused and padded rows."""
    mapping = CFGGraphBuffers(6, device="cpu")
    addresses = [value.data_ptr() for value in (mapping.owners, mapping.partners, mapping.active)]
    mapping.update(CFGPairingLayout(("a",), ((3,),), ((0,),)), 5, 6)
    assert mapping.owners.tolist() == [3, 1, 2, 3, 4, 5]
    assert mapping.partners.tolist() == [0, 1, 2, 0, 4, 5]
    assert mapping.active.tolist() == [True] * 5 + [False]
    mapping.update(CFGPairingLayout(("b",), ((0,),), ((1,),)), 2, 6)
    assert mapping.owners.tolist() == [0, 0, 2, 3, 4, 5]
    assert mapping.partners.tolist() == [1, 1, 2, 3, 4, 5]
    mapping.update(None, 1, 6)
    assert mapping.owners.tolist() == list(range(6))
    assert mapping.partners.tolist() == list(range(6))
    assert mapping.active.tolist() == [True] + [False] * 5
    assert addresses == [value.data_ptr() for value in (mapping.owners, mapping.partners, mapping.active)]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fixed_shape_guidance_matches_eager_and_masks_padding(
    device: str | torch.device,
    dtype: torch.dtype,
) -> None:
    """Verify fixed shape guidance matches eager and masks padding.

    Args:
        device: Device on which tensors are allocated.
        dtype: Tensor precision to exercise.
    """
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    logits = torch.tensor(
        [
            [[0.0, 3.0, 5.0, -10.0]],
            [[0.0, 1.0, 6.0, -10.0]],
            [[0.0, 7.0, 1.0, -10.0]],
            [[3.0, 4.0, 0.0, -10.0]],
            [[0.0, 1.0, 0.0, -10.0]],
            [[0.0, 0.0, 0.0, 100.0]],
        ],
        device=device,
        dtype=dtype,
    )
    predictor, _, embedder = _predictor([logits, logits], device)
    layout = CFGPairingLayout(("a", "b"), ((3,), (2,)), ((0,), (4,)))
    mapping = CFGGraphBuffers(6, device=device)
    mapping.update(layout, 5, 6)
    kwargs = dict(
        positions=torch.ones(6, dtype=torch.long, device=device),
        predict=torch.tensor([True] * 5 + [False], device=device),
        cfg_scale=torch.tensor([2.5, 1.0, 3.0, 2.5, 3.0, 1.0], device=device),
        temperature=0.0,
        top_k=4,
    )
    hidden = torch.zeros(6, 2, device=device)
    expected = predictor.generate_codes(hidden, pairing=layout, **kwargs)
    result = predictor.generate_codes(hidden, graph_pairing=mapping, **kwargs)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    assert result[-1].tolist() == [8, 8]
    assert result.tolist()[:5] == [[0, 0], [2, 2], [1, 1], [0, 0], [1, 1]]
    assert embedder.inputs[-1][-1].tolist() == [8]


def test_fixed_shape_predictor_uses_fresh_noise_and_runtime_settings() -> None:
    """Verify fixed shape predictor uses fresh noise and runtime settings."""
    logits = torch.zeros(4, 1, 4)
    predictor, _, _ = _predictor([logits])
    mapping = CFGGraphBuffers(4, device="cpu")
    mapping.update(CFGPairingLayout(("r",), ((2,),), ((0,),)), 3, 4)
    temperature = torch.ones(4)
    settings = dict(
        positions=torch.zeros(4, dtype=torch.long),
        graph_pairing=mapping,
        cfg_scale=torch.ones(4),
        temperature=temperature,
        top_k=torch.ones(4, dtype=torch.long),
    )
    results = [predictor.generate_codes(torch.zeros(4, 2), **settings).clone() for _ in range(24)]
    assert len({tuple(value[2].tolist()) for value in results}) > 1
    assert all(torch.equal(value[0], value[2]) and value[3].item() == 8 for value in results)
    temperature.zero_()
    assert predictor.generate_codes(torch.zeros(4, 2), **settings).flatten().tolist() == [0, 0, 0, 8]


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_graph_replay_updates_pairing_and_settings_without_recapture() -> None:
    """Verify CUDA graph replay updates pairing and settings without recapture."""
    logits = torch.zeros(4, 1, 4, device="cuda")
    logits[:, 0, 0] = 4
    logits[1, 0, 1] = 8
    predictor, _, _ = _predictor([logits], "cuda")
    mapping = CFGGraphBuffers(4, device="cuda")
    hidden = torch.zeros(4, 2, device="cuda")
    positions = torch.zeros(4, dtype=torch.long, device="cuda")
    temperature = torch.zeros(4, device="cuda")
    scale = torch.ones(4, device="cuda")
    top_k = torch.full((4,), 4, dtype=torch.long, device="cuda")

    def run() -> torch.Tensor:
        """Generate acoustic codes using the current graph buffer contents.

        Returns:
            Acoustic codes produced with the current graph buffers and sampling settings.
        """
        return predictor.generate_codes(
            hidden, positions=positions, graph_pairing=mapping, cfg_scale=scale, temperature=temperature, top_k=top_k
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    # Capture without live pair metadata, as the real runner does during startup.
    with torch.cuda.graph(graph):
        result = run()
    for layout, active in [
        (CFGPairingLayout(("a",), ((1,),), ((0,),)), 3),
        (CFGPairingLayout(("b",), ((0,),), ((1,),)), 2),
        (None, 1),
    ]:
        mapping.update(layout, active, 4)
        expected = run().clone()
        graph.replay()
        torch.testing.assert_close(result, expected)
    mapping.update(CFGPairingLayout(("c",), ((0,),), ((1,),)), 2, 4)
    logits.zero_()
    temperature.fill_(1.0)
    draws = []
    for _ in range(24):
        graph.replay()
        value = result.clone()
        assert torch.equal(value[0], value[1])
        draws.append(value[0].item())
    assert len(set(draws)) > 1


@pytest.mark.parametrize("compiled_prefill", [False, True])
def test_graph_guard_accepts_supported_policies_and_rejects_async(compiled_prefill: bool) -> None:
    """Verify supported graph policies retain synchronous execution restrictions.

    Args:
        compiled_prefill: Whether to use compiled piecewise prefill.
    """
    from easymagpie_vllm_omni.cfg_scheduler import validate_cfg_config
    from test_cfg_scheduler import _config
    from vllm.config import CompilationMode, CUDAGraphMode

    config = _config()
    config.model_config.enforce_eager = False
    config.model_config.hf_config.cfg_capability = {"version": 1}
    config.compilation_config = SimpleNamespace(
        mode=CompilationMode.VLLM_COMPILE if compiled_prefill else CompilationMode.NONE,
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE if compiled_prefill else CUDAGraphMode.FULL_DECODE_ONLY,
    )
    validate_cfg_config(config)
    for mode in [CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE, CUDAGraphMode.NONE]:
        config.compilation_config.cudagraph_mode = mode
        with pytest.raises(ValueError, match="CFG synthesis"):
            validate_cfg_config(config)
    config.compilation_config.cudagraph_mode = (
        CUDAGraphMode.FULL_AND_PIECEWISE if compiled_prefill else CUDAGraphMode.FULL_DECODE_ONLY
    )
    config.scheduler_config.async_scheduling = True
    with pytest.raises(ValueError, match="CFG synthesis"):
        validate_cfg_config(config)


@pytest.mark.parametrize("compiled_prefill", [False, True])
def test_graph_guard_rejects_mismatched_compilation_policy(compiled_prefill: bool) -> None:
    """Verify graph guard rejects mismatched compilation policy.

    Args:
        compiled_prefill: Whether to use compiled piecewise prefill.
    """
    from easymagpie_vllm_omni.cfg_graph import uses_cfg_decode_graphs
    from easymagpie_vllm_omni.cfg_scheduler import validate_cfg_config
    from test_cfg_scheduler import _config
    from vllm.config import CompilationMode, CUDAGraphMode

    config = _config()
    config.model_config.enforce_eager = False
    config.model_config.hf_config.cfg_capability = {"version": 1}
    config.scheduler_config.scheduler_cls = "easymagpie_vllm_omni.cfg_scheduler.EasyMagpieCFGScheduler"
    config.compilation_config = SimpleNamespace(
        mode=CompilationMode.VLLM_COMPILE if compiled_prefill else CompilationMode.NONE,
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY if compiled_prefill else CUDAGraphMode.FULL_AND_PIECEWISE,
    )
    with pytest.raises(ValueError, match="CFG synthesis"):
        validate_cfg_config(config)
    assert not uses_cfg_decode_graphs(config)


def test_runner_stages_unwrapped_model_after_reordering_and_clears_padding(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify runner stages unwrapped model after reordering and clears padding.

    Args:
        monkeypatch: Fixture for replacing dependencies during the test.
    """
    from easymagpie_vllm_omni.cfg_pairing import CFGPair
    from easymagpie_vllm_omni.runner import EasyMagpieGPUARModelRunner
    from vllm_omni.worker.gpu_ar_model_runner import GPUARModelRunner

    pair = CFGPair.create("r")
    model = SimpleNamespace(
        cfg_graph_buffers=CFGGraphBuffers(4, device="cpu"),
        _dec_audio_valid=torch.ones(4, dtype=torch.long),
        _dec_phoneme_valid=torch.ones(4, dtype=torch.long),
        has_phoneme=True,
    )
    runner = object.__new__(EasyMagpieGPUARModelRunner)
    # Writes to this wrapper would not reach the underlying captured model.
    runner.model = SimpleNamespace()
    monkeypatch.setattr(EasyMagpieGPUARModelRunner, "get_model", lambda self: model)
    runner.requests = {
        rid: SimpleNamespace(additional_information_cpu={**pair.metadata(rid), "use_cfg": True})
        for rid in pair.physical_ids
    }
    ids = list(pair.physical_ids)
    runner.input_batch = SimpleNamespace(req_ids=ids, num_computed_tokens_cpu=[5, 5])
    step = SimpleNamespace(num_scheduled_tokens=dict.fromkeys(ids, 1))

    def prepare(self, *args: Any) -> str:
        """Simulate base-runner input preparation and request reordering.

        Args:
            *args: Additional positional arguments forwarded to the base API or accepted by the test double.

        Returns:
            The base-runner result after the simulated request reordering.
        """
        ids.reverse()
        return "prepared"

    monkeypatch.setattr(GPUARModelRunner, "_preprocess", prepare)
    assert runner._preprocess(step, 4) == "prepared"
    assert model.cfg_graph_buffers.owners.tolist() == [1, 1, 2, 3]
    assert model._dec_audio_valid.tolist() == [1, 1, 0, 0]
    assert model._dec_phoneme_valid.tolist() == [1, 1, 0, 0]
    # Same capture size, reused for plain conditional traffic.
    ids[:] = ["plain"]
    step.num_scheduled_tokens = {"plain": 1}
    runner._preprocess(step, 4)
    assert model.cfg_graph_buffers.owners.tolist() == [0, 1, 2, 3]
    assert model.cfg_graph_buffers.active.tolist() == [True, False, False, False]


def test_graph_phonemes_do_not_update_private_or_padding_rows() -> None:
    """Verify graph phonemes do not update private or padding rows."""
    from easymagpie_vllm_omni.easymagpie import EasyMagpieTTSForConditionalGeneration
    from test_cfg_synthesis import _input_model

    model = _input_model()
    model.arch = SimpleNamespace(phoneme_stacking_factor=1, phoneme_vocab_size=3)
    model.phoneme_final_proj = lambda hidden: torch.tensor([[0.0, 10.0, 0.0]]).expand(hidden.shape[0], -1)
    model.phoneme_confidence_unk_threshold = 0.0
    model._dec_phoneme_state = torch.full((4, 2), 2, dtype=torch.long)
    model.cfg_guidance_layout = None  # Dummy capture sees no Python pair.
    model.cfg_graph_buffers = CFGGraphBuffers(4, device="cpu")
    model.cfg_graph_buffers.update(CFGPairingLayout(("r",), ((1,),), ((0,),)), 3, 4)
    EasyMagpieTTSForConditionalGeneration._predict_phonemes(model, torch.zeros(4, 2), slice(0, 4))
    assert model._dec_phoneme_state[:, 0].tolist() == [2, 1, 1, 2]
    # The sticky EOS column belongs to preprocess and stays untouched.
    assert model._dec_phoneme_state[:, 1].tolist() == [2, 2, 2, 2]


def test_graph_forward_copies_public_feedback_and_suppresses_padding_eos() -> None:
    """Verify graph forward copies public feedback and suppresses padding EOS."""
    from test_cfg_synthesis import _input_model
    from torch import nn

    model = _input_model()
    model.cfg_guidance_layout = None
    model.cfg_graph_buffers = CFGGraphBuffers(4, device="cpu")
    model.cfg_graph_buffers.update(CFGPairingLayout(("r",), ((1,),), ((0,),)), 3, 4)
    model.has_phoneme = False
    model.audio_eos_id = 7
    model._dec_audio_codes = torch.tensor([[99], [5], [4], [7]])
    model._dec_audio_valid = torch.tensor([0, 1, 1, 1])
    model._dec_text_tokens = torch.zeros(4, dtype=torch.long)
    model._dec_text_mask = torch.zeros(4, dtype=torch.long)
    model._out_codes = torch.zeros(4, 1, dtype=torch.long)
    model._token_stop = torch.zeros(4, dtype=torch.bool)
    model._sample_stop = torch.zeros(4, dtype=torch.bool)
    model._acoustic_temperature = torch.zeros(4)
    model._acoustic_top_k = torch.full((4,), 4, dtype=torch.long)
    model._cfg_scale = torch.ones(4)
    model.use_fixed_acoustic_sampling = False
    model.text_embedding = nn.Embedding(4, 2)
    model._get_query_dispatch = lambda: (None, 0, None)
    logits = torch.zeros(4, 1, 4)
    logits[1, 0, 3] = 10  # Public EOS must be copied to the private history.
    model.code_predictor, _, _ = _predictor([logits])
    model.code_predictor.embed_audio_frame = lambda codes: codes.float().expand(-1, 2)

    class Backbone(nn.Module):
        """Test double for Backbone behavior."""

        def forward(self, **kwargs: Any) -> torch.Tensor:
            """Record or forward tensors through the test backbone or predictor block.

            Args:
                **kwargs: Additional keyword arguments forwarded to the base API or accepted by the test double.

            Returns:
                Tensor returned by the test predictor or backbone.
            """
            self.inputs = kwargs["inputs_embeds"].clone()
            return kwargs["inputs_embeds"]

    model.backbone = Backbone()
    with torch.inference_mode():
        model.forward(torch.zeros(4, dtype=torch.long), positions=torch.ones(4, dtype=torch.long))
    assert model._dec_audio_codes.flatten().tolist() == [5, 5, 4, 7]
    assert model.backbone.inputs[:, 0].tolist() == [5.0, 5.0, 4.0, 0.0]
    assert model._out_codes.flatten().tolist() == [7, 7, 0, 8]
    assert model._sample_stop.tolist() == [True, True, False, False]


def test_padded_paired_prefill_preserves_distinct_embeddings_and_only_advances_caches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify padded paired prefill preserves distinct embeddings and only advances caches.

    Args:
        monkeypatch: Fixture for replacing dependencies during the test.
    """
    from easymagpie_vllm_omni import easymagpie
    from easymagpie_vllm_omni.config import NO_AUDIO_FRAME
    from test_cfg_synthesis import _input_model
    from torch import nn

    model = _input_model()
    model.has_phoneme = False
    model.cfg_guidance_layout = CFGPairingLayout(("r",), ((0, 1, 2),), ((3, 4, 5),))
    model.cfg_graph_buffers = CFGGraphBuffers(8, device="cpu")
    model.cfg_graph_buffers.update(model.cfg_guidance_layout, 6, 8)
    model._combined_embeddings = torch.zeros(8, 2)
    model._dec_audio_codes = torch.arange(8).reshape(8, 1)
    model._dec_audio_valid = torch.zeros(8, dtype=torch.long)
    model._out_codes = torch.ones(8, 1, dtype=torch.long)
    model._token_stop = torch.ones(8, dtype=torch.bool)
    model._sample_stop = torch.ones(8, dtype=torch.bool)
    model.vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            cudagraph_mode=easymagpie.CUDAGraphMode.FULL_AND_PIECEWISE, cudagraph_capture_sizes=[1, 2, 4, 8]
        )
    )
    metadata = SimpleNamespace(max_query_len=3, query_start_loc=torch.tensor([0, 3, 6]))
    monkeypatch.setattr(easymagpie, "get_forward_context", lambda: SimpleNamespace(attn_metadata={"attn": metadata}))

    class Backbone(nn.Module):
        """Test double for Backbone behavior."""

        def forward(self, **kwargs: Any) -> torch.Tensor:
            """Record or forward tensors through the test backbone or predictor block.

            Args:
                **kwargs: Additional keyword arguments forwarded to the base API or accepted by the test double.

            Returns:
                Tensor returned by the test predictor or backbone.
            """
            return kwargs["inputs_embeds"]

    model.backbone = Backbone()
    advanced = []
    # Any acoustic sampling here would fail: this object exposes only cache advancement.
    model.code_predictor.advance = lambda hidden, positions: advanced.append((hidden.clone(), positions.clone()))
    embeddings = torch.tensor([[1.0, 2.0]] * 3 + [[9.0, 10.0]] * 3 + [[0.0, 0.0]] * 2)
    positions = torch.tensor([0, 1, 2, 0, 1, 2, 0, 0])
    with torch.inference_mode():
        result = model.forward(torch.zeros(8, dtype=torch.long), positions=positions, inputs_embeds=embeddings)
    torch.testing.assert_close(result, embeddings)
    assert len(advanced) == 1
    torch.testing.assert_close(advanced[0][0], embeddings)
    torch.testing.assert_close(advanced[0][1], positions)
    assert model._out_codes.eq(NO_AUDIO_FRAME).all()
    assert not model._sample_stop.any()


def test_cfg_profile_parses_compiled_configuration_and_keeps_codec_eager() -> None:
    """Verify CFG profile enables compiled graphs while keeping the codec eager."""
    import yaml
    from conftest import EASYMAGPIE_ROOT as root
    from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode

    graph = yaml.safe_load((root / "deploy/easymagpie_cfg.yaml").read_text())
    stage = graph["stages"][0]
    config = CompilationConfig(**stage["compilation_config"])
    assert config.mode == CompilationMode.VLLM_COMPILE
    assert config.cudagraph_mode == CUDAGraphMode.FULL_AND_PIECEWISE
    assert config.cudagraph_capture_sizes == [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
    assert config.max_cudagraph_capture_size == 512
    assert stage["enforce_eager"] is False
    assert stage["async_scheduling"] is False
    assert graph["dtype"] == "float16"
    assert graph["stages"][1]["enforce_eager"] is True
    assert graph["stages"][1]["dtype"] == "float32"


@pytest.mark.parametrize("compiled_prefill", [False, True])
def test_fixed_shape_activation_is_scoped_to_paired_synthesis(compiled_prefill: bool) -> None:
    """Verify fixed shape activation is scoped to paired synthesis.

    Args:
        compiled_prefill: Whether to use compiled piecewise prefill.
    """
    from easymagpie_vllm_omni.cfg_graph import uses_cfg_decode_graphs
    from vllm.config import CompilationMode, CUDAGraphMode

    config = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=False),
        scheduler_config=SimpleNamespace(scheduler_cls="easymagpie_vllm_omni.cfg_scheduler.EasyMagpieCFGScheduler"),
        compilation_config=SimpleNamespace(
            mode=CompilationMode.VLLM_COMPILE if compiled_prefill else CompilationMode.NONE,
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE if compiled_prefill else CUDAGraphMode.FULL_DECODE_ONLY,
        ),
    )
    assert uses_cfg_decode_graphs(config)
    for scheduler in [
        None,
        "easymagpie_vllm_omni.scheduler.EasyMagpieARAsyncScheduler",
    ]:
        config.scheduler_config.scheduler_cls = scheduler
        assert not uses_cfg_decode_graphs(config)


def test_compiled_profile_dispatches_prefill_piecewise_and_decode_full() -> None:
    """Verify compiled profile dispatches prefill piecewise and decode full."""
    import yaml
    from conftest import EASYMAGPIE_ROOT
    from easymagpie_vllm_omni.cfg_graph import uses_cfg_decode_graphs
    from easymagpie_vllm_omni.cfg_scheduler import validate_cfg_config
    from test_cfg_scheduler import _config
    from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode
    from vllm.v1.cudagraph_dispatcher import CudagraphDispatcher

    profile = yaml.safe_load((EASYMAGPIE_ROOT / "deploy/easymagpie_cfg.yaml").read_text())
    stage = profile["stages"][0]
    compilation = CompilationConfig(**stage["compilation_config"])
    assert compilation.mode == CompilationMode.VLLM_COMPILE
    assert compilation.cudagraph_mode == CUDAGraphMode.FULL_AND_PIECEWISE
    compilation.set_splitting_ops_for_v1(all2all_backend="allgather_reducescatter")
    assert compilation.is_attention_compiled_piecewise()

    config = _config()
    config.compilation_config = compilation
    config.model_config.enforce_eager = False
    config.model_config.hf_config.cfg_capability = {"version": 1}
    config.scheduler_config.scheduler_cls = "easymagpie_vllm_omni.cfg_scheduler.EasyMagpieCFGScheduler"
    config.scheduler_config.max_num_seqs = stage["max_num_seqs"]
    config.num_speculative_tokens = 0
    config.lora_config = None
    validate_cfg_config(config)
    assert uses_cfg_decode_graphs(config)
    dispatcher = CudagraphDispatcher(config)
    dispatcher.initialize_cudagraph_keys(compilation.cudagraph_mode)
    mode, batch = dispatcher.dispatch(10, uniform_decode=False)
    assert mode == CUDAGraphMode.PIECEWISE
    assert batch.num_tokens == 16
    mode, batch = dispatcher.dispatch(2, uniform_decode=True)
    assert mode == CUDAGraphMode.FULL
    assert batch.num_tokens == 2
    mode, batch = dispatcher.dispatch(stage["max_num_seqs"], uniform_decode=True)
    assert mode == CUDAGraphMode.FULL
    assert batch.num_tokens == stage["max_num_seqs"] == 64
    # Long prefill remains supported outside the capture range, without graph replay.
    mode, _ = dispatcher.dispatch(compilation.max_cudagraph_capture_size + 1, uniform_decode=False)
    assert mode == CUDAGraphMode.NONE


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_fixed_sampling_graph_replay_keeps_cfg_scale_and_shared_feedback() -> None:
    """Replay fixed constants with live pair mappings, padding, and fresh RNG."""
    logits = torch.zeros(4, 1, 4, device="cuda", dtype=torch.float16)
    logits[1, 0, 1] = 90
    logits[0, 0, 2] = 90
    predictor, _, _ = _predictor([logits, logits], "cuda")
    predictor._frame_gumbel_buf = torch.zeros(4, 2, 4, device="cuda")
    mapping = CFGGraphBuffers(4, device="cuda")
    hidden = torch.zeros(4, 2, device="cuda")
    positions = torch.zeros(4, dtype=torch.long, device="cuda")

    def run() -> torch.Tensor:
        return predictor.generate_codes(hidden, positions=positions, graph_pairing=mapping, fixed_sampling=True)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = run()
    for layout, expected in [
        (CFGPairingLayout(("a",), ((1,),), ((0,),)), [[1, 1], [1, 1], [8, 8], [8, 8]]),
        (CFGPairingLayout(("b",), ((0,),), ((1,),)), [[2, 2], [2, 2], [8, 8], [8, 8]]),
        (None, [[2, 2], [1, 1], [8, 8], [8, 8]]),
    ]:
        mapping.update(layout, 2, 4)
        graph.replay()
        assert result.tolist() == expected
    logits.zero_()
    mapping.update(CFGPairingLayout(("c",), ((1,),), ((0,),)), 2, 4)
    outputs = set()
    for _ in range(24):
        graph.replay()
        assert torch.equal(result[0], result[1])
        assert result[2:].eq(8).all()
        outputs.add(tuple(result[1].tolist()))
    assert len(outputs) > 1


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("class_form", [False, True])
def test_async_graph_policy_selects_buffers_and_preserves_sync_guard(
    compiled: bool,
    class_form: bool,
) -> None:
    """Verify only the async CFG scheduler with a matching graph mode enables CFG decode graphs.

    The synchronous CFG validator must still reject the async config, and disabling async scheduling or
    switching the graph mode must disable CFG decode graphs and fail async validation.

    Args:
        compiled: Whether to use the compiled graph policy instead of the eager decode-only policy.
        class_form: Whether the scheduler is configured as a class instead of a qualified name.
    """
    from easymagpie_vllm_omni.cfg_async_scheduler import EasyMagpieCFGAsyncScheduler
    from easymagpie_vllm_omni.cfg_graph import uses_cfg_decode_graphs
    from easymagpie_vllm_omni.cfg_scheduler import validate_cfg_config
    from test_cfg_scheduler import _config
    from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode

    config = _config()
    config.use_v2_model_runner = False
    config.model_config.enforce_eager = False
    config.model_config.hf_config.cfg_capability = {"version": 1}
    config.scheduler_config.async_scheduling = True
    scheduler_cls = EasyMagpieCFGAsyncScheduler
    config.scheduler_config.scheduler_cls = (
        scheduler_cls if class_form else f"{scheduler_cls.__module__}.{scheduler_cls.__qualname__}"
    )
    config.compilation_config = CompilationConfig(
        mode=CompilationMode.VLLM_COMPILE if compiled else CompilationMode.NONE,
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE if compiled else CUDAGraphMode.FULL_DECODE_ONLY,
    )
    scheduler = object.__new__(scheduler_cls)
    scheduler._validate_config(config)
    assert uses_cfg_decode_graphs(config)
    assert config.scheduler_config.async_scheduling is True
    with pytest.raises(ValueError, match="synchronous"):
        validate_cfg_config(config)

    config.scheduler_config.async_scheduling = False
    assert not uses_cfg_decode_graphs(config)
    with pytest.raises(ValueError):
        scheduler._validate_config(config)

    config.scheduler_config.async_scheduling = True
    config.compilation_config.cudagraph_mode = (
        CUDAGraphMode.FULL_DECODE_ONLY if compiled else CUDAGraphMode.FULL_AND_PIECEWISE
    )
    assert not uses_cfg_decode_graphs(config)
    with pytest.raises(ValueError):
        scheduler._validate_config(config)


@pytest.mark.parametrize("selection", ["unrelated", "subclass", "sync"])
def test_async_graph_activation_rejects_unregistered_schedulers(selection: str) -> None:
    """Verify CFG decode graphs stay disabled and async validation fails for other scheduler classes.

    Args:
        selection: Configured scheduler: an unrelated async scheduler, an async CFG subclass, or the sync one.
    """
    from easymagpie_vllm_omni.cfg_async_scheduler import EasyMagpieCFGAsyncScheduler
    from easymagpie_vllm_omni.cfg_graph import uses_cfg_decode_graphs
    from easymagpie_vllm_omni.cfg_scheduler import EasyMagpieCFGScheduler
    from test_cfg_scheduler import _config
    from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode

    class Unregistered(EasyMagpieCFGAsyncScheduler):
        """Async CFG scheduler subclass that is not the registered scheduler class."""

        pass

    config = _config()
    config.model_config.enforce_eager = False
    config.model_config.hf_config.cfg_capability = {"version": 1}
    config.scheduler_config.async_scheduling = True
    config.scheduler_config.scheduler_cls = {
        "unrelated": "easymagpie_vllm_omni.scheduler.EasyMagpieARAsyncScheduler",
        "subclass": Unregistered,
        "sync": EasyMagpieCFGScheduler,
    }[selection]
    config.compilation_config = CompilationConfig(
        mode=CompilationMode.NONE, cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY
    )
    assert not uses_cfg_decode_graphs(config)
    with pytest.raises(ValueError):
        object.__new__(EasyMagpieCFGAsyncScheduler)._validate_config(config)


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("feature", ["chunked", "prefix", "tp", "pp", "speculation", "kv", "ec", "v2", "capability"])
def test_async_graph_policies_preserve_permanent_exclusions(
    compiled: bool,
    feature: str,
) -> None:
    """Verify each unsupported feature or a missing CFG capability fails async validation under graph policies.

    Args:
        compiled: Whether to use the compiled graph policy instead of the eager decode-only policy.
        feature: Unsupported feature enabled after the base config validates.
    """
    from easymagpie_vllm_omni.cfg_async_scheduler import EasyMagpieCFGAsyncScheduler
    from test_cfg_scheduler import _config
    from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode

    config = _config()
    config.model_config.enforce_eager = False
    config.model_config.hf_config.cfg_capability = {"version": 1}
    config.scheduler_config.async_scheduling = True
    config.scheduler_config.scheduler_cls = EasyMagpieCFGAsyncScheduler
    config.compilation_config = CompilationConfig(
        mode=CompilationMode.VLLM_COMPILE if compiled else CompilationMode.NONE,
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE if compiled else CUDAGraphMode.FULL_DECODE_ONLY,
    )
    scheduler = object.__new__(EasyMagpieCFGAsyncScheduler)
    scheduler._validate_config(config)
    if feature == "chunked":
        config.scheduler_config.enable_chunked_prefill = True
    elif feature == "prefix":
        config.cache_config.enable_prefix_caching = True
    elif feature == "tp":
        config.parallel_config.tensor_parallel_size = 2
    elif feature == "pp":
        config.parallel_config.pipeline_parallel_size = 2
    elif feature == "speculation":
        config.speculative_config = object()
    elif feature == "kv":
        config.kv_transfer_config = object()
    elif feature == "ec":
        config.ec_transfer_config = object()
    elif feature == "v2":
        config.use_v2_model_runner = True
    else:
        config.model_config.hf_config.cfg_capability = None
    with pytest.raises(ValueError):
        scheduler._validate_config(config)
    assert config.scheduler_config.async_scheduling is True


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_one_token_prefill_clears_stale_decode_gates_before_uniform_forward(
    monkeypatch: pytest.MonkeyPatch,
    mixed: bool,
    device: str,
) -> None:
    """A decode-shaped prefill advances caches without inheriting audio or EOS gates.

    Args:
        monkeypatch: Pytest fixture used to stub prefill preprocessing.
        mixed: Whether a live decode row runs in the same forward as the prefill row.
        device: Device on which tensors are allocated.
    """
    from test_cfg_synthesis import _input_model
    from torch import nn

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    model = _input_model()
    model._combined_embeddings = torch.zeros(4, 2, device=device)
    model.has_phoneme = False
    model.cfg_guidance_layout = None
    model.cfg_graph_buffers = CFGGraphBuffers(4, device=device)
    model.cfg_graph_buffers.update(None, 2 if mixed else 1, 4)
    model._dec_audio_codes = torch.full((4, 1), 7, dtype=torch.long, device=device)
    model._dec_audio_valid = torch.ones(4, dtype=torch.long, device=device)
    model._dec_text_tokens = torch.zeros(4, dtype=torch.long, device=device)
    model._dec_text_mask = torch.ones(4, dtype=torch.long, device=device)
    model._out_codes = torch.zeros(4, 1, dtype=torch.long, device=device)
    model._token_stop = torch.ones(4, dtype=torch.bool, device=device)
    model._sample_stop = torch.ones(4, dtype=torch.bool, device=device)
    model._acoustic_temperature = torch.zeros(4, device=device)
    model._acoustic_top_k = torch.full((4,), 4, dtype=torch.long, device=device)
    model._cfg_scale = torch.ones(4, device=device)
    model.use_fixed_acoustic_sampling = False
    model.text_embedding = nn.Embedding(4, 2, device=device)
    model.audio_eos_id = 7
    model._get_query_dispatch = lambda: (None, 0, None)
    logits = torch.zeros(4, 1, 4, device=device)
    logits[:, 0, 3] = 90  # Valid decode samples EOS; the new prefill must not.
    model.code_predictor, _, _ = _predictor([logits], device)
    model.code_predictor.embed_audio_frame = lambda codes: codes.float().expand(-1, 2)

    class Backbone(nn.Module):
        """Identity backbone that records its input embeddings."""

        def forward(self, **kwargs: Any) -> torch.Tensor:
            """Record and return the input embeddings unchanged.

            Args:
                **kwargs: Backbone inputs; `inputs_embeds` is recorded and returned.

            Returns:
                The `inputs_embeds` tensor.
            """
            self.inputs = kwargs["inputs_embeds"].clone()
            return kwargs["inputs_embeds"]

    model.backbone = Backbone()
    # Isolate the semantic gate from speaker embedding construction. This is one
    # prefill query token, not a max_tokens=1 output limit on a long prompt.
    embedding = torch.tensor([[3.0, 4.0]], device=device)
    monkeypatch.setattr(model, "_preprocess_prefill", lambda ids, embeds, *a: (ids, embedding, {}))
    ids = torch.zeros(4, dtype=torch.long, device=device)
    with torch.inference_mode():
        _, prepared, _ = model.preprocess(ids[:1], None, _omni_is_prefill=True)
        assert model._dec_audio_valid[0].item() == -1  # Prefill mark: no audio feedback and no prediction.
        assert model._dec_text_mask[0].item() == 0
        embeddings = torch.zeros(4, 2, device=device)
        embeddings[:1].copy_(prepared)
        model.forward(ids, positions=torch.tensor([0, 5, 0, 0], device=device), inputs_embeds=embeddings)
    torch.testing.assert_close(model.backbone.inputs[0], embedding[0])
    assert model._out_codes[0].item() == -1  # Marked as no audio frame, not sampled EOS.
    assert not model._sample_stop[0].item()
    assert model._out_codes[2:].eq(8).all()
    assert not model._sample_stop[2:].any()
    if mixed:
        assert model._out_codes[1].item() == 7
        assert model._sample_stop[1].item()
