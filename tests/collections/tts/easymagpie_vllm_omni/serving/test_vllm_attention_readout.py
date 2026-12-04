# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from easymagpie_vllm_omni.timestamp_observer import V2TimestampObserver
from easymagpie_vllm_omni.timestamps import bundle_timestamp_runtime, load_timestamp_runtime, unpack_alignment_packets
from safetensors.torch import save_file

pytestmark = pytest.mark.unit


class AttentionOperation(torch.nn.Module):
    def forward(self, query, key, value):
        return query + 1


class NemotronHAttention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.num_heads, self.num_kv_heads, self.head_dim = 4, 2, 4
        self.scaling = 0.5
        self.attn = AttentionOperation()


def _model(tmp_path, readout_type='causal_encoder', composition=True, dtype=torch.float32, cfg=False):
    native = Path(__file__).resolve().parents[5] / 'nemo/collections/tts/modules/attention_alignment.py'
    config = bundle_timestamp_runtime(tmp_path, native)
    config.update(text_bos_id=100, text_pad_id=102, timestamp_config={'confirmation_frames': 1})
    (tmp_path / 'config.json').write_text(json.dumps(config))
    runtime = load_timestamp_runtime(tmp_path)
    settings = dict(
        num_layers=3,
        num_heads=4,
        head_dim=4,
        hidden_size=8,
        query_chunk_size=2,
        use_attention_composition=composition,
        composition_num_routes=2,
        use_context_conditioning=True,
        context_dim=8,
        context_hidden_size=4,
        readout_type=readout_type,
    )
    head = runtime.AttentionReadout(**settings)
    with torch.no_grad():
        head.up.weight.normal_(std=0.1)
        head.context_up.weight.normal_(std=0.1)
        if readout_type == 'causal_encoder':
            for block in head.encoder:
                block['temporal'].bias.normal_(std=0.2)
    weights = tmp_path / 'attention_readout.safetensors'
    save_file(head.state_dict(), str(weights))
    config.update(
        attention_readout_config=settings,
        attention_readout_file=weights.name,
        attention_readout_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
    )
    (tmp_path / 'config.json').write_text(json.dumps(config))
    (tmp_path / 'codec_native').mkdir()
    (tmp_path / 'codec_native/config.json').write_text(json.dumps({'frame_stacking_factor': 1}))
    backbone = torch.nn.Module()
    backbone.layers = torch.nn.ModuleList()
    for index in range(6):
        layer = torch.nn.Module()
        layer.mixer = NemotronHAttention() if index % 2 else torch.nn.Identity()
        backbone.layers.append(layer)
    model = SimpleNamespace(
        arch=SimpleNamespace(
            acoustic_predictor_type='acoustic_codes_predictor', frame_stacking_factor=1, num_audio_codebooks=2
        ),
        _cfg_enabled=cfg,
        backbone=backbone,
        model_path=str(tmp_path),
        text_eos_id=101,
        speech_delay=2,
        _combined_embeddings=torch.zeros(32, 16, dtype=dtype),
        _out_codes=torch.full((32, 2), 3),
        audio_eos_id=4097,
    )
    vllm = SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1),
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        model_config=SimpleNamespace(max_model_len=32),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=32),
    )
    return model, vllm, runtime, head


def _info(request='request', **updates):
    result = dict(
        request_id=request,
        return_timestamps=True,
        speaker_id='eng',
        _omni_is_prefill=True,
        _omni_num_computed_tokens=0,
        _omni_prompt_len=4,
        text_prefill_num=2,
        prefill_text_tokens=[97, 98],
        text_tokens=[97, 98, 99],
    )
    result.update(updates)
    return result


def _capture(model, qks):
    outputs = []
    for layer, (query, key) in zip((layer for layer in model.backbone.layers if hasattr(layer.mixer, 'attn')), qks):
        outputs.append(layer.mixer.attn(query.flatten(1), key.flatten(1), key.flatten(1)))
    return outputs


def _packets(observer):
    return [
        unpack_alignment_packets(SimpleNamespace(multimodal_output={'alignment': packet}))
        for packet in observer.output_packets
    ]


@torch.no_grad()
@pytest.mark.parametrize('readout_type', ['pointwise', 'causal_encoder'])
@pytest.mark.parametrize('composition', [False, True])
@pytest.mark.parametrize('chunked_prefill', [False, True])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_vllm_readout_matches_native_dense_history_and_preserves_inputs(
    tmp_path, readout_type, composition, chunked_prefill, dtype
):
    torch.manual_seed(31)
    model, config, runtime, native = _model(tmp_path, readout_type, composition, dtype)
    qks = [(torch.randn(9, 4, 4).to(dtype), torch.randn(9, 2, 4).to(dtype)) for _ in range(3)]
    before_inputs = [(q.clone(), k.clone()) for q, k in qks]
    context = torch.randn(1, 8)
    before_rng = torch.random.get_rng_state()
    observer = V2TimestampObserver(model, config)
    assert torch.equal(torch.random.get_rng_state(), before_rng)
    info = _info()
    for offset, length in ((0, 2), (2, 2)) if chunked_prefill else ((0, 4),):
        info.update(_omni_num_computed_tokens=offset)
        observer.register_query(
            torch.zeros(length, dtype=torch.long),
            info,
            {},
            0,
            text_context=context if offset == 0 else None,
            phoneme_positions=(3,) if offset + length == 4 else (),
        )
        _capture(model, [(q[offset : offset + length], k[offset : offset + length]) for q, k in qks])
        observer.finish_forward()
        assert not _packets(observer)[0]
    packets = []
    for position in range(4, 9):
        info.update(_omni_is_prefill=False, _omni_num_computed_tokens=position, decode_offset=position - 2)
        observer.register_query(
            torch.zeros(1, dtype=torch.long),
            info,
            {},
            0,
            phoneme_positions=(position,) if position in (4, 6) else (),
        )
        outputs = _capture(model, [(q[position : position + 1], k[position : position + 1]) for q, k in qks])
        for actual, (q, _) in zip(outputs, qks):
            torch.testing.assert_close(actual, q[position : position + 1].flatten(1) + 1, atol=0, rtol=0)
        observer.finish_forward()
        packets.extend(_packets(observer)[0])
    rows = torch.arange(2, 9)
    turn = runtime.AttentionAlignmentTurn(
        0,
        rows,
        torch.tensor([2, 3, 4]),
        torch.zeros_like(rows),
        intermediate_positions=torch.tensor([3, 4, 6]),
    )
    request = native.prepare_request(runtime.AttentionReadoutRequest([turn], text_context=context))
    layers = [
        runtime.collect_attention_readout(
            q.permute(1, 0, 2).unsqueeze(0),
            k.permute(1, 0, 2).repeat_interleave(2, dim=0).unsqueeze(0),
            request,
            layer_index=index,
        )[0]
        for index, (q, k) in enumerate(qks)
    ]
    evidence = tuple(layers) if composition else torch.cat(layers, dim=0)
    expected = native((evidence,), request)[0][2:, :-1]
    torch.testing.assert_close(torch.tensor([p['probabilities'] for p in packets]), expected, atol=1e-6, rtol=1e-5)
    assert all(p['source'] == 'attention_readout' for p in packets)
    assert all(p['attention_blocks'] == [1, 3, 5] and p['attention_heads_per_layer'] == 4 for p in packets)
    assert [p['codec_frame_start'] for p in packets] == list(range(5))
    assert [p['sequence'] for p in packets] == list(range(5))
    assert [r['token_id'] for r in packets[0]['registrations']] == [97, 98, 99]
    assert observer._states['request'].key_length == 9
    assert observer._states['request'].phonemes == [3, 4, 6]
    for (q, k), (old_q, old_k) in zip(qks, before_inputs):
        torch.testing.assert_close(q, old_q, atol=0, rtol=0)
        torch.testing.assert_close(k, old_k, atol=0, rtol=0)
    assert torch.equal(torch.random.get_rng_state(), before_rng)


@torch.no_grad()
def test_cfg_observes_only_conditional_rows_and_releases_eos_state(tmp_path):
    torch.manual_seed(32)
    model, config, _, _ = _model(tmp_path, cfg=True)
    observer = V2TimestampObserver(model, config)
    for request, role, start in (('conditional', 'cond', 0), ('unconditional', 'uncond', 4)):
        observer.register_query(
            torch.zeros(4, dtype=torch.long),
            _info(request, cfg_role=role),
            {},
            start,
            text_context=torch.zeros(1, 8) if role == 'cond' else None,
            phoneme_positions=(3,) if role == 'cond' else (),
        )
    qks = [(torch.randn(8, 4, 4), torch.randn(8, 2, 4)) for _ in range(3)]
    _capture(model, qks)
    observer.finish_forward()
    assert set(observer._states) == {'conditional'}
    assert len(observer.output_packets) == 2 and not any(_packets(observer))
    for request, role, start in (('unconditional', 'uncond', 0), ('conditional', 'cond', 1)):
        observer.register_query(
            torch.zeros(1, dtype=torch.long),
            _info(request, cfg_role=role, _omni_is_prefill=False, _omni_num_computed_tokens=4, decode_offset=2),
            {},
            start,
            phoneme_positions=(4,) if role == 'cond' else (),
        )
    _capture(model, [(q[:2], k[:2]) for q, k in qks])
    model._out_codes[1].fill_(model.audio_eos_id)
    observer.finish_forward()
    packets = _packets(observer)
    assert not packets[0] and packets[1][0]['audio_eos']
    assert packets[1][0]['valid_codec_frames'] == 0
    state = observer._states['conditional']
    assert state.closed and state.encoder_cache and state.composition_cache
    observer.register_query(
        torch.zeros(1, dtype=torch.long),
        _info('conditional', cfg_role='cond', _omni_is_prefill=False, _omni_num_computed_tokens=5, decode_offset=3),
        {},
        0,
    )
    _capture(model, [(q[:1], k[:1]) for q, k in qks])
    observer.finish_forward()
    assert observer.output_packets[0].numel() == 0 and state.key_length == 5
    observer.discard_requests(['conditional', 'unconditional'])
    assert not observer._states


@torch.no_grad()
def test_readout_prefill_uses_actual_text_overlay_and_rejects_response_reuse(tmp_path):
    model, config, _, _ = _model(tmp_path)
    observer = V2TimestampObserver(model, config)
    info = _info(text_prefill_num=1)
    observer.register_query(
        torch.zeros(4, dtype=torch.long), info, {}, 0, text_context=torch.zeros(1, 8), text_start_position=1
    )
    assert observer._states['request'].positions == [1, 2, 3]
    _capture(model, [(torch.zeros(4, 4, 4), torch.zeros(4, 2, 4)) for _ in range(3)])
    observer.finish_forward()
    with pytest.raises(ValueError, match='new request for each response'):
        observer.register_query(
            torch.zeros(1, dtype=torch.long), _info(_omni_num_computed_tokens=4, _omni_prompt_len=5), {}, 0
        )


def test_readout_requires_context_and_the_original_codec_clock(tmp_path):
    model, config, _, _ = _model(tmp_path)
    observer = V2TimestampObserver(model, config)
    with pytest.raises(ValueError, match='context-text'):
        observer.register_query(torch.zeros(4, dtype=torch.long), _info(), {}, 0)
    values = json.loads((tmp_path / 'config.json').read_text())
    values['timestamp_frame_seconds'] = 100.0
    (tmp_path / 'config.json').write_text(json.dumps(values))
    with pytest.raises(ValueError, match='frame clock'):
        V2TimestampObserver(model, config)
