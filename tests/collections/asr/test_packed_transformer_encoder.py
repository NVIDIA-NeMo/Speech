# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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
import gc
import importlib
import importlib.util
import sys
from types import SimpleNamespace

import pytest
import torch
import torch._dynamo
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.utils._python_dispatch import TorchDispatchMode

from nemo.collections.asr.modules import transformer_encoder_utils as transformer_encoder_utils_module
from nemo.collections.asr.modules.transformer_encoder import (
    MultiHeadAttention,
    StreamingTransformerEncoder,
    TransformerEncoder,
    TransformerEncoderConfig,
)
from nemo.collections.asr.parts.packed_sequence import (
    PackedEncoderActivations,
    pack_encoder_output,
    packed_encoder_position_ids,
    packed_sequence_ids,
    packed_slot_layout,
    split_encoder_output,
    split_packed_data,
    unpack_encoder_output,
)
from nemo.collections.asr.parts.submodules import packed_attention as packed_attention_module
from nemo.collections.asr.parts.submodules.multi_head_attention import RotaryPositionalEncoding


@pytest.fixture(autouse=True)
def reset_dynamo_after_each_test():
    """Leave no compiled state behind for the suites that run after this module.

    The padded forwards of these tests compile FlexAttention with one Dynamo cache for the whole process;
    past its recompile limit a later compile runs eagerly, and the eager FlexAttention
    copies from the CPU inside the online CUDA-graph capture of the parallel expert encoder.
    """
    yield
    torch._dynamo.reset()


def _supports_cuda_varlen_flash_attention():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        return False
    return transformer_encoder_utils_module._get_flash_attention_varlen() is not None


requires_cuda_varlen_flash_attention = pytest.mark.skipif(
    not _supports_cuda_varlen_flash_attention(), reason="requires an SM80+ CUDA varlen FlashAttention provider"
)


def _record_flash_attention(monkeypatch):
    """Record the arguments of every variable-length FlashAttention call of the packed attention."""
    calls = []
    select = packed_attention_module._flash_attention_varlen

    def recording_select(q, *, prefer_fa3=False):
        provider = select(q, prefer_fa3=prefer_fa3)
        if provider is None:
            return None

        def recording_provider(*args, **kwargs):
            calls.append(
                {
                    "provider": getattr(provider, "_sequence_packed_provider", "external"),
                    "prefer_fa3": prefer_fa3,
                    **kwargs,
                }
            )
            return provider(*args, **kwargs)

        return recording_provider

    monkeypatch.setattr(packed_attention_module, "_flash_attention_varlen", recording_select)
    return calls


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("heads", "head_dim", "table_dtype", "position_dtype"),
    [(8, 64, torch.float32, torch.int64), (3, 64, torch.bfloat16, torch.int32), (4, 48, torch.float32, torch.int32)],
)
def test_packed_bf16_rotary_matches_eager(monkeypatch, heads, head_dim, table_dtype, position_dtype):
    pytest.importorskip("triton")
    if torch.version.cuda is None or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires NVIDIA CUDA with BF16 support")
    generator = torch.Generator(device="cuda").manual_seed(17)
    rope = RotaryPositionalEncoding(head_dim)
    rope.create_pe(torch.arange(513, device="cuda"), dtype=table_dtype)
    positions = torch.randint(513, (613,), device="cuda", dtype=position_dtype, generator=generator)
    positions[:3] = torch.tensor([512, 0, 511], device=positions.device, dtype=position_dtype)
    q = torch.randn((613, heads, head_dim), dtype=torch.bfloat16, device="cuda", generator=generator)
    k = torch.randn(q.shape, dtype=q.dtype, device=q.device, generator=generator)

    utils = transformer_encoder_utils_module
    with torch.no_grad():
        assert utils._can_fuse_packed_rope(rope, q, k, positions)
        actual = utils._apply_packed_rope(rope, q, k, positions)
        monkeypatch.setattr(utils, "_HAVE_TRITON", False)
        expected = utils._apply_packed_rope(rope, q, k, positions)

    for actual_output, expected_output in zip(actual, expected, strict=True):
        assert torch.equal(actual_output.view(torch.int16), expected_output.view(torch.int16))


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_packed_bf16_rotary_keeps_gradients_on_the_reference_path(monkeypatch):
    pytest.importorskip("triton")
    from nemo.collections.asr.parts.triton import packed_rotary

    def unexpected_fusion(*args):
        pytest.fail("Training with autograd must use the differentiable rotary path.")

    monkeypatch.setattr(packed_rotary, "apply_packed_rotary", unexpected_fusion)
    rope = RotaryPositionalEncoding(64)
    rope.create_pe(torch.arange(7, device="cuda"), dtype=torch.float32)
    q = torch.randn(7, 2, 64, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    k = q.detach().clone().requires_grad_()
    positions = torch.tensor([0, 1, 0, 1, 2, 3, 4], device="cuda")
    q_rot, k_rot = transformer_encoder_utils_module._apply_packed_rope(rope, q, k, positions)
    (q_rot.float().square().sum() + k_rot.float().square().sum()).backward()
    assert q.grad is not None and k.grad is not None


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_packed_bf16_rotary_preserves_forward_ad_and_rotary_overrides():
    pytest.importorskip("triton")

    class CustomRotary(RotaryPositionalEncoding):
        def _apply_rotary(self, t, cos, sin):
            return super()._apply_rotary(t, cos, sin) + 1

    utils = transformer_encoder_utils_module
    q = torch.ones(4, 2, 64, dtype=torch.bfloat16, device="cuda")
    positions = torch.zeros(4, dtype=torch.int64, device="cuda")
    custom = CustomRotary(64)
    custom.create_pe(positions[:1], dtype=torch.float32)
    rope = RotaryPositionalEncoding(64)
    rope.create_pe(positions[:1], dtype=torch.float32)
    with torch.no_grad():
        q_rot, k_rot = utils._apply_packed_rope(custom, q, q, positions)
        assert torch.equal(q_rot, q + 1) and torch.equal(k_rot, q + 1)
        with torch.autograd.forward_ad.dual_level():
            dual = torch.autograd.forward_ad.make_dual(q, q.clone())
            q_rot, _ = utils._apply_packed_rope(rope, dual, q, positions)
            primal, tangent = torch.autograd.forward_ad.unpack_dual(q_rot)
            assert torch.equal(primal, q) and torch.equal(tangent, q)


def test_packed_encoder_output_round_trip_and_positions():
    padded = torch.arange(3 * 5 * 4, dtype=torch.float32).reshape(3, 5, 4)[..., ::2]
    assert not padded.is_contiguous()
    lengths = torch.tensor([5, 2, 0])

    packed = pack_encoder_output(padded, lengths)

    assert packed.data.shape == (7, 2)
    assert packed.lengths.dtype == torch.int64
    assert packed.cu_seqlens.dtype == torch.int32
    assert packed.cu_seqlens.tolist() == [0, 5, 7, 7]
    assert packed.max_seqlen == 5
    assert packed_encoder_position_ids(packed).tolist() == [0, 1, 2, 3, 4, 0, 1]
    assert [part.shape[0] for part in split_encoder_output(packed)] == [5, 2, 0]
    torch.testing.assert_close(
        unpack_encoder_output(packed), padded * (torch.arange(5)[None, :, None] < lengths[:, None, None])
    )


def test_packed_encoder_output_all_empty_is_differentiable():
    padded = torch.randn(2, 0, 4, requires_grad=True)
    packed = pack_encoder_output(padded, torch.zeros(2, dtype=torch.long))

    assert packed.data.shape == (0, 4)
    assert packed.cu_seqlens.tolist() == [0, 0, 0]
    assert packed.max_seqlen == 0
    packed.data.sum().backward()
    assert padded.grad is not None


def test_split_packed_data_preserves_empty_rows_and_validates_integer_metadata():
    data = torch.arange(6)
    lengths = torch.tensor([2, 0, 4])
    rows = split_packed_data(data, lengths, torch.tensor([0, 2, 2, 6]))

    assert [row.tolist() for row in rows] == [[0, 1], [], [2, 3, 4, 5]]
    with pytest.raises(TypeError, match="integer dtype"):
        split_packed_data(data, lengths.float(), torch.tensor([0, 2, 2, 6]))
    with pytest.raises(TypeError, match="integer dtype"):
        split_packed_data(data, lengths, torch.tensor([0.0, 2.0, 2.0, 6.0]))


@pytest.mark.parametrize(
    ("lengths", "match"),
    [
        (torch.tensor([1]), "shape"),
        (torch.tensor([-1, 1]), "between"),
        (torch.tensor([3, 1]), "between"),
        (torch.tensor([1.0, 1.0]), "integer dtype"),
        (torch.tensor([True, False]), "integer dtype"),
    ],
)
def test_pack_encoder_output_rejects_invalid_lengths(lengths, match):
    padded = torch.randn(2, 2, 4)
    with pytest.raises((TypeError, ValueError), match=match):
        pack_encoder_output(padded, lengths)


def test_pack_encoder_output_uses_prevalidated_metadata_constructor(monkeypatch):
    from nemo.collections.asr.parts import packed_sequence as packed_sequence_module

    def fail_if_revalidated(*args, **kwargs):
        raise AssertionError("pack_encoder_output must not revalidate CUDA metadata")

    monkeypatch.setattr(packed_sequence_module, "_validate_packed_encoder_activations", fail_if_revalidated)
    packed = pack_encoder_output(torch.randn(2, 3, 4), torch.tensor([3, 1]))

    assert packed.cu_seqlens.tolist() == [0, 3, 4]
    assert packed.max_seqlen == 3


def test_packed_encoder_output_validates_manual_metadata():
    with pytest.raises(ValueError, match="differences equal to lengths"):
        PackedEncoderActivations(
            data=torch.randn(3, 4),
            lengths=torch.tensor([1, 2]),
            cu_seqlens=torch.tensor([0, 2, 3], dtype=torch.int32),
            max_seqlen=2,
        )


def test_packed_encoder_output_rejects_noncontiguous_cu_seqlens():
    cu_seqlens = torch.tensor([0, 99, 1, 99, 3, 99], dtype=torch.int32)[::2]
    assert not cu_seqlens.is_contiguous()
    with pytest.raises(ValueError, match="cu_seqlens must be contiguous"):
        PackedEncoderActivations(
            data=torch.randn(3, 4),
            lengths=torch.tensor([1, 2]),
            cu_seqlens=cu_seqlens,
            max_seqlen=2,
        )


def test_packed_encoder_output_pytree_transforms_do_not_revalidate_temporary_leaves():
    packed = pack_encoder_output(torch.randn(2, 3, 4), torch.tensor([3, 1]))

    leaves, spec = torch.utils._pytree.tree_flatten(packed)
    restored = torch.utils._pytree.tree_unflatten(leaves, spec)
    placeholder = torch.utils._pytree.tree_map(lambda _: None, packed)

    assert restored.data is packed.data
    assert restored.lengths is packed.lengths
    assert restored.cu_seqlens is packed.cu_seqlens
    assert restored.max_seqlen == packed.max_seqlen
    assert restored.padding_value == packed.padding_value
    assert restored.padded_length == packed.padded_length
    assert placeholder.data is None
    assert placeholder.lengths is None
    assert placeholder.cu_seqlens is None
    assert placeholder.max_seqlen is None
    assert placeholder.padding_value is None
    assert placeholder.padded_length is None


def _make_encoder(*, position: str, attention: str = "full", qk_norm: bool = False, rotary_fraction: float = 1.0):
    return TransformerEncoder(
        feat_in=8,
        d_model=32,
        n_heads=2,
        n_layers=2,
        subsampling_factor=2,
        drop_rate=0.0,
        dropout_pre_encoder=0.0,
        dropout_emb=0.0,
        self_attention_model=position,
        attn_mode=attention,
        qk_norm=qk_norm,
        qkv_bias=True,
        rotary_fraction=rotary_fraction,
        sync_max_audio_length=False,
    ).eval()


@pytest.mark.parametrize("position", ["rope", "abs_pos", "no_pos", "rel_pos"])
@pytest.mark.parametrize("attention", ["full", "causal"])
@pytest.mark.parametrize("qk_norm", [False, True])
def test_sequence_packed_matches_padded_valid_outputs_cpu(position, attention, qk_norm):
    kwargs = {"rotary_fraction": 0.5} if position == "rope" else {}
    torch.manual_seed(0)
    encoder = _make_encoder(position=position, attention=attention, qk_norm=qk_norm, **kwargs)
    audio = torch.randn(3, 8, 12)
    lengths = torch.tensor([12, 7, 4])

    with torch.no_grad():
        padded, output_lengths = encoder(audio, lengths)
        packed = encoder.forward_sequence_packed(audio, lengths)

    restored = unpack_encoder_output(packed, total_length=padded.shape[-1])
    valid = torch.arange(padded.shape[-1])[None, :] < output_lengths[:, None]
    torch.testing.assert_close(restored[valid], padded.transpose(1, 2)[valid], rtol=1e-5, atol=1e-6)
    assert packed.total_tokens == int(output_lengths.sum())


@pytest.mark.parametrize("position", ["rope", "abs_pos", "no_pos", "rel_pos"])
def test_sequence_packed_accepts_token_flat_features_without_dense_pre_encode(position):
    torch.manual_seed(0)
    encoder = _make_encoder(position=position)
    audio = torch.randn(3, 8, 12)
    lengths = torch.tensor([12, 7, 4])
    audio.masked_fill_(torch.arange(audio.shape[-1])[None, None, :] >= lengths[:, None, None], 0.0)
    packed_features = pack_encoder_output(audio.transpose(1, 2), lengths)

    with torch.no_grad():
        from_dense = encoder.forward_sequence_packed(audio, lengths)
        from_packed = encoder.forward_sequence_packed(packed_features, lengths)

    assert from_packed.total_tokens == int(from_packed.lengths.sum())
    assert torch.equal(from_packed.lengths, from_dense.lengths)
    torch.testing.assert_close(from_packed.data, from_dense.data, rtol=1e-5, atol=1e-6)


def test_sequence_packed_token_flat_feature_outputs_and_gradients_match_dense_input():
    torch.manual_seed(0)
    dense_encoder = _make_encoder(position="rope").train()
    packed_encoder = copy.deepcopy(dense_encoder)
    lengths = torch.tensor([12, 7, 4])
    dense_features = torch.randn(3, 8, 12)
    dense_features.masked_fill_(torch.arange(12)[None, None, :] >= lengths[:, None, None], 0.0)
    dense_features.requires_grad_()
    packed_source = pack_encoder_output(dense_features.detach().transpose(1, 2), lengths)
    packed_features = PackedEncoderActivations(
        packed_source.data.clone().requires_grad_(),
        packed_source.lengths,
        packed_source.cu_seqlens,
        packed_source.max_seqlen,
    )

    dense_output = dense_encoder.forward_sequence_packed(dense_features, lengths)
    packed_output = packed_encoder.forward_sequence_packed(packed_features, lengths)
    dense_output.data.square().mean().backward()
    packed_output.data.square().mean().backward()

    torch.testing.assert_close(packed_output.data, dense_output.data, rtol=1e-5, atol=1e-6)
    dense_valid_grads = pack_encoder_output(dense_features.grad.transpose(1, 2), lengths).data
    torch.testing.assert_close(packed_features.data.grad, dense_valid_grads, rtol=1e-5, atol=1e-6)
    for (dense_name, dense_parameter), (packed_name, packed_parameter) in zip(
        dense_encoder.named_parameters(), packed_encoder.named_parameters()
    ):
        assert dense_name == packed_name
        if dense_parameter.grad is not None:
            torch.testing.assert_close(packed_parameter.grad, dense_parameter.grad, rtol=1e-5, atol=1e-6)


def test_sequence_packed_token_flat_feature_stacking_preserves_activation_checkpointing():
    encoder = _make_encoder(position="rope").train()
    encoder.pre_encode = checkpoint_wrapper(encoder.pre_encode)
    lengths = torch.tensor([12, 7])
    padded = torch.randn(2, 12, 8)
    padded.masked_fill_(torch.arange(12)[None, :, None] >= lengths[:, None, None], 0.0)
    packed = pack_encoder_output(padded, lengths)
    packed = PackedEncoderActivations(
        packed.data.detach().clone().requires_grad_(), packed.lengths, packed.cu_seqlens, packed.max_seqlen
    )

    output = encoder.forward_sequence_packed(packed, lengths)
    output.data.square().mean().backward()

    assert packed.data.grad is not None
    assert encoder.pre_encode._checkpoint_wrapped_module.proj.weight.grad is not None


@pytest.mark.parametrize(("position", "qk_norm"), [("rope", True), ("rel_pos", False)])
@pytest.mark.parametrize("fused_qkv", [False, True])
def test_sequence_packed_all_empty_keeps_attention_parameters_in_backward(position, qk_norm, fused_qkv):
    encoder = _make_encoder(position=position, qk_norm=qk_norm).train()
    inputs = torch.empty(2, 0, encoder.d_model, requires_grad=True)

    packed = encoder.forward_sequence_packed(
        inputs,
        torch.zeros(2, dtype=torch.long),
        bypass_pre_encode=True,
        fused_qkv=fused_qkv,
    )
    packed.data.sum().backward()

    assert inputs.grad is not None
    for layer in encoder.layers:
        for name, parameter in layer.attn.named_parameters():
            assert parameter.grad is not None, f"missing gradient for attention parameter {name}"
            assert torch.count_nonzero(parameter.grad) == 0


def test_sequence_packed_boundaries_isolate_other_utterances_and_causal_future():
    torch.manual_seed(0)
    encoder = _make_encoder(position="rope", attention="causal")
    encoded = torch.randn(2, 6, encoder.d_model)
    lengths = torch.tensor([6, 4])
    changed = encoded.clone()
    changed[0, 4:] = torch.randn_like(changed[0, 4:]) * 100
    changed[1] = torch.randn_like(changed[1]) * 100

    with torch.no_grad():
        original = encoder.forward_sequence_packed(encoded, lengths, bypass_pre_encode=True)
        mutated = encoder.forward_sequence_packed(changed, lengths, bypass_pre_encode=True)

    torch.testing.assert_close(original.data[:4], mutated.data[:4], rtol=1e-5, atol=1e-6)


_RESTRICTED_ATTENTION_CONFIGS = {
    "causal_tail": {"causal_tail_len": 3},
    "causal_tail_blocks": {"causal_tail_len": 4, "causal_tail_block_size": 2},
    "causal_tail_long": {"causal_tail_len": 40, "causal_tail_block_size": 4},
    "sliding_window": {"att_context_size": [4, 0]},
    "sliding_window_lookahead": {"att_context_size": [2, 1]},
    "sliding_window_right_only": {"att_context_size": [-1, 2]},
    "sliding_window_left_only": {"att_context_size": [3, -1]},
    "chunked_limited": {"att_context_size": [4, 1], "att_context_style": "chunked_limited"},
    "chunked_limited_partial_left": {"att_context_size": [5, 1], "att_context_style": "chunked_limited"},
    "chunked_limited_unlimited_left": {"att_context_size": [-1, 2], "att_context_style": "chunked_limited"},
    "chunked_limited_unlimited_right": {"att_context_size": [4, -1], "att_context_style": "chunked_limited"},
}


def _make_restricted_encoder(config: str, *, position: str):
    kwargs = _RESTRICTED_ATTENTION_CONFIGS[config]
    encoder_cls = StreamingTransformerEncoder if "att_context_size" in kwargs else TransformerEncoder
    return encoder_cls(
        feat_in=8,
        d_model=32,
        n_heads=2,
        n_layers=2,
        subsampling_factor=2,
        drop_rate=0.0,
        dropout_pre_encoder=0.0,
        dropout_emb=0.0,
        self_attention_model=position,
        qkv_bias=True,
        sync_max_audio_length=False,
        **kwargs,
    ).eval()


@pytest.mark.parametrize("position", ["rope", "rel_pos", "abs_pos", "no_pos"])
@pytest.mark.parametrize("config", sorted(_RESTRICTED_ATTENTION_CONFIGS))
def test_sequence_packed_applies_restricted_attention_cpu(config, position):
    torch.manual_seed(0)
    encoder = _make_restricted_encoder(config, position=position)
    audio = torch.randn(3, 8, 24)
    lengths = torch.tensor([24, 17, 6])

    with torch.no_grad():
        padded, output_lengths = encoder(audio, lengths)
        packed = encoder.forward_sequence_packed(audio, lengths)

    restored = unpack_encoder_output(packed, total_length=padded.shape[-1])
    valid = torch.arange(padded.shape[-1])[None, :] < output_lengths[:, None]
    torch.testing.assert_close(restored[valid], padded.transpose(1, 2)[valid], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("config", ["causal_tail", "sliding_window", "chunked_limited"])
def test_sequence_packed_restricted_attention_gradients_match_export_path_cpu(config):
    """CPU FlexAttention has no backward; the export path of the padded forward is the differentiable reference."""
    torch.manual_seed(0)
    padded_encoder = _make_restricted_encoder(config, position="rel_pos").train()
    packed_encoder = copy.deepcopy(padded_encoder)
    padded_input = torch.randn(3, 10, 32, requires_grad=True)
    packed_input = padded_input.detach().clone().requires_grad_()
    lengths = torch.tensor([10, 0, 7])

    padded, _ = padded_encoder.forward_internal(padded_input, lengths, bypass_pre_encode=True, for_export=True)
    packed = packed_encoder.forward_sequence_packed(packed_input, lengths, bypass_pre_encode=True)
    valid = torch.arange(10)[None, :] < lengths[:, None]
    projection = torch.randn_like(packed.data)
    (padded.transpose(1, 2)[valid] * projection).sum().backward()
    (packed.data * projection).sum().backward()

    torch.testing.assert_close(packed.data, padded.transpose(1, 2)[valid], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(packed_input.grad[valid], padded_input.grad[valid], rtol=1e-5, atol=1e-6)
    for name, parameter in packed_encoder.named_parameters():
        torch.testing.assert_close(
            parameter.grad, dict(padded_encoder.named_parameters())[name].grad, rtol=1e-5, atol=1e-6
        )


@pytest.mark.parametrize("attention", ["full", "causal"])
@pytest.mark.parametrize("config", [None] + sorted(_RESTRICTED_ATTENTION_CONFIGS))
def test_packed_attention_context_keys_match_the_padded_mask(config, attention):
    """The keys of every token in the packed context are the keys the padded forward's mask lets it attend to."""
    if config is not None and attention == "causal":
        pytest.skip("the restricted patterns are defined on full attention")
    encoder = (
        _make_encoder(position="rope", attention=attention)
        if config is None
        else _make_restricted_encoder(config, position="rope")
    )
    lengths = torch.tensor([37, 0, 1, 12, 5])
    packed = pack_encoder_output(torch.zeros(5, 37, 1), lengths)
    starts, ends = encoder._packed_attention_context(packed).key_spans()
    mask_mod = encoder._build_mask_mod(lengths)
    positions = torch.arange(37)
    for token, (sequence, position) in enumerate(
        zip(packed_sequence_ids(packed), packed_encoder_position_ids(packed))
    ):
        offset = int(packed.cu_seqlens[sequence])
        allowed = mask_mod(sequence, 0, position, positions)
        expected = positions[allowed]
        assert expected.tolist() == list(range(int(starts[token]) - offset, int(ends[token]) - offset))


def test_sequence_packed_rel_pos_extends_the_position_table():
    torch.manual_seed(0)
    encoder = TransformerEncoder(
        feat_in=8,
        d_model=32,
        n_heads=2,
        n_layers=2,
        subsampling_factor=2,
        drop_rate=0.0,
        dropout_pre_encoder=0.0,
        dropout_emb=0.0,
        self_attention_model="rel_pos",
        causal_tail_len=3,
        # between the longest utterance and the FlexAttention table length
        pos_emb_max_len=64,
        sync_max_audio_length=False,
    ).eval()
    encoded = torch.randn(2, 40, 32)
    lengths = torch.tensor([40, 23])

    with torch.no_grad():
        packed = encoder.forward_sequence_packed(encoded, lengths, bypass_pre_encode=True)
        padded, _ = encoder(encoded, lengths, bypass_pre_encode=True)

    valid = torch.arange(40)[None, :] < lengths[:, None]
    torch.testing.assert_close(packed.data, padded.transpose(1, 2)[valid], rtol=1e-5, atol=1e-6)


def test_sequence_packed_multi_context_training_draws_one_context_per_forward(monkeypatch):
    encoder = StreamingTransformerEncoder(
        feat_in=8,
        d_model=32,
        n_heads=2,
        n_layers=2,
        subsampling_factor=2,
        drop_rate=0.0,
        dropout_pre_encoder=0.0,
        dropout_emb=0.0,
        qkv_bias=True,
        sync_max_audio_length=False,
        att_context_size=[[4, 0], [2, 1]],
    ).train()
    draws = []
    sample = encoder._sample_att_context_size

    def record_draw():
        draws.append(sample())
        return draws[-1]

    monkeypatch.setattr(encoder, "_sample_att_context_size", record_draw)
    torch.manual_seed(0)
    encoded = torch.randn(2, 12, 32)
    lengths = torch.tensor([12, 5])
    for step in range(4):
        with torch.no_grad():
            packed = encoder.forward_sequence_packed(encoded, lengths, bypass_pre_encode=True)
        # one draw per forward, none by the layers
        assert len(draws) == 2 * step + 1
        # the padded forward with the context the packed forward drew
        monkeypatch.setattr(encoder, "att_context_size", draws[-1])
        encoder.eval()
        with torch.no_grad():
            padded, _ = encoder(encoded, lengths, bypass_pre_encode=True)
        encoder.train()
        valid = torch.arange(12)[None, :] < lengths[:, None]
        torch.testing.assert_close(packed.data, padded.transpose(1, 2)[valid], rtol=1e-5, atol=1e-6)


def test_sequence_packed_fused_qkv_matches_default_and_preserves_checkpoint_keys():
    torch.manual_seed(0)
    encoder = _make_encoder(position="rope", qk_norm=True)
    inputs = torch.randn(2, 6, encoder.d_model)
    lengths = torch.tensor([6, 3])
    state_keys = set(encoder.state_dict())

    with torch.no_grad():
        independent = encoder.forward_sequence_packed(inputs, lengths, bypass_pre_encode=True)
        fused = encoder.forward_sequence_packed(inputs, lengths, bypass_pre_encode=True, fused_qkv=True)

    torch.testing.assert_close(fused.data, independent.data, rtol=1e-5, atol=1e-6)
    assert set(encoder.state_dict()) == state_keys


def test_sequence_packed_qkv_runs_a_specialized_projection_through_its_forward():
    torch.manual_seed(0)
    encoder = _make_encoder(position="rope")
    inputs = torch.randn(2, 6, encoder.d_model)
    lengths = torch.tensor([6, 3])
    with torch.no_grad():
        plain = encoder.forward_sequence_packed(inputs, lengths, bypass_pre_encode=True)
    calls = []

    class _RecordingLinear(torch.nn.Linear):
        def forward(self, x):
            calls.append(tuple(x.shape))
            return super().forward(x)

    for layer in encoder.layers:
        projection = _RecordingLinear(layer.attn.w_qkv.in_features, layer.attn.w_qkv.out_features)
        projection.load_state_dict(layer.attn.w_qkv.state_dict())
        layer.attn.w_qkv = projection

    with torch.no_grad():
        specialized = encoder.forward_sequence_packed(inputs, lengths, bypass_pre_encode=True)

    assert calls == [(9, encoder.d_model)] * len(encoder.layers)
    torch.testing.assert_close(specialized.data, plain.data, rtol=1e-5, atol=1e-6)


def test_sequence_packed_layers_receive_only_valid_tokens(monkeypatch):
    encoder = _make_encoder(position="rope")
    encoded = torch.randn(3, 7, encoder.d_model)
    lengths = torch.tensor([7, 3, 1])
    observed = []
    original = encoder.layers[0].ffn.forward

    def record(x):
        observed.append(tuple(x.shape))
        return original(x)

    monkeypatch.setattr(encoder.layers[0].ffn, "forward", record)
    with torch.no_grad():
        encoder.forward_sequence_packed(encoded, lengths, bypass_pre_encode=True)

    assert observed == [(11, encoder.d_model)]


def test_sequence_packed_flash_device_probe_is_cached(monkeypatch):
    provider = object()
    capability_probes = []
    provider_probes = []
    tensor = SimpleNamespace(
        is_cuda=True,
        dtype=torch.bfloat16,
        shape=(1, 2, 16),
        device=torch.device("cuda:0"),
    )

    def get_device_capability(device):
        capability_probes.append(device)
        return (9, 0)

    def get_provider():
        provider_probes.append(None)
        return provider

    monkeypatch.setattr(torch.version, "cuda", "12.8")
    monkeypatch.setattr(torch.cuda, "get_device_capability", get_device_capability)
    monkeypatch.setattr(transformer_encoder_utils_module, "_get_flash_attention_varlen", get_provider)
    transformer_encoder_utils_module._get_flash_attention_varlen_for_device.cache_clear()
    try:
        assert (
            transformer_encoder_utils_module._select_flash_attention_varlen(tensor, static_eligible=True) is provider
        )
        assert (
            transformer_encoder_utils_module._select_flash_attention_varlen(tensor, static_eligible=True) is provider
        )
        assert capability_probes == [torch.device("cuda:0")]
        assert provider_probes == [None]
    finally:
        transformer_encoder_utils_module._get_flash_attention_varlen_for_device.cache_clear()


@pytest.mark.parametrize(
    ("capability", "prefer_fa3", "deterministic", "provider"),
    [
        ((9, 0), True, False, "fa3"),
        ((9, 0), False, False, "default"),
        ((9, 0), True, True, "default"),
        ((10, 0), True, False, "default"),
        ((12, 0), True, False, "default"),
    ],
)
def test_sequence_packed_fa3_is_opt_in_and_hopper_only(monkeypatch, capability, prefer_fa3, deterministic, provider):
    utils = transformer_encoder_utils_module
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: deterministic)
    monkeypatch.setattr(utils, "_get_flash_attention_3_varlen", lambda: "fa3")
    monkeypatch.setattr(utils, "_get_flash_attention_varlen", lambda: "default")
    tensor = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16, shape=(2, 1, 128), device=torch.device("cuda:0"))
    utils._get_flash_attention_varlen_for_device.cache_clear()
    try:
        assert utils._select_flash_attention_varlen(tensor, static_eligible=True, prefer_fa3=prefer_fa3) == provider
        tensor.shape = (0, 1, 128)
        assert utils._select_flash_attention_varlen(tensor, static_eligible=True, prefer_fa3=prefer_fa3) is None
        tensor.shape = (2, 1, 128)
        assert utils._select_flash_attention_varlen(tensor, static_eligible=False, prefer_fa3=prefer_fa3) is None
        tensor.dtype = torch.float16
        assert utils._select_flash_attention_varlen(tensor, static_eligible=True, prefer_fa3=True) == "default"
    finally:
        utils._get_flash_attention_varlen_for_device.cache_clear()


@pytest.mark.parametrize("package_name", ["flash_attn_3", "flash_attn_interface"])
def test_sequence_packed_fa3_adapts_the_varlen_api(monkeypatch, package_name):
    utils = transformer_encoder_utils_module
    calls = []

    def varlen(*args, **kwargs):
        calls.append((args, kwargs))
        return args[2]

    interface = SimpleNamespace(flash_attn_varlen_func=varlen)
    monkeypatch.setattr(utils, "_FLASH_ATTN_3_PACKAGE", package_name)
    package = SimpleNamespace(flash_attn_interface=interface) if package_name == "flash_attn_3" else interface
    monkeypatch.setitem(sys.modules, package_name, package)
    utils._get_flash_attention_3_varlen.cache_clear()
    try:
        attention = utils._get_flash_attention_3_varlen()
        q = torch.zeros(3, 1, 128)
        offsets = torch.tensor([0, 1, 3], dtype=torch.int32)
        output = attention(q, q, q, offsets, offsets, 2, 2, dropout_p=0.0, softmax_scale=None, causal=False)
        assert output is q
        assert calls == [((q, q, q, offsets, offsets, 2, 2), {"softmax_scale": None, "causal": False})]
    finally:
        utils._get_flash_attention_3_varlen.cache_clear()


@requires_cuda_varlen_flash_attention
@pytest.mark.gpu
@pytest.mark.parametrize(
    ("d_model", "causal", "dropout_p", "expected_prefer_fa3"),
    [
        (128, False, 0.0, True),
        (128, True, 0.0, False),
        (64, False, 0.0, False),
        (128, False, 0.1, False),
    ],
)
def test_sequence_packed_prefer_fa3_forwarding(monkeypatch, d_model, causal, dropout_p, expected_prefer_fa3):
    seen = []
    select = packed_attention_module._flash_attention_varlen

    def recording_select(q, *, prefer_fa3=False):
        seen.append(prefer_fa3)
        return select(q)

    monkeypatch.setattr(packed_attention_module, "_flash_attention_varlen", recording_select)
    lengths = torch.tensor([3, 2], device="cuda")
    cu_seqlens = torch.tensor([0, 3, 5], dtype=torch.int32, device="cuda")
    x = torch.randn(5, d_model, device="cuda", dtype=torch.bfloat16)
    context = packed_attention_module.PackedAttentionContext(
        PackedEncoderActivations(x, lengths, cu_seqlens, max_seqlen=3), causal=causal
    )
    if dropout_p > 0.0:
        q = x.view(5, 1, d_model)
        packed_attention_module.packed_attention(q, q, q, context, dropout_p=dropout_p, prefer_fa3=True)
    else:
        cfg = TransformerEncoderConfig(
            d_model=d_model,
            n_heads=1,
            self_attention_model="no_pos",
            qkv_bias=False,
            packed_flash_attention_3=True,
        )
        attention = MultiHeadAttention(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
        with torch.no_grad():
            attention.forward_sequence_packed(x, context)
    assert seen == [expected_prefer_fa3]


def test_sequence_packed_fa3_missing_hopper_package_is_actionable(monkeypatch):
    utils = transformer_encoder_utils_module
    monkeypatch.setattr(utils, "_FLASH_ATTN_3_PACKAGE", None)
    utils._get_flash_attention_3_varlen.cache_clear()
    with pytest.raises(ImportError, match="compatible Hopper build"):
        utils._get_flash_attention_3_varlen()


def test_sequence_packed_fa3_supports_a_binary_namespace_with_a_flat_interface(monkeypatch):
    utils = transformer_encoder_utils_module
    monkeypatch.setitem(sys.modules, "flash_attn_3", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "flash_attn_interface", SimpleNamespace())
    spec = importlib.util.spec_from_file_location("transformer_encoder_utils_fresh", utils.__file__)
    fresh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fresh)
    assert fresh._FLASH_ATTN_3_PACKAGE == "flash_attn_interface"


@pytest.mark.gpu
def test_sequence_packed_fa3_matches_reference_on_hopper():
    utils = transformer_encoder_utils_module
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires an SM90 Hopper GPU")
    if utils._FLASH_ATTN_3_PACKAGE is None:
        pytest.skip("requires FlashAttention 3 with variable-length backward")

    generator = torch.Generator(device="cuda").manual_seed(213)
    packed = torch.randn(53, 2, 128, device="cuda", dtype=torch.bfloat16, generator=generator)
    q, k, v = (
        torch.randn(packed.shape, device="cuda", dtype=packed.dtype, generator=generator).requires_grad_()
        for _ in range(3)
    )
    offsets = torch.tensor([0, 0, 17, 17, 53], device="cuda", dtype=torch.int32)
    attention = utils._select_flash_attention_varlen(q, static_eligible=True, prefer_fa3=True)
    assert attention._sequence_packed_provider == "fa3"

    rng = torch.cuda.get_rng_state()
    actual = attention(q, k, v, offsets, offsets, 36, 36, dropout_p=0.0, softmax_scale=None, causal=False)
    actual_grads = torch.autograd.grad(actual, (q, k, v), packed)
    assert torch.equal(torch.cuda.get_rng_state(), rng)

    reference_inputs = tuple(tensor.detach().double().requires_grad_() for tensor in (q, k, v))
    expected = torch.cat(
        [
            torch.nn.functional.scaled_dot_product_attention(
                *(tensor[start:end].transpose(0, 1) for tensor in reference_inputs)
            ).transpose(0, 1)
            for start, end in ((0, 17), (17, 53))
        ]
    )
    expected_grads = torch.autograd.grad(expected, reference_inputs, packed.double())
    for value, reference in zip((actual, *actual_grads), (expected, *expected_grads), strict=True):
        error = torch.linalg.vector_norm(value.double() - reference) / torch.linalg.vector_norm(reference)
        assert error.item() < 0.015


@pytest.mark.gpu
def test_sequence_packed_encoder_uses_fa3_with_checkpoint_replay_on_hopper(monkeypatch):
    utils = transformer_encoder_utils_module
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires an SM90 Hopper GPU")
    if utils._FLASH_ATTN_3_PACKAGE is None:
        pytest.skip("requires FlashAttention 3 with variable-length backward")

    encoder = (
        TransformerEncoder(
            feat_in=128,
            d_model=128,
            n_heads=1,
            n_layers=1,
            subsampling_factor=1,
            drop_rate=0.0,
            self_attention_model="no_pos",
            packed_flash_attention_3=True,
        )
        .cuda()
        .bfloat16()
        .train()
    )
    flash_calls = _record_flash_attention(monkeypatch)
    encoder.layers[0] = checkpoint_wrapper(encoder.layers[0])
    generator = torch.Generator(device="cuda").manual_seed(342)
    x = torch.randn(3, 36, 128, device="cuda", dtype=torch.bfloat16, generator=generator).requires_grad_()
    lengths = torch.tensor([17, 0, 36], device="cuda")
    packed = encoder.forward_sequence_packed(x, lengths, bypass_pre_encode=True)
    assert packed.data.shape == (53, 128)
    assert flash_calls and all(call["provider"] == "fa3" for call in flash_calls)
    packed.data.float().square().mean().backward()
    assert torch.isfinite(x.grad).all()
    assert torch.count_nonzero(x.grad[1]) == 0


def test_flash_attention_varlen_aten_provider_is_reported(monkeypatch):
    if getattr(torch.ops.aten, "_flash_attention_forward", None) is None:
        pytest.skip("PyTorch build does not expose the ATen FlashAttention operator")
    monkeypatch.setattr(transformer_encoder_utils_module, "_EXTERNAL_FLASH_ATTN_INSTALLED", False)
    transformer_encoder_utils_module._get_flash_attention_varlen.cache_clear()
    try:
        provider = transformer_encoder_utils_module._get_flash_attention_varlen()
        assert provider is not None
        assert provider._sequence_packed_provider == "aten"
    finally:
        transformer_encoder_utils_module._get_flash_attention_varlen.cache_clear()


@pytest.mark.parametrize("broken", [None, SimpleNamespace()], ids=["import_fails", "no_varlen_function"])
def test_flash_attention_varlen_falls_back_when_the_installed_package_does_not_import(monkeypatch, broken):
    if getattr(torch.ops.aten, "_flash_attention_forward", None) is None:
        pytest.skip("PyTorch build does not expose the ATen FlashAttention operator")
    monkeypatch.setitem(sys.modules, "flash_attn", broken)
    monkeypatch.setattr(transformer_encoder_utils_module, "_EXTERNAL_FLASH_ATTN_INSTALLED", True)
    transformer_encoder_utils_module._get_flash_attention_varlen.cache_clear()
    try:
        assert transformer_encoder_utils_module._get_flash_attention_varlen()._sequence_packed_provider == "aten"
    finally:
        transformer_encoder_utils_module._get_flash_attention_varlen.cache_clear()


@pytest.mark.parametrize("entry, installed", [(None, False), (SimpleNamespace(), True)], ids=["blocked", "stub"])
def test_flash_attention_install_is_detected_when_the_module_loads(monkeypatch, entry, installed):
    """An entry of sys.modules decides, also one that find_spec refuses (a stub without a spec)."""
    monkeypatch.setitem(sys.modules, "flash_attn", entry)
    spec = importlib.util.spec_from_file_location(
        "transformer_encoder_utils_fresh", transformer_encoder_utils_module.__file__
    )
    fresh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fresh)
    assert fresh._EXTERNAL_FLASH_ATTN_INSTALLED is installed


def test_flash_attention_varlen_external_provider_is_preferred(monkeypatch):
    external = object()
    monkeypatch.setitem(sys.modules, "flash_attn", SimpleNamespace(flash_attn_varlen_func=external))
    monkeypatch.setattr(transformer_encoder_utils_module, "_EXTERNAL_FLASH_ATTN_INSTALLED", True)
    transformer_encoder_utils_module._get_flash_attention_varlen.cache_clear()
    try:
        assert transformer_encoder_utils_module._get_flash_attention_varlen() is external
    finally:
        transformer_encoder_utils_module._get_flash_attention_varlen.cache_clear()


@requires_cuda_varlen_flash_attention
@pytest.mark.gpu
def test_sequence_packed_attention_compiles_without_a_graph_break_without_the_external_package(monkeypatch):
    """Dynamo inlines the cached provider lookup into the compiled caller instead of reading its cache."""
    if getattr(torch.ops.aten, "_flash_attention_forward", None) is None:
        pytest.skip("PyTorch build does not expose the ATen FlashAttention operator")
    # The external package is unimportable from here on, so the lookup must not import it.
    monkeypatch.setitem(sys.modules, "flash_attn", None)
    monkeypatch.setattr(transformer_encoder_utils_module, "_EXTERNAL_FLASH_ATTN_INSTALLED", False)
    transformer_encoder_utils_module._get_flash_attention_varlen_for_device.cache_clear()
    transformer_encoder_utils_module._get_flash_attention_varlen.cache_clear()
    cfg = TransformerEncoderConfig(d_model=32, n_heads=2, self_attention_model="no_pos", qkv_bias=False)
    attention = MultiHeadAttention(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    x = torch.randn(5, 32, device="cuda", dtype=torch.bfloat16)
    lengths = torch.tensor([3, 2], device="cuda")
    cu_seqlens = torch.tensor([0, 3, 5], dtype=torch.int32, device="cuda")
    context = packed_attention_module.PackedAttentionContext(
        PackedEncoderActivations(x, lengths, cu_seqlens, max_seqlen=3), causal=True
    )
    probe = torch.empty((5, 2, 16), device="cuda", dtype=torch.bfloat16)
    torch._dynamo.reset()
    try:
        with torch.no_grad():
            assert packed_attention_module._flash_attention_varlen(probe)._sequence_packed_provider == "aten"
            expected = attention.forward_sequence_packed(x, context)
            explanation = torch._dynamo.explain(attention.forward_sequence_packed)(x, context)
            assert explanation.graph_break_count == 0, [reason.reason for reason in explanation.break_reasons]
            assert any(
                node.target is torch.ops.aten._flash_attention_forward
                for graph in explanation.graphs
                for node in graph.graph.nodes
            )
            torch._dynamo.reset()
            output = torch.compile(attention.forward_sequence_packed, fullgraph=True)(x, context)
        torch.testing.assert_close(output, expected)
    finally:
        transformer_encoder_utils_module._get_flash_attention_varlen_for_device.cache_clear()
        transformer_encoder_utils_module._get_flash_attention_varlen.cache_clear()
        torch._dynamo.reset()


def test_flex_attention_is_compiled_once_on_first_cuda_use(monkeypatch):
    compile_calls = []

    def compile_(fn, **kwargs):
        compile_calls.append((fn, kwargs))
        return object()

    monkeypatch.setattr(torch, "compile", compile_)
    transformer_encoder_utils_module._compiled_flex_attention.cache_clear()
    try:
        cpu_attention = transformer_encoder_utils_module._get_flex_attention(torch.zeros(1))
        assert cpu_attention is transformer_encoder_utils_module.flex_attention
        assert compile_calls == []
        cuda_input = SimpleNamespace(is_cuda=True)
        cuda_attention = transformer_encoder_utils_module._get_flex_attention(cuda_input)
        assert transformer_encoder_utils_module._get_flex_attention(cuda_input) is cuda_attention
        assert compile_calls == [(transformer_encoder_utils_module.flex_attention, {"dynamic": True})]
    finally:
        transformer_encoder_utils_module._compiled_flex_attention.cache_clear()


def test_flex_attention_module_import_does_not_compile(monkeypatch):
    def compile_(fn, **kwargs):
        raise AssertionError(f"torch.compile({fn.__name__}) ran at import")

    monkeypatch.setattr(torch, "compile", compile_)
    importlib.reload(transformer_encoder_utils_module)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA FlexAttention")
@pytest.mark.gpu
def test_outer_compile_of_encoder_is_one_graph():
    torch.manual_seed(0)
    encoder = _make_encoder(position="rope").cuda()
    audio = torch.randn(3, 8, 41, device="cuda")
    lengths = torch.tensor([41, 30, 17], device="cuda")
    torch._dynamo.reset()
    with torch.no_grad():
        expected, _ = encoder(audio_signal=audio, length=lengths)
        compiled, _ = torch.compile(encoder, fullgraph=True, backend="eager")(audio_signal=audio, length=lengths)
    torch.testing.assert_close(compiled, expected)


def test_sequence_packed_adds_no_state_dict_keys_and_loads_strictly():
    encoder = _make_encoder(position="rope")
    before = set(encoder.state_dict())
    with torch.no_grad():
        encoder.forward_sequence_packed(torch.randn(2, 5, encoder.d_model), torch.tensor([5, 2]), True)
    after = set(encoder.state_dict())
    clone = _make_encoder(position="rope")

    result = clone.load_state_dict(encoder.state_dict(), strict=True)

    assert before == after
    assert result.missing_keys == []
    assert result.unexpected_keys == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlexAttention backward requires CUDA")
@pytest.mark.gpu
def test_sequence_packed_supports_activation_checkpoint_wrapped_layers():
    encoder = _make_encoder(position="rope").to(device="cuda", dtype=torch.bfloat16).train()
    state_keys = set(encoder.state_dict())
    for idx, layer in enumerate(encoder.layers):
        encoder.layers[idx] = checkpoint_wrapper(layer)
    inputs = torch.randn(2, 8, 10, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    packed = encoder.forward_sequence_packed(inputs, torch.tensor([10, 4], device="cuda"))
    packed.data.square().mean().backward()

    assert inputs.grad is not None
    assert encoder.layers[0]._checkpoint_wrapped_module.attn.w_qkv.weight.grad is not None
    assert set(encoder.state_dict()) == state_keys


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlexAttention backward requires CUDA")
@pytest.mark.parametrize("position", ["rope", "rel_pos"])
@pytest.mark.gpu
def test_sequence_packed_checkpoint_wrapped_causal_layers_match_unwrapped_fp32(position):
    torch.manual_seed(0)
    encoder = _make_encoder(position=position, attention="causal").cuda().train()
    padded_encoder = copy.deepcopy(encoder)
    wrapped = copy.deepcopy(encoder)
    for idx, layer in enumerate(wrapped.layers):
        wrapped.layers[idx] = checkpoint_wrapper(layer)
    inputs = torch.randn(3, 8, 12, device="cuda")
    lengths = torch.tensor([12, 3, 7], device="cuda")

    padded, output_lengths = padded_encoder(inputs, lengths)
    valid = torch.arange(padded.shape[-1], device="cuda")[None, :] < output_lengths[:, None]
    padded = padded.transpose(1, 2)[valid]
    # a fixed projection: the final LayerNorm makes a loss like the mean square nearly constant
    projection = torch.randn_like(padded)
    (padded * projection).sum().backward()
    outputs, gradients = [], []
    for model in (encoder, wrapped):
        packed = model.forward_sequence_packed(inputs, lengths)
        (packed.data * projection).sum().backward()
        outputs.append(packed.data)
        gradients.append([parameter.grad for parameter in model.parameters()])

    torch.testing.assert_close(outputs[0], padded, rtol=1e-5, atol=1e-5)
    for grad, padded_parameter in zip(gradients[0], padded_encoder.parameters()):
        torch.testing.assert_close(grad, padded_parameter.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(outputs[1], outputs[0])
    for wrapped_grad, grad in zip(gradients[1], gradients[0]):
        torch.testing.assert_close(wrapped_grad, grad)


@pytest.mark.parametrize("ff_activation", ["gelu", "swiglu"])
@pytest.mark.parametrize("bounded", [False, True])
def test_retained_output_dropout_mask_matches_checkpointed_block_cpu(ff_activation, bounded):
    _check_retained_output_dropout_mask("cpu", torch.float32, ff_activation, bounded)


@requires_cuda_varlen_flash_attention
@pytest.mark.gpu
@pytest.mark.parametrize("ff_activation", ["gelu", "swiglu"])
@pytest.mark.parametrize("bounded", [False, True])
def test_retained_output_dropout_mask_matches_checkpointed_block_cuda(ff_activation, bounded):
    pytest.importorskip("triton")
    _check_retained_output_dropout_mask("cuda", torch.bfloat16, ff_activation, bounded)


def _check_retained_output_dropout_mask(device, dtype, ff_activation, bounded):
    config = dict(
        feat_in=8,
        d_model=32,
        n_heads=2,
        n_layers=2,
        subsampling_factor=1,
        drop_rate=0.2,
        self_attention_model="no_pos",
        sync_max_audio_length=False,
        ff_activation=ff_activation,
    )
    reference = TransformerEncoder(**config).to(device=device, dtype=dtype).train()
    candidate = TransformerEncoder(**config, retain_packed_output_dropout_mask=True).to(device=device, dtype=dtype)
    candidate.load_state_dict(reference.state_dict(), strict=True)
    candidate.train()
    for encoder in (reference, candidate):
        encoder.layers = torch.nn.ModuleList([checkpoint_wrapper(layer) for layer in encoder.layers])

    valid_rows = 17
    packed_rows = 20 if bounded else valid_rows
    shape = (packed_rows, 32) if bounded else (2, 12, 32)
    signal = torch.randn(shape, device=device, dtype=dtype)
    lengths = torch.tensor([12, 5, 0] if bounded else [12, 5], device=device)
    cotangent = torch.randn(valid_rows, 32, device=device, dtype=dtype)
    steps = []
    for encoder in (reference, candidate):
        source = signal.detach().clone().requires_grad_()
        encoder_input = source
        if bounded:
            offsets = torch.tensor([0, 12, 17, 17], device=device, dtype=torch.int32)
            encoder_input = PackedEncoderActivations(source, lengths, offsets, max_seqlen=12, bounded=True)
        torch.manual_seed(7)
        output = encoder.forward_sequence_packed(encoder_input, lengths, bypass_pre_encode=True)
        assert output.bounded is bounded and output.data.shape == (packed_rows, 32)
        valid_output = output.data[:valid_rows]
        if ff_activation == "gelu":
            with _CountOutputProjections(packed_rows) as replay:
                valid_output.backward(cotangent)
            expected_projections = 0 if device == "cuda" and encoder is candidate else reference.n_layers
            assert replay.count == expected_projections
        else:
            valid_output.backward(cotangent)
        if bounded:
            assert torch.count_nonzero(source.grad[valid_rows:]) == 0
        steps.append((valid_output, source.grad, torch.rand(4, device=device)))

    for actual, expected in zip(steps[1], steps[0], strict=True):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    for (actual_name, actual), (expected_name, expected) in zip(
        candidate.named_parameters(), reference.named_parameters(), strict=True
    ):
        assert actual_name == expected_name
        torch.testing.assert_close(actual.grad, expected.grad, atol=0, rtol=0)
    assert candidate.state_dict().keys() == reference.state_dict().keys()


class _CountOutputProjections(TorchDispatchMode):
    def __init__(self, packed_rows):
        super().__init__()
        self.packed_rows = packed_rows
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if (
            func is torch.ops.aten.addmm.default
            and args[1].shape == (self.packed_rows, 128)
            and args[2].shape == (128, 32)
        ):
            self.count += 1
        return func(*args, **(kwargs or {}))


@requires_cuda_varlen_flash_attention
@pytest.mark.gpu
def test_sequence_packed_thd_cuda_matches_padded_outputs_and_gradients(monkeypatch):
    flash_calls = _record_flash_attention(monkeypatch)
    torch.manual_seed(0)
    padded_encoder = _make_encoder(position="rope", qk_norm=True).to(device="cuda", dtype=torch.bfloat16).train()
    packed_encoder = copy.deepcopy(padded_encoder)
    padded_input = torch.randn(3, 12, padded_encoder.d_model, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    packed_input = padded_input.detach().clone().requires_grad_()
    lengths = torch.tensor([12, 7, 3], device="cuda")

    padded, output_lengths = padded_encoder(padded_input, lengths, bypass_pre_encode=True)
    packed = packed_encoder.forward_sequence_packed(packed_input, lengths, bypass_pre_encode=True)
    restored = unpack_encoder_output(packed, total_length=padded.shape[-1])
    valid = torch.arange(padded.shape[-1], device="cuda")[None, :] < output_lengths[:, None]
    padded_valid = padded.transpose(1, 2)[valid]
    packed_valid = restored[valid]
    padded_valid.float().square().mean().backward()
    packed_valid.float().square().mean().backward()

    torch.testing.assert_close(packed_valid, padded_valid, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(packed_input.grad, padded_input.grad, rtol=3e-2, atol=3e-2)
    for name in (
        "layers.0.attn.w_qkv.weight",
        "layers.0.attn.out_proj.weight",
        "layers.0.attn.q_norm.weight",
        "layers.0.ffn.net.0.weight",
    ):
        torch.testing.assert_close(
            dict(packed_encoder.named_parameters())[name].grad,
            dict(padded_encoder.named_parameters())[name].grad,
            rtol=3e-2,
            atol=3e-2,
        )
    assert flash_calls
    assert packed.data.shape == (int(lengths.sum()), packed_encoder.d_model)


@requires_cuda_varlen_flash_attention
@pytest.mark.parametrize(
    ("dtype", "position", "attention", "qk_norm", "rotary_fraction"),
    [
        (torch.float16, "rope", "full", False, 0.5),
        (torch.bfloat16, "rope", "causal", False, 1.0),
        (torch.bfloat16, "abs_pos", "causal", True, 1.0),
        (torch.float16, "no_pos", "full", True, 1.0),
    ],
)
@pytest.mark.gpu
def test_sequence_packed_cuda_fast_path_matrix(dtype, position, attention, qk_norm, rotary_fraction, monkeypatch):
    flash_calls = _record_flash_attention(monkeypatch)
    torch.manual_seed(0)
    encoder = _make_encoder(
        position=position,
        attention=attention,
        qk_norm=qk_norm,
        rotary_fraction=rotary_fraction,
    ).to(device="cuda", dtype=dtype)
    inputs = torch.randn(3, 12, 32, device="cuda", dtype=dtype)
    lengths = torch.tensor([12, 0, 5], device="cuda")

    with torch.no_grad():
        padded, output_lengths = encoder(inputs, lengths, bypass_pre_encode=True)
        packed = encoder.forward_sequence_packed(inputs, lengths, bypass_pre_encode=True)

    restored = unpack_encoder_output(packed, total_length=padded.shape[-1])
    valid = torch.arange(padded.shape[-1], device="cuda")[None, :] < output_lengths[:, None]
    torch.testing.assert_close(restored[valid], padded.transpose(1, 2)[valid], rtol=3e-2, atol=3e-2)
    # causal attention runs by FlashAttention's causal flag
    assert flash_calls and all(call["causal"] == (attention == "causal") for call in flash_calls)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA FlexAttention")
@pytest.mark.parametrize("config", ["causal_tail", "sliding_window", "chunked_limited"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.gpu
def test_sequence_packed_cuda_restricted_attention_half_precision(config, dtype):
    torch.manual_seed(0)
    encoder = _make_restricted_encoder(config, position="rope").to(device="cuda", dtype=dtype)
    inputs = torch.randn(3, 12, 32, device="cuda", dtype=dtype)
    lengths = torch.tensor([12, 0, 9], device="cuda")

    with torch.no_grad():
        padded, output_lengths = encoder(inputs, lengths, bypass_pre_encode=True)
        packed = encoder.forward_sequence_packed(inputs, lengths, bypass_pre_encode=True)

    restored = unpack_encoder_output(packed, total_length=padded.shape[-1])
    valid = torch.arange(padded.shape[-1], device="cuda")[None, :] < output_lengths[:, None]
    torch.testing.assert_close(restored[valid], padded.transpose(1, 2)[valid], rtol=3e-2, atol=3e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA FlexAttention")
@pytest.mark.parametrize("config", ["causal_tail", "chunked_limited"])
@pytest.mark.parametrize("position", ["rope", "rel_pos"])
@pytest.mark.gpu
def test_sequence_packed_cuda_restricted_attention_bf16_autocast_training(config, position):
    """The training precision: fp32 weights under bf16 autocast, outputs and gradients against the padded forward."""
    torch.manual_seed(0)
    padded_encoder = _make_restricted_encoder(config, position=position).cuda().train()
    packed_encoder = copy.deepcopy(padded_encoder)
    padded_input = torch.randn(2, 10, 32, device="cuda", requires_grad=True)
    packed_input = padded_input.detach().clone().requires_grad_()
    lengths = torch.tensor([10, 7], device="cuda")
    valid = torch.arange(10, device="cuda")[None, :] < lengths[:, None]
    projection = torch.randn(int(lengths.sum()), 32, device="cuda")

    with torch.autocast("cuda", dtype=torch.bfloat16):
        padded, _ = padded_encoder(padded_input, lengths, bypass_pre_encode=True)
        packed = packed_encoder.forward_sequence_packed(packed_input, lengths, bypass_pre_encode=True)
    (padded.transpose(1, 2)[valid].float() * projection).sum().backward()
    (packed.data.float() * projection).sum().backward()

    torch.testing.assert_close(packed.data.float(), padded.transpose(1, 2)[valid].float(), rtol=5e-2, atol=5e-2)
    torch.testing.assert_close(packed_input.grad[valid], padded_input.grad[valid], rtol=5e-2, atol=5e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA FlexAttention")
@pytest.mark.parametrize("config", ["causal_tail", "sliding_window", "chunked_limited"])
@pytest.mark.parametrize("position", ["rope", "rel_pos"])
@pytest.mark.gpu
def test_sequence_packed_cuda_restricted_attention_gradients_match_padded(config, position):
    torch.manual_seed(0)
    padded_encoder = _make_restricted_encoder(config, position=position).cuda().train()
    packed_encoder = copy.deepcopy(padded_encoder)
    padded_input = torch.randn(2, 10, 32, device="cuda", requires_grad=True)
    packed_input = padded_input.detach().clone().requires_grad_()
    lengths = torch.tensor([10, 7], device="cuda")

    padded, _ = padded_encoder(padded_input, lengths, bypass_pre_encode=True)
    packed = packed_encoder.forward_sequence_packed(packed_input, lengths, bypass_pre_encode=True)
    valid = torch.arange(10, device="cuda")[None, :] < lengths[:, None]
    projection = torch.randn_like(packed.data)
    (padded.transpose(1, 2)[valid] * projection).sum().backward()
    (packed.data * projection).sum().backward()

    torch.testing.assert_close(packed.data, padded.transpose(1, 2)[valid], rtol=2e-4, atol=2e-5)
    torch.testing.assert_close(packed_input.grad[valid], padded_input.grad[valid], rtol=2e-4, atol=2e-5)
    for name, parameter in packed_encoder.named_parameters():
        torch.testing.assert_close(
            parameter.grad, dict(padded_encoder.named_parameters())[name].grad, rtol=2e-4, atol=2e-5
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA FlexAttention")
@pytest.mark.gpu
def test_sequence_packed_cuda_fp32_relative_position_fallback_gradients():
    torch.manual_seed(0)
    padded_encoder = _make_encoder(position="rel_pos").cuda().train()
    packed_encoder = copy.deepcopy(padded_encoder)
    padded_input = torch.randn(2, 8, 32, device="cuda", requires_grad=True)
    packed_input = padded_input.detach().clone().requires_grad_()
    lengths = torch.tensor([8, 3], device="cuda")

    padded, _ = padded_encoder(padded_input, lengths, bypass_pre_encode=True)
    packed = packed_encoder.forward_sequence_packed(packed_input, lengths, bypass_pre_encode=True)
    valid = torch.arange(8, device="cuda")[None, :] < lengths[:, None]
    padded.transpose(1, 2)[valid].square().mean().backward()
    packed.data.square().mean().backward()

    torch.testing.assert_close(packed_input.grad[valid], padded_input.grad[valid], rtol=2e-4, atol=2e-5)
    for suffix in ("linear_pos.weight", "pos_bias_u", "pos_bias_v"):
        packed_grad = dict(packed_encoder.named_parameters())[f"layers.0.attn.{suffix}"].grad
        padded_grad = dict(padded_encoder.named_parameters())[f"layers.0.attn.{suffix}"].grad
        torch.testing.assert_close(packed_grad, padded_grad, rtol=2e-4, atol=2e-5)


@requires_cuda_varlen_flash_attention
@pytest.mark.gpu
def test_sequence_packed_reduces_forward_backward_peak_memory_for_uneven_batch(monkeypatch):
    flash_calls = _record_flash_attention(monkeypatch)
    torch.manual_seed(0)
    encoder = TransformerEncoder(
        feat_in=64,
        d_model=128,
        n_heads=4,
        n_layers=2,
        subsampling_factor=1,
        drop_rate=0.0,
        dropout_pre_encoder=0.0,
        dropout_emb=0.0,
        self_attention_model="rope",
        sync_max_audio_length=False,
    ).to(device="cuda", dtype=torch.bfloat16)
    encoder.train()
    source = torch.randn(4, 64, 256, device="cuda", dtype=torch.bfloat16)
    lengths = torch.tensor([256, 64, 32, 16], device="cuda")

    def run(sequence_packed: bool, measure: bool = False) -> int:
        gc.collect()
        torch.cuda.empty_cache()
        encoder.zero_grad(set_to_none=True)
        inputs = source.detach().clone().requires_grad_()
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        if measure:
            torch.cuda.reset_peak_memory_stats()
        if sequence_packed:
            output = encoder.forward_sequence_packed(inputs, lengths).data
        else:
            output = encoder(inputs, lengths)[0]
        output.float().sum().backward()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - baseline if measure else 0
        del output, inputs
        return peak

    # Warm both kernel families so compilation and allocator setup are excluded.
    run(sequence_packed=False)
    run(sequence_packed=True)
    padded_peak = run(sequence_packed=False, measure=True)
    packed_peak = run(sequence_packed=True, measure=True)

    assert flash_calls
    assert packed_peak < padded_peak * 0.7, (
        f"Expected native THD to materially reduce peak activation memory; "
        f"padded={padded_peak:,} bytes, packed={packed_peak:,} bytes."
    )


def test_packed_slot_layout_slots_and_round_trip():
    packed = pack_encoder_output(torch.arange(2 * 5 * 1, dtype=torch.float32).reshape(2, 5, 1), torch.tensor([5, 2]))
    layout = packed_slot_layout(packed, alignment=3, gap=3)
    # ceil((5 + 3) / 3) * 3 = 9 and ceil((2 + 3) / 3) * 3 = 6
    assert layout.slot_lengths.tolist() == [9, 6] and layout.slot_offsets.tolist() == [0, 9]
    assert layout.total_slots == 15
    assert layout.token_slots.tolist() == [0, 1, 2, 3, 4, 9, 10]
    slots = layout.scatter(packed.data)
    assert slots.shape == (15, 1) and slots[5:9].abs().sum() == 0 and slots[11:].abs().sum() == 0
    torch.testing.assert_close(layout.gather(slots), packed.data)
    assert packed_sequence_ids(packed).tolist() == [0, 0, 0, 0, 0, 1, 1]
    with pytest.raises(ValueError, match="alignment"):
        packed_slot_layout(packed, alignment=0)


def test_packed_encoder_output_detach_and_cpu_keep_metadata():
    data = torch.randn(3, 2, requires_grad=True)
    packed = pack_encoder_output(data.unsqueeze(0), torch.tensor([3]))
    detached = packed.detach().cpu()
    assert not detached.data.requires_grad and detached.lengths.tolist() == [3] and detached.max_seqlen == 3


@pytest.mark.run_only_on('GPU')
def test_sequence_packed_rope_follows_a_move_of_parameters_and_buffers_alone():
    """The packed path reads the rotary tables without the module's forward; a wrapper that moved the
    parameters and buffers alone (what FSDP does) must still find them on the device."""
    torch.manual_seed(0)
    encoder = _make_encoder(position="rope")
    reference = copy.deepcopy(encoder).cuda()
    for parameter in encoder.parameters():
        parameter.data = parameter.data.cuda()
    for name, buffer in encoder.named_buffers():
        module_name, _, buffer_name = name.rpartition('.')
        setattr(encoder.get_submodule(module_name), buffer_name, buffer.cuda())
    rope = encoder.layers[0].attn.rope
    assert rope.cos.device.type == 'cpu'
    audio, lengths = torch.randn(2, 8, 12, device='cuda'), torch.tensor([12, 7], device='cuda')
    with torch.no_grad():
        packed = encoder.forward_sequence_packed(audio, lengths)
        expected = reference.forward_sequence_packed(audio, lengths)
    assert rope.cos.device.type == 'cuda' and rope.cos.dtype == torch.float32
    assert rope.cos.shape == reference.layers[0].attn.rope.cos.shape
    assert not any(name.endswith(('.cos', '.sin')) for name, _ in encoder.named_buffers())
    torch.testing.assert_close(packed.data, expected.data)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlexAttention backward requires CUDA")
@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["chunked_limited", "causal_tail"])
def test_sequence_packed_direct_aot_function_with_flex_attention(mode):
    """Limited-context packed attention traces and compiles under direct aot_function without Dynamo."""
    from functorch.compile import aot_function
    from torch._functorch.partitioners import min_cut_rematerialization_partition
    from torch._guards import detect_fake_mode
    from torch._inductor import config as inductor_config
    from torch._inductor.compile_fx import compile_fx_inner
    from torch._inductor.decomposition import select_decomp_table
    from torch._inductor.fx_passes.joint_graph import joint_graph_passes
    from torch._inductor.virtualized import V

    torch.manual_seed(0)
    if mode == "chunked_limited":
        encoder = StreamingTransformerEncoder(
            feat_in=32,
            d_model=32,
            drop_rate=0.0,
            n_heads=2,
            n_layers=2,
            self_attention_model="rel_pos",
            att_context_style="chunked_limited",
            att_context_size=[8, 3],
            sync_max_audio_length=False,
        ).cuda()
    else:
        encoder = TransformerEncoder(
            feat_in=32,
            d_model=32,
            drop_rate=0.0,
            n_heads=2,
            n_layers=2,
            self_attention_model="rel_pos",
            causal_tail_len=4,
            causal_tail_block_size=2,
            sync_max_audio_length=False,
        ).cuda()
    lengths = torch.tensor([16, 10], device="cuda", dtype=torch.int64)
    cu_seqlens = torch.tensor([0, 16, 26], device="cuda", dtype=torch.int32)
    x = torch.randn(26, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        eager_packed = PackedEncoderActivations.from_validated(x, lengths, cu_seqlens, max_seqlen=16, bounded=True)
        eager_out = encoder.forward_sequence_packed(eager_packed, None, bypass_pre_encode=True).data
    # fixed random projection: the final LayerNorm makes a norm-like loss nearly constant
    projection = torch.randn_like(eager_out, dtype=torch.float32)
    eager_loss = (eager_out.float() * projection).sum()
    (eager_gx,) = torch.autograd.grad(eager_loss, (x,))

    saved_p = [(m, k, v) for m in encoder.modules() for k, v in list(m._parameters.items()) if v is not None]
    saved_b = [(m, k, v) for m in encoder.modules() for k, v in list(m._buffers.items()) if v is not None]
    extra = [
        (m, k, v)
        for m in encoder.modules()
        for k, v in list(m.__dict__.items())
        if isinstance(v, torch.Tensor) and k not in m._parameters and k not in m._buffers
    ]
    n_p, n_b = len(saved_p), len(saved_b)

    def fwd(*args):
        x_in, cu_in, lens_in = args[:3]
        p_in = args[3 : 3 + n_p]
        b_in = args[3 + n_p : 3 + n_p + n_b]
        e_in = args[3 + n_p + n_b :]
        try:
            for (m, k, _), t in zip(saved_p, p_in):
                m._parameters[k] = t
            for (m, k, _), t in zip(saved_b, b_in):
                m._buffers[k] = t
            for (m, k, _), t in zip(extra, e_in):
                m.__dict__[k] = t
            packed = PackedEncoderActivations.from_validated(x_in, lens_in, cu_in, max_seqlen=16, bounded=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                return encoder.forward_sequence_packed(packed, None, bypass_pre_encode=True).data
        finally:
            for m, k, v in saved_p:
                m._parameters[k] = v
            for m, k, v in saved_b:
                m._buffers[k] = v
            for m, k, v in extra:
                m.__dict__[k] = v

    def partition_fn(gm, joint_inputs, **kwargs):
        with V.set_fake_mode(detect_fake_mode(joint_inputs)):
            joint_graph_passes(gm)
        return min_cut_rematerialization_partition(gm, joint_inputs, **kwargs)

    all_in = (x, cu_seqlens, lengths) + tuple(v for _, _, v in saved_p + saved_b + extra)
    with inductor_config.patch(comprehensive_padding=False, shape_padding=False):
        compiled = aot_function(
            fwd,
            fw_compiler=compile_fx_inner,
            bw_compiler=compile_fx_inner,
            partition_fn=partition_fn,
            decompositions=select_decomp_table(),
            num_params_buffers=len(saved_p) + len(saved_b) + len(extra),
        )
        aot_out = compiled(*all_in)
        (aot_gx,) = torch.autograd.grad((aot_out.float() * projection).sum(), (x,))
    torch.testing.assert_close(aot_out, eager_out, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(aot_gx, eager_gx, rtol=2e-2, atol=2e-2)


@pytest.mark.unit
def test_get_flex_attention_and_streaming_context_under_fake_tensor_mode():
    """_get_flex_attention and StreamingTransformerEncoder._packed_attention_context work with FakeTensors."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.nn.attention.flex_attention import flex_attention

    from nemo.collections.asr.modules.transformer_encoder_utils import _get_flex_attention

    with FakeTensorMode():
        fake_cuda = torch.empty((1, 2, 16, 16), device="cuda", dtype=torch.bfloat16)
        assert _get_flex_attention(fake_cuda) is flex_attention

    for style, ctx_size, max_seqlen, expected_table in [
        ("chunked_limited", [64, 15], 300, 128),
        ("chunked_limited", [0, 0], 300, 128),
        ("chunked_limited", [64, 15], 8, 128),
        ("chunked_limited", [-1, 15], 300, 512),
        ("sliding_window", [200, 10], 300, 256),
        ("sliding_window", [-1, -1], 300, 512),
    ]:
        enc = StreamingTransformerEncoder(
            feat_in=32,
            d_model=32,
            n_heads=2,
            n_layers=1,
            self_attention_model="rel_pos",
            att_context_style=style,
            att_context_size=ctx_size,
            sync_max_audio_length=False,
        )
        with FakeTensorMode():
            data = torch.zeros(max_seqlen, 32)
            lens = torch.tensor([max_seqlen])
            cu = torch.tensor([0, max_seqlen], dtype=torch.int32)
            packed = PackedEncoderActivations.from_validated(data, lens, cu, max_seqlen=max_seqlen, bounded=True)
            ctx = enc._packed_attention_context(packed)
            assert ctx.rel_pos_table_len == expected_table
