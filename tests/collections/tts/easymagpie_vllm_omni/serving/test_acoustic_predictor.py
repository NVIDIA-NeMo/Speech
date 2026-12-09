# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Focused tests for the NemotronTTS v2 architecture adapter."""
from __future__ import annotations

from itertools import accumulate
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from easymagpie_vllm_omni import acoustic_predictor  # noqa: E402
from easymagpie_vllm_omni.acoustic_predictor import (  # noqa: E402
    CodecLatentAudioEmbedder,
    EasyMagpieAcousticCodesPredictor,
)
from easymagpie_vllm_omni.config import NUM_SPECIAL_AUDIO_TOKENS, EasyMagpieOmniArch  # noqa: E402
from vllm.config import VllmConfig, set_current_vllm_config  # noqa: E402
from vllm.model_executor.layers.activation import get_act_fn  # noqa: E402


@pytest.fixture
def cached_v2_predictor(tmp_path):
    from convert_to_vllm import select_weights
    from vllm.config import AttentionConfig, CacheConfig
    from vllm.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    config = VllmConfig(
        cache_config=CacheConfig(block_size=16),
        attention_config=AttentionConfig(backend=AttentionBackendEnum.FLASH_ATTN),
    )
    arch = _v2_arch(hidden_dim=32, embedding_dim=32, audio_embedding_dim=32)
    hf_config = SimpleNamespace(
        **vars(arch),
        hidden_size=32,
        head_dim=32,
        num_attention_heads=1,
        num_key_value_heads=1,
        num_hidden_layers=2,
        intermediate_size=48,
        mlp_bias=False,
        mlp_hidden_act="silu",
        hybrid_override_pattern="*-",
        layer_norm_epsilon=1e-5,
    )
    config.model_config = SimpleNamespace(
        hf_config=hf_config,
        dtype=torch.float16,
        is_diffusion=False,
        is_mm_prefix_lm=False,
        is_moe=False,
        rswa_window=None,
        get_head_size=lambda: hf_config.head_dim,
    )
    with set_current_vllm_config(config):
        init_distributed_environment(1, 0, (tmp_path / "distributed").as_uri(), 0, backend="gloo")
        try:
            initialize_model_parallel()
            with torch.device("cuda"), set_default_torch_dtype(torch.float16):
                predictor = EasyMagpieAcousticCodesPredictor(vllm_config=config, prefix="predictor")
            rng = torch.Generator(device="cuda").manual_seed(5)
            checkpoint = {}
            for name, param in predictor.named_parameters():
                tensor = torch.randn(param.shape, generator=rng, dtype=param.dtype, device=param.device) * 0.15
                if name.startswith("audio_embedder."):
                    checkpoint[name.removeprefix("audio_embedder.")] = tensor
                elif ".qkv_proj." in name:
                    for shard, value in zip("qkv", tensor.chunk(3), strict=True):
                        checkpoint[f"acoustic_codes_predictor.{name.replace('qkv_proj', f'{shard}_proj')}"] = value
                else:
                    checkpoint[f"acoustic_codes_predictor.{name}"] = (
                        torch.ones_like(param) if name.endswith(".norm.weight") else tensor
                    )
            converted = select_weights(checkpoint, arch.hidden_dim, torch.float16)
            weights = (
                (
                    (
                        name.removeprefix("acoustic_codes_predictor.")
                        if name.startswith("acoustic_codes_predictor.")
                        else f"audio_embedder.{name}"
                    ),
                    value,
                )
                for name, value in converted.items()
                if not name.startswith("decoder.")
            )
            with torch.no_grad():
                assert predictor.load_weights(weights) == set(dict(predictor.named_parameters()))

            for layer in config.compilation_config.static_forward_context.values():
                shape = (2, layer.num_kv_heads, config.cache_config.block_size, 2 * layer.head_size)
                layer.bind_kv_cache(torch.zeros(shape, device="cuda", dtype=layer.kv_cache_torch_dtype))
            # Use greedy codes so the comparison is independent of sampling noise.
            predictor._sample_top_k = 1
            predictor._gumbel_buf = predictor._gumbel_buf[..., :1].contiguous()
            yield predictor, config, rng, checkpoint
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()


def _full_context_v2_reference(predictor, history, prefill_len, checkpoint, eps):
    """Evaluate the fixture's single-head blocks with dense causal attention."""
    from torch.nn import functional as F

    hidden = history.float()
    causal_mask = torch.ones(len(history), len(history), device=history.device, dtype=torch.bool).tril()
    codes, logits = [], []
    arch = predictor.arch
    for book in range(arch.num_stacked_codebooks):
        prefix = f"acoustic_codes_predictor.blocks.{book}"

        def weight(name):
            return checkpoint[f"{prefix}.{name}"].float()

        def norm(rows, name):
            return F.rms_norm(rows, (arch.hidden_dim,), weight(f"{name}.weight"), eps)

        x = norm(hidden, "layers.0.norm")
        q, k, v = (F.linear(x, weight(f"layers.0.mixer.{part}_proj.weight")) for part in "qkv")
        scores = (q @ k.T) * (q.shape[-1] ** -0.5)
        attended = scores.masked_fill(~causal_mask, -torch.inf).softmax(dim=-1) @ v
        hidden = hidden + F.linear(attended, weight("layers.0.mixer.o_proj.weight"))
        up = F.linear(norm(hidden, "layers.1.norm"), weight("layers.1.mixer.up_proj.weight"))
        hidden = norm(hidden + F.linear(F.silu(up), weight("layers.1.mixer.down_proj.weight")), "norm")
        book_logits = F.linear(hidden, weight("codebook_projection.weight"), weight("codebook_projection.bias"))
        book_codes = book_logits.argmax(dim=-1)
        book_codes = torch.where(book_codes == arch.codebook_size, arch.audio_eos_id, book_codes)
        book_codes[:prefill_len] = arch.mask_token_id
        logits.append(book_logits)
        codes.append(book_codes)
        if book + 1 < arch.num_stacked_codebooks:
            hidden = hidden + predictor.audio_embedder.embed_codebooks(book_codes.unsqueeze(-1), (book,))
    return torch.stack(codes, dim=1), torch.stack(logits, dim=1)


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.version.cuda or not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8,
    reason="FlashAttention requires NVIDIA CUDA compute capability 8.0 or newer",
)
@torch.inference_mode()
def test_cached_v2_predictor_matches_independent_full_contexts(cached_v2_predictor):
    from vllm.forward_context import set_forward_context
    from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata

    predictor, config, rng, checkpoint = cached_v2_predictor
    logits = []
    for block in predictor.blocks:
        block.codebook_projection.register_forward_hook(lambda _module, _inputs, output: logits.append(output))

    def run_step(rows, predict=None):
        lengths = [len(hidden) for _, _, hidden in rows]
        positions = [torch.arange(offset, offset + len(hidden), device="cuda") for _, offset, hidden in rows]
        slots = torch.cat([page * config.cache_config.block_size + pos for (page, _, _), pos in zip(rows, positions)])
        seq_lens = [offset + length for (_, offset, _), length in zip(rows, lengths)]
        metadata = FlashAttentionMetadata(
            num_actual_tokens=sum(lengths),
            max_query_len=max(lengths),
            max_seq_len=max(seq_lens),
            query_start_loc=torch.tensor(list(accumulate(lengths, initial=0)), device="cuda", dtype=torch.int32),
            seq_lens=torch.tensor(seq_lens, device="cuda", dtype=torch.int32),
            block_table=torch.tensor([[page] for page, _, _ in rows], device="cuda", dtype=torch.int32),
            slot_mapping=slots,
        )
        names = config.compilation_config.static_forward_context
        hidden = torch.cat([hidden for _, _, hidden in rows])
        with set_forward_context({name: metadata for name in names}, config, slot_mapping=dict.fromkeys(names, slots)):
            if predict is None:
                return predictor.advance(hidden, positions=torch.cat(positions))
            logits.clear()
            codes = predictor.generate_codes(hidden, positions=torch.cat(positions), predict=predict)
            return codes, torch.stack(logits, dim=1)

    histories = [torch.randn(length + 3, 32, generator=rng, device="cuda", dtype=torch.float16) for length in (3, 2)]
    requests = [(1, 3, histories[0]), (0, 2, histories[1])]
    references = {
        page: _full_context_v2_reference(
            predictor, history, prefix, checkpoint, config.model_config.hf_config.layer_norm_epsilon
        )
        for page, prefix, history in requests
    }
    run_step([(page, 0, history[:prefix]) for page, prefix, history in requests])
    for step in range(3):
        requests.reverse()
        rows = [
            (page, prefix + step, history[prefix + step : prefix + step + 1]) for page, prefix, history in requests
        ]
        actual_codes, actual_logits = run_step(rows, torch.ones(2, device="cuda", dtype=torch.bool))
        for index, (page, prefix, _) in enumerate(requests):
            reference_codes, reference_logits = references[page]
            torch.testing.assert_close(actual_codes[index], reference_codes[prefix + step])
            torch.testing.assert_close(
                actual_logits[index].float(), reference_logits[prefix + step], rtol=5e-3, atol=5e-3
            )


def _v2_arch(**overrides) -> EasyMagpieOmniArch:
    values = dict(
        hidden_dim=4,
        embedding_dim=4,
        audio_embedding_dim=4,
        num_audio_codebooks=2,
        codebook_size=32,
        frame_stacking_factor=1,
        acoustic_predictor_type="acoustic_codes_predictor",
        use_codec_latent_audio_embedding=True,
        codec_num_levels_per_group=[2, 2, 2, 2, 2],
        phoneme_stacking_factor=0,
        phoneme_vocab_size=0,
    )
    values.update(overrides)
    arch = EasyMagpieOmniArch(**values)
    arch.validate()
    return arch


@pytest.mark.unit
def test_codec_latent_audio_embedder_matches_fsq_projection_and_special_rows():
    arch = _v2_arch()
    embedder = CodecLatentAudioEmbedder(arch)
    with torch.no_grad():
        embedder.audio_code_projection.weight.copy_(
            torch.arange(arch.embedding_dim * 10, dtype=torch.float32).reshape(arch.embedding_dim, 10) / 10
        )
        embedder.audio_code_projection.bias.copy_(torch.tensor([0.1, 0.2, 0.3, 0.4]))
        embedder.audio_special_embeddings.weight.zero_()
        embedder.audio_special_embeddings.weight[1].copy_(torch.tensor([1.0, 2.0, 3.0, 4.0]))

    regular_codes = torch.tensor([[0, 31]])
    regular_latent = embedder._decode(regular_codes).flatten(start_dim=1)
    expected_regular = torch.nn.functional.linear(
        regular_latent,
        embedder.audio_code_projection.weight,
        embedder.audio_code_projection.bias,
    )
    torch.testing.assert_close(embedder.embed_audio_frame(regular_codes), expected_regular)

    special_codes = torch.tensor([[arch.audio_eos_id, 31]])
    special_latent = embedder._decode(special_codes.clamp(max=arch.codebook_size - 1))
    special_latent[:, 0].zero_()
    expected_special = (
        torch.nn.functional.linear(
            special_latent.flatten(start_dim=1),
            embedder.audio_code_projection.weight,
            embedder.audio_code_projection.bias,
        )
        + embedder.audio_special_embeddings.weight[1]
    )
    torch.testing.assert_close(embedder.embed_audio_frame(special_codes), expected_special)


@torch.no_grad()
def test_embed_codebooks_averages_reordered_projection_slices_and_special_rows():
    arch = _v2_arch()
    embedder = CodecLatentAudioEmbedder(arch)
    unit = torch.arange(1.0, arch.embedding_dim + 1)
    projection = embedder.audio_code_projection
    projection.weight.zero_()
    projection.weight[:, 0].copy_(unit)
    projection.weight[:, embedder.latent_dim].copy_(2 * unit)
    projection.bias.copy_(unit / 4)
    eos_slot = arch.audio_eos_id - arch.codebook_size
    embedder.audio_special_embeddings.weight[eos_slot].copy_(5 * unit)
    embedder.audio_special_embeddings.weight[NUM_SPECIAL_AUDIO_TOKENS + eos_slot].copy_(7 * unit)
    codes = torch.tensor([[0, arch.audio_eos_id], [arch.audio_eos_id, 0]])

    # Grouped FSQ code 0 decodes to -1 in each latent dimension.
    expected = projection.bias + torch.stack((5 * unit - 2 * unit, 7 * unit - unit)) / 2
    torch.testing.assert_close(embedder.embed_codebooks(codes, (1, 0)), expected)


@pytest.fixture
def v2_predictor(monkeypatch, vllm_config_factory):
    class RecordingBlock(torch.nn.Module):
        def __init__(self, *, codebook_index, num_output_tokens, **_):
            super().__init__()
            self.codebook_indices = (codebook_index,)
            self.num_codes = 1
            self.num_output_tokens = num_output_tokens
            self.logits_calls = 0

        def forward(self, hidden, positions):
            self.hidden = hidden
            self.positions = positions
            return hidden

        def compute_logits(self, hidden):
            self.logits_calls += 1
            winner = 3 if self.codebook_indices == (0,) else self.num_output_tokens - 1
            logits = hidden.new_full((hidden.shape[0], 1, self.num_output_tokens), -100.0)
            logits[..., winner] = 100.0
            return logits

    monkeypatch.setattr(acoustic_predictor, "AcousticCodesPredictorBlock", RecordingBlock)
    config = vllm_config_factory(**vars(_v2_arch()), num_hidden_layers=2)
    return EasyMagpieAcousticCodesPredictor(vllm_config=config)


def test_generate_codes_advances_all_rows_and_uses_mask_and_eos_tokens(v2_predictor):
    predictor = v2_predictor
    arch = predictor.arch
    hidden = torch.zeros((2, arch.hidden_dim))
    positions = torch.tensor([2, 7])

    codes = predictor.generate_codes(hidden, positions=positions, predict=torch.tensor([True, False]))

    torch.testing.assert_close(codes, torch.tensor([[3, arch.audio_eos_id], [arch.mask_token_id] * 2]))
    first, second = predictor.blocks
    torch.testing.assert_close(first.positions, positions)
    torch.testing.assert_close(second.positions, positions)
    torch.testing.assert_close(first.hidden, hidden)
    previous = torch.tensor([[3], [arch.mask_token_id]])
    torch.testing.assert_close(second.hidden, hidden + predictor.audio_embedder.embed_codebooks(previous, (0,)))


def test_advance_conditions_on_mask_without_running_code_heads(v2_predictor):
    predictor = v2_predictor
    arch = predictor.arch
    hidden = torch.zeros((3, arch.hidden_dim))
    positions = torch.tensor([2, 7, 8])

    predictor.advance(hidden, positions=positions)

    first, second = predictor.blocks
    assert first.logits_calls == second.logits_calls == 0
    torch.testing.assert_close(first.positions, positions)
    torch.testing.assert_close(second.positions, positions)
    previous = torch.full((3, 1), arch.mask_token_id)
    torch.testing.assert_close(second.hidden, hidden + predictor.audio_embedder.embed_codebooks(previous, (0,)))


def test_sampling_workspace_moves_with_module_without_entering_state_dict(v2_predictor):
    predictor = v2_predictor
    assert predictor._gumbel_buf.dtype == torch.float32
    assert "_gumbel_buf" not in predictor.state_dict()
    assert predictor.to("meta")._gumbel_buf.device.type == "meta"


@torch.no_grad()
def test_load_weights_routes_separate_attention_weights_to_packed_shards(v2_predictor):
    attention = torch.nn.Module()
    attention.mixer = torch.nn.Module()
    attention.mixer.qkv_proj = torch.nn.Linear(2, 4, bias=False)
    v2_predictor.blocks[0].layers = torch.nn.ModuleList([attention])
    packed_weight = attention.mixer.qkv_proj.weight
    rows = {"q": slice(0, 2), "k": slice(2, 3), "v": slice(3, 4)}

    def load_shard(param, tensor, shard_id):
        assert param is packed_weight
        param[rows[shard_id]].copy_(tensor)

    packed_weight.weight_loader = load_shard
    prefix = "blocks.0.layers.0.mixer"
    q, k, v = torch.tensor([[1.0, 2.0], [3.0, 4.0]]), torch.tensor([[5.0, 6.0]]), torch.tensor([[7.0, 8.0]])

    loaded = v2_predictor.load_weights(
        [(f"{prefix}.v_proj.weight", v), (f"{prefix}.q_proj.weight", q), (f"{prefix}.k_proj.weight", k)]
    )

    assert loaded == {f"{prefix}.qkv_proj.weight"}
    torch.testing.assert_close(packed_weight, torch.cat((q, k, v)))


@pytest.mark.parametrize("activation, registered", [("gelu", "gelu"), ("swish", "swish"), ("relu_squared", "relu2")])
def test_predictor_block_uses_vllm_activation_registry(activation, registered, monkeypatch):
    def make_mlp(**_):
        layer = torch.nn.Identity()
        layer.mixer = SimpleNamespace(act_fn=get_act_fn("relu2"))
        return layer

    monkeypatch.setattr(acoustic_predictor, "NemotronHAttentionDecoderLayer", lambda **_: torch.nn.Identity())
    monkeypatch.setattr(acoustic_predictor, "NemotronHMLPDecoderLayer", make_mlp)
    config = VllmConfig()
    with set_current_vllm_config(config):
        block = acoustic_predictor.AcousticCodesPredictorBlock(
            vllm_config=config,
            predictor_config=SimpleNamespace(mlp_hidden_act=activation, hidden_size=4, layer_norm_epsilon=1e-5),
            codebook_index=0,
            num_output_tokens=5,
            prefix="predictor",
            cache_layer_index=2,
        )
        assert block.layers[1].mixer.act_fn is get_act_fn(registered)
