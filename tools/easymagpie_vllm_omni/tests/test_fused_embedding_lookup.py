# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fixed-weight lookup retains ordinary, special and strided code semantics."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('triton')
from easymagpie_vllm_omni.acoustic_predictor import CodecLatentAudioEmbedder
from easymagpie_vllm_omni.fused_embedding_lookup import lookup_codebook


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('codebook', [8, 9])
@pytest.mark.parametrize('channel', [0, 2])
def test_lookup_signed_special_and_strided_codes(codebook, channel):
    table = torch.arange(3 * (codebook + 8) * 17, device='cuda', dtype=torch.float32)
    table = table.reshape(3, codebook + 8, 17).to(torch.bfloat16)
    codes = torch.tensor([-8193, -1, 0, codebook - 1, codebook, codebook + 7, codebook + 8, 2**35], device='cuda')
    codes = codes.repeat_interleave(2)[::2, None]
    indices = torch.where(codes[:, 0] < codebook, codes[:, 0] % codebook, codes[:, 0].clamp(max=codebook + 7))
    assert torch.equal(lookup_codebook(table, codes, channel, codebook), table[channel, indices])


def test_cpu_and_non_bf16_keep_original_embedding_path():
    arch = SimpleNamespace(
        num_stacked_codebooks=2, codebook_size=8, embedding_dim=16, codec_num_levels_per_group=[2, 2, 2]
    )
    embedder = CodecLatentAudioEmbedder(arch).eval()
    assert not embedder.prepare_codebook_lookup()
    for codes, channels in [(torch.tensor([[1], [9]]), (1,)), (torch.tensor([[1, 2], [8, 9]]), (0, 1))]:
        assert torch.equal(
            embedder.embed_codebooks(codes, channels), embedder._embed_codebooks_original(codes, channels)
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_failed_startup_validation_disables_lookup(monkeypatch):
    import easymagpie_vllm_omni.fused_embedding_lookup as lookup

    arch = SimpleNamespace(
        num_stacked_codebooks=2, codebook_size=8, embedding_dim=16, codec_num_levels_per_group=[2, 2, 2]
    )
    embedder = CodecLatentAudioEmbedder(arch).cuda().bfloat16().eval()
    monkeypatch.setattr(lookup, 'validate_lookup', lambda *_: False)
    assert not embedder.prepare_codebook_lookup()
    assert embedder._codebook_lookup is None
    codes = torch.tensor([[0], [9]], device='cuda')
    assert torch.equal(embedder.embed_codebooks(codes, (0,)), embedder._embed_codebooks_original(codes, (0,)))
