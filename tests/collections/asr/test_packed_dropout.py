# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.version.cuda is None or torch.cuda.get_device_capability()[0] < 8,
        reason="requires NVIDIA SM80 or newer",
    ),
]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(31, 127), (8, 128), (9, 0)])
def test_compact_dropout_matches_training_dropout(dtype, shape):
    pytest.importorskip("triton")
    from nemo.collections.asr.parts.triton.packed_dropout import dropout_with_compact_mask

    source = torch.randn(shape, device="cuda", dtype=dtype, requires_grad=True)
    gradient = torch.randn(shape[::-1], device="cuda", dtype=dtype).T
    probability = 0.21
    torch.manual_seed(97)
    expected = torch.nn.functional.dropout(source, probability)
    expected_grad = torch.autograd.grad(expected, source, gradient)[0]
    expected_rng = torch.cuda.get_rng_state()

    saved = []

    def save(tensor):
        saved.append(tensor)
        return tensor

    torch.manual_seed(97)
    with torch.autograd.graph.saved_tensors_hooks(save, lambda tensor: tensor):
        actual = dropout_with_compact_mask(source, probability)
    actual_grad = torch.autograd.grad(actual, source, gradient)[0]
    assert len(saved) == 1
    assert saved[0].dtype == torch.uint8
    assert saved[0].untyped_storage().nbytes() == (source.numel() + 7) // 8
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(actual_grad, expected_grad, atol=0, rtol=0)
    assert torch.equal(torch.cuda.get_rng_state(), expected_rng)


def test_compact_dropout_compiled_preserves_masks_and_rng():
    pytest.importorskip("triton")
    from nemo.collections.asr.parts.triton.packed_dropout import dropout_with_compact_mask

    def forward(x):
        return dropout_with_compact_mask(x, 0.1), dropout_with_compact_mask(x, 0.1)

    source = torch.ones(7, 127, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    compiled = torch.compile(forward, backend="aot_eager", fullgraph=True)
    compiled(source)
    torch.manual_seed(26)
    expected = forward(source)
    expected_grad = torch.autograd.grad((expected[0] + expected[1]).sum(), source)[0]
    expected_rng = torch.cuda.get_rng_state()

    torch.manual_seed(26)
    actual = compiled(source)
    actual_grad = torch.autograd.grad((actual[0] + actual[1]).sum(), source)[0]
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, atol=0, rtol=0)
    torch.testing.assert_close(actual_grad, expected_grad, atol=0, rtol=0)
    assert not torch.equal(actual[0], actual[1])
    assert torch.equal(torch.cuda.get_rng_state(), expected_rng)


def test_compact_dropout_cuda_graph_replays_with_fresh_masks():
    pytest.importorskip("triton")
    from nemo.collections.asr.parts.triton.packed_dropout import dropout_with_compact_mask

    source = torch.ones(12, 127, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        dropout_with_compact_mask(source, 0.25).sum().backward()
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = dropout_with_compact_mask(source, 0.25)
        (gradient,) = torch.autograd.grad(output.sum(), source)
    graph.replay()
    first = output.clone()
    torch.testing.assert_close(first, gradient, atol=0, rtol=0)
    graph.replay()
    assert not torch.equal(first, output)
    torch.testing.assert_close(output, gradient, atol=0, rtol=0)
