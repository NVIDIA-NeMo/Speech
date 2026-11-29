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

"""RNN-T joint kernels over a packed lattice.

Each utterance contributes ``T * (U + 1)`` rows to one flat list, and tiles are cut from it at a
caller-chosen row budget, so a tile carries no padding whatever lengths it spans. Rows resolve their
own coordinates through ``_locate``, storing no per-row index array.
"""

from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint

from nemo.collections.asr.parts.turbo_transducer.types import TurboJointKernelConfig
from nemo.core.utils.optional_libs import TRITON_AVAILABLE

if TRITON_AVAILABLE:
    import triton
    import triton.language as tl

    @triton.jit
    def _activate_fwd(value, activation: tl.constexpr):
        # No fallback branch: an unlisted activation matches nothing and fails to compile.
        if activation == "relu":
            return tl.maximum(value, 0.0)
        if activation == "sigmoid":
            return tl.sigmoid(value)
        if activation == "tanh":
            return (2.0 * tl.sigmoid(2.0 * value)) - 1.0

    @triton.jit
    def _activate_bwd(pre_activation, activation: tl.constexpr):
        """d act / d pre-activation, recomputed from the pre-activation."""
        if activation == "relu":
            return tl.where(pre_activation > 0.0, 1.0, 0.0)
        output = _activate_fwd(pre_activation, activation)
        if activation == "sigmoid":
            return output * (1.0 - output)
        if activation == "tanh":
            return 1.0 - (output * output)

    @triton.jit
    def _rng_row_stride(hidden_size):
        """Row spacing, in draws, that keeps each block's first element on a Philox boundary.

        Four elements share a draw, so rows round up to a multiple of four. Memory is addressed with
        ``hidden_size``, not this.
        """
        return ((hidden_size + 3) // 4) * 4

    @triton.jit
    def _apply_dropout(value, seed, base_index, dropout_p: tl.constexpr, block_hidden: tl.constexpr):
        """Apply the joint's dropout to a hidden block, rescaling survivors by ``1 / (1 - p)``.

        An element's draw is fixed by its position in the grid ``_rng_row_stride`` spaces, so no mask
        is stored and every kernel reaches the same one.
        """
        if dropout_p == 1.0:
            return tl.zeros_like(value)
        if dropout_p > 0.0:
            keys = base_index // 4 + tl.arange(0, block_hidden // 4)
            first, second, third, fourth = tl.rand4x(seed, keys)
            # Interleave back into element order, so the draw does not depend on block_hidden
            uniform = tl.reshape(tl.join(tl.join(first, third), tl.join(second, fourth)), [block_hidden])
            return tl.where(uniform > dropout_p, value / (1.0 - dropout_p), 0.0)
        return value

    @triton.jit
    def _locate(row_starts_ptr, states_ptr, row, batch, batch_pow2: tl.constexpr, range_width=None):
        """Resolve a packed row to its sample, frame, state, and that sample's state count."""
        lanes = tl.arange(0, batch_pow2)
        starts = tl.load(row_starts_ptr + lanes, mask=lanes <= batch, other=0)
        batch_idx = tl.sum(tl.where((lanes <= batch) & (starts <= row), 1, 0)) - 1
        start = tl.sum(tl.where(lanes == batch_idx, starts, 0))
        states = tl.sum(tl.where(lanes == batch_idx, tl.load(states_ptr + lanes, mask=lanes < batch, other=1), 0))
        within = row - start
        width = states if range_width is None else tl.minimum(states, range_width)
        return batch_idx, within // width, within % width, states

    @triton.autotune(configs=[triton.Config({}, num_warps=warps) for warps in (1, 2, 4)], key=["hidden_size"])
    @triton.jit
    def _packed_joint_fwd(
        encoder_ptr,
        predictor_ptr,
        row_starts_ptr,
        states_ptr,
        hidden_ptr,
        seed_ptr,
        predictor_mask_ptr,
        tile_start,
        batch,
        source_stride,
        target_stride,
        hidden_size,
        activation: tl.constexpr,
        dropout_p: tl.constexpr,
        batch_pow2: tl.constexpr,
        block_hidden: tl.constexpr,
        targets_ptr,
        labels_ptr,
        range_width=None,
        range_starts_ptr=None,
    ):
        """Add the encoder and predictor states, activate, apply dropout, and write the hidden row and target ID.

        The hidden buffer is indexed from the tile's start, the strips by the resolved coordinates.
        """
        local = tl.program_id(0).to(tl.int64)
        row = tile_start + local
        batch_idx, source_idx, target_idx, states = _locate(
            row_starts_ptr, states_ptr, row, batch, batch_pow2, range_width
        )
        if range_starts_ptr is not None:
            target_idx += tl.load(range_starts_ptr + batch_idx * source_stride + source_idx)

        target_offset = batch_idx.to(tl.int64) * (target_stride - 1) + target_idx
        token = tl.load(targets_ptr + target_offset, mask=target_idx < states - 1, other=-1)
        tl.store(labels_ptr + local, token)

        offsets = tl.arange(0, block_hidden)
        mask = offsets < hidden_size
        encoder = tl.load(
            encoder_ptr + (batch_idx * source_stride + source_idx) * hidden_size + offsets, mask=mask, other=0.0
        ).to(tl.float32)
        predictor = tl.load(
            predictor_ptr + (batch_idx * target_stride + target_idx) * hidden_size + offsets,
            mask=mask & tl.load(predictor_mask_ptr + batch_idx * target_stride + target_idx),
            other=0.0,
        ).to(tl.float32)
        hidden = _activate_fwd(encoder + predictor, activation)
        rng_base = row * _rng_row_stride(hidden_size)
        hidden = _apply_dropout(hidden, tl.load(seed_ptr), rng_base, dropout_p, block_hidden)
        tl.store(hidden_ptr + local * hidden_size + offsets, hidden, mask=mask)

    @triton.jit
    def _apply_dropout_rows(
        value, seed, base_index, dropout_p: tl.constexpr, block_rows: tl.constexpr, block_hidden: tl.constexpr
    ):
        """Apply the joint's dropout to a block of rows.

        Each row draws from its own grid position, so the mask does not depend on the block shape.
        """
        if dropout_p == 1.0:
            return tl.zeros_like(value)
        if dropout_p > 0.0:
            keys = base_index[:, None] // 4 + tl.arange(0, block_hidden // 4)[None, :]
            first, second, third, fourth = tl.rand4x(seed, keys)
            uniform = tl.reshape(tl.join(tl.join(first, third), tl.join(second, fourth)), [block_rows, block_hidden])
            return tl.where(uniform > dropout_p, value / (1.0 - dropout_p), 0.0)
        return value

    @triton.autotune(
        configs=[
            triton.Config(
                {"block_frames": frames, "block_states": states, "block_hidden": hidden, "span": span},
                num_warps=warps,
            )
            for frames, states, hidden, span, warps in (
                (32, 1, 64, 32, 4),
                (32, 1, 64, 128, 4),
                (16, 1, 64, 64, 4),
                (16, 4, 32, 256, 4),
            )
        ],
        # Keyed on the model's hidden size alone: the transcript extent changes every batch, and
        # tuning on it would retune for the whole run to pick between configurations that measure
        # the same on real shapes.
        key=["hidden_size"],
        # Timing a config runs the kernel repeatedly, and both gradients may close with atomics, so
        # without this every trial would accumulate on top of the last.
        reset_to_zero=["grad_encoder_ptr", "grad_predictor_ptr"],
    )
    @triton.jit
    def _packed_joint_bwd(
        encoder_ptr,
        predictor_ptr,
        row_starts_ptr,
        states_ptr,
        lengths_ptr,
        grad_hidden_ptr,
        grad_encoder_ptr,
        grad_predictor_ptr,
        seed_ptr,
        predictor_mask_ptr,
        tile_start,
        tile_rows,
        source_stride,
        target_stride,
        hidden_size,
        activation: tl.constexpr,
        dropout_p: tl.constexpr,
        block_frames: tl.constexpr,
        block_states: tl.constexpr,
        block_hidden: tl.constexpr,
        span: tl.constexpr,
        range_width=None,
        range_starts_ptr=None,
    ):
        """Reduce the hidden-state gradient onto both axes in one pass over it.

        A program owns a block of frames, a chunk of the hidden size, and ``span`` of the transcript.
        A span covering the transcript leaves one program per frame block and closes the encoder sum,
        so it stores; a shorter span puts more programs on the lattice, which is what keeps
        parallelism up on long transcripts, and closes that sum atomically instead. The decoder sum
        is partial either way.
        """
        # matches the grid, which splits the transcript the same way
        state_blocks = tl.cdiv(target_stride, span)
        chunk = tl.program_id(0)
        frame_block = tl.program_id(1)
        batch_idx = tl.program_id(2) // state_blocks
        state_block = tl.program_id(2) % state_blocks

        start = tl.load(row_starts_ptr + batch_idx)
        states = tl.load(states_ptr + batch_idx)
        source_length = tl.load(lengths_ptr + batch_idx)

        frame = frame_block * block_frames + tl.arange(0, block_frames)
        hidden = chunk * block_hidden + tl.arange(0, block_hidden)
        frame_mask = frame < source_length
        hidden_mask = hidden < hidden_size
        live = frame_mask[:, None] & hidden_mask[None, :]

        if range_starts_ptr is not None:
            width = tl.minimum(states, range_width)
            window_start = tl.load(range_starts_ptr + batch_idx * source_stride + frame, mask=frame_mask, other=0)
            first_state = 0
        else:
            width = states
            window_start = tl.full((block_frames,), 0, tl.int32)
            first_state = state_block * span

        # The rows this program owns lie between these bounds, so one outside the tile does nothing.
        low = start + frame_block * block_frames * width + first_state
        high = start + min((frame_block + 1) * block_frames, source_length) * width
        if high <= tile_start or low >= tile_start + tile_rows:
            return

        encoder = tl.load(
            encoder_ptr + (batch_idx * source_stride + frame)[:, None] * hidden_size + hidden[None, :],
            mask=live,
            other=0.0,
        ).to(tl.float32)
        total = tl.zeros((block_frames, block_hidden), tl.float32)
        seed = tl.load(seed_ptr)
        rng_stride = _rng_row_stride(hidden_size)

        for step in tl.range(0, span, block_states):
            state = state_block * span + step + tl.arange(0, block_states)
            window_pos = state[None, :] - window_start[:, None]
            row = start + frame[:, None] * width + window_pos
            local = row - tile_start
            covered = frame_mask[:, None] & (window_pos >= 0) & (window_pos < width)
            covered &= (local >= 0) & (local < tile_rows)

            state_mask = state < states
            state_mask &= tl.load(predictor_mask_ptr + batch_idx * target_stride + state, mask=state_mask, other=False)
            predictor = tl.load(
                predictor_ptr + (batch_idx * target_stride + state)[:, None] * hidden_size + hidden[None, :],
                mask=state_mask[:, None] & hidden_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            inside = covered[:, :, None] & hidden_mask[None, None, :]
            grad = tl.load(
                grad_hidden_ptr + local[:, :, None] * hidden_size + hidden[None, None, :], mask=inside, other=0.0
            ).to(tl.float32)
            # the mask is drawn per row, so the tile is flattened over its rows to draw it
            grad = tl.reshape(
                _apply_dropout_rows(
                    tl.reshape(grad, [block_frames * block_states, block_hidden]),
                    seed,
                    tl.reshape(row, [block_frames * block_states]) * rng_stride + chunk * block_hidden,
                    dropout_p,
                    block_frames * block_states,
                    block_hidden,
                ),
                [block_frames, block_states, block_hidden],
            )
            grad *= _activate_bwd(encoder[:, None, :] + predictor[None, :, :], activation)
            grad = tl.where(inside, grad, 0.0)
            total += tl.sum(grad, axis=1)
            if tl.sum(covered.to(tl.int32)) > 0:
                tl.atomic_add(
                    grad_predictor_ptr + (batch_idx * target_stride + state)[:, None] * hidden_size + hidden[None, :],
                    tl.sum(grad, axis=0),
                    mask=state_mask[:, None] & hidden_mask[None, :],
                )

        address = grad_encoder_ptr + (batch_idx * source_stride + frame)[:, None] * hidden_size + hidden[None, :]
        if state_blocks == 1:
            tl.store(address, total, mask=live)
        else:
            tl.atomic_add(address, total, mask=live)

    @triton.autotune(
        configs=[
            triton.Config({"block_rows": rows}, num_warps=warps)
            for rows, warps in ((64, 1), (128, 1), (128, 4), (256, 4), (512, 4), (512, 8))
        ],
        # The work per row is the same at every shape, so one choice serves the whole run.
        key=[],
    )
    @triton.jit
    def _packed_scatter(
        target_ptr,
        blank_ptr,
        target_plane_ptr,
        blank_plane_ptr,
        row_starts_ptr,
        states_ptr,
        tile_start,
        rows,
        batch,
        source_stride,
        target_states,
        gather: tl.constexpr,
        batch_pow2: tl.constexpr,
        block_rows: tl.constexpr,
        range_starts_ptr,
        valid_targets_ptr,
    ):
        """Move a block of rows' scores between packed order and the rectangular planes.

        Addresses are derived from the rows rather than read from an index, so neither direction
        stores one. A block amortises that derivation over its rows; ``gather`` runs it backwards.
        """
        local = tl.program_id(0) * block_rows + tl.arange(0, block_rows)
        live = local < rows
        row = (tile_start + local).to(tl.int64)

        lanes = tl.arange(0, batch_pow2)
        starts = tl.load(row_starts_ptr + lanes, mask=lanes <= batch, other=0)
        counts = tl.load(states_ptr + lanes, mask=lanes < batch, other=1)
        batch_idx = tl.sum(tl.where((lanes[None, :] <= batch) & (starts[None, :] <= row[:, None]), 1, 0), axis=1) - 1
        picked = lanes[None, :] == batch_idx[:, None]
        start = tl.sum(tl.where(picked, starts[None, :], 0), axis=1)
        states = tl.sum(tl.where(picked, counts[None, :], 0), axis=1)

        within = row - start
        frame = batch_idx * source_stride + within // states
        u = within % states
        if range_starts_ptr is not None:
            u += tl.load(range_starts_ptr + frame, mask=live, other=0)
        plane = frame * target_states + u
        has_target = tl.load(valid_targets_ptr + batch_idx * target_states + u, mask=live, other=False)
        if gather:
            tl.store(target_ptr + local, tl.load(target_plane_ptr + plane, mask=has_target, other=0.0), mask=live)
            tl.store(blank_ptr + local, tl.load(blank_plane_ptr + plane, mask=live, other=0.0), mask=live)
        else:
            tl.store(
                target_plane_ptr + plane, tl.load(target_ptr + local, mask=has_target, other=0.0), mask=has_target
            )
            tl.store(blank_plane_ptr + plane, tl.load(blank_ptr + local, mask=live, other=0.0), mask=live)


def packed_joint_hidden(encoder, predictor, targets, layout, start, rows, activation, dropout_p, predictor_mask, seed):
    with torch.cuda.device(encoder.device):
        return _PackedJoint.apply(
            encoder.contiguous(),
            predictor.contiguous(),
            layout,
            seed,
            predictor_mask.contiguous(),
            start,
            rows,
            activation,
            dropout_p,
            targets.contiguous(),
        )


class _PackedJoint(torch.autograd.Function):
    """Joint state for one tile of packed rows, ``[rows, H]``.

    Saves the two projections rather than the state, and rebuilds the pre-activation in backward.
    """

    @staticmethod
    def forward(
        ctx,
        encoder,
        predictor,
        layout,
        seed,
        predictor_mask,
        start,
        rows,
        activation,
        dropout_p,
        targets,
    ):
        offsets, states = layout.offsets, layout.states
        range_width = layout.width if layout.starts is not None else None
        hidden_size = encoder.shape[2]
        hidden = torch.empty(rows, hidden_size, device=encoder.device, dtype=encoder.dtype)
        labels = targets.new_empty(rows)
        block = triton.next_power_of_2(hidden_size)
        _packed_joint_fwd[(rows,)](
            encoder,
            predictor,
            offsets,
            states,
            hidden,
            seed,
            predictor_mask,
            start,
            len(states),
            encoder.shape[1],
            predictor.shape[1],
            hidden_size,
            activation=activation,
            dropout_p=dropout_p,
            batch_pow2=triton.next_power_of_2(len(states) + 1),
            block_hidden=max(4, block),
            targets_ptr=targets,
            labels_ptr=labels,
            range_width=range_width,
            range_starts_ptr=layout.starts,
        )
        ctx.save_for_backward(
            encoder, predictor, offsets, states, layout.src_lengths, seed, predictor_mask, layout.starts
        )
        ctx.meta = (activation, dropout_p, range_width)
        ctx.tile_start = start
        return hidden, labels

    @staticmethod
    def backward(ctx, grad_hidden, _):
        encoder, predictor, offsets, states, lengths, seed, predictor_mask, range_starts = ctx.saved_tensors
        activation, dropout_p, range_width = ctx.meta
        grad_hidden = grad_hidden.contiguous()
        batch, hidden_size = len(states), encoder.shape[2]
        grad_encoder = torch.zeros_like(encoder, dtype=torch.float32)
        grad_predictor = torch.zeros_like(predictor, dtype=torch.float32)
        max_states, max_frames = predictor.shape[1], encoder.shape[1]
        # TODO: For pruned backward, process only each frame's retained window and accumulate by absolute predictor state.
        grid = lambda meta: (  # noqa: E731
            triton.cdiv(hidden_size, meta["block_hidden"]),
            triton.cdiv(max_frames, meta["block_frames"]),
            batch * triton.cdiv(max_states, meta["span"]),
        )
        _packed_joint_bwd[grid](
            encoder,
            predictor,
            offsets,
            states,
            lengths,
            grad_hidden,
            grad_encoder,
            grad_predictor,
            seed,
            predictor_mask,
            ctx.tile_start,
            grad_hidden.shape[0],
            max_frames,
            max_states,
            hidden_size,
            activation=activation,
            dropout_p=dropout_p,
            range_width=range_width,
            range_starts_ptr=range_starts,
        )
        return (grad_encoder.to(encoder.dtype), grad_predictor.to(predictor.dtype)) + (None,) * 8


def packed_tile_scores(
    encoder,
    predictor,
    weight,
    bias,
    targets,
    layout,
    seed,
    predictor_mask,
    start,
    rows,
    activation,
    dropout_p,
    blank_id,
    *,
    row_grad_bounds=None,
    consistency=False,
    symmetrical=True,
    backend=None,
    use_high_precision_mm=False,
    input_grad_full_precision=False,
    weight_grad_full_precision=False,
    backward_mode=None,
    mm_full_precision=False,
):
    """Return the target and blank log-probabilities for packed rows [start, start + rows).

    Checkpointing recomputes the joint hidden states in backward. Paired scoring also returns per-row KL.
    """
    from nemo.collections.asr.parts.turbo_transducer.rnnt_joint_fused_vocab import score_packed_joint

    hidden, labels = packed_joint_hidden(
        encoder, predictor, targets, layout, start, rows, activation, dropout_p, predictor_mask, seed
    )
    return score_packed_joint(
        hidden,
        labels,
        layout,
        weight=weight,
        bias=bias,
        blank_id=blank_id,
        consistency=consistency,
        symmetrical=symmetrical,
        backend=backend,
        use_high_precision_mm=use_high_precision_mm,
        input_grad_full_precision=input_grad_full_precision,
        weight_grad_full_precision=weight_grad_full_precision,
        backward_mode=backward_mode,
        mm_full_precision=mm_full_precision,
        grad_bound=None if row_grad_bounds is None else row_grad_bounds[start : start + rows],
    )


class _PackedScatter(torch.autograd.Function):
    """Place one packed range's target and blank scores into the recurrence planes."""

    @staticmethod
    def forward(ctx, target_tile, blank_tile, target_plane, blank_plane, layout, start, valid_targets):
        rows = target_tile.numel()
        batch, time, states = layout.shape
        with torch.cuda.device(target_tile.device):
            _packed_scatter[lambda meta: (triton.cdiv(rows, meta["block_rows"]),)](
                target_tile,
                blank_tile,
                target_plane,
                blank_plane,
                layout.offsets,
                layout.packed_states,
                start,
                rows,
                batch,
                time,
                states,
                gather=False,
                batch_pow2=triton.next_power_of_2(batch + 1),
                range_starts_ptr=layout.starts,
                valid_targets_ptr=valid_targets,
            )
        ctx.save_for_backward(valid_targets)
        ctx.layout, ctx.start, ctx.rows = layout, start, rows
        return target_plane, blank_plane

    @staticmethod
    def backward(ctx, grad_target_plane, grad_blank_plane):
        (valid_targets,) = ctx.saved_tensors
        grad_target = grad_target_plane.new_empty(ctx.rows)
        grad_blank = torch.empty_like(grad_target)
        layout, start, rows = ctx.layout, ctx.start, ctx.rows
        batch, time, states = layout.shape
        with torch.cuda.device(grad_target.device):
            _packed_scatter[lambda meta: (triton.cdiv(rows, meta["block_rows"]),)](
                grad_target,
                grad_blank,
                grad_target_plane.contiguous(),
                grad_blank_plane.contiguous(),
                layout.offsets,
                layout.packed_states,
                start,
                rows,
                batch,
                time,
                states,
                gather=True,
                batch_pow2=triton.next_power_of_2(batch + 1),
                range_starts_ptr=layout.starts,
                valid_targets_ptr=valid_targets,
            )
        return grad_target, grad_blank, grad_target_plane, grad_blank_plane, None, None, None


packed_scatter = _PackedScatter.apply


def packed_joint_logprobs(
    projected_encoder: torch.Tensor,
    projected_predictor: torch.Tensor,
    targets: torch.Tensor,
    layout,
    output_weight: torch.Tensor,
    output_bias: torch.Tensor,
    activation: str,
    dropout_p: float,
    blank: int,
    clamp: float,
    config: TurboJointKernelConfig,
    predictor_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return target and blank score planes [B, T, U+1]. With clamping, only the RNN-T loss may consume them."""
    if not projected_encoder.is_cuda:
        raise RuntimeError("Flash RNN-T training requires CUDA tensors")
    device = projected_encoder.device
    targets = targets.contiguous()
    max_joint_rows = config.max_joint_rows
    tiles = (layout.rows + max_joint_rows - 1) // max_joint_rows
    tile_rows = (layout.rows + tiles - 1) // tiles

    # The terminal-blank hook fills one clamp bound per row before the tiles replay in backward.
    grad_bound = torch.empty(layout.rows, dtype=torch.float32, device=device) if clamp > 0 else None

    target_scores, blank_scores, valid_targets = layout.new_score_planes(targets, output_weight.shape[0])

    vocab_kernel_kwargs = config.vocab_kernel_kwargs(projected_encoder.dtype)
    for start in range(0, layout.rows, tile_rows):
        rows = min(tile_rows, layout.rows - start)
        # Drawn outside the tile so the recomputation replays the forward's mask. With dropout off
        # the branch that reads it is not compiled, so any valid address works.
        seed = layout.src_lengths
        if dropout_p > 0.0:
            seed = torch.randint(0, 2**31 - 1, (1,), device=device, dtype=torch.int32)
        target_score_tile, blank_score_tile = checkpoint(
            packed_tile_scores,
            projected_encoder,
            projected_predictor,
            output_weight,
            output_bias,
            targets,
            layout,
            seed,
            predictor_mask,
            start,
            rows,
            activation,
            dropout_p,
            blank,
            row_grad_bounds=grad_bound,
            use_reentrant=False,
            preserve_rng_state=False,
            **vocab_kernel_kwargs,
        )
        target_scores, blank_scores = packed_scatter(
            target_score_tile, blank_score_tile, target_scores, blank_scores, layout, start, valid_targets
        )

    if grad_bound is not None and blank_scores.requires_grad:
        # Every RNN-T alignment ends in this blank, so its gradient is the negative per-utterance loss scale.
        def read_terminal_blank_grad(grad):
            terminal = grad[
                torch.arange(layout.shape[0], device=device),
                (layout.src_lengths - 1).clamp_min(0),
                layout.tgt_lengths.long(),
            ]
            grad_bound.copy_(
                torch.repeat_interleave(clamp * terminal.abs(), layout.offsets.diff(), output_size=layout.rows)
            )

        blank_scores.register_hook(read_terminal_blank_grad)
    return target_scores, blank_scores
