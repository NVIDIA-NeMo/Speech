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
caller-chosen row budget, so a tile carries no padding whatever lengths it spans. In forward, rows resolve their
own coordinates through ``_locate``, storing no per-row index array.
"""

from __future__ import annotations

import torch
from torch.autograd.function import once_differentiable

from nemo.collections.asr.parts.turbo_transducer.types import TransducerLossInputs, TurboJointKernelConfig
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
        pair_stride=0,
        unpruned_utterance_row_starts_ptr=None,
    ):
        """Add the encoder and predictor states, activate, apply dropout, and write the hidden row and target ID.

        During consistency training, the loss compares teacher and student predictions at each lattice position.
        The first half of the tile holds teacher rows and the second holds the matching student rows in the same order.
        Dropout uses each row's global lattice index so backward can replay its mask.
        """
        local = tl.program_id(0).to(tl.int64)
        side = tl.program_id(1).to(tl.int64)
        row = tile_start + local + side * pair_stride
        local += side * tl.num_programs(0)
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
        rng_row = row
        if unpruned_utterance_row_starts_ptr is not None:
            # Replay dropout at the row's original packed position.
            rng_row = tl.load(unpruned_utterance_row_starts_ptr + batch_idx) + source_idx * states + target_idx
        rng_base = rng_row * _rng_row_stride(hidden_size)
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
        samples_per_side,
        range_width=None,
        range_starts_ptr=None,
        pair_stride=0,
        unpruned_utterance_row_starts_ptr=None,
        grad_row_to_unpruned_row_ptr=None,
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
        side = (batch_idx >= samples_per_side).to(tl.int64)
        tile_start += side * pair_stride
        grad_hidden_ptr += side * tile_rows * hidden_size

        start = tl.load(row_starts_ptr + batch_idx)
        states = tl.load(states_ptr + batch_idx)
        source_length = tl.load(lengths_ptr + batch_idx)

        frame = frame_block * block_frames + tl.arange(0, block_frames)
        hidden = chunk * block_hidden + tl.arange(0, block_hidden)
        frame_mask = frame < source_length
        hidden_mask = hidden < hidden_size
        live = frame_mask[:, None] & hidden_mask[None, :]

        if grad_row_to_unpruned_row_ptr is not None:
            # The first selected row minus the frame's unpruned row offset gives the first target state in its window.
            width = tl.minimum(states, range_width)
            first_unpruned_row = tl.load(
                grad_row_to_unpruned_row_ptr + start + frame.to(tl.int64) * width, mask=frame_mask, other=0
            )
            unpruned_utterance_start = tl.load(unpruned_utterance_row_starts_ptr + batch_idx)
            window_start = (first_unpruned_row - unpruned_utterance_start - frame.to(tl.int64) * states).to(tl.int32)
            first_state = 0
        elif range_starts_ptr is not None:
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
        if unpruned_utterance_row_starts_ptr is not None:
            unpruned_utterance_start = tl.load(unpruned_utterance_row_starts_ptr + batch_idx)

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
            rng_row = row
            if unpruned_utterance_row_starts_ptr is not None:
                rng_row = unpruned_utterance_start + frame[:, None].to(tl.int64) * states + state[None, :]
            # the mask is drawn per row, so the tile is flattened over its rows to draw it
            grad = tl.reshape(
                _apply_dropout_rows(
                    tl.reshape(grad, [block_frames * block_states, block_hidden]),
                    seed,
                    tl.reshape(rng_row, [block_frames * block_states]) * rng_stride + chunk * block_hidden,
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
        full_states_ptr,
        kl_ptr,
        kl_plane_ptr,
        kl_width,
        kl_uses_full_lattice: tl.constexpr = False,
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
        window_pos = within % states
        u = window_pos
        valid = live
        if range_starts_ptr is not None:
            u += tl.load(range_starts_ptr + frame, mask=live, other=0)
            valid = live & (u < tl.load(full_states_ptr + batch_idx, mask=live, other=0))

        if kl_ptr is not None:
            # KL has one plane per pair. Use the target state in a full plane or the position in the shared pruning window.
            kl_pos = frame * kl_width + (u if kl_uses_full_lattice else window_pos)
            if gather:
                tl.store(kl_ptr + local, tl.load(kl_plane_ptr + kl_pos, mask=valid, other=0.0), mask=live)
            else:
                tl.store(kl_plane_ptr + kl_pos, tl.load(kl_ptr + local, mask=valid, other=0.0), mask=valid)

        plane = frame * target_states + u
        for side in tl.static_range(2 if kl_ptr is not None else 1):
            # Both halves have the same lengths and pruning windows.
            score = side * rows + local
            pos = plane + side * tl.cast(batch, tl.int64) * source_stride * target_states
            label = (batch_idx + side * batch) * target_states + u
            has_target = tl.load(valid_targets_ptr + label, mask=valid, other=False)
            if gather:
                tl.store(target_ptr + score, tl.load(target_plane_ptr + pos, mask=has_target, other=0.0), mask=live)
                tl.store(blank_ptr + score, tl.load(blank_plane_ptr + pos, mask=valid, other=0.0), mask=live)
            else:
                tl.store(
                    target_plane_ptr + pos, tl.load(target_ptr + score, mask=has_target, other=0.0), mask=has_target
                )
                tl.store(blank_plane_ptr + pos, tl.load(blank_ptr + score, mask=valid, other=0.0), mask=valid)


def packed_joint_hidden(
    encoder, predictor, targets, layout, start, rows, activation, dropout_p, predictor_mask, seed, *, paired=False
):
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
            paired,
        )


class _PackedJoint(torch.autograd.Function):
    """Joint state for one tile of packed rows.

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
        paired,
    ):
        offsets, states = layout.offsets, layout.states
        range_width = layout.width if layout.starts is not None else None
        hidden_size = encoder.shape[2]
        sides = 2 if paired else 1
        pair_stride = layout.rows // 2 if paired else 0
        hidden = torch.empty(sides * rows, hidden_size, device=encoder.device, dtype=encoder.dtype)
        labels = targets.new_empty(sides * rows)
        block = triton.next_power_of_2(hidden_size)
        _packed_joint_fwd[(rows, sides)](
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
            pair_stride=pair_stride,
            unpruned_utterance_row_starts_ptr=layout.unpruned_utterance_row_starts if dropout_p else None,
        )
        ctx.save_for_backward(
            encoder,
            predictor,
            offsets,
            states,
            layout.src_lengths,
            seed,
            predictor_mask,
            layout.starts,
            layout.unpruned_utterance_row_starts,
            layout.pruned_utterance_row_offsets if layout.backward_width else None,
        )
        ctx.backward_width = layout.backward_width
        ctx.meta = (activation, dropout_p, range_width)
        ctx.tile_start = start
        ctx.tile_rows = rows
        ctx.pair_stride = pair_stride
        return hidden, labels

    @staticmethod
    def backward(ctx, grad_hidden, _):
        (
            encoder,
            predictor,
            offsets,
            states,
            lengths,
            seed,
            predictor_mask,
            range_starts,
            unpruned_utterance_row_starts,
            pruned_utterance_row_offsets,
        ) = ctx.saved_tensors
        activation, dropout_p, range_width = ctx.meta
        tile_rows, pair_stride = ctx.tile_rows, ctx.pair_stride
        grad_row_to_unpruned_row = None
        if grad_hidden.is_sparse:
            grad_row_to_unpruned_row = grad_hidden.indices()[0]
            grad_hidden = grad_hidden.values()
            unpruned_utterance_row_starts, offsets = offsets, pruned_utterance_row_offsets
            range_width = ctx.backward_width
            tile_rows = grad_hidden.shape[0] // (2 if pair_stride else 1)
            pair_stride = tile_rows if pair_stride else 0
        else:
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
            tile_rows,
            max_frames,
            max_states,
            hidden_size,
            activation=activation,
            dropout_p=dropout_p,
            range_width=range_width,
            range_starts_ptr=range_starts,
            pair_stride=pair_stride,
            grad_row_to_unpruned_row_ptr=grad_row_to_unpruned_row,
            unpruned_utterance_row_starts_ptr=(
                unpruned_utterance_row_starts if dropout_p or grad_row_to_unpruned_row is not None else None
            ),
            samples_per_side=batch // 2 if ctx.pair_stride else batch,
        )
        return (grad_encoder.to(encoder.dtype), grad_predictor.to(predictor.dtype)) + (None,) * 9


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

    For consistency, the same range in the student half supplies the matching rows.
    """
    from nemo.collections.asr.parts.turbo_transducer.rnnt_joint_fused_vocab import score_packed_joint

    hidden, labels = packed_joint_hidden(
        encoder, predictor, targets, layout, start, rows, activation, dropout_p, predictor_mask, seed, paired=consistency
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
    """Place one tile's scores in the output planes and gather their gradients from the same positions."""

    @staticmethod
    def forward(
        ctx, target_tile, blank_tile, target_plane, blank_plane, kl_plane, kl_tile, layout, start, valid_targets
    ):
        batch, time, states = layout.shape
        rows = target_tile.numel()
        if kl_tile is not None:
            batch //= 2
            rows = kl_tile.numel()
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
                full_states_ptr=layout.states,
                kl_ptr=kl_tile,
                kl_plane_ptr=kl_plane,
                kl_width=layout.width,
            )
        ctx.save_for_backward(valid_targets)
        ctx.layout, ctx.start, ctx.rows = layout, start, rows
        return target_plane, blank_plane, kl_plane

    @staticmethod
    def backward(ctx, grad_target_plane, grad_blank_plane, grad_kl_plane):
        (valid_targets,) = ctx.saved_tensors
        grad_target, grad_blank, grad_kl = _PackedScatter.gather(
            grad_target_plane, grad_blank_plane, grad_kl_plane, ctx.layout, ctx.start, ctx.rows, valid_targets
        )
        return grad_target, grad_blank, grad_target_plane, grad_blank_plane, grad_kl_plane, grad_kl, None, None, None

    @staticmethod
    def gather(grad_target_plane, grad_blank_plane, grad_kl_plane, layout, start, rows, valid_targets):
        batch = layout.shape[0] if grad_kl_plane is None else layout.shape[0] // 2
        _, time, states = layout.shape
        grad_kl = grad_kl_plane.new_empty(rows) if grad_kl_plane is not None else None
        grad_target = grad_target_plane.new_empty(rows if grad_kl is None else 2 * rows)
        grad_blank = torch.empty_like(grad_target)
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
                full_states_ptr=layout.states,
                kl_ptr=grad_kl,
                kl_plane_ptr=grad_kl_plane.contiguous() if grad_kl_plane is not None else None,
                kl_width=grad_kl_plane.shape[2] if grad_kl_plane is not None else layout.width,
                kl_uses_full_lattice=grad_kl_plane is not None and grad_kl_plane.shape[2] != layout.width,
            )
        return grad_target, grad_blank, grad_kl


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
    *,
    consistency: bool = False,
    symmetrical: bool = True,
) -> TransducerLossInputs:
    """Return the target and blank score planes and, for paired scoring, the per-position KL."""
    if not projected_encoder.is_cuda:
        raise RuntimeError("The packed joint requires CUDA tensors")
    if consistency and clamp > 0:
        raise ValueError("Consistency loss does not support logit gradient clamping")
    seed = layout.src_lengths
    if dropout_p:
        seed = torch.randint(0, 2**31 - 1, (1,), device=targets.device, dtype=torch.int32)
    score_kwargs = dict(
        activation=activation,
        dropout_p=dropout_p,
        blank_id=blank,
        consistency=consistency,
        symmetrical=symmetrical,
        **config.vocab_kernel_kwargs(),
    )
    inputs = (
        projected_encoder,
        projected_predictor,
        output_weight,
        output_bias,
        targets.contiguous(),
        layout,
        seed,
        predictor_mask,
    )
    budget = config.max_joint_rows
    grad_bounds = targets.new_empty(layout.rows, dtype=torch.float32) if clamp > 0 else None
    if budget is not None:
        scores = _CheckpointedScores.apply(*inputs, budget, grad_bounds, score_kwargs)
    else:
        scores, _ = _score_tiles(*inputs, budget, grad_bounds, score_kwargs)
    blank_scores = scores[1]
    if grad_bounds is not None and blank_scores.requires_grad:
        def read_terminal_blank_grad(grad):
            terminal = grad[
                torch.arange(layout.shape[0], device=grad.device),
                (layout.src_lengths - 1).clamp_min(0),
                layout.tgt_lengths.long().clamp(0, layout.shape[2] - 1),
            ]
            grad_bounds.copy_(
                torch.repeat_interleave(clamp * terminal.abs(), layout.offsets.diff(), output_size=layout.rows)
            )

        blank_scores.register_hook(read_terminal_blank_grad)
    return TransducerLossInputs(*scores)


def _tile_ranges(rows, budget, consistency, *, reverse=False):
    sides = 2 if consistency else 1
    rows_per_side = rows // sides
    if budget is None:
        yield 0, rows_per_side
        return
    if budget < sides:
        raise ValueError("A consistency tile needs room for a teacher and a student row")
    num_tiles = max(1, triton.cdiv(rows_per_side, budget // sides))
    tile_rows = triton.cdiv(rows_per_side, num_tiles)
    tiles = range(num_tiles)
    for tile in reversed(tiles) if reverse else tiles:
        start = tile * tile_rows
        yield start, min(tile_rows, rows_per_side - start)


def _score_tiles(
    encoder, predictor, weight, bias, targets, layout, seed, predictor_mask, budget, bounds, score_kwargs
):
    consistency = score_kwargs["consistency"]
    planes, valid_targets = layout.new_score_planes(targets, weight.shape[0], consistency=consistency)
    inputs = (encoder, predictor, weight, bias, targets, layout, seed, predictor_mask)
    for start, rows in _tile_ranges(layout.rows, budget, consistency):
        target, blank, kl = packed_tile_scores(*inputs, start, rows, row_grad_bounds=bounds, **score_kwargs)
        planes = packed_scatter(target, blank, *planes, kl, layout, start, valid_targets)
    return planes, valid_targets


class _CheckpointedScores(torch.autograd.Function):
    """Replay the packed scorer on the rows that participate in backward."""

    @staticmethod
    def forward(
        ctx, encoder, predictor, weight, bias, targets, layout, seed, predictor_mask, budget, bounds, score_kwargs
    ):
        planes, valid_targets = _score_tiles(
            encoder, predictor, weight, bias, targets, layout, seed, predictor_mask, budget, bounds, score_kwargs
        )
        ctx.save_for_backward(encoder, predictor, weight, bias, targets, seed, predictor_mask, valid_targets)
        ctx.layout, ctx.budget, ctx.bounds, ctx.score_kwargs = layout, budget, bounds, score_kwargs
        return planes

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_target, grad_blank, grad_kl):
        encoder, predictor, weight, bias, targets, seed, predictor_mask, valid_targets = ctx.saved_tensors
        grad_target, grad_blank = grad_target.contiguous(), grad_blank.contiguous()
        if grad_kl is not None:
            grad_kl = grad_kl.contiguous()

        layout, bounds = ctx.layout, ctx.bounds
        consistency = ctx.score_kwargs["consistency"]
        if layout.backward_width:
            layout = layout.backward_layout(grad_target, grad_blank, consistency)
            if bounds is not None:
                bounds = bounds.index_select(0, ctx.layout.packed_indices_for(layout))

        with torch.enable_grad():
            # Separate gradient edges give each argument its own partial derivative, even if two share a graph.
            inputs = tuple(x.view_as(x) for x in (encoder, predictor, weight, bias))
            trainable = tuple(x for x in inputs if x.requires_grad)
            input_grads = None
            num_scores = 3 if consistency else 2
            for start, rows in _tile_ranges(layout.rows, ctx.budget, consistency, reverse=True):
                scores = packed_tile_scores(
                    *inputs, targets, layout, seed, predictor_mask, start, rows,
                    row_grad_bounds=bounds, **ctx.score_kwargs,
                )
                tile_score_grads = _PackedScatter.gather(
                    grad_target, grad_blank, grad_kl, layout, start, rows, valid_targets
                )
                grads = torch.autograd.grad(scores[:num_scores], trainable, grad_outputs=tile_score_grads[:num_scores])
                if input_grads is None:
                    input_grads = grads
                else:
                    for total, grad in zip(input_grads, grads):
                        total.add_(grad)
                del grads

        gradients = iter(input_grads)
        return tuple(next(gradients) if x.requires_grad else None for x in inputs) + (None,) * 7
