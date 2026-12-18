# SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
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


from typing import Callable

import torch

from nemo.collections.asr.inference.streaming.decoders.greedy.greedy_decoder import GreedyDecoder


class RNNTGreedyDecoder(GreedyDecoder):
    """RNNT Greedy decoder class"""

    def __init__(self, vocabulary: list[str], conf_func: Callable = None):
        """
        Initialize the RNNTGreedyDecoder
        Args:
            vocabulary (list[str]): list of vocabulary tokens
            conf_func (Callable): function to compute confidence
        """
        super().__init__(vocabulary, conf_func)

    def pick_label(self, held: int, token: int) -> int:
        """
        Label a frame keeps when `token` is emitted at a frame already labeled `held`. The dense label is one per
        frame, and a continuation sub-token must not hide the word start emitted at the same frame.
        """
        if (
            not self.is_token_silent(held)
            and self.is_token_start_of_word(held)
            and not self.is_token_start_of_word(token)
        ):
            return held
        return token

    def __call__(
        self,
        global_timestamps: torch.Tensor | list[int],
        tokens: torch.Tensor | list[int],
        length: int,
        offset: int = 0,
        confidences: torch.Tensor | list[float] | None = None,
        chunk_start: int | None = None,
    ) -> tuple[dict, list[int], int]:
        """
        Decode the RNNT hypothesis using timestamps
        Args:
            global_timestamps (torch.Tensor | list[int]): global timestamps since the start of the stream
            tokens (torch.Tensor | list[int]): tokens since the start of the stream
            length (int): length of the alignment
            offset (int): offset to apply to the timestamps to make them local
            confidences (torch.Tensor | list[float] | None): per-token (non-blank) confidence scores aligned
                with `tokens`. If None, zero confidence is returned for each decoded token.
            chunk_start (int | None): first global frame of this chunk. Tokens stamped before it (a beam
                revision of an earlier frame) are returned but get no label here, since the labels cover this chunk
                only; the caller places them at their own frame.
        Returns:
            tuple[dict, list[int], int]:
                output: dictionary containing the decoded tokens, timestamps, and confidences
                current labels: list of current labels including the blank token
                new offset: new offset value for the next decoding step
        """
        if isinstance(global_timestamps, list):
            global_timestamps = torch.tensor(global_timestamps)
        if isinstance(tokens, list):
            tokens = torch.tensor(tokens)
        if isinstance(confidences, torch.Tensor):
            confidences = confidences.tolist()

        output = {"tokens": [], "timesteps": [], "confidences": [], "last_token": None, "last_token_idx": None}
        cur_labels = [self.blank_id] * length
        new_offset = len(tokens)
        if offset > 0:
            trimmed_tokens = tokens[offset:].tolist()
            trimmed_timestamps = global_timestamps[offset:].tolist()
            trimmed_confidences = confidences[offset:] if confidences is not None else None
        else:
            trimmed_tokens = tokens.tolist()
            trimmed_timestamps = global_timestamps.tolist()
            trimmed_confidences = confidences

        if len(trimmed_tokens) == 0:
            return output, cur_labels, new_offset

        output["tokens"].extend(trimmed_tokens)
        output["timesteps"].extend(trimmed_timestamps)
        if trimmed_confidences is not None:
            output["confidences"].extend(trimmed_confidences)
        else:
            output["confidences"].extend([0.0] * len(trimmed_tokens))
        output["last_token"] = trimmed_tokens[-1]
        output["last_token_idx"] = trimmed_timestamps[-1]

        for t, token in zip(trimmed_timestamps, trimmed_tokens):
            if chunk_start is not None and t < chunk_start:
                continue
            slot = t % length
            cur_labels[slot] = self.pick_label(cur_labels[slot], token)
        return output, cur_labels, new_offset


class ClippedRNNTGreedyDecoder:
    """
    Clipped RNNT Greedy decoder class
    Decodes the tokens within a given clip range and returns the clipped tokens and timestamps.
    """

    def __init__(
        self,
        vocabulary: list[str],
        tokens_per_frame: int,
        conf_func: Callable = None,
        endpointer=None,
        seam_overlap_frames: int = 0,
        whole_chunk_frames: int | None = None,
    ):
        """
        Initialize the ClippedRNNTGreedyDecoder
        Args:
            vocabulary (list[str]): list of vocabulary tokens
            tokens_per_frame (int): number of tokens per frame
            conf_func (Callable): function to compute confidence
            endpointer (Any): endpointer to detect EOU
            seam_overlap_frames (int): frames before the previous end that are decoded again at each seam
            whole_chunk_frames (int | None): whole model frames in the chunk, rounded down; tokens_per_frame
                when None. A frame that overlaps the previous window only partly counts as decoded before.
        """
        self.greedy_decoder = RNNTGreedyDecoder(vocabulary, conf_func)
        self.endpointer = endpointer
        self.tokens_per_frame = tokens_per_frame
        self.seam_overlap_frames = seam_overlap_frames
        self.whole_chunk_frames = tokens_per_frame if whole_chunk_frames is None else whole_chunk_frames

    @staticmethod
    def extract_clipped_and_tail_single_pass(
        timesteps: torch.Tensor,
        tokens: torch.Tensor,
        start_idx: int,
        end_idx: int,
        return_tail_result: bool,
        confidences: torch.Tensor | None = None,
    ) -> tuple[list[int], list[int], list[float], list[int]]:
        """
        Extract clipped and tail data using tensor operations - no conversion overhead.
        Confidences (if provided) are clipped with the same mask as tokens/timesteps;
        otherwise zero confidence is returned for each clipped token.
        """
        if len(timesteps) == 0:
            return [], [], [], []
        clipped_mask = (timesteps >= start_idx) & (timesteps < end_idx)
        clipped_timesteps = timesteps[clipped_mask].tolist()
        clipped_tokens = tokens[clipped_mask].tolist()
        if confidences is not None:
            clipped_confidences = confidences[clipped_mask].tolist()
        else:
            clipped_confidences = [0.0] * len(clipped_tokens)
        tail_tokens = []
        if return_tail_result:
            tail_mask = timesteps >= end_idx
            if tail_mask.any():
                tail_tokens = tokens[tail_mask].tolist()

        return clipped_timesteps, clipped_tokens, clipped_confidences, tail_tokens

    def __call__(
        self,
        global_timesteps: torch.Tensor,
        tokens: torch.Tensor,
        clip_start: int,
        clip_end: int,
        alignment_length: int,
        is_last: bool = False,
        is_start: bool = True,
        return_tail_result: bool = False,
        state_start_idx: int = 0,
        state_end_idx: int = 0,
        timestamp_offset: int = 0,
        vad_segments: torch.Tensor = None,
        stop_history_eou: int = None,
        confidences: torch.Tensor | None = None,
    ) -> tuple[dict, dict, bool, int, int]:
        """
        Decode using timestamps instead of dense alignment
        Optimized version with vectorized operations and single-pass processing
        Args:
            global_timesteps (torch.Tensor): global timestamps since the start of the stream
            tokens (torch.Tensor): tokens
            clip_start (int): start index of the clip, including the seam overlap frames
            clip_end (int): end index of the clip
            alignment_length (int): length of the alignment
            is_last (bool): is the last frame or not.
            is_start (bool): is the first frame for this stream or not.
            return_tail_result (bool): return tail result left after clip_end in the buffer
            state_start_idx (int): start index from stream state
            state_end_idx (int): end index from stream state
            timestamp_offset (int): offset to apply to the timestamps to make them local
            vad_segments (torch.Tensor): Optional VAD segments to use for end-of-utterance detection
            stop_history_eou (int): stop history of EOU, if None then use the default stop history
            confidences (torch.Tensor | None): Optional per-token (non-blank) confidence scores aligned with
                `tokens`. If None, zero confidence is returned for each clipped token.
        Returns:
            tuple[dict, dict, bool, int, int]:
                clipped output, tail output, is_eou, updated start_idx, updated end_idx.
                With a seam overlap, the clipped output's "previous_end_idx" is the frame where the previous
                window ended; tokens before it were decoded again. It is None without a seam overlap.
        """
        # Initialize end-of-utterance state based on input parameters
        if timestamp_offset:
            timesteps = global_timesteps - timestamp_offset
        else:
            timesteps = global_timesteps
        is_eou = is_last
        eou_detected_at = alignment_length
        start_idx, end_idx = state_start_idx, state_end_idx
        # Frames before the previous end overlap the previous window; only a seam overlap decodes them again
        previous_end_idx = end_idx
        if end_idx > clip_start:
            end_idx -= self.tokens_per_frame
            start_idx = max(end_idx - self.seam_overlap_frames, 0)
            previous_end_idx -= self.whole_chunk_frames
        if self.seam_overlap_frames == 0 or is_start:
            previous_end_idx = None
        if is_start:
            start_idx, end_idx = clip_start, clip_start
        elif end_idx <= clip_start + self.seam_overlap_frames:
            # The previous window ended where the chunk starts, so this step decodes the whole clip
            start_idx, end_idx = clip_start, clip_end

        if len(timesteps) == 0 or len(tokens) == 0:
            return (
                {"tokens": [], "timesteps": [], "confidences": [], "last_token": None, "last_token_idx": None},
                {"tokens": []},
                True,
                start_idx,
                end_idx,
            )

        mask = timesteps >= start_idx
        timesteps_trimmed = timesteps[mask]
        tokens_trimmed = tokens[mask]
        # If not already at end of utterance and endpointer exists, try to detect end of utterance
        if not is_eou and self.endpointer is not None:
            if vad_segments is not None and len(vad_segments) > 0:
                if vad_segments[-1][1] != 0.0:
                    is_eou, eou_detected_at = self.endpointer.detect_eou_vad(
                        vad_segments=vad_segments, search_start_point=start_idx, stop_history_eou=stop_history_eou
                    )
                else:
                    is_eou = True
                    eou_detected_at = -1
            else:
                is_eou, eou_detected_at = self.endpointer.detect_eou_given_timestamps(
                    timesteps=timesteps_trimmed,
                    tokens=tokens_trimmed,
                    alignment_length=alignment_length,
                    stop_history_eou=stop_history_eou,
                )
        # If EOU is detected beyond current end frame, extend end frame to include it
        if is_eou and eou_detected_at > end_idx:
            end_idx = min(eou_detected_at, alignment_length)

        # If the end frame is within the clip range, set the end frame to the clip end
        if clip_start <= end_idx < clip_end:
            end_idx = clip_end
            is_eou = False
        clipped_timesteps, clipped_tokens, clipped_confidences, tail_tokens = (
            self.extract_clipped_and_tail_single_pass(
                timesteps, tokens, start_idx, end_idx, return_tail_result, confidences=confidences
            )
        )
        # Make timestamps global again
        if timestamp_offset:
            clipped_timesteps = [t + timestamp_offset for t in clipped_timesteps]
        # Initialize output with last_token tracking like in __call__ method
        clipped_output = {
            "tokens": clipped_tokens,
            "timesteps": clipped_timesteps,
            "confidences": clipped_confidences,
            "last_token": None,
            "last_token_idx": None,
            "previous_end_idx": (previous_end_idx + timestamp_offset if previous_end_idx is not None else None),
        }

        # Set last_token and last_token_idx if there are tokens
        if len(clipped_tokens) > 0:
            clipped_output["last_token"] = clipped_tokens[-1]
            clipped_output["last_token_idx"] = clipped_timesteps[-1] if len(clipped_timesteps) > 0 else None

        # Create tail output
        tail_output = {"tokens": tail_tokens}
        return clipped_output, tail_output, is_eou, start_idx, end_idx
