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


import os
import re
from functools import partial, wraps
from typing import Iterable

import torch
from omegaconf import DictConfig, open_dict
from torch import Tensor

from nemo.collections.asr.inference.utils.constants import BIG_EPSILON, SENTENCEPIECE_UNDERSCORE, SMALL_EPSILON
from nemo.collections.asr.parts.mixins.streaming import StreamingEncoder
from nemo.collections.asr.parts.preprocessing.features import normalize_batch
from nemo.collections.asr.parts.utils.asr_confidence_utils import (
    get_confidence_aggregation_bank,
    get_confidence_measure_bank,
)
from nemo.collections.common.tokenizers.tokenizer_spec import TokenizerSpec


def check_existance_of_required_attributes(obj: object, required_args: list[str]) -> None:
    """
    Check if the required attributes exist in the object
    Args:
        obj: (object) Object to check the attributes of
        required_args: (list[str]) List of required attributes
    """
    not_found_args = []
    for arg in required_args:
        if not hasattr(obj, arg):
            not_found_args.append(arg)
    if not_found_args:
        raise ValueError(f"Required attributes not found: {not_found_args}")


def normalize_features(features: Tensor, feature_lens: Tensor = None) -> Tensor:
    """Normalize the features.
    Args:
        features: (Tensor) features. Shape is torch.Size([B, C, T]).
        feature_lens: (Tensor) feature lengths. Shape is torch.Size([B]).
    Returns:
        (Tensor) normalized features. Shape is torch.Size([B, C, T]).
    """
    return normalize_batch(features, feature_lens, "per_feature")[0]


def ids_to_text_without_stripping(tokens: list[int], tokenizer: TokenizerSpec, sep: str = ' ') -> str:
    """
    Convert a list of token IDs to text without stripping.
    Args:
        tokens: (list[int]) List of token IDs.
        tokenizer: (TokenizerSpec) Tokenizer.
        sep: (str) Separator between words. Default is ' '.
    Returns:
        (str) Text.
    """
    pieces = tokenizer.ids_to_tokens(tokens)
    text = "".join(
        [(p.replace(SENTENCEPIECE_UNDERSCORE, sep) if p.startswith(SENTENCEPIECE_UNDERSCORE) else p) for p in pieces]
    )
    return text


def roll_right_and_fill(x: Tensor, shifts: Tensor, fill: Tensor, dim: int) -> Tensor:
    """
    Roll every row of a batch to the right along `dim` by its own shift
    and take the positions the roll vacates from `fill`.
    Args:
        x: (Tensor) Batch of rows, modified in place. Shape is torch.Size([B, ...]).
        shifts: (Tensor) Non-negative shift of every row. Shape is torch.Size([B]).
        fill: (Tensor) Values for the vacated positions. Shape is the shape of one row of x.
        dim: (int) Dimension of x to roll along, not the batch dimension.
    Returns:
        (Tensor) x with the shifted rows rolled.
    """
    rows = shifts.nonzero().squeeze(1)
    if rows.numel() == 0:
        return x
    size = x.shape[dim]
    along_dim = [1] * x.dim()
    along_dim[dim] = size
    positions = torch.arange(size, device=x.device).view(along_dim)
    row_shifts = shifts[rows].view(-1, *[1] * (x.dim() - 1))
    shifted_rows = x[rows]
    rolled = shifted_rows.gather(dim, ((positions - row_shifts) % size).expand_as(shifted_rows))
    x[rows] = torch.where(positions < row_shifts, fill.unsqueeze(0).to(x.dtype), rolled)
    return x


class TokenTextTable:
    """
    Converts token IDs to text without stripping, like `ids_to_text_without_stripping`,
    but asks the tokenizer for each token ID only once.
    Args:
        tokenizer: (TokenizerSpec) Tokenizer.
        sep: (str) Separator between words. Default is ' '.
    """

    def __init__(self, tokenizer: TokenizerSpec, sep: str = ' '):
        self.tokenizer = tokenizer
        self.sep = sep
        self._texts: dict[int, str] = {}

    def ids_to_text(self, tokens: list[int]) -> str:
        """
        Convert a list of token IDs to text without stripping.
        Args:
            tokens: (list[int]) List of token IDs.
        Returns:
            (str) Text.
        """
        texts = self._texts
        try:
            return "".join([texts[token] for token in tokens])
        except KeyError:
            for token in tokens:
                if token not in texts:
                    texts[token] = ids_to_text_without_stripping([token], self.tokenizer, self.sep)
            return "".join([texts[token] for token in tokens])


def memoize_normalization_mode():
    """
    Decorator to memoize the normalization mode.
    In the first call, the normalization mode is detected and cached.
    In the subsequent calls, the cached normalization mode is used.
    """

    def decorator(func):
        mode = None  # Cache the detected format

        @wraps(func)
        def wrapper(log_probs: torch.Tensor) -> torch.Tensor:
            nonlocal mode

            if mode is None:
                ONE = torch.tensor(1.0, dtype=log_probs.dtype)
                if torch.allclose(log_probs[0][0].sum(), ONE, atol=BIG_EPSILON):
                    # assume that softmax is already applied
                    mode = 'prob'
                else:
                    if not torch.allclose(log_probs[0][0].exp().sum(), ONE, atol=BIG_EPSILON):
                        # It's neither prob nor log-softmax, need to apply log_softmax
                        mode = "logits"
                    else:
                        # It's already in log-softmax form
                        mode = "log_softmax"

            # Fast-path execution
            if mode == "prob":
                return torch.log(log_probs + SMALL_EPSILON)
            elif mode == 'logits':
                return torch.log_softmax(log_probs, dim=-1)
            else:
                return log_probs

        return wrapper

    return decorator


@memoize_normalization_mode()
def normalize_log_probs(log_probs: torch.Tensor) -> torch.Tensor:
    """
    log_probs: (B, T, vocab_size) log probabilities
    Returns:
        (Tensor) normalized log probabilities. Shape is torch.Size([B, T, vocab_size]).
    """
    # Ensure log_probs are normalized
    return log_probs


def drop_trailing_features(features: Tensor, expected_feature_buffer_len: int) -> Tensor:
    """Drop the trailing features if the number of features is greater than the expected feature buffer length.
    Args:
        features: (Tensor) features. Shape is torch.Size([B, C, T1]).
        expected_feature_buffer_len: (int) Expected feature buffer length.
    Returns:
        (Tensor) features. Shape is torch.Size([B, C, T2]).
    """
    if features.shape[2] > expected_feature_buffer_len:
        features = features[:, :, :expected_feature_buffer_len]
    return features


def make_preprocessor_deterministic(asr_model_cfg: DictConfig, disable_normalization: bool = True) -> DictConfig:
    """
    Make the preprocessor deterministic by disabling normalization, dither and padding
    Args:
        asr_model_cfg: (DictConfig) ASR model configuration.
        disable_normalization: (bool) Whether to disable normalization. Default is True.
    Returns:
        (DictConfig) ASR model configuration with deterministic preprocessor.
    """
    # Enable config overwriting
    with open_dict(asr_model_cfg):
        # Normalization will be done per buffer in frame_bufferer
        # Do not normalize whatever the model's preprocessor setting is
        asr_model_cfg.preprocessor.dither = 0.0
        asr_model_cfg.preprocessor.pad_to = 0

        if disable_normalization:
            asr_model_cfg.preprocessor.normalize = "None"

    return asr_model_cfg


def get_confidence_utils(confidence_cfg: DictConfig) -> tuple:
    """
    Get the confidence function and the confidence aggregator
    Args:
        confidence_cfg: (DictConfig) Confidence configuration.
    Returns:
        (tuple) Confidence function and the confidence aggregator.
    """
    if confidence_cfg.method_cfg.name == "max_prob":
        conf_type = "max_prob"
        conf_alpha = 1.0
    else:
        conf_type = f"entropy_{confidence_cfg.method_cfg.entropy_type}_{confidence_cfg.method_cfg.entropy_norm}"
        conf_alpha = confidence_cfg.method_cfg.alpha

    conf_func = get_confidence_measure_bank()[conf_type]
    conf_func = partial(conf_func, t=conf_alpha)
    confidence_aggregator = get_confidence_aggregation_bank()[confidence_cfg.aggregation]
    return conf_func, confidence_aggregator


def get_leading_punctuation_regex_pattern(puncts: set[str]) -> str:
    """
    Get the regex pattern for the punctuation marks.
    Args:
        puncts (set[str]): Set of punctuation marks.
    Returns:
        (str) Regex pattern for the punctuation marks.
    """
    if not puncts:
        return ""
    escaped_puncts = '|'.join(re.escape(punct) for punct in puncts)
    return r'\s+(' + escaped_puncts + ')'


def get_repeated_punctuation_regex_pattern(puncts: set[str]) -> str:
    """
    Get the regex pattern for the repeated punctuation marks.
    Args:
        puncts (set[str]): Set of punctuation marks.
    Returns:
        (str) Regex pattern for the repeated punctuation marks.
    """
    if not puncts:
        return ""
    escaped_puncts = ''.join(re.escape(p) for p in puncts)
    return r'([' + escaped_puncts + r']){2,}'


def update_punctuation_and_language_tokens_timestamps(
    tokens: Tensor, timestamp: Tensor, tokens_to_move: set[int], underscore_id: int
) -> Tensor:
    """
    RNNT models predict punctuations and language tokens at the end of the sequence.
    Due to this, it appears as if there's a silence between the last word and the punctuation.
    This function moves the tokens close to preceding word in the list.
    Args:
        tokens: (Tensor) Tokens tensor.
        timestamp: (Tensor) Timestamps tensor.
        tokens_to_move: (set[int]) Set of tokens to move.
        underscore_id: (int) ID of the underscore token.
    Returns:
        (Tensor) Updated timestamps tensor.
    """

    n_tokens = tokens.shape[0]
    if n_tokens != timestamp.shape[0]:
        raise ValueError("Tokens and timestamps must have the same length")

    tokens_to_move_with_underscore = tokens_to_move.union({underscore_id})
    token_ids = tokens.tolist()
    # If all tokens need moving, don't change timestamps (no content words to attach to)
    if all(token in tokens_to_move_with_underscore for token in token_ids):
        return timestamp

    groups = []
    i = 0
    while i < n_tokens:
        if token_ids[i] in tokens_to_move_with_underscore:
            start_idx = i
            end_idx = i
            j = i + 1
            while j < n_tokens and token_ids[j] in tokens_to_move_with_underscore:
                if token_ids[j] != underscore_id:
                    end_idx = j
                j += 1
            if start_idx != end_idx or token_ids[start_idx] in tokens_to_move:
                groups.append((start_idx, end_idx + 1))
            i = j
        else:
            i += 1

    if not groups:
        return timestamp

    updated_timestamps = timestamp.clone()
    for start_idx, end_idx in groups:
        # Give all tokens_to_move the same timestamp as the preceding word
        updated_timestamps[start_idx:end_idx] = timestamp[start_idx - 1] if start_idx > 0 else 0

    return updated_timestamps


def adjust_vad_segments(vad_segments: Tensor, left_padding_size: float) -> Tensor | None:
    """
    Adjust VAD segments for stateful mode by subtracting left_padding and applying clipping rules.
    Args:
        vad_segments: (Tensor) VAD segments tensor with shape [num_segments, 2] (start_time, end_time)
        left_padding_size: (float) Amount of left padding in seconds to subtract from segments
    Returns:
        (Tensor | None) Adjusted VAD segments tensor or None if no valid segments are left.
    """
    if vad_segments is None or len(vad_segments) == 0:
        return vad_segments

    # Vectorized operations on the entire tensor
    adjusted_segments = vad_segments - left_padding_size

    # Filter out segments that end before or at 0
    valid_mask = adjusted_segments[:, 1] > 0

    if not valid_mask.any():
        return None

    adjusted_segments = adjusted_segments[valid_mask]

    # Clip start times to 0
    adjusted_segments[:, 0] = torch.clamp(adjusted_segments[:, 0], min=0.0)

    return adjusted_segments


def seconds_to_frames(seconds: float | int | Iterable[float | int], model_stride_in_secs: float) -> int | list[int]:
    """
    Convert seconds to frames.
    Args:
        seconds: (float | int | Iterable[float | int]) Time in seconds
        model_stride_in_secs: (float) Stride of the model in seconds
    Returns:
        (int | list[int]) Number of frames
    """
    if isinstance(seconds, (float, int)):
        return int(seconds / model_stride_in_secs)

    if isinstance(seconds, Iterable):
        return [int(s / model_stride_in_secs) for s in seconds]

    raise ValueError(f"Invalid type for seconds: {type(seconds)}")


def filter_token_triples(
    tokens: list[int], timesteps: list[int], confidences: list[float], token_ids_to_remove: set[int]
) -> tuple[list[int], list[int], list[float]]:
    """
    Remove the given token ids from aligned (tokens, timesteps, confidences) lists.
    Args:
        tokens: (list[int]) Token ids.
        timesteps: (list[int]) Timesteps aligned with tokens.
        confidences: (list[float]) Confidences aligned with tokens.
        token_ids_to_remove: (set[int]) Token ids to filter out.
    Returns:
        (tuple[list[int], list[int], list[float]]) Filtered aligned lists.
    """
    kept = [
        (token, timestep, confidence)
        for token, timestep, confidence in zip(tokens, timesteps, confidences)
        if token not in token_ids_to_remove
    ]
    if not kept:
        return [], [], []
    filtered_tokens, filtered_timesteps, filtered_confidences = (list(column) for column in zip(*kept))
    return filtered_tokens, filtered_timesteps, filtered_confidences


def filter_token_sequences(
    tokens: list[int], timesteps: list[int], confidences: list[float], sequences: tuple[tuple[int, ...], ...]
) -> tuple[list[int], list[int], list[float]]:
    """
    Remove contiguous token sub-sequences from aligned (tokens, timesteps, confidences) lists.
    Used for language tags that are spelled out from sub-word pieces (e.g. "<mt-MT>") instead of
    existing as a single vocabulary token, which ``filter_token_triples`` cannot match.
    Args:
        tokens: (list[int]) Token ids.
        timesteps: (list[int]) Timesteps aligned with tokens.
        confidences: (list[float]) Confidences aligned with tokens.
        sequences: (tuple[tuple[int, ...], ...]) Token id sequences to remove, longest first.
    Returns:
        (tuple[list[int], list[int], list[float]]) Filtered aligned lists.
    """
    if not sequences or not tokens:
        return tokens, timesteps, confidences

    keep = [True] * len(tokens)
    i = 0
    while i < len(tokens):
        for sequence in sequences:
            end = i + len(sequence)
            if tuple(tokens[i:end]) == sequence:
                keep[i:end] = [False] * len(sequence)
                i = end
                break
        else:
            i += 1

    if all(keep):
        return tokens, timesteps, confidences
    return (
        [t for t, k in zip(tokens, keep) if k],
        [t for t, k in zip(timesteps, keep) if k],
        [c for c, k in zip(confidences, keep) if k],
    )


def filter_tokens_from_greedy_output(
    output: dict,
    labels: list[int],
    token_ids_to_remove: set[int],
    blank_id: int,
    token_sequences_to_remove: tuple[tuple[int, ...], ...] = (),
) -> tuple[dict, list[int]]:
    """
    Remove language tags emitted by multilingual models from a greedy-decoder chunk output,
    keeping tokens/timesteps/confidences aligned.
    Single-token tags are also replaced with blanks in the label buffer so that they are not
    counted as speech during EOU detection. Multi-token tags are only dropped from the output,
    since their pieces are ordinary tokens that also occur in normal text.
    Args:
        output: (dict) Greedy decoder output with "tokens", "timesteps", "confidences",
            "last_token" and "last_token_idx" keys.
        labels: (list[int]) Current labels (including blanks) aligned with the chunk frames.
        token_ids_to_remove: (set[int]) Token ids to filter out.
        blank_id: (int) Blank token id used in the label buffer.
        token_sequences_to_remove: (tuple[tuple[int, ...], ...]) Token id sequences to filter out.
    Returns:
        (tuple[dict, list[int]]) Filtered output and labels.
    """
    if not output["tokens"] or not (token_ids_to_remove or token_sequences_to_remove):
        return output, labels

    tokens, timesteps, confidences = filter_token_triples(
        output["tokens"], output["timesteps"], output["confidences"], token_ids_to_remove
    )
    tokens, timesteps, confidences = filter_token_sequences(tokens, timesteps, confidences, token_sequences_to_remove)
    labels = [blank_id if label in token_ids_to_remove else label for label in labels]
    output = dict(output)
    output["tokens"], output["timesteps"], output["confidences"] = tokens, timesteps, confidences
    output["last_token"] = tokens[-1] if tokens else None
    output["last_token_idx"] = timesteps[-1] if timesteps else None
    return output, labels


def set_compile_cache_dir(cache_dir: str) -> None:
    """Make torch.compile store its compiled artifacts in cache_dir and reuse them in later runs.
    It must be called before the first compiled call.
    Args:
        cache_dir: (str) Directory for the inductor and Triton caches, created if it does not exist.
    """
    cache_dir = os.path.abspath(os.path.expanduser(cache_dir))
    os.makedirs(cache_dir, exist_ok=True)
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = cache_dir
    os.environ["TRITON_CACHE_DIR"] = os.path.join(cache_dir, "triton")


def compile_encoder_body(encoder, compile_kwargs: dict | None = None) -> None:
    """Compile the body of a cache-aware encoder with ``torch.compile``.
    The feature length of a chunk must stay the same between calls.
    Args:
        encoder: The encoder whose ``forward_internal`` is replaced by the compiled one. Its streaming step must be
            the one of ``StreamingEncoder``, which runs ``forward_internal``.
        compile_kwargs: (dict | None) Keyword arguments for ``torch.compile``. Set ``dynamic`` to true when the
            batch size changes between calls.
    """
    if not hasattr(encoder, "forward_internal"):
        raise ValueError("compile_encoder is set, but the encoder has no forward_internal to compile")
    if getattr(type(encoder), "cache_aware_stream_step", None) is not StreamingEncoder.cache_aware_stream_step:
        raise ValueError(
            f"compile_encoder is set, but the streaming step of {type(encoder).__name__} does not run "
            "forward_internal, so the compiled body would never be called"
        )
    compiled = torch.compile(encoder.forward_internal, **(compile_kwargs or {}))

    def forward_internal(audio_signal, length, bypass_pre_encode=False, **kwargs):
        if not bypass_pre_encode:
            torch._dynamo.mark_static(audio_signal, 2)
        return compiled(audio_signal, length, bypass_pre_encode=bypass_pre_encode, **kwargs)

    encoder.forward_internal = forward_internal
