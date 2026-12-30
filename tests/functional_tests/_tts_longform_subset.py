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
"""Build deterministic, fast CI manifest slices for MagpieTTS functional tests.

Two modes are supported:
- ``longform``: Preserve all rows of the longform CI manifest (so short + longform mixed
  batching, speaker distribution, and SSIM/CER statistics stay intact) while shortening
  every multi-chunk passage to the shortest prefix of at least two complete real sentences
  reaching ``>= 50`` words (crossing Magpie's 45-word English multi-chunk threshold without
  synthesizing all 8 sentences of every passage).
- ``slice``: Take a deterministic contiguous slice of utterances (e.g. rows 32..47 of
  ``an4_val_context_v1.json``) so CER/SSIM evaluation reflects real multi-word speech
  instead of ultra-short single-word utterances while keeping runtime under 2 minutes.

This module uses only the Python standard library so functional-test shell scripts can
run it before importing NeMo.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from typing import Optional, Sequence

# Magpie splits English once the whole utterance reaches 45 words, then decodes one chunk per sentence.
MIN_WORDS = 50
TARGET_WORDS = 56
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _plain_words(text: str) -> list[str]:
    words = []
    for raw in text.split():
        word = raw.strip(".,!?;:\"'()[]")
        if word:
            words.append(word)
    return words


def _as_sentence(words: list[str]) -> str:
    return " ".join(words).strip() + "."


def shorten_to_multi_chunk(text: str, min_words: int = MIN_WORDS, target_words: int = TARGET_WORDS) -> str:
    """Return at least two sentences totaling at least ``min_words`` words.

    Prefers real sentence boundaries from ``text`` so punctuation, prosody, and word
    normalization stay natural. Falls back to a midpoint two-sentence split when the
    source text lacks sentence punctuation or has fewer than ``min_words`` words.
    """
    if target_words < min_words:
        target_words = min_words

    sentences = [part.strip() for part in _SENTENCE_SPLIT_RE.split(text.strip()) if part.strip()]
    if len(sentences) >= 2:
        kept: list[str] = []
        word_count = 0
        for sentence in sentences:
            kept.append(sentence)
            word_count += len(sentence.split())
            if len(kept) >= 2 and word_count >= min_words:
                return " ".join(kept)

    words = _plain_words(text)
    if len(words) < target_words:
        filler = words or ["alpha"]
        repeated: list[str] = []
        while len(repeated) < target_words:
            repeated.extend(filler)
        words = repeated[:target_words]
    else:
        words = words[:target_words]
    midpoint = max(len(words) // 2, 1)
    return f"{_as_sentence(words[:midpoint])} {_as_sentence(words[midpoint:])}"


def _longest_text(record: dict) -> str:
    candidates = [record.get("text") or "", record.get("normalized_text") or "", record.get("original_text") or ""]
    return max(candidates, key=lambda value: len(value.split()))


def select_longform_record(records: list[dict]) -> dict:
    """Pick the manifest row whose text will actually exercise multi-chunk decoding."""
    if not records:
        raise ValueError("Longform manifest is empty.")
    return max(records, key=lambda record: len(_longest_text(record).split()))


def apply_shortening(record: dict, min_words: int = MIN_WORDS) -> dict:
    """Shorten every text field consistently so synthesis and CER/SSIM refer to the same utterance."""
    shortened = shorten_to_multi_chunk(_longest_text(record), min_words=min_words)
    updated = dict(record)
    wrote_text = False
    for key in ("text", "normalized_text", "original_text"):
        if updated.get(key):
            updated[key] = shortened
            wrote_text = True
    if not wrote_text:
        updated["text"] = shortened
    return updated


def _read_manifest_records(src_manifest: str) -> list[dict]:
    with open(src_manifest, encoding="utf-8") as manifest_file:
        return [json.loads(line) for line in manifest_file if line.strip()]


def _write_subset_files(
    records: list[dict],
    dest_manifest: str,
    dest_evalset: str,
    dataset_name: str,
    audio_dir: str = "/",
    tokenizer_names: Optional[Sequence[str]] = None,
) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(dest_manifest)) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(dest_evalset)) or ".", exist_ok=True)
    with open(dest_manifest, "w", encoding="utf-8") as manifest_file:
        for record in records:
            manifest_file.write(json.dumps(record, ensure_ascii=False) + "\n")
    entry: dict = {"manifest_path": os.path.abspath(dest_manifest), "audio_dir": audio_dir}
    if tokenizer_names:
        entry["tokenizer_names"] = list(tokenizer_names)
    evalset = {dataset_name: entry}
    with open(dest_evalset, "w", encoding="utf-8") as evalset_file:
        json.dump(evalset, evalset_file)
    return dataset_name


def write_ci_longform_subset(
    src_manifest: str,
    dest_manifest: str,
    dest_evalset: str,
    dataset_name: str = "an4_val_ci_longform_ci",
    min_words: int = MIN_WORDS,
) -> str:
    """Shorten every longform passage while preserving all manifest rows and speakers."""
    records = _read_manifest_records(src_manifest)
    if not records:
        raise ValueError(f"Longform manifest {src_manifest} is empty.")
    updated: list[dict] = []
    shortened_any = False
    for record in records:
        if len(_longest_text(record).split()) >= min_words:
            updated.append(apply_shortening(record, min_words=min_words))
            shortened_any = True
        else:
            updated.append(dict(record))
    if not shortened_any:
        longest = select_longform_record(records)
        longest_idx = records.index(longest)
        updated[longest_idx] = apply_shortening(longest, min_words=min_words)
    return _write_subset_files(updated, dest_manifest, dest_evalset, dataset_name=dataset_name)


def write_ci_slice_subset(
    src_manifest: str,
    dest_manifest: str,
    dest_evalset: str,
    start: int = 32,
    count: int = 16,
    step: int = 1,
    dataset_name: str = "an4_val_ci_subset",
    tokenizer_names: Optional[Sequence[str]] = None,
) -> str:
    """Write a deterministic strided slice ``records[start::step][:count]`` and an evalset JSON pointing at it."""
    if start < 0 or count <= 0 or step <= 0:
        raise ValueError(
            f"Expected start >= 0, count > 0, and step > 0, got start={start}, count={count}, step={step}."
        )
    records = _read_manifest_records(src_manifest)
    sliced = records[start::step][:count]
    if not sliced:
        raise ValueError(f"Slice [{start}::{step}][:{count}] of {src_manifest} ({len(records)} records) is empty.")
    return _write_subset_files(
        sliced,
        dest_manifest,
        dest_evalset,
        dataset_name=dataset_name,
        tokenizer_names=tokenizer_names,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("longform", "slice"), default="longform")
    parser.add_argument("--src", required=True, help="Source manifest (JSONL).")
    parser.add_argument("--manifest", required=True, help="Destination subset manifest.")
    parser.add_argument("--evalset", required=True, help="Destination evalset JSON.")
    parser.add_argument("--dataset_name", default=None, help="Optional dataset key written into the evalset JSON.")
    parser.add_argument("--start", type=int, default=32, help="Start record index for --mode slice.")
    parser.add_argument("--count", type=int, default=16, help="Number of records for --mode slice.")
    parser.add_argument("--step", type=int, default=1, help="Stride between selected records for --mode slice.")
    parser.add_argument(
        "--tokenizer_names", nargs="*", default=None, help="Optional tokenizer_names evalset override."
    )
    args = parser.parse_args()

    if args.mode == "longform":
        dataset_name = write_ci_longform_subset(
            args.src,
            args.manifest,
            args.evalset,
            dataset_name=args.dataset_name or "an4_val_ci_longform_ci",
        )
    else:
        dataset_name = write_ci_slice_subset(
            args.src,
            args.manifest,
            args.evalset,
            start=args.start,
            count=args.count,
            step=args.step,
            dataset_name=args.dataset_name or "an4_val_ci_subset",
            tokenizer_names=args.tokenizer_names,
        )
    print(dataset_name)


if __name__ == "__main__":
    main()
