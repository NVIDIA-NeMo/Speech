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
"""Incremental text input for EasyMagpieTTS."""
from __future__ import annotations

import asyncio
import copy
from typing import Any, cast

from vllm.engine.protocol import StreamingInput


# Segment completion includes time spent queued behind other requests. Keep
# this comfortably above the multi-second queueing observed at concurrency 32,
# while still bounding a genuinely stalled engine request.
_DEFAULT_PACE_TIMEOUT_S = 30.0
_QUEUE_DEPTH = 8
_DONE = object()


def _sampling_params_with_max_tokens(params: Any, max_tokens: int) -> Any:
    cloned = copy.deepcopy(params)
    cloned.max_tokens = max(1, int(max_tokens))
    return cloned


class EasyMagpieInputStream:
    """Turn queued text-token chunks into one resumable engine input stream."""

    def __init__(
        self,
        *,
        prefill_prompt: dict[str, Any],
        sampling_params: Any,
        text_eos_id: int,
        max_new_tokens: int,
        pace_timeout_s: float = _DEFAULT_PACE_TIMEOUT_S,
        text_prefill_num: int = 0,
        queue_depth: int = _QUEUE_DEPTH,
        coalesce_queued_tokens: bool = True,
    ) -> None:
        self.prefill_prompt = prefill_prompt
        self.sampling_params = sampling_params
        self.text_eos_id = int(text_eos_id)
        self.max_new_tokens = max(1, int(max_new_tokens))
        self.text_prefill_num = max(0, int(text_prefill_num))
        self.pace_timeout_s = max(0.0, float(pace_timeout_s))
        self.coalesce_queued_tokens = coalesce_queued_tokens
        self._input_queue: asyncio.Queue[list[int] | object] = asyncio.Queue(maxsize=max(1, queue_depth))
        self._segment_completions: asyncio.Queue[None] = asyncio.Queue()
        self._finished = False
        self._received_first_update = False
        self._pending_first_tokens: list[int] = []
        self.observed_output_frames = 0

    @property
    def finished(self) -> bool:
        return self._finished

    async def put_tokens(self, token_ids: list[int]) -> None:
        if self._finished:
            raise RuntimeError("Cannot append tokens after input.done")
        if not token_ids:
            return
        normalized = [int(token_id) for token_id in token_ids]
        if not self._received_first_update:
            self._pending_first_tokens.extend(normalized)
            if len(self._pending_first_tokens) < self.text_prefill_num:
                return
            normalized = self._pending_first_tokens
            self._pending_first_tokens = []
        await self._input_queue.put(normalized)
        self._received_first_update = True

    async def finish(self) -> None:
        if not self._finished:
            if self._pending_first_tokens:
                raise ValueError(
                    f"first input update must contain at least {self.text_prefill_num} text tokens; "
                    f"received {len(self._pending_first_tokens)}"
                )
            self._finished = True
            await self._input_queue.put(_DONE)

    def observe_output(self, output: Any) -> None:
        """Track generated frames and release the next text update at segment completion."""
        if getattr(output, "stage_id", None) != 0:
            return
        outputs = getattr(output, "outputs", None) or []
        if not outputs:
            return
        token_ids = getattr(outputs[0], "token_ids", None) or []
        finish_reason = getattr(outputs[0], "finish_reason", None)
        self.observed_output_frames += len(token_ids)
        if finish_reason is not None:
            self._segment_completions.put_nowait(None)

    async def _wait_for_segment_completion(self) -> None:
        if self.pace_timeout_s <= 0:
            return
        try:
            await asyncio.wait_for(self._segment_completions.get(), timeout=self.pace_timeout_s)
        except asyncio.TimeoutError as error:
            raise TimeoutError("Timed out waiting for stage-0 segment completion") from error

    def _accumulate_queued_tokens(self, token_ids: list[int]) -> tuple[list[int], bool]:
        """Coalesce text received while stage 0 was producing prior frames."""
        if not self.coalesce_queued_tokens:
            return token_ids, False
        done = False
        while not self._input_queue.empty():
            item = self._input_queue.get_nowait()
            if item is _DONE:
                done = True
                break
            token_ids.extend(cast(list[int], item))
        return token_ids, done

    async def inputs(self):
        """Yield token-bearing prefill, updates, EOS, then the acoustic tail."""
        first_item = await self._input_queue.get()
        if first_item is _DONE:
            return
        # Cumulative index of the next text id in the model's buffer. Each segment
        # is tagged with the absolute ``text_token_start`` of its first id so the
        # model absorbs it exactly once regardless of async segment lookahead (see
        # EasyMagpieTTSForConditionalGeneration._preprocess_decode).
        text_token_start = 0

        first_token_ids = cast(list[int], first_item)
        first_prompt = copy.deepcopy(self.prefill_prompt)
        first_info = first_prompt.setdefault("additional_information", {})
        first_info["text_token"] = first_token_ids
        first_info["text_token_start"] = text_token_start
        if self.text_prefill_num:
            first_info["text_prefill_num"] = self.text_prefill_num
            first_info["prefill_text_tokens"] = first_token_ids[: self.text_prefill_num]
            first_required_frames = 1 + len(first_token_ids) - self.text_prefill_num
        else:
            first_required_frames = len(first_token_ids)
        yield StreamingInput(
            prompt=first_prompt,
            sampling_params=_sampling_params_with_max_tokens(self.sampling_params, first_required_frames),
        )
        text_token_start += len(first_token_ids)

        input_done = False
        while True:
            item = await self._input_queue.get()
            if item is _DONE:
                break
            token_ids = cast(list[int], item)
            await self._wait_for_segment_completion()
            token_ids, input_done = self._accumulate_queued_tokens(token_ids)
            if input_done:
                token_ids.append(self.text_eos_id)
            yield StreamingInput(
                prompt={
                    "prompt_token_ids": [0],
                    "additional_information": {"text_token": token_ids, "text_token_start": text_token_start},
                },
                sampling_params=_sampling_params_with_max_tokens(self.sampling_params, len(token_ids)),
            )
            text_token_start += len(token_ids)
            if input_done:
                break

        await self._wait_for_segment_completion()
        if not input_done:
            yield StreamingInput(
                prompt={
                    "prompt_token_ids": [0],
                    "additional_information": {
                        "text_token": [self.text_eos_id],
                        "text_token_start": text_token_start,
                    },
                },
                sampling_params=_sampling_params_with_max_tokens(self.sampling_params, 1),
            )
            text_token_start += 1
            await self._wait_for_segment_completion()

        tail_max_tokens = self.max_new_tokens - self.observed_output_frames
        yield StreamingInput(
            prompt={
                "prompt_token_ids": [0],
                "additional_information": {"text_token": []},
            },
            sampling_params=_sampling_params_with_max_tokens(
                self.sampling_params,
                tail_max_tokens,
            ),
        )
