# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fast UTF-8 serialization with the existing decoded JSON schema."""
import json

try:
    import orjson
except ImportError:
    orjson = None


def encode_alignment(event):
    if orjson is not None:
        return orjson.dumps(event, option=orjson.OPT_NON_STR_KEYS).decode('utf-8')
    return json.dumps(event, separators=(',', ':'), ensure_ascii=False)


async def send_alignment(websocket, event):
    await websocket.send_text(encode_alignment(event))
