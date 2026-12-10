# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in compression level, preserving negotiated per-message-deflate settings."""
import atexit
import importlib
import json
import os
from functools import wraps
from pathlib import Path

_records = []
_last_condition = None
_registered = False


def _selection():
    path = os.environ.get('EASYMAGPIE_WS_COMPRESSION_LEVEL_FILE')
    if path:
        value = json.loads(Path(path).read_text())
    else:
        value = {'level': os.environ.get('EASYMAGPIE_WS_COMPRESSION_LEVEL', 'default'), 'condition': 'fixed'}
    raw = value['level']
    level = 'default' if raw in ['default', -1, '-1'] else int(raw)
    if level not in ['default', 3]:
        raise ValueError('Supported experiment levels: default or3')
    return level, value.get('condition', 'fixed')


def _save():
    path = os.environ.get('EASYMAGPIE_WS_COMPRESSION_STATS')
    if path and _records:
        p = Path(path + '.' + str(os.getpid()) + '.json')
        p.write_text(json.dumps(_records, indent=2))


def install_ws_compression():
    global _registered
    if not (
        os.environ.get('EASYMAGPIE_WS_COMPRESSION_LEVEL_FILE') or os.environ.get('EASYMAGPIE_WS_COMPRESSION_LEVEL')
    ):
        return
    from uvicorn.protocols.websockets.auto import AutoWebSocketsProtocol

    module = importlib.import_module(AutoWebSocketsProtocol.__module__)
    original = module.ServerPerMessageDeflateFactory
    if getattr(original, '_easymagpie_level_selection', False):
        return

    class SelectedDeflateFactory(original):
        _easymagpie_level_selection = True

        def __init__(self, *args, **kwargs):
            self._selected, self._condition = _selection()
            if self._selected != 'default':
                settings = dict(kwargs.get('compress_settings', args[4] if len(args) > 4 else None) or {})
                settings['level'] = self._selected
                if len(args) > 4:
                    args = (*args[:4], settings, *args[5:])
                else:
                    kwargs['compress_settings'] = settings
            super().__init__(*args, **kwargs)

        def process_request_params(self, *args, **kwargs):
            global _last_condition
            result = super().process_request_params(*args, **kwargs)
            extension = result[1]
            row = dict(
                level=self._selected,
                condition=self._condition,
                protocol=module.__name__,
                compress_settings=self.compress_settings,
                local_max_window_bits=extension.local_max_window_bits,
                remote_max_window_bits=extension.remote_max_window_bits,
                local_no_context_takeover=extension.local_no_context_takeover,
                remote_no_context_takeover=extension.remote_no_context_takeover,
            )
            _records.append(row)
            print('EASYMAGPIE_WS_COMPRESSION_NEGOTIATED', json.dumps(row), flush=True)
            return result

    module.ServerPerMessageDeflateFactory = SelectedDeflateFactory
    if not _registered:
        atexit.register(_save)
        _registered = True
