# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fast deflate preserves standard-client payloads, context and fragments."""
import builtins
import json
import zlib

import pytest
from easymagpie_vllm_omni.ws_compression_backend import install_fast_compression


def test_disabled_backend_preserves_existing_compressor(monkeypatch):
    from websockets.extensions import permessage_deflate

    before = permessage_deflate.zlib
    monkeypatch.setenv('EASYMAGPIE_WS_ZLIB_NG', '0')
    install_fast_compression()
    assert permessage_deflate.zlib is before


def test_optional_dependency_fallback_and_explicit_requirement(monkeypatch):
    original = builtins.__import__

    def without_optional(name, *args, **kwargs):
        if name == 'zlib_ng':
            raise ImportError('Optional backend unavailable')
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', without_optional)
    monkeypatch.setenv('EASYMAGPIE_WS_ZLIB_NG', 'auto')
    install_fast_compression()
    monkeypatch.setenv('EASYMAGPIE_WS_ZLIB_NG', '1')
    with pytest.raises(RuntimeError, match='fast-inference'):
        install_fast_compression()


def test_standard_deflate_interoperability_context_and_fragments(monkeypatch):
    pytest.importorskip('zlib_ng')
    from websockets.extensions import permessage_deflate
    from websockets.frames import Frame, Opcode

    monkeypatch.setattr(permessage_deflate, 'zlib', zlib)
    monkeypatch.setenv('EASYMAGPIE_WS_ZLIB_NG', '1')
    install_fast_compression()
    backend = permessage_deflate.zlib
    install_fast_compression()
    assert permessage_deflate.zlib is backend
    extension = permessage_deflate.PerMessageDeflate(False, False, 12, 12, compress_settings={'memLevel': 5})
    decoder = zlib.decompressobj(wbits=-12)
    encoder = zlib.compressobj(wbits=-12, memLevel=5)
    payloads = [b'', json.dumps({'words': ['one', 'two', 'three'], 'start': 0.16}).encode(), bytes(range(256)) * 128]
    for payload in payloads * 3:
        wire = extension.encode(Frame(Opcode.BINARY, payload))
        assert wire.rsv1
        assert decoder.decompress(bytes(wire.data) + b'\x00\x00\xff\xff') == payload
        wire_data = encoder.compress(payload) + encoder.flush(zlib.Z_SYNC_FLUSH)
        decoded = extension.decode(Frame(Opcode.BINARY, wire_data[:-4], rsv1=True), max_size=1 << 20)
        assert decoded.data == payload
    first = extension.encode(Frame(Opcode.BINARY, payloads[-1][:123], fin=False))
    last = extension.encode(Frame(Opcode.CONT, payloads[-1][123:], fin=True))
    assert first.rsv1 and not last.rsv1
    assert decoder.decompress(first.data) + decoder.decompress(bytes(last.data) + b'\x00\x00\xff\xff') == payloads[-1]
