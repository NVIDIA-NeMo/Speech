# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Optional lossless deflate backend; leave negotiated compression unchanged."""
import os


def install_fast_compression():
    choice = os.environ.get('EASYMAGPIE_WS_ZLIB_NG', '0')
    if choice not in ('1', 'auto'):
        return
    try:
        from zlib_ng import zlib_ng
    except ImportError:
        if choice == '1':
            raise RuntimeError('Install the fast-inference extra or set EASYMAGPIE_WS_ZLIB_NG=auto or 0') from None
        return
    from websockets.extensions import permessage_deflate

    if permessage_deflate.zlib is zlib_ng:
        return
    permessage_deflate.zlib = zlib_ng
    print('EASYMAGPIE_COMPRESSION_BACKEND zlib_ng', flush=True)
