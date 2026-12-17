# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Start the supported Omni CLI after installing narrow release compatibility."""
import sys

from easymagpie_vllm_omni.compat_latest import install_omni_runtime_hooks, install_protocol_aliases
from easymagpie_vllm_omni.serving_defaults import configure_supported_runtime, prepare_serve_arguments

configure_supported_runtime()
install_protocol_aliases()  # Also runs before unpickling spawned worker targets.
install_omni_runtime_hooks()


def main():
    sys.argv[1:] = prepare_serve_arguments(sys.argv[1:])
    install_protocol_aliases()
    from vllm_omni.entrypoints.cli.main import main as omni_main

    omni_main()


if __name__ == '__main__':
    main()
