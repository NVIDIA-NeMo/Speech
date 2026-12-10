# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Start the supported Omni CLI after installing narrow release compatibility."""
from easymagpie_vllm_omni.compat_latest import install_omni_runtime_hooks, install_protocol_aliases

install_protocol_aliases()  # Also runs before unpickling spawned worker targets.
install_omni_runtime_hooks()


def main():
    install_protocol_aliases()
    from vllm_omni.entrypoints.cli.main import main as omni_main

    omni_main()


if __name__ == '__main__':
    main()
