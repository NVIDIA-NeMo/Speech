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
# Sourced by functional/nightly test scripts to skip Triton autotune benchmark sweeps across
# all child Python processes (coverage, torchrun, oomptimizer subprocesses) without modifying
# production Triton kernels.

export NEMO_CI_FAST_TRITON_AUTOTUNE=1
_NEMO_FAST_TRITON_SITE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/_fast_triton_site" && pwd)"
case ":${PYTHONPATH:-}:" in
  *":${_NEMO_FAST_TRITON_SITE_DIR}:"*) ;;
  *) export PYTHONPATH="${_NEMO_FAST_TRITON_SITE_DIR}${PYTHONPATH:+:${PYTHONPATH}}" ;;
esac
unset _NEMO_FAST_TRITON_SITE_DIR
