# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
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
# Sourced by the L0_Unit_Tests_GPU_* scripts and the CI configure job.
#
# Pull requests run only `@pytest.mark.gpu` tests (every other test runs in L0_Unit_Tests_CPU_*), and skip slow
# `@pytest.mark.production_kernel` tests only when a complete PR-vs-base diff confirms no Triton kernel files changed
# (or `RUN_PRODUCTION_KERNEL_TESTS=0` was computed by CI from a full checkout). Whenever that comparison is unavailable
# or `RUN_PRODUCTION_KERNEL_TESTS=1` is set, `production_kernel` tests stay enabled (fail-closed).
# The scheduled (nightly) run executes the whole unit-test suite on GPU (including `production_kernel`) and fails if
# a test allocates CUDA memory without `@pytest.mark.gpu` (`--check-gpu-markers`).
_gpu_unit_test_triton_unchanged() {
    command -v git >/dev/null 2>&1 || return 1
    local git_cmd=(git -c safe.directory='*')
    "${git_cmd[@]}" rev-parse --is-inside-work-tree >/dev/null 2>&1 || return 1

    local base_ref=""
    if [[ -n "${CI_BASE_SHA:-}" ]]; then
        base_ref="${CI_BASE_SHA}"
    elif [[ -n "${GITHUB_BASE_REF:-}" ]]; then
        base_ref="origin/${GITHUB_BASE_REF}"
    else
        "${git_cmd[@]}" rev-parse --verify --quiet "origin/main^{commit}" >/dev/null || return 1
        local head_sha main_sha
        head_sha=$("${git_cmd[@]}" rev-parse HEAD 2>/dev/null) || return 1
        main_sha=$("${git_cmd[@]}" rev-parse "origin/main^{commit}" 2>/dev/null) || return 1
        [[ "${head_sha}" != "${main_sha}" ]] || return 1
        base_ref="origin/main"
    fi

    "${git_cmd[@]}" rev-parse --verify --quiet "${base_ref}^{commit}" >/dev/null || return 1
    local merge_base
    merge_base=$("${git_cmd[@]}" merge-base "${base_ref}" HEAD 2>/dev/null) || return 1

    local changed
    changed=$("${git_cmd[@]}" diff --name-only "${merge_base}..HEAD" 2>/dev/null) || return 1

    local grep_status=0
    grep -Eq '(^|/)triton/|_triton\.py$' <<<"${changed}" || grep_status=$?
    # grep exits 1 when no Triton kernel files matched; any match (0) or error (>=2) fails closed.
    [[ "${grep_status}" -eq 1 ]]
}

if [[ "${CI_EVENT_NAME:-}" == "schedule" ]]; then
    GPU_TEST_SELECTION=(-m "not pleasefixme" --check-gpu-markers)
elif [[ "${RUN_PRODUCTION_KERNEL_TESTS:-}" == "1" ]]; then
    GPU_TEST_SELECTION=(-m "gpu and not pleasefixme")
elif [[ "${RUN_PRODUCTION_KERNEL_TESTS:-}" == "0" ]]; then
    GPU_TEST_SELECTION=(-m "gpu and not pleasefixme and not production_kernel")
elif [[ -z "${RUN_PRODUCTION_KERNEL_TESTS:-}" ]] && _gpu_unit_test_triton_unchanged; then
    GPU_TEST_SELECTION=(-m "gpu and not pleasefixme and not production_kernel")
else
    GPU_TEST_SELECTION=(-m "gpu and not pleasefixme")
fi
unset -f _gpu_unit_test_triton_unchanged
