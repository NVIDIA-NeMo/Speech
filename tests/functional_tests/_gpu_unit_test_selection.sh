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
# Sourced by the L0_Unit_Tests_GPU_* scripts.
#
# Pull requests run only `@pytest.mark.gpu` tests (every other test runs in L0_Unit_Tests_CPU_*), and skip slow
# `@pytest.mark.production_kernel` tests unless Triton kernels changed or `RUN_PRODUCTION_KERNEL_TESTS=1` is set.
# The scheduled (nightly) run executes the whole unit-test suite on GPU (including `production_kernel`) and fails if
# a test allocates CUDA memory without `@pytest.mark.gpu` (`--check-gpu-markers`).
_gpu_unit_test_triton_changed() {
    command -v git >/dev/null 2>&1 || return 1
    local git_cmd=(git -c safe.directory='*')
    "${git_cmd[@]}" rev-parse --is-inside-work-tree >/dev/null 2>&1 || return 1

    local changed=""
    if [[ -n "${GITHUB_BASE_REF:-}" ]] && "${git_cmd[@]}" rev-parse --verify --quiet "origin/${GITHUB_BASE_REF}^{commit}" >/dev/null; then
        if "${git_cmd[@]}" merge-base "origin/${GITHUB_BASE_REF}" HEAD >/dev/null 2>&1; then
            changed=$("${git_cmd[@]}" diff --name-only "origin/${GITHUB_BASE_REF}...HEAD" 2>/dev/null) || return 1
        else
            changed=$("${git_cmd[@]}" diff --name-only "origin/${GITHUB_BASE_REF}..HEAD" 2>/dev/null) || return 1
        fi
    elif [[ "${CI_EVENT_NAME:-}" == "push" ]] && "${git_cmd[@]}" rev-parse --verify --quiet "HEAD^1^{commit}" >/dev/null; then
        changed=$("${git_cmd[@]}" diff --name-only "HEAD^1..HEAD" 2>/dev/null) || return 1
    elif "${git_cmd[@]}" rev-parse --verify --quiet "origin/main^{commit}" >/dev/null \
        && [[ "$("${git_cmd[@]}" rev-parse HEAD 2>/dev/null)" != "$("${git_cmd[@]}" rev-parse origin/main 2>/dev/null)" ]] \
        && "${git_cmd[@]}" merge-base origin/main HEAD >/dev/null 2>&1; then
        changed=$("${git_cmd[@]}" diff --name-only "origin/main...HEAD" 2>/dev/null) || return 1
    elif "${git_cmd[@]}" rev-parse --verify --quiet "HEAD^1^{commit}" >/dev/null; then
        changed=$("${git_cmd[@]}" diff --name-only "HEAD^1..HEAD" 2>/dev/null) || return 1
    else
        return 1
    fi

    grep -Eq '(^|/)triton/' <<<"${changed}"
}

if [[ "${CI_EVENT_NAME:-}" == "schedule" ]]; then
    GPU_TEST_SELECTION=(-m "not pleasefixme" --check-gpu-markers)
elif [[ "${RUN_PRODUCTION_KERNEL_TESTS:-0}" == "1" ]] || _gpu_unit_test_triton_changed; then
    GPU_TEST_SELECTION=(-m "gpu and not pleasefixme")
else
    GPU_TEST_SELECTION=(-m "gpu and not pleasefixme and not production_kernel")
fi
unset -f _gpu_unit_test_triton_changed
