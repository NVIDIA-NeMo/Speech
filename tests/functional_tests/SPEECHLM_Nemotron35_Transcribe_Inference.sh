# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

set -euo pipefail
source tests/functional_tests/_fast_triton_env.sh

scratch=$(mktemp -d "${NEMOTRON35_TEST_SCRATCH:-/tmp}/nemotron35-serving.XXXXXX")
trap 'rm -rf "$scratch"' EXIT
export NEMO_HOME="$scratch/cache"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_PLUGINS=nemo_speechlm
export VLLM_USE_V2_MODEL_RUNNER=0
# Run vLLM EngineCore in-process to avoid spawning two extra cold Python+CUDA child
# processes and to collect coverage across both standard and MTP decoding in one run.
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export CUDA_VISIBLE_DEVICES=0
export COVERAGE_FILE="${NEMOTRON35_COVERAGE_FILE:-/workspace/.coverage}"

# Stage the fixture once so the engine and draft workers do their reads on local disk.
cp -r "${NEMOTRON35_SERVING_FIXTURE:-/home/TestData/nemo-speech-ci-models/nemotron35-transcribe-ci-v1}" "$scratch/fixture"
export NEMOTRON35_SERVING_DIR="$scratch"
test_script=tests/functional_tests/nemotron35_transcribe_inference.py

echo "Standard + two-token MTP decoding"
NEMOTRON35_MTP=both coverage run --parallel-mode --source="$PWD/nemo" \
    -m pytest --noconftest -v "$test_script"
