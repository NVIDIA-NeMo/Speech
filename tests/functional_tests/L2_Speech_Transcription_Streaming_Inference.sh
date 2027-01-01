# SPDX-FileCopyrightText: Copyright (c) 2020-2025, NVIDIA CORPORATION & AFFILIATES.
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
set -e
source "$(dirname "${BASH_SOURCE[0]}")/_fast_triton_env.sh"

# Run all 4 streaming inference pipelines (buffered/cache_aware x CTC/RNNT) in one Python process
# so NeMo imports once instead of 4x sequential startups; size streaming buffers to fit the 9-file subset.
coverage run -a --data-file=/workspace/.coverage --source=/workspace/nemo \
    tests/functional_tests/_run_asr_streaming_suite.py streaming_pipeline \
    --config-dir="examples/asr/conf/asr_streaming_inference" \
    -- \
    --config-name=buffered_ctc.yaml \
    audio_file="/home/TestData/an4_transcribe/test_subset/" \
    output_filename="/tmp/buffered_ctc_test_res.json" \
    output_dir="/tmp/buffered_ctc_test_dir" \
    streaming.batch_size=16 \
    lang=en \
    enable_itn=False \
    enable_nmt=False \
    asr_output_granularity=segment \
    -- \
    --config-name=buffered_rnnt.yaml \
    asr.model_name="/home/TestData/asr/stt_en_fastconformer_transducer_large.nemo" \
    audio_file="/home/TestData/an4_transcribe/test_subset/" \
    output_filename="/tmp/buffered_rnnt_test_res.json" \
    output_dir="/tmp/buffered_rnnt_test_dir" \
    streaming.batch_size=16 \
    lang=en \
    enable_itn=False \
    enable_nmt=False \
    asr_output_granularity=segment \
    -- \
    --config-name=cache_aware_ctc.yaml \
    audio_file="/home/TestData/an4_transcribe/test_subset/" \
    output_filename="/tmp/cache_aware_ctc_test_res.json" \
    output_dir="/tmp/cache_aware_ctc_test_dir" \
    streaming.batch_size=16 \
    streaming.num_slots=16 \
    lang=en \
    enable_itn=False \
    enable_nmt=False \
    asr_output_granularity=segment \
    -- \
    --config-name=cache_aware_rnnt.yaml \
    audio_file="/home/TestData/an4_transcribe/test_subset/" \
    output_filename="/tmp/cache_aware_rnnt_test_res.json" \
    output_dir="/tmp/cache_aware_rnnt_test_dir" \
    streaming.batch_size=16 \
    streaming.num_slots=16 \
    lang=en \
    enable_itn=False \
    enable_nmt=False \
    asr_output_granularity=segment