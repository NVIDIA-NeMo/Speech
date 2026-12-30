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

# Keep the full dev-other evaluation and 4.5% WER gate intact; parallelize NFS audio loading and increase batch size.
CUDA_VISIBLE_DEVICES=0 coverage run -a --data-file=/workspace/.coverage --source=/workspace/nemo examples/asr/speech_to_text_eval.py \
    pretrained_name=nvidia/stt_en_fastconformer_ctc_large \
    dataset_manifest=/home/TestData/librispeech/librivox-dev-other.json \
    batch_size=128 \
    num_workers=4 \
    tolerance=0.045
