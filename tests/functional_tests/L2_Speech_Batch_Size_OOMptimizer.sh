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

# 1D bucketing
coverage run -a --data-file=/workspace/.coverage --source=/workspace/nemo scripts/speech_recognition/oomptimizer.py \
  -c /home/TestData/oomptimizer/fast-conformer_ctc_bpe.yaml \
  -m nemo.collections.asr.models.EncDecCTCModelBPE \
  -b "[5.0,10.0]" \
  -t 0.1
# 2D bucketing
coverage run -a --data-file=/workspace/.coverage --source=/workspace/nemo scripts/speech_recognition/oomptimizer.py \
  -c /home/TestData/oomptimizer/fast-conformer_ctc_bpe.yaml \
  -m nemo.collections.asr.models.EncDecCTCModelBPE \
  -b "[[5.0,30],[5.0,45],[10.0,57],[10.0,71]]" \
  -t 0.1
