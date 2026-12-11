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
source tests/functional_tests/_gpu_unit_test_selection.sh
python -c "from nemo.collections.asr.models import ASRModel" && NEMO_NUMBA_MINVER=0.53 CUDA_VISIBLE_DEVICES=0 coverage run -a --data-file=/workspace/.coverage --source=/workspace/ -m pytest \
    tests/collections/asr \
    --shard-id=0 --num-shards=3 \
    "${GPU_TEST_SELECTION[@]}" --with_downloads

# The run above sees one GPU. The tests of a device that is not current need a second one,
# and a runner without it fails here instead of skipping.
CUDA_VISIBLE_DEVICES=0,1 python -c "import torch; assert torch.cuda.device_count() >= 2, torch.cuda.device_count()"
NEMO_NUMBA_MINVER=0.53 CUDA_VISIBLE_DEVICES=0,1 coverage run -a --data-file=/workspace/.coverage --source=/workspace/ -m pytest \
    tests/collections/asr/test_packed_depthwise_conv.py \
    tests/collections/asr/test_activation_dropout.py \
    -k on_a_device_that_is_not_current \
    "${GPU_TEST_SELECTION[@]}" --with_downloads
