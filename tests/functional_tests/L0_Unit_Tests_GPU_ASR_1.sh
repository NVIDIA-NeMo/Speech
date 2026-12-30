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
NEMO_NUMBA_MINVER=0.53 CUDA_VISIBLE_DEVICES=0 coverage run -a --data-file=/workspace/.coverage --source=/workspace/ -m pytest \
    tests/collections/asr \
    --shard-id=0 --num-shards=4 \
    "${GPU_TEST_SELECTION[@]}" --with_downloads

# The regular ASR and common passes expose one GPU. Require both devices
# and NCCL here so the distributed tests cannot silently skip.
CUDA_VISIBLE_DEVICES=0,1 python - <<'PYTHON'
import torch

if torch.cuda.device_count() < 2 or not torch.distributed.is_nccl_available():
    raise SystemExit("The two-GPU test pass requires two visible CUDA devices and NCCL.")
PYTHON
NEMO_NUMBA_MINVER=0.53 CUDA_VISIBLE_DEVICES=0,1 coverage run -a --data-file=/workspace/.coverage --source=/workspace/ -m pytest \
    tests/collections/asr/test_packed_depthwise_conv.py::TestPackedDepthwiseConvKernel::test_runs_on_a_device_that_is_not_current \
    tests/collections/asr/test_activation_dropout.py::TestActivationDropoutDevice::test_on_a_device_that_is_not_current \
    tests/collections/common/data/lhotse/test_broadcasting.py::test_nccl_device_tensor_broadcast_and_source_errors \
    "${GPU_TEST_SELECTION[@]}" --with_downloads
