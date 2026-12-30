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
# Preserve all 6 manifest rows (short + longform mixed batch, speakers, and CER/SSIM targets intact) while
# shortening the longform passages to multi-chunk prefixes (>= 50 words); --disable_alternate_sv skips titanet_small only.
set -euo pipefail
LONGFORM_CI_DIR="$(mktemp -d)"
trap 'rm -rf "${LONGFORM_CI_DIR}"' EXIT
python tests/functional_tests/_tts_longform_subset.py \
    --mode longform \
    --src /home/TestData/an4_dataset/an4_val_context_v1_longform_tiny_normalized.json \
    --manifest "${LONGFORM_CI_DIR}/manifest.json" \
    --evalset "${LONGFORM_CI_DIR}/evalset.json" >/dev/null

CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
coverage run -a --data-file=/workspace/.coverage --source=/workspace/nemo examples/tts/magpietts_inference.py \
    --deterministic \
    --codecmodel_path /home/TestData/tts/21fps_causal_codecmodel.nemo \
    --datasets_json_path "${LONGFORM_CI_DIR}/evalset.json" \
    --datasets an4_val_ci_longform_ci \
    --out_dir ./mplf_zs_0 \
    --batch_size 6 \
    --use_cfg \
    --cfg_scale 2.5 \
    --num_repeats 1 \
    --temperature 0.6 \
    --nemo_files /home/TestData/tts/2602_MagpieTTS/feb26_Magpie-TTS-ML-V1--val_cer_gt=0.3258-step=1000.nemo \
    --apply_attention_prior \
    --apply_prior_to_layers "3,4,5,6,7,8,9" \
    --estimate_alignment_from_layers "3,4,5,6" \
    --use_local_transformer \
    --run_evaluation \
    --disable_alternate_sv \
    --clean_up_disk \
    --cer_target 0.02 \
    --ssim_target 0.44 \
    --asr_model_name /home/TestData/tts/pretrained_models/parakeet-tdt-1.1b/parakeet-tdt-1.1b.nemo \
    --eou_model_name /home/TestData/tts/pretrained_models/wav2vec2-base-960h
