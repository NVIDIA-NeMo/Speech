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
set -euo pipefail

# Slice 16 real multi-word utterances (rows 32..47) for fast CI evaluation under 2 minutes while keeping
# full CER/SSIM quality targets intact; --disable_alternate_sv skips titanet_small only.
CI_SUBSET_DIR="$(mktemp -d)"
trap 'rm -rf "${CI_SUBSET_DIR}"' EXIT
python tests/functional_tests/_tts_longform_subset.py \
    --mode slice \
    --src /home/TestData/an4_dataset/an4_val_context_v1.json \
    --manifest "${CI_SUBSET_DIR}/manifest.json" \
    --evalset "${CI_SUBSET_DIR}/evalset.json" \
    --dataset_name an4_val_ci_subset \
    --start 32 \
    --count 16 >/dev/null

# Run ZeroShot inference+evaluation and the legacy-checkpoint smoke in one Python/NeMo process.
CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
coverage run -a --data-file=/workspace/.coverage --source=/workspace/nemo tests/functional_tests/_run_magpietts_zeroshot_ci.py \
    --deterministic \
    --codecmodel_path /home/TestData/tts/21fps_causal_codecmodel.nemo \
    --datasets_json_path "${CI_SUBSET_DIR}/evalset.json" \
    --datasets an4_val_ci_subset \
    --out_dir ./mp_zs_0 \
    --batch_size 8 \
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
    --cer_target 0.09 \
    --ssim_target 0.74 \
    --asr_model_name /home/TestData/tts/pretrained_models/parakeet-tdt-1.1b/parakeet-tdt-1.1b.nemo \
    --eou_model_name /home/TestData/tts/pretrained_models/wav2vec2-base-960h
