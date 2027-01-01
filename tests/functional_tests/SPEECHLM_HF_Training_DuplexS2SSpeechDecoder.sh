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
source tests/functional_tests/_fast_triton_env.sh

# Run training (with end-of-training validation) and HF export in a single Python process.
torchrun --nproc-per-node 1 --no-python \
  coverage run -a --data-file=/workspace/.coverage --source=/workspace/nemo \
    tests/functional_tests/_run_speechlm_pipeline.py \
    --stage examples/speechlm2/s2s_duplex_speech_decoder_train.py \
      model.pretrained_llm=/home/TestData/speechlm/pretrained_models/TinyLlama--TinyLlama_v1.1 \
      model.pretrained_audio_codec=/home/TestData/speechlm/pretrained_models/Low_Frame-rate_Speech_Codec++_bf16_nodiscrim.nemo \
      model.pretrained_asr=/home/TestData/speechlm/pretrained_models/stt_en_fastconformer_hybrid_large_streaming_80ms.nemo \
      model.scoring_asr=/home/TestData/speechlm/pretrained_models/stt_en_fastconformer_transducer_large.nemo \
      data.train_ds.input_cfg.0.shar_path=/home/TestData/speechlm/lhotse/speechlm2/train_micro \
      data.train_ds.num_workers=0 \
      data.validation_ds.datasets.val_set_0.shar_path=/home/TestData/speechlm/lhotse/speechlm2/train_micro \
      trainer.devices=1 \
      trainer.max_steps=3 \
      trainer.num_sanity_val_steps=0 \
      trainer.val_check_interval=3 \
      trainer.limit_val_batches=1 \
      exp_manager.checkpoint_callback_params.save_top_k=0 \
      ++exp_manager.checkpoint_callback_params.save_weights_only=true \
    --stage-no-dist examples/speechlm2/to_hf.py \
      class_path=nemo.collections.speechlm2.models.DuplexS2SSpeechDecoderModel \
      ckpt_path=glob:s2s_sdv2_results/checkpoints/*last.ckpt \
      ckpt_config=s2s_sdv2_results/exp_config.yaml \
      output_dir=test_speechlm2_speech_decoder_hf_model
