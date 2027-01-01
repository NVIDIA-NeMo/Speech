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

SALM_EVAL_INPUTS=$(mktemp /tmp/salm_automodel_eval_inputs.XXXXXX.jsonl)
trap 'rm -f "$SALM_EVAL_INPUTS"' EXIT
python3 -c '
import gzip, json, os, sys
src_path, dst_path = sys.argv[1], sys.argv[2]
base_dir = os.path.dirname(os.path.abspath(src_path))
def resolve_sources(cut):
    for src in cut.get("recording", {}).get("sources", []):
        p = src.get("source", "")
        if p and not os.path.isabs(p):
            src["source"] = os.path.normpath(os.path.join(base_dir, p))
    for track in cut.get("tracks", []):
        if isinstance(track, dict) and isinstance(track.get("cut"), dict):
            resolve_sources(track["cut"])
with gzip.open(src_path, "rt", encoding="utf-8") as src, open(dst_path, "w", encoding="utf-8") as dst:
    for line in src.readlines()[-2:]:
        cut = json.loads(line)
        resolve_sources(cut)
        dst.write(json.dumps(cut) + "\n")
' /home/TestData/speechlm/lhotse/libri/librispeech_cuts_lower_dev-clean-2-first10.jsonl.gz "$SALM_EVAL_INPUTS"

# Run SALMAutomodel training -> HF export -> generation -> WER eval in a single Python process.
# The LLM is Qwen3 because Automodel's native Llama implementation has no generate().
torchrun --nproc-per-node 1 --no-python \
  coverage run -a --data-file=/workspace/.coverage --source=/workspace/nemo \
    tests/functional_tests/_run_speechlm_pipeline.py \
    --stage examples/speechlm2/salm_train.py --config-name=salm_automodel \
      model.pretrained_llm=/home/TestData/speechlm/pretrained_models/Qwen--Qwen3-1.7B \
      model.prompt_format=qwen \
      'model.audio_locator_tag="<|audioplaceholder|>"' \
      model.pretrained_asr=/home/TestData/speechlm/pretrained_models/canary-1b-flash.nemo \
      data.train_ds.input_cfg.0.cuts_path=/home/TestData/speechlm/lhotse/libri/librispeech_cuts_lower_train-clean-5.jsonl.gz \
      data.train_ds.num_workers=0 \
      data.validation_ds.datasets.val_set_0.input_cfg.0.cuts_path=/home/TestData/speechlm/lhotse/libri/librispeech_cuts_lower_dev-clean-2.jsonl.gz \
      trainer.devices=1 \
      trainer.strategy.ep_size=1 \
      trainer.max_steps=4 \
      trainer.num_sanity_val_steps=0 \
      trainer.val_check_interval=4 \
      trainer.limit_val_batches=1 \
      exp_manager.checkpoint_callback_params.save_top_k=0 \
    --stage-no-dist examples/speechlm2/to_hf.py \
      class_path=nemo.collections.speechlm2.models.SALMAutomodel \
      ckpt_path=glob:salm_results/checkpoints/*last.ckpt \
      ckpt_config=salm_results/exp_config.yaml \
      output_dir=test_salm_automodel_hf_model \
    --stage-no-dist examples/speechlm2/salm_generate.py \
      pretrained_name=test_salm_automodel_hf_model \
      inputs="$SALM_EVAL_INPUTS" \
      batch_size=2 \
      max_new_tokens=16 \
      output_manifest=generations_automodel.jsonl \
    --stage-no-dist examples/speechlm2/salm_eval.py \
      pretrained_name=test_salm_automodel_hf_model \
      inputs="$SALM_EVAL_INPUTS" \
      batch_size=2 \
      max_new_tokens=16 \
      output_manifest=generations_automodel_wer.jsonl

head generations_automodel.jsonl
head generations_automodel_wer.jsonl
