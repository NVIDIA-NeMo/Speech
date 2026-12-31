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

# Build a deterministic language-stratified subset (2 full batches of batch_size=8) so the test
# exercises multilingual cache-aware prompt streaming and multi-batch buffer reset in <100s.
SRC_MANIFEST="/home/TestData/asr/prompt_parakeet/multilingual_dev_target_lang_field.json"
SUBSET_MANIFEST="/tmp/multilingual_dev_target_lang_field_subset.json"
python - "${SRC_MANIFEST}" "${SUBSET_MANIFEST}" <<'PY'
from collections import defaultdict
import json
from pathlib import Path
import sys

src = Path(sys.argv[1])
dst = Path(sys.argv[2])
max_samples = 16

by_lang = defaultdict(list)
with src.open() as f:
    for idx, line in enumerate(f):
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        audio_path = Path(item["audio_filepath"])
        if not audio_path.is_absolute():
            item["audio_filepath"] = str((src.parent / audio_path).resolve())
        lang = item.get("target_lang") or item.get("lang") or "unknown"
        by_lang[lang].append((item.get("duration", float("inf")), idx, item))

for lang in by_lang:
    by_lang[lang].sort(key=lambda t: (t[0], t[1]))

selected = []
langs = list(by_lang.keys())
round_idx = 0
while len(selected) < max_samples:
    added = False
    for lang in langs:
        if round_idx < len(by_lang[lang]):
            selected.append(by_lang[lang][round_idx][2])
            added = True
            if len(selected) >= max_samples:
                break
    if not added:
        break
    round_idx += 1

with dst.open("w") as f:
    for item in selected:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")
PY

coverage run -a --data-file=/workspace/.coverage --source=/workspace/nemo examples/asr/asr_cache_aware_streaming/speech_to_text_cache_aware_streaming_infer.py \
    model_path="/home/TestData/asr/stt_ml_fastconformer_rnnt_xl_streaming_prompt.nemo" \
    dataset_manifest="${SUBSET_MANIFEST}" \
    output_path="/tmp/stt_cache_aware_streaming_prompt_test_res" \
    target_lang=auto \
    att_context_size="[56,0]" \
    decoder_type=rnnt \
    pad_and_drop_preencoded=true \
    batch_size=8 \
    strip_lang_tags=false
