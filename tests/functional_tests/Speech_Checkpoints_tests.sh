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

# Evaluate on a deterministic evenly-strided 384-utterance subset spanning all speakers/chapters of
# LibriSpeech dev-other (~6.8k words) to prevent 120-647s NFS I/O spikes under nightly CI contention
# while preserving real pretrained checkpoint restore, transcription, and WER tolerance validation.
SRC_MANIFEST="/home/TestData/librispeech/librivox-dev-other.json"
SUBSET_MANIFEST="/tmp/librivox-dev-other-subset.json"
python - "${SRC_MANIFEST}" "${SUBSET_MANIFEST}" <<'PY'
import json
from pathlib import Path
import sys

src = Path(sys.argv[1])
dst = Path(sys.argv[2])
target_samples = 384

with src.open() as f:
    entries = [json.loads(line) for line in f if line.strip()]

if len(entries) > target_samples:
    indices = [int(i * len(entries) / target_samples) for i in range(target_samples)]
    selected = [entries[idx] for idx in indices]
else:
    selected = entries

with dst.open("w") as f:
    for entry in selected:
        audio_path = Path(entry["audio_filepath"])
        if not audio_path.is_absolute():
            entry["audio_filepath"] = str((src.parent / audio_path).resolve())
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
PY

CUDA_VISIBLE_DEVICES=0 coverage run -a --data-file=/workspace/.coverage --source=/workspace/nemo examples/asr/speech_to_text_eval.py \
    pretrained_name=nvidia/stt_en_fastconformer_ctc_large \
    dataset_manifest="${SUBSET_MANIFEST}" \
    batch_size=64 \
    num_workers=4 \
    tolerance=0.055
