# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

import json

import numpy as np
import pytest
import torch

from examples.speaker_tasks.recognition.extract_speaker_embeddings import get_embeddings


class StubSpeakerModel:
    """Returns fixed embeddings in place of a real speaker model."""

    def __init__(self, embeddings):
        self.embeddings = embeddings

    def batch_inference(self, manifest_file, batch_size=1, device='cpu'):
        return self.embeddings, None, None, None


@pytest.mark.unit
def test_saved_embeddings_load_with_weights_only(tmp_path):
    manifest = tmp_path / "manifest.json"
    entries = [{"audio_filepath": f"/data/id{i}/video/utt.wav"} for i in range(2)]
    manifest.write_text("\n".join(json.dumps(entry) for entry in entries), encoding="utf-8")
    model = StubSpeakerModel([np.array([1.0, 0.0], dtype=np.float32), np.array([0.0, 1.0], dtype=np.float32)])

    get_embeddings(model, str(manifest), embedding_dir=str(tmp_path), device='cpu')

    embeddings = torch.load(tmp_path / "embeddings" / "manifest_embeddings.pt", weights_only=True)
    value = 0.5**0.5
    assert set(embeddings) == {"id0@video@utt.wav", "id1@video@utt.wav"}
    torch.testing.assert_close(embeddings["id0@video@utt.wav"], torch.tensor([value, -value]))
    torch.testing.assert_close(embeddings["id1@video@utt.wav"], torch.tensor([-value, value]))
