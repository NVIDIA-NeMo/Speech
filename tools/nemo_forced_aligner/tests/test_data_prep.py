# SPDX-FileCopyrightText: Copyright (c) 2023, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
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

from pathlib import Path

import pytest


@pytest.mark.parametrize('encoding', ['utf-8', 'utf-8-sig'])
def test_manifest_validation(tmp_path, monkeypatch, encoding):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3]))
    from tools.nemo_forced_aligner.utils.data_prep import (
        get_batch_starts_ends,
        is_entry_in_all_lines,
        is_entry_in_any_lines,
    )

    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text('{"audio_filepath":"clip.wav","text":"hello"}\n', encoding=encoding)

    assert is_entry_in_all_lines(manifest, "audio_filepath")
    assert is_entry_in_any_lines(manifest, "text")
    assert get_batch_starts_ends(manifest, batch_size=1) == ([0], [1])
