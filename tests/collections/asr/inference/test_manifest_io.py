# SPDX-FileCopyrightText: Copyright (c) 2027, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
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

from nemo.collections.asr.inference.utils.manifest_io import dump_output
from nemo.collections.asr.inference.utils.text_segment import TextSegment
from nemo.collections.asr.parts.utils.manifest_utils import read_manifest


class TestDumpOutput:
    @pytest.mark.unit
    def test_audio_files_with_the_same_name_keep_their_own_segments(self, tmp_path):
        texts = {"/data/spk1/001.wav": "yes", "/data/spk2/001.wav": "no", "/data/spk1/002.wav": "go"}

        records = _dump(list(texts.items()), tmp_path)

        segments = {record["audio_filepath"]: read_manifest(record["json_filepath"]) for record in records}
        assert segments == {
            path: [{"text": text, "start": 0.0, "end": 1.0, "conf": 0.5}] for path, text in texts.items()
        }

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "audio_filepaths, expected",
        [
            pytest.param(["/a/001.wav", "/a/002.wav"], ["001.json", "002.json"], id="unique_names"),
            pytest.param(
                ["/a/001.wav", "/b/001.wav", "/c/001.wav"], ["001.json", "001_1.json", "001_2.json"], id="same_name"
            ),
            pytest.param(
                ["/a/001.wav", "/b/001.wav", "/a/001_1.wav"],
                ["001.json", "001_2.json", "001_1.json"],
                id="suffix_used_by_another_audio_file",
            ),
            pytest.param(["/a/001.wav", "/a/001.flac"], ["001.json", "001_1.json"], id="same_name_other_format"),
            pytest.param(["/a/001.wav", "/a/001.wav"], ["001.json", "001_1.json"], id="same_audio_file_twice"),
        ],
    )
    def test_segment_file_names(self, tmp_path, audio_filepaths, expected):
        records = _dump([(path, "hi") for path in audio_filepaths], tmp_path)

        assert [Path(record["json_filepath"]).name for record in records] == expected


def _dump(streams: list[tuple[str, str]], tmp_path: Path) -> list[dict]:
    """Dump one segment for each (audio filepath, text) pair and return the records of the output manifest."""
    output = {
        stream_id: {
            "audio_filepath": audio_filepath,
            "text": text,
            "translation": "",
            "segments": [TextSegment(text=text, start=0.0, end=1.0, conf=0.5)],
        }
        for stream_id, (audio_filepath, text) in enumerate(streams)
    }
    dump_output(output, str(tmp_path / "output.json"), output_dir=str(tmp_path / "segments"))
    return read_manifest(tmp_path / "output.json")
