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
import tempfile
from pathlib import Path

from lhotse import CutSet, Recording
from lhotse.array import Array, TemporalArray


def as_indexed_cutset(cuts: CutSet, directory) -> CutSet:
    """Save ``cuts`` as an indexed Shar in a new subdirectory of ``directory`` and open it lazily.

    Lhotse checkpoints samplers only over indexed lazy inputs, so stateful-loader tests cannot use eager CutSets.
    Shar stores in-memory audio and custom arrays in its tar shards; the fields to write are taken from the first cut.
    Features are left as references in the cut manifest.
    """
    first = next(iter(cuts))
    fields = {}
    if first.has_recording:
        fields["recording"] = "wav"
    for name, value in (first.custom or {}).items():
        if isinstance(value, Recording):
            fields[name] = "wav"
        elif isinstance(value, (Array, TemporalArray)):
            fields[name] = "numpy"
    out_dir = Path(tempfile.mkdtemp(dir=directory))
    cuts.to_shar(out_dir, fields=fields, shard_size=None, compress_jsonl=False, create_index=True)
    return CutSet.from_shar(in_dir=out_dir, indexed=True)
