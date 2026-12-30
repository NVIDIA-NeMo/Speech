# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check that the GPU ASR CI jobs cover every shard exactly once."""

import re
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


class TestASRGPUShards(unittest.TestCase):
    def test_matrix_covers_all_shards(self):
        workflow = yaml.safe_load((ROOT / ".github/workflows/cicd-main-speech.yml").read_text())
        jobs = workflow["jobs"]["unit-tests"]["strategy"]["matrix"]["include"]
        gpu_asr_jobs = [job for job in jobs if job["script"].startswith("L0_Unit_Tests_GPU_ASR_")]
        self.assertEqual(len(gpu_asr_jobs), 4)
        shards = []
        for job in gpu_asr_jobs:
            script = ROOT / "tests/functional_tests" / (job["script"] + ".sh")
            matches = re.findall(r"--shard-id=(\d+) --num-shards=(\d+)", script.read_text())
            self.assertEqual(len(matches), 1, str(script))
            shard_id, num_shards = map(int, matches[0])
            self.assertEqual(num_shards, len(gpu_asr_jobs), str(script))
            self.assertEqual(job["runner"], "${{ inputs.runner }}")
            self.assertEqual(job["timeout"], gpu_asr_jobs[0]["timeout"])
            shards.append(shard_id)
        self.assertEqual(sorted(shards), list(range(len(gpu_asr_jobs))))


if __name__ == "__main__":
    unittest.main()
