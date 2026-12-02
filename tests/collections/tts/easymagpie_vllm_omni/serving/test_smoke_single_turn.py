# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks for the baseline CLI; these do not claim GPU inference coverage."""
import importlib.util
import unittest
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[5] / "tools/easymagpie_vllm_omni/scripts/smoke_single_turn.py"
_SPEC = importlib.util.spec_from_file_location("smoke_single_turn", _SCRIPT)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)


class TestSingleTurnPrompt(unittest.TestCase):
    def test_existing_single_turn_protocol_has_no_audio_history(self):
        prompt = _MODULE.build_prompt("Hello.", "megan", "en", 12)
        self.assertEqual(prompt["prompt_token_ids"], [0] * 12)
        self.assertNotIn("multi_modal_data", prompt)
        self.assertEqual(prompt["additional_information"]["speaker_id"], "megan")
        self.assertEqual(prompt["additional_information"]["context_text"], "[EN]")
        self.assertEqual(prompt["additional_information"]["temperature"], 0.7)
        self.assertEqual(prompt["additional_information"]["top_k"], 80)

    def test_required_conditioning_is_validated(self):
        for values in [("", "megan", "en", 12), ("Hello", "", "en", 12), ("Hello", "megan", "", 12)]:
            with self.subTest(values=values), self.assertRaises(ValueError):
                _MODULE.build_prompt(*values)

    def test_prompt_must_have_conditioning_rows(self):
        with self.assertRaises(ValueError):
            _MODULE.build_prompt("Hello.", "megan", "en", 0)


if __name__ == "__main__":
    unittest.main()
