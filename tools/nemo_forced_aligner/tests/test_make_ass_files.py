# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "seconds, expected",
    [
        (0, "00:00:00.00"),
        (9.876, "00:00:09.88"),
        (59.99, "00:00:59.99"),
        (59.999, "00:01:00.00"),
        (3599.999, "01:00:00.00"),
        (3661.25, "01:01:01.25"),
    ],
)
def test_seconds_to_ass_format(seconds, expected, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from utils.make_ass_files import seconds_to_ass_format

    assert seconds_to_ass_format(seconds) == expected
