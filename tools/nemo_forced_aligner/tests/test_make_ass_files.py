# SPDX-FileCopyrightText: Copyright (c) 2026, Mahmoud Segni. All rights reserved.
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

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.make_ass_files import rgb_list_to_hex_bgr, seconds_to_ass_format


@pytest.mark.parametrize(
    "seconds, expected",
    [
        (0, "00:00:00.00"),
        (59.99, "00:00:59.99"),
        # Rounding to centiseconds before splitting carries into the minute
        # instead of emitting the out-of-spec "60.00" seconds field.
        (59.996, "00:01:00.00"),
        (119.999, "00:02:00.00"),
        (3600.0, "01:00:00.00"),
        (3661.5, "01:01:01.50"),
        (7322.0, "02:02:02.00"),
    ],
)
def test_seconds_to_ass_format(seconds, expected):
    assert seconds_to_ass_format(seconds) == expected


@pytest.mark.parametrize(
    "rgb, expected",
    [
        ([0, 0, 0], "000000"),
        # The default text_being_spoken_rgb — previously emitted the 5-digit
        # "9ab39" because channels below 16 lost their leading zero.
        ([57, 171, 9], "09ab39"),
        # Previously "ff0ab" — a different color than the intended ff00ab.
        ([171, 0, 255], "ff00ab"),
        # Pure red in BGR order.
        ([255, 0, 0], "0000ff"),
        ([9, 171, 255], "ffab09"),
    ],
)
def test_rgb_list_to_hex_bgr(rgb, expected):
    assert rgb_list_to_hex_bgr(rgb) == expected
