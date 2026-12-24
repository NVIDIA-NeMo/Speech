# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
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

import gc

import pytest

from nemo.utils.gc_utils import disable_gc


@pytest.mark.unit
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("fails", [False, True])
def test_disable_gc_restores_prior_setting(enabled, fails):
    previous = gc.isenabled()
    (gc.enable if enabled else gc.disable)()
    try:
        if fails:
            with pytest.raises(ValueError, match="body failed"), disable_gc():
                assert not gc.isenabled()
                raise ValueError("body failed")
        else:
            with disable_gc():
                assert not gc.isenabled()
        assert gc.isenabled() == enabled
    finally:
        (gc.enable if previous else gc.disable)()


@pytest.mark.unit
@pytest.mark.parametrize("enabled", [False, True])
def test_disable_gc_inner_failure_keeps_outer_scope_paused(enabled):
    previous = gc.isenabled()
    (gc.enable if enabled else gc.disable)()
    try:
        with disable_gc():
            with pytest.raises(ValueError, match="inner failed"), disable_gc():
                assert not gc.isenabled()
                raise ValueError("inner failed")
            assert not gc.isenabled()
        assert gc.isenabled() == enabled
    finally:
        (gc.enable if previous else gc.disable)()
