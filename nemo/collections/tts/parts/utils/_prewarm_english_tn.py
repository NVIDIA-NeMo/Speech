# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Populate the English text normalization cache without importing the TTS collection."""

import sys
from pathlib import Path

from filelock import FileLock


def main(cache_dir: Path) -> None:
    """Compile the cased English normalization grammars into the given cache directory."""
    from nemo_text_processing.text_normalization.normalize import Normalizer

    with FileLock(str(cache_dir / "en.lock")):
        Normalizer(lang="en", input_case="cased", cache_dir=str(cache_dir))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
