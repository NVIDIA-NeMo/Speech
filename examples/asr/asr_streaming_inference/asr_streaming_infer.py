# SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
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

"""
This script serves as the entry point for local ASR inference, supporting buffered CTC/RNNT/TDT and cache-aware CTC/RNNT inference.

The script performs the following steps:
    (1) Accepts as input a single audio file, a directory of audio files, or a manifest file.
        - Note: Input audio files must be 16 kHz, mono-channel WAV files.
    (2) Creates a pipeline object to perform inference.
    (3) Runs inference on the input audio files.
    (4) Writes the transcriptions to an output json/jsonl file. Word/Segment level output is written to a separate JSON file.

For cache-aware streaming, pass ``asr.use_cuda_graphs=true`` to enable encoder CUDA graphs.

Example usage:
python asr_streaming_infer.py \
        --config-path=../conf/asr_streaming_inference/ \
        --config-name=config.yaml \
        audio_file=<path to audio file, directory of audio files, or manifest file> \
        output_filename=<path to output jsonfile> \
        lang=en \
        enable_itn=False \
        enable_nmt=False \
        asr_output_granularity=segment \
        ...
        # See ../conf/asr_streaming_inference/*.yaml for all available options

Note:
    The output file is a json file with the following structure:
    {"audio_filepath": "path/to/audio/file", "text": "transcription of the audio file", "json_filepath": "path/to/json/file"}
    The JSON file is named after the audio file. Repeated names get a numeric suffix, e.g. `001.json` and `001_1.json`.
"""


import hydra

from nemo.collections.asr.inference.factory.pipeline_builder import PipelineBuilder

from nemo.collections.asr.inference.utils.audio_io import read_audio
from nemo.collections.asr.inference.utils.manifest_io import calculate_duration, dump_output, prepare_audio_data
from nemo.collections.asr.inference.utils.pipeline_eval import (
    calculate_asr_laal,
    calculate_translation_laal,
    evaluate_pipeline,
)
from nemo.collections.asr.inference.utils.progressbar import TQDMProgressBar

from nemo.utils import logging
from nemo.utils.timers import SimpleTimer

# disable nemo_text_processing logging
try:
    from nemo_text_processing.utils import logger as nemo_text_logger

    nemo_text_logger.propagate = False
except ImportError:
    # NB: nemo_text_processing requires pynini, which is tricky to install on MacOS
    # since nemo_text_processing is not necessary for ASR, wrap the import
    logging.warning("NeMo text processing library is unavailable.")


@hydra.main(version_base=None)
def main(cfg):

    # Set the logging level
    logging.setLevel(cfg.log_level)
    if cfg.run_steps < 1:
        raise ValueError("run_steps must be at least 1")

    # Reading audio filepaths
    audio_filepaths, manifest, options, filepath_order = prepare_audio_data(
        cfg.audio_file,
        per_stream_biasing_defaults=cfg.asr.get("per_stream_biasing_defaults", None),
        sort_by_duration=True,
    )
    logging.info(f"Found {len(audio_filepaths)} audio files")
    if manifest:
        keys = list(manifest[0].keys())
        logging.info(f"Found {len(keys)} keys in the input manifest: {keys}")

    # Build the pipeline
    pipeline = PipelineBuilder.build_pipeline(cfg)

    # With preload_audio=true every file stays in host memory for the whole run, so RTFx excludes disk I/O.
    data_dur, durations = calculate_duration(audio_filepaths)
    audio_samples = None
    if cfg.get("preload_audio", False):
        needed_gib = data_dur * cfg.streaming.sample_rate * 4 / 1024**3  # mono float32 samples
        logging.info(f"Preloading {len(audio_filepaths)} audio files into host memory, about {needed_gib:.1f} GiB")
        audio_samples = [read_audio(path, target_sr=cfg.streaming.sample_rate, mono=True) for path in audio_filepaths]
    else:
        logging.warning(
            "RTFx measurement enabled, but preload_audio=false. RTFx includes disk I/O; "
            "set preload_audio=true to exclude it."
        )

    # Warmup and run the pipeline
    timer = SimpleTimer()
    measurements = []
    for run_step in range(cfg.warmup_steps + cfg.run_steps):
        if run_step < cfg.warmup_steps:
            logging.info(f"Running warmup step {run_step}")
        else:
            logging.info(f"Running inference step {run_step}")
        progress_bar = TQDMProgressBar()
        timer.reset()
        timer.start(device=pipeline.device)
        output = pipeline.run(audio_filepaths, progress_bar=progress_bar, options=options, audio_samples=audio_samples)
        timer.stop(pipeline.device)
        if run_step >= cfg.warmup_steps:
            measurements.append(timer.total_sec())

    # Calculate RTFx
    if cfg.warmup_steps == 0:
        logging.warning(
            "RTFx measurement enabled, but warmup_steps=0. At least one warmup step is recommended to measure RTFx."
        )
    exec_dur = sum(measurements) / len(measurements)
    rtfx = data_dur / exec_dur if exec_dur > 0 else float('inf')
    logging.info(f"RTFx: {rtfx:.2f} ({data_dur:.2f}s / {exec_dur:.2f}s)")

    # Calculate ASR LAAL
    asr_laal = calculate_asr_laal(output, durations, manifest, cfg)
    if asr_laal is not None:
        logging.info(f"ASR LAAL: {asr_laal:.2f}ms")

    # Calculate Translation LAAL
    st_laal = calculate_translation_laal(output, durations, manifest, cfg)
    if st_laal is not None:
        logging.info(f"ST LAAL: {st_laal:.2f}ms")

    # Dump the transcriptions to a output file
    dump_output(
        output=output,
        output_filename=cfg.output_filename,
        output_dir=cfg.output_dir,
        manifest=manifest,
        filepath_order=filepath_order,
    )

    # Evaluate the pipeline
    evaluate_pipeline(cfg.output_filename, cfg)
    logging.info("Done!")


if __name__ == "__main__":
    main()
