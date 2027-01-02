.. _asr-inference:

=========
Inference
=========

This page covers how to load ASR models and run inference in NeMo.


Loading Checkpoints
-------------------

**From a local file:**

.. code-block:: python

    import nemo.collections.asr as nemo_asr
    model = nemo_asr.models.ASRModel.restore_from("path/to/checkpoint.nemo")

**From HuggingFace:**

.. code-block:: python

    model = nemo_asr.models.ASRModel.from_pretrained("nvidia/parakeet-tdt-0.6b-v2")


Exporting ASR models to ONNX
----------------------------

Install the optional export packages alongside your ASR installation with
``pip install 'nemo_toolkit[asr,onnx]'``. In a source checkout, add ``--extra onnx``
to your usual ``uv sync`` command. For numerical verification with ``check_trace=True``,
install ``onnxruntime`` or ``onnxruntime-gpu``. Without a runtime, this option checks
the ONNX graph structure only.

NeMo uses the PyTorch Dynamo exporter with ONNX opset 18 by default.
Set ``onnx_opset_version`` to request a specific version. If Dynamo produces a different
opset, NeMo raises ``RuntimeError`` before saving the affected graph.
Use a separate model instance for deployment because export prepares modules in place.

.. note::

    NeMo Speech has dropped TorchScript support. PyTorch 2.16 removed ``torch.jit.script``.
    The export API no longer accepts ``.ts`` or ``.pt`` filenames.
    To migrate, load the original NeMo checkpoint and export it to ONNX.
    Training checkpoints are unaffected.

    Dynamo exports submodules inline. Leave ``export_modules_as_functions`` set to ``False``.
    For RNNT inference, replace the scripted loader with ``ONNXGreedyBatchedRNNTInfer``.
    For speaker diarization, remove ``clustering.parameters.export_script_module``
    or set it to ``False``.

Standalone RNN-T and TDT components
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For runtimes that load the encoder, LSTM prediction network and joiner separately,
export each component from an evaluation-mode model.

.. code-block:: python

    model.eval()
    model.encoder.export("encoder.onnx")
    model.decoder.export("decoder.onnx")
    model.joint.export("joiner.onnx")

The decoder takes token IDs, token lengths and two separate LSTM state tensors (hidden and cell).
Carry both returned states into the next decoding step. The joiner takes encoder and prediction
features in batch, channel, time order. For TDT, the last dimension of the logits also includes
the duration scores. Keep any external weights alongside the corresponding graph.


Cache-aware streaming Conformer RNN-T
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Load a cache-aware RNN-T checkpoint and enable its streaming interface before export.

.. code-block:: python

    model.eval()
    model.set_export_config({"cache_support": True})
    paths, _ = model.export("streaming.onnx", check_trace=True)
    encoder_path, decoder_joint_path = paths

The encoder consumes preprocessed features, their valid lengths, and three batch-first cache inputs
(``cache_last_channel``, ``cache_last_time``, ``cache_last_channel_len``). Initialize the caches to zero
for a new stream. Pass the three corresponding cache outputs to the next chunk in the same order.
Batch size and feature frame count can vary within the model's streaming constraints.
The attention context and convolution kernel determine cache capacities.
Keep each graph alongside its external ``.onnx.data`` weights, if present.
The offline RNNT greedy example does not manage streaming caches.

Offline Transformer encoder
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Export the encoder separately from the preprocessor and decoder.

.. code-block:: python

    model.eval()
    encoder = model.encoder
    encoder.set_max_audio_length(5000)
    encoder.export("encoder.onnx")

Set the maximum length to cover the longest feature sequence you need; the exported positional cache cannot grow later.
Batch size and sequence length may vary within that limit.

Inputs are ``audio_signal`` of shape ``(batch, features, frames)`` and int64 ``length`` of shape ``(batch,)``.
Outputs are ``outputs`` of shape ``(batch, channels, encoded_frames)`` and int64 ``encoded_lengths``.

Export uses scaled dot-product attention with the encoder's weights, positional encodings and masks.
Ordinary training and inference retain FlexAttention.
Check outputs, lengths and transcripts with your intended runtime and precision, since rounding can affect recognition.

Preprocessing, decoding, streaming caches and ``bypass_pre_encode`` are outside this interface.
For RNNT/TDT, ``model.export("model.onnx")`` exports the encoder and combined prediction/joint network separately.
Keep each exported ``.onnx`` file alongside its external ``.onnx.data`` weights, if present.
The RNNT greedy loader expects the blank token last. TDT decoding also requires the duration outputs.


Building a TensorRT Engine for a Transformer Encoder
----------------------------------------------------

To run the offline encoder with TensorRT, compile it directly into a standalone plan with Torch-TensorRT, without an ONNX file:

.. code-block:: bash

    python examples/asr/export/build_torch_trt_encoder.py \
        --model model.nemo --engine encoder.plan

The script captures the encoder with ``torch.export`` and converts the whole graph in FP32 with TF32 disabled.
Unsupported operations fail the conversion; the plan has no PyTorch fallback.
The plan has the same inputs and outputs as the ONNX export above.

Batch size and padded frame count are dynamic within the limits given by ``--min-frames``, ``--opt-frames``, ``--max-frames``, ``--opt-batch`` and ``--max-batch``.
Building requires a CUDA device and matching PyTorch, Torch-TensorRT and TensorRT versions, and running the plan requires TensorRT only.
The script refuses to overwrite an existing ``--engine`` file.
Build the plan for the GPU and TensorRT version that will run it, and compare its outputs with the ONNX or PyTorch results at the same precision.
The `example README <https://github.com/NVIDIA-NeMo/Speech/blob/main/examples/asr/export/README_torch_tensorrt.md>`_ lists the validated versions, the limits of the conversion and the minimum frame count with feature stacking.


Basic Transcription
-------------------

**Python API:**

.. code-block:: python

    outputs = model.transcribe(audio=["file1.wav", "file2.wav"], batch_size=2)
    print(outputs[0].text)

The ``audio`` argument accepts file paths (strings), lists of paths, numpy arrays, or PyTorch tensors.
Audio must be 16 kHz mono-channel.

**Numpy/Tensor inputs:**

.. code-block:: python

    import soundfile as sf
    audio, sr = sf.read("audio.wav", dtype='float32')
    outputs = model.transcribe([audio], batch_size=1)

**Command line:**

.. code-block:: bash

    python examples/asr/transcribe_speech.py \
        pretrained_name="nvidia/parakeet-tdt-0.6b-v2" \
        audio_dir=<path_to_audio_dir>

**Batch generator (for incremental processing):**

``model.transcribe()`` already handles large file lists internally via batching. Use ``transcribe_generator`` only when you need to process results incrementally (e.g., writing to disk batch-by-batch to avoid holding all outputs in memory):

.. code-block:: python

    config = model.get_transcribe_config()
    config.batch_size = 32
    for batch_outputs in model.transcribe_generator(audio_files, override_config=config):
        # write batch results to disk immediately
        ...

``TranscribeConfig`` fields:

.. list-table::
   :header-rows: 1

   * - Field
     - Default
     - Description
   * - ``batch_size``
     - 4
     - Batch size for inference. Larger = better throughput but more memory.
   * - ``return_hypotheses``
     - False
     - If True, return ``Hypothesis`` objects (with timestamps, scores) instead of plain strings.
   * - ``use_lhotse``
     - True
     - Use Lhotse dataloading for inference.
   * - ``num_workers``
     - None
     - Number of DataLoader workers.
   * - ``channel_selector``
     - None
     - Select channel(s) from multi-channel audio. ``'average'`` to average across channels.
   * - ``timestamps``
     - None
     - If True, return word/segment timestamps (requires ``return_hypotheses=True``).
   * - ``augmentor``
     - None
     - Optional augmentation config to apply during transcription.
   * - ``verbose``
     - True
     - Show progress bar.

For multi-task models (Canary), ``MultiTaskTranscriptionConfig`` extends this with ``prompt``, ``text_field``, ``lang_field``, and ``enable_chunking``.

**Alignments:**

.. code-block:: python

    hyps = model.transcribe(audio=["file.wav"], return_hypotheses=True)
    alignments = hyps[0].alignments


Timestamps
----------

Obtain word, segment, or character timestamps with Parakeet models (CTC/RNNT/TDT):

**Simple usage:**

.. code-block:: python

    hypotheses = model.transcribe(["audio.wav"], timestamps=True)

    for stamp in hypotheses[0].timestamp['word']:
        print(f"{stamp['start']}s - {stamp['end']}s : {stamp['word']}")

    for stamp in hypotheses[0].timestamp['segment']:
        print(f"{stamp['start']}s - {stamp['end']}s : {stamp['segment']}")

**Advanced configuration:**

For Transducer decoding strategies (greedy, beam, TSD, ALSD, mAES) and their parameters, see the Transducer Decoding section in :doc:`Configs <./configs>`.
For CTC and AED decoding classes, see the :doc:`API reference <./api>`.
For decoding customization (confidence, CUDA graphs, language models, word boosting), see :doc:`ASR Language Modeling and Customization <./asr_language_modeling_and_customization>`.

.. code-block:: python

    from omegaconf import open_dict

    decoding_cfg = model.cfg.decoding
    with open_dict(decoding_cfg):
        decoding_cfg.preserve_alignments = True
        decoding_cfg.compute_timestamps = True
        decoding_cfg.segment_seperators = [".", "?", "!"]
        decoding_cfg.word_seperator = " "
        model.change_decoding_strategy(decoding_cfg)

    hypotheses = model.transcribe(["audio.wav"], return_hypotheses=True)
    timestamp_dict = hypotheses[0].timestamp

    time_stride = 8 * model.cfg.preprocessor.window_stride
    for stamp in timestamp_dict['word']:
        start = stamp['start_offset'] * time_stride
        end = stamp['end_offset'] * time_stride
        word = stamp['char'] if 'char' in stamp else stamp['word']
        print(f"{start:0.2f} - {end:0.2f} : {word}")


.. _asr-long-audio-inference:

Long Audio Inference
--------------------

For audio longer than what fits in memory (especially with Conformer's quadratic attention):

**Planned chunking (recommended):**

.. code-block:: python

    from nemo.collections.asr.parts.mixins.transcription import ChunkingConfig

    outputs = model.transcribe(
        ["recording.wav"],
        batch_size=4,
        timestamps=True,  # optional
        chunking=ChunkingConfig(chunk_size=30.0, context_size=2.0),
    )
    print(outputs[0].text)

From the command line:

.. code-block:: bash

    python examples/asr/transcribe_speech.py \
        pretrained_name=nvidia/parakeet-tdt-0.6b-v2 \
        audio_dir=/path/to/audio \
        '+chunking={chunk_size:30.0,context_size:2.0}'

Each recording is split into chunks of ``chunk_size`` seconds. Each chunk is transcribed with
``context_size`` seconds of extra audio on each side; the context improves recognition near
chunk edges, and its output is kept from one chunk only, so joins are not duplicated. Encoder
memory depends on the chunk duration plus context and on the batch size, not on the recording
length. CTC models keep each recording's owned output frames on the CPU until the recording is
complete: frame labels by default, and full log probabilities when hypotheses, alignments,
confidence or a fusion model are requested, so that storage grows with the recording length.
The defaults (30 s and 2 s) suit Parakeet and Canary models.

Planned chunking works with CTC, RNNT/TDT, hybrid and AED (Canary) models, and accepts files,
manifests and waveforms at the model's sample rate. It is off unless ``chunking`` is set. With
``override_config`` or ``transcribe_generator``, set ``config.chunking`` instead; as with the
other arguments, ``override_config`` takes precedence over ``chunking=``.

Limitations:

* CTC results keep the usual CTC hypothesis fields, including confidence and alignments.
  RNNT/TDT and AED results contain text and word/segment timestamps; token confidence,
  alignments and AED cross-attention scores are not returned.
* AED models transcribe only (no speech translation). Their timestamps require a CTC timestamp
  model, as in ``canary-1b-v2``.
* One best hypothesis per chunk. CTC supports ``greedy`` and ``greedy_batch`` without an n-gram LM.
* These raise an error: RNNT/TDT models with an aggregate tokenizer, or with a character
  vocabulary and TDT durations; ``decoding.restart_after_tokens``; augmentations; partial
  hypotheses; external DataLoaders.
* The encoder sees one chunk at a time, so results can differ from whole-recording inference.

**Which method to use:** planned chunking for every model type. Local attention (below) is an
alternative for Fast Conformer models; it keeps one encoder pass over the whole recording, so
memory still grows with its length. Buffered inference scripts (below) are a streaming-style
alternative.

**Buffered / chunked inference:**

Divide audio into overlapping chunks and merge outputs. Scripts are in
`examples/asr/asr_chunked_inference <https://github.com/NVIDIA-NeMo/Speech/tree/main/examples/asr/asr_chunked_inference>`_.

**Local attention (alternative for Fast Conformer):**

Switch to Longformer-style local+global attention for linear-cost inference on audio >1 hour:

.. code-block:: python

    model = nemo_asr.models.ASRModel.from_pretrained("nvidia/parakeet-ctc-1.1b")
    model.change_attention_model(
        self_attention_model="rel_pos_local_attn",
        att_context_size=[128, 128]
    )

Or via CLI:

.. code-block:: bash

    python examples/asr/speech_to_text_eval.py \
        (...other parameters...) \
        ++model_change.conformer.self_attention_model="rel_pos_local_attn" \
        ++model_change.conformer.att_context_size=[128, 128]

**Subsampling memory optimization:**

For very long files where even the subsampling module runs out of memory:

.. code-block:: python

    model.change_subsampling_conv_chunking_factor(1)  # auto-chunk subsampling


Multi-task Inference (Canary)
-----------------------------

Canary models use prompt slots to control transcription behavior.

**Via manifest:**

.. code-block:: python

    from nemo.collections.asr.models import EncDecMultiTaskModel

    canary = EncDecMultiTaskModel.from_pretrained("nvidia/canary-1b-v2")
    decode_cfg = canary.cfg.decoding
    decode_cfg.beam.beam_size = 1
    canary.change_decoding_strategy(decode_cfg)

    results = canary.transcribe("manifest.json", batch_size=16)

For the manifest format required by Canary models, see :ref:`Canary Manifest Format <canary-manifest-format>`.

**Via direct parameters:**

.. code-block:: python

    results = canary.transcribe(
        audio=["audio.wav"],
        batch_size=4,
        source_lang="en",
        target_lang="en",
        pnc=True,
    )


.. _asr-enforcing-single-language:

Enforcing a Single Language
~~~~~~~~~~~~~~~~~~~~~~~~~~~

For multilingual Canary models, you can enforce a specific output language by explicitly setting ``source_lang`` and
``target_lang``. When both are set to the same language, the model will transcribe in that language only:

.. code-block:: python

    results = canary.transcribe(
        audio=["audio.wav"],
        source_lang="de",
        target_lang="de",
    )

This prevents phonetic drift where the model may switch languages mid-utterance.


Streaming Inference
-------------------

NeMo provides a unified streaming-first Pipeline API for real-time ASR under ``nemo.collections.asr.inference``.
It supports buffered CTC/RNNT/TDT pipelines (overlapping chunks with any offline model) and cache-aware CTC/RNNT pipelines (processes each frame once using cached activations).

See the `Streaming ASR Pipelines tutorial <https://github.com/NVIDIA-NeMo/Speech/blob/main/tutorials/asr/Streaming_ASR_Pipelines.ipynb>`_ for a comprehensive walkthrough covering buffered and cache-aware pipelines, per-stream options, EoU detection, word timestamps, per-stream biasing, ITN, and speech translation.

See :ref:`cache-aware streaming conformer` for model architecture details.

The cache-aware pipelines move by whole encoder frames, so ``streaming.chunk_size_in_secs`` must be a multiple of
the subsampling factor times the feature stride: 0.08 s for an 8x FastConformer at a 10 ms stride, so 0.56 s works
and 0.55 s raises an error. Without it, the pipelines use the model's own chunk size.

.. note::

   End-of-utterance models with ``<EOU>``/``<EOB>`` tokens (e.g. ``parakeet_realtime_eou_120m-v1``) and
   ``decoding.restart_after_tokens`` are not supported by the streaming pipelines, which raise an error for them.
   Such models stop emitting tokens after the first ``<EOU>`` unless decoding restarts after it. Use ``transcribe()``
   with ``decoding.restart_after_tokens`` or
   ``examples/asr/asr_cache_aware_streaming/speech_to_text_cache_aware_streaming_infer.py`` with
   ``rnnt_decoding.restart_after_tokens='["<EOU>","<EOB>"]'`` instead (see ``examples/asr/asr_eou/README.md``).


Prompt-conditioned Streaming (Multilingual)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Prompt-conditioned cache-aware streaming models
(:class:`~nemo.collections.asr.models.EncDecRNNTBPEModelWithPrompt` and
:class:`~nemo.collections.asr.models.EncDecHybridRNNTCTCBPEModelWithPrompt`) select a language
prompt at inference time via ``target_lang``. The cache-aware simulation script accepts the
flag directly:

.. code-block:: bash

    python examples/asr/asr_cache_aware_streaming/speech_to_text_cache_aware_streaming_infer.py \
        model_path=<path_to_nemo_checkpoint> \
        dataset_manifest=<path_to_manifest> \
        target_lang=en-US \
        decoder_type=rnnt \
        strip_lang_tags=true

``target_lang`` must be a key of the model's ``prompt_dictionary``. A bare language code such as
``en`` is also accepted when it matches exactly one locale key (for example ``en-US``). An
unsupported language raises an error. ``target_lang=auto`` (the default when ``target_lang`` is
unset) selects the language-agnostic prompt; quality on languages the model was not trained on is
not guaranteed. This script applies one prompt to every sample. For per-utterance languages, use
``model.transcribe()``, which reads each manifest entry's ``lang`` field when ``target_lang`` is
unset and uses ``auto`` for entries without one.
Setting ``strip_lang_tags=true`` removes ``<xx-XX>`` language tags from the decoded text
(pattern is customizable via ``lang_tag_pattern``).

In Python, call ``set_inference_prompt`` once before decoding:

.. code-block:: python

    model = nemo_asr.models.EncDecRNNTBPEModelWithPrompt.restore_from("path/to/model.nemo")
    model.set_inference_prompt("en-US")
    # ... subsequent conformer_stream_step / streaming pipeline calls use this prompt ...

See :ref:`RNN-T with Prompt Conditioning Configuration <RNNT-Prompt_model__Config>` for the
full model config reference.

The script also drives the :ref:`unified streaming and offline transducer <Unified-RNNT_model>`
(:class:`~nemo.collections.asr.models.EncDecUnifiedRNNTBPEModel`); for it, ``target_lang`` must be a
key of the model's ``language_dictionary``. See
:ref:`Unified RNN-T Configuration <Unified-RNNT_model__Config>` for its offline and streaming
inference views.


Apple MPS Support
-----------------

Inference on Apple M-Series GPUs is supported with PyTorch 2.0+:

.. code-block:: bash

    PYTORCH_ENABLE_MPS_FALLBACK=1 python examples/asr/speech_to_text_eval.py \
        (...other parameters...) \
        allow_mps=true


Execution Flow
--------------

When writing custom inference scripts, follow the execution flow diagram at the
`ASR examples README <https://github.com/NVIDIA-NeMo/Speech/blob/main/examples/asr/README.md>`_.
