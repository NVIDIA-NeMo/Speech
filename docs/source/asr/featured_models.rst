Featured Models
===============

NeMo Speech supports several speech recognition architectures across the ASR and SpeechLM2 collections.
This page covers the key model families and their capabilities.
For pretrained checkpoints, see :doc:`All Checkpoints <./asr_checkpoints>`.
For config file details, see :doc:`Configuration Files <./configs>`.

Nemotron 3.5 Transcribe
~~~~~~~~~~~~~~~~~~~~~~~

:doc:`Nemotron 3.5 Transcribe </speechlm2/nemotron_transcribe>` is an offline speech-augmented language model
for multilingual transcription, speech translation, and audio understanding. Instructions control transcript
style and vocabulary context; speaker attribution and word timestamps support meeting and media workflows.

* `NVIDIA-Nemotron-3.5-Transcribe-30B-A4B <https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B>`__
  — 40 languages, recordings up to one hour, BF16 reference checkpoint
* Published FP8 and NVFP4 variants are linked in the :doc:`model guide </speechlm2/nemotron_transcribe>`.

Serve this model with the SpeechLM2 vLLM plugin using the model guide. For real-time speech recognition,
see Nemotron-3.5-ASR-Streaming below.


Parakeet
~~~~~~~~

Parakeet is a family of ASR models with a :ref:`FastConformer Encoder <Fast-Conformer>` and CTC, RNN-T, or TDT decoders.

* `Parakeet-TDT-0.6B V3 <https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3>`__ — 25 languages, PnC, blazing fast
* `Parakeet-TDT-0.6B V2 <https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2>`__ — English-only, PnC, blazing fast
* `Parakeet-TDT/CTC-110M <https://huggingface.co/nvidia/parakeet-tdt_ctc-110m>`__ — Edge deployment
* `Nemotron-3.5-ASR-Streaming <https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b>`__ — Real-time streaming, 40 languages
* `Multitalker-Parakeet <https://huggingface.co/nvidia/multitalker-parakeet-streaming-0.6b-v1>`__ — Multi-speaker streaming


Canary
~~~~~~

Canary models are encoder-decoder models with a :ref:`FastConformer Encoder <Fast-Conformer>` and Transformer Decoder :cite:`asr-models-vaswani2017aayn`.
They support ASR in 25 EU languages, speech translation (AST), and punctuation/capitalization (PnC).

* `Canary-1B V2 <https://huggingface.co/nvidia/canary-1b-v2>`__ — Flagship: 25 languages, PnC, timestamps
* `Canary-1B Flash <https://huggingface.co/nvidia/canary-1b-flash>`__ / `180M Flash <https://huggingface.co/nvidia/canary-180m-flash>`__ — Optimized for speed

Canary supports chunked and `streaming inference <https://github.com/NVIDIA-NeMo/Speech/blob/main/tutorials/asr/Streaming_ASR_Pipelines.ipynb>`__.


.. _Conformer_model:

Conformer
---------

The Conformer :cite:`asr-models-gulati2020conformer` combines self-attention and convolution modules. NeMo supports CTC, Transducer, and HAT variants.

* **Conformer-CTC**: Non-autoregressive, uses :class:`~nemo.collections.asr.models.EncDecCTCModelBPE`
* **Conformer-Transducer**: Autoregressive, uses :class:`~nemo.collections.asr.models.EncDecRNNTBPEModel`
* **Conformer-HAT**: Separates labels and blank predictions for better external LM integration (`paper <https://arxiv.org/abs/2003.07705>`_)

.. _Conformer-CTC_model:
.. _Conformer-Transducer_model:
.. _Conformer-HAT_model:

Configs: ``examples/asr/conf/conformer/``

.. _Fast-Conformer:

Fast-Conformer
--------------

Fast Conformer has 8x depthwise convolutional subsampling and reduced kernel sizes, making it ~2.4x faster than standard Conformer with minimal quality loss.
Supports Longformer-style local attention for audio >1 hour.

Configs: ``examples/asr/conf/fastconformer/``

.. _cache-aware streaming conformer:

Cache-aware Streaming Conformer
-------------------------------

Streaming models trained with limited right context for real-time inference with caching to avoid duplicate computation. Supports three modes: fully causal, regular look-ahead, and chunk-aware look-ahead (recommended).

* `Tutorial notebook <https://github.com/NVIDIA-NeMo/Speech/blob/main/tutorials/asr/Online_ASR_Microphone_Demo_Cache_Aware_Streaming.ipynb>`_
* Simulation script: ``examples/asr/asr_cache_aware_streaming/speech_to_text_cache_aware_streaming_infer.py``
* Supports multiple look-aheads with ``att_context_size`` lists

**CUDA graphs for the streaming encoder step (inference):** the steady-state streaming step has
static shapes, so it can be captured once into a CUDA graph and replayed with a single kernel
launch per chunk instead of ~10^3 launches, which substantially reduces per-step latency for
low-latency streaming. For the covered non-autocast configurations the graph path is expected to
preserve eager execution semantics (unit tests assert exact equality against eager); non-uniform
steps (first/last chunk) automatically fall back to eager. Enable with
``asr_model.encoder.set_streaming_cuda_graphs(True)`` or ``use_cuda_graphs=true`` in the
simulation script above (see
:class:`~nemo.collections.asr.parts.submodules.streaming_encoder_cuda_graphs.CudaGraphsStreamingEncoderStep`).

Configs: ``examples/asr/conf/fastconformer/cache_aware_streaming/``

.. _RNNT-Prompt_model:

**With Prompt Conditioning (RNN-T only):** Cache-aware streaming RNN-T model with language-ID prompt conditioning for multilingual ASR via
:class:`~nemo.collections.asr.models.EncDecRNNTBPEModelWithPrompt`. The streaming inference
script accepts a ``target_lang`` flag to select the prompt at runtime
(see :ref:`RNN-T with Prompt Conditioning Configuration <RNNT-Prompt_model__Config>`).
Config: ``fastconformer_transducer_bpe_streaming_prompt.yaml``

.. _Unified-RNNT_model:

Unified Streaming and Offline Transducer
----------------------------------------

One RNN-T model for both cache-aware streaming and offline decoding, the
`Unified ASR Transducer <https://arxiv.org/abs/2604.19079>`__
(:class:`~nemo.collections.asr.models.EncDecUnifiedRNNTBPEModel`). The streaming Transformer
encoder, prediction network and joint are shared; streaming and offline are two views of the same
weights:

* **streaming** — ``chunked_limited`` attention with one ``att_context_size`` pair sampled per batch,
  on raw features, so the cache-aware streaming step reproduces it exactly;
* **offline** — full attention on per-utterance normalized features.

Training optimizes both views, either together in every step (``dual``, optionally with a
consistency loss between the views) or one view drawn per step (``hybrid``). The encoder can also be
conditioned on the utterance language, with a language-agnostic ``auto`` prompt mixed into training
so one model serves both prompted and language-agnostic decoding.

* Training script: ``examples/asr/asr_transducer/speech_to_text_unified_rnnt_bpe.py``
* Streaming inference: ``examples/asr/asr_cache_aware_streaming/speech_to_text_cache_aware_streaming_infer.py``
* Offline inference: ``examples/asr/transcribe_speech.py``

See :ref:`Unified RNN-T Configuration <Unified-RNNT_model__Config>`.
Config: ``examples/asr/conf/transformer/unified_transformer_rnnt_bpe.yaml``


Multitalker Streaming
---------------------

Streaming multi-speaker ASR based on cache-aware FastConformer with speaker kernel injection :cite:`asr-models-wang25y_interspeech`. Deploys one model instance per speaker for robust transcription of overlapped speech.

* `Model card <https://huggingface.co/nvidia/multitalker-parakeet-streaming-0.6b-v1>`__
* `Tutorial <https://github.com/NVIDIA-NeMo/Speech/blob/main/tutorials/asr/Streaming_Multitalker_ASR.ipynb>`_

.. _Hybrid-Transducer_CTC_model:

Hybrid-Transducer-CTC
----------------------

Models with both RNN-T and CTC decoders trained jointly. Switch at inference time via ``asr_model.change_decoding_strategy(decoder_type='ctc' or 'rnnt')``.

* :class:`~nemo.collections.asr.models.EncDecHybridRNNTCTCBPEModel` (BPE) / :class:`~nemo.collections.asr.models.EncDecHybridRNNTCTCModel` (char)
* Configs: ``examples/asr/conf/fastconformer/hybrid_transducer_ctc/``

.. _Hybrid-Transducer-CTC-Prompt_model:

**With Prompt Conditioning:** Extends Hybrid models with learnable prompt embeddings for multilingual/multi-domain ASR via :class:`~nemo.collections.asr.models.EncDecHybridRNNTCTCBPEModelWithPrompt`. Config: ``fastconformer_hybrid_transducer_ctc_bpe_prompt.yaml``


References
----------

.. bibliography:: asr_all.bib
    :style: plain
    :labelprefix: ASR-MODELS
    :keyprefix: asr-models-
