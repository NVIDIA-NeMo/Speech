Configuration Files
===================

The SpeechLM2 models use YAML configuration files to define model architecture, training parameters, and data settings.
This page describes the configuration structure and important parameters for each model type in the collection.

Configuration Structure
-----------------------

SpeechLM2 configuration files typically have the following high-level structure:

.. code-block:: yaml

    model:
      # Model architecture settings
      ...
    
    trainer:
      # PyTorch Lightning trainer settings
      ...
    
    exp_manager:
      # Experiment logging settings
      ...
    
    data:
      # Dataset settings
      ...

SALM Configuration
------------------

The SALM (Speech-Augmented Language Model) configuration includes settings for the pretrained LLM, audio perception module, and training parameters.
See the `SALM paper <https://arxiv.org/abs/2310.09424>`_ for more details.

.. code-block:: yaml

    model:
      # Pretrained model paths
      pretrained_llm: "TinyLlama/TinyLlama_v1.1"  # HF model path
      pretrained_asr: "stt_en_fastconformer_hybrid_large_streaming_80ms"  # NeMo checkpoint name
      pretrained_weights: True  # Whether to load weights or just architecture

      # Fine-tune from a previous training checkpoint (weights only, fresh optimizer)
      init_from_checkpoint: null  # path to .ckpt, DCP dir, or HF dir

      # Special token settings
      audio_locator_tag: "<audio>"  # Tag to replace with audio embeddings
      
      # Freezing parameters
      freeze_params:
        - "^llm\\.model\\.layers\\.[0-4]\\..+$"  # Regex patterns for parameters to freeze
      prevent_freeze_params: []  # Keep these trainable, overriding freeze_params and module-level freezing
      
      # Optional LoRA settings for efficient fine-tuning
      lora:
        task_type: CAUSAL_LM
        r: 8
        lora_alpha: 32
        lora_dropout: 0.1
      
      # Audio perception module configuration
      perception:
        # the perception class to build (SALMWithAsrDecoder needs AudioTranscriptionPerceptionModule)
        target: nemo.collections.speechlm2.modules.perception.AudioPerceptionModule
        
        preprocessor:
          normalize: 'NA'
        
        encoder:
          self_attention_model: rel_pos
          att_context_size: [-1, -1]
          conv_context_size: regular
          conv_norm_type: batch_norm
        
        modality_adapter:
          _target_: nemo.collections.asr.modules.ConformerEncoder
          feat_in: 1024
          feat_out: -1
          n_layers: 2
          d_model: 1024
          subsampling: dw_striding
          subsampling_factor: 1
          subsampling_conv_channels: 256
          causal_downsampling: false
          ff_expansion_factor: 4
          self_attention_model: rel_pos
          n_heads: 8
          att_context_size: [-1, -1]
          att_context_style: regular
          xscaling: true
          untie_biases: true
          pos_emb_max_len: 5000
          conv_kernel_size: 9
          conv_norm_type: batch_norm
          conv_context_size: null
          dropout: 0
          dropout_pre_encoder: 0
          dropout_emb: 0.0

SALMAutomodel Configuration
----------------------------

The SALMAutomodel configuration extends the SALM configuration with NeMo Automodel
support. The key difference is ``use_nemo_automodel: true`` and the use of
``AutomodelParallelStrategy`` instead of ``DDPStrategy``.

The example below shows a configuration for training with NVIDIA Nemotron Nano V3
MoE as the LLM backbone, with Expert Parallelism across 8 GPUs:

.. code-block:: yaml

    model:
      use_nemo_automodel: true  # Selects SALMAutomodel in salm_train.py
      pretrained_llm: nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16
      pretrained_asr: "nvidia/canary-1b-flash"
      pretrained_weights: True
      encoder_chunk_size_seconds: 30.0

      freeze_params:
        - "^llm\\..+$"
        - "^perception\\.preprocessor\\..+$"
        - "^perception\\.encoder\\..+$"
      prevent_freeze_params: []

      # LoRA uses Automodel-native format (not HF PEFT):
      # lora:
      #   dim: 128
      #   alpha: 256
      #   dropout: 0.01
      #   target_modules: ["q_proj", "v_proj"]

      perception:
        target: nemo.collections.speechlm2.modules.perception.AudioPerceptionModule
        output_dim: 2048
        modality_adapter:
          _target_: nemo.collections.speechlm2.modules.perception.IdentityConnector
          d_model: 1024

    trainer:
      strategy:
        _target_: nemo.collections.speechlm2.parts.parallel.AutomodelParallelStrategy
        ep_size: 8  # Expert Parallelism across 8 GPUs for MoE
        # tp_size: 1
        # dp_size: null  # inferred

Parameter storage dtype
^^^^^^^^^^^^^^^^^^^^^^^

By default the parameters are stored in the compute dtype (bfloat16 with
``trainer.precision: bf16-automodel``). ``trainer.strategy.param_storage_dtype``
stores the LLM and perception parameters, and their gradients, in another dtype
while forward and backward still run in bfloat16:

.. code-block:: yaml

    trainer:
      precision: bf16-automodel
      strategy:
        _target_: nemo.collections.speechlm2.parts.parallel.AutomodelParallelStrategy
        param_storage_dtype: float32

Use it with optimizers that update the parameters in place without a separate
higher-precision master copy (for example ``nemo.core.optim.muon.Muon``): with
bfloat16 storage, small updates are lost to rounding.

* Requires ``trainer.precision: bf16-automodel``, an FSDP2 ``distributed_config``
  whose ``mp_policy.param_dtype`` is bfloat16 (the default), and more than one
  data-parallel rank (on a single rank the LLM is not FSDP2-sharded, so nothing
  would cast its parameters).
  Any other precision (``bf16-true``, ``bf16-mixed``, ``bf16-flash``) or a
  non-FSDP2 ``distributed_config`` raises an error instead of silently storing
  bfloat16 parameters.
* Works with ``model.perception_freeze_config``: frozen perception parameters are
  stored in the compute dtype, trainable ones in ``param_storage_dtype``. Sharded
  parameters keep their data- and tensor-parallel placements through the cast.
* Applies to training only. Checkpoints keep the stored dtype; exported Hugging
  Face checkpoints and inference loading use the dtype requested at export or load time.
* Memory: parameters, gradients and optimizer states take the size of the storage dtype
  (twice the bfloat16 size for float32).

NeMo Automodel applies MoE-specific optimizations automatically when an MoE model
is detected:

* **Grouped GEMM** — fuses expert computations into a single batched matrix multiply
  for higher GPU throughput.
* **DeepEP** (Deep Expert Parallelism) — efficient all-to-all expert routing across
  GPUs, minimizing communication overhead for MoE layers.

Note the differences from the SALM configuration:

* ``model.use_nemo_automodel: true`` — selects ``SALMAutomodel`` in the training script.
* ``model.pretrained_llm`` can point to MoE models like ``nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16``.
* ``trainer.strategy._target_`` uses ``AutomodelParallelStrategy`` instead of ``ModelParallelStrategy``.
* ``ep_size`` controls Expert Parallelism on the FSDP data-parallel axis — dense layers are sharded via FSDP2, while MoE layers use EP for expert routing on the same GPUs.
* LoRA config uses ``dim``/``alpha`` keys (Automodel native) instead of ``r``/``lora_alpha`` (HF PEFT).
* No ``embed_tokens`` freeze pattern — embeddings stay inside the LLM.
* ``encoder_chunk_size_seconds`` controls long-audio chunking for the speech encoder.
  Audio rows longer than this value are split on the time axis, encoded as a chunk
  batch, and concatenated back into one embedding sequence before the LLM forward.
  Set it to ``null`` to disable chunking. With a ``ParallelExpertEncoder`` and
  ``packed_encoder_sequences: true``, this same value instead chunks both the ASR
  and diarization branches after feature stacking; set the data audio-token
  estimator's ``chunk_size_seconds`` to ``null`` because this does not change the
  total encoder-token count.
* A ``ParallelExpertEncoder`` under ``packed_encoder_sequences: true`` and the independent speaker encoder
  (``speaker_encoder``, which always runs its two encoders sequence-packed)
  raise an error with the encoder's reason for a branch encoder whose configuration has no sequence-packed form.
  Set ``allow_padded_fallback: true`` to run such a branch on the padded batch and re-pack its output instead;
  that is slower than the packed form and logs one warning with the reason. The option is set
  under ``pe_encoder_overrides`` for a ``ParallelExpertEncoder`` bundle (a local ``.nemo`` file as ``pe_encoder_path``),
  inside ``pe_encoder_config`` for an inline one,
  and under ``speaker_encoder`` for the independent speaker encoder.
  A config, bundle or exported model without the key refuses the fallback, in training and in serving.
  A ``ConformerEncoder`` branch with ``causal_downsampling: true`` has a sequence-packed form
  only with its own ``causal_downsampling_packed: true``, which is off by default.
* The Sortformer head after the diarization encoder of a ``ParallelExpertEncoder`` always runs sequence-packed,
  every utterance as if it were alone in its batch, so its memory grows with the total number of frames.
  This includes its Transformer layers with enabled adapters and attention dropout.
  A high-resolution head (10 ms output) now gives the last output frame of an utterance shorter than the longest
  of its batch as for a batch of one: the padded head read the padded states there, so that frame depended on
  the batch. The Transformer layers of the head choose their attention backend like ``abs_pos`` attention (see
  "Packed encoder sequences" below).

SALMAutomodel-Specific Options
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The SALMAutomodel config exposes a few extra knobs that pass through to NeMo
Automodel. All are optional — defaults preserve standard behavior.

**Garbage collection:**

.. code-block:: yaml

    model:
      # Optional positive optimizer-step interval; null keeps automatic GC.
      gc_every_steps: null

Setting ``gc_every_steps`` to a positive integer disables Python's automatic
garbage collector at fit start and uses NeMo Automodel's generation-1 collector
at that optimizer-step cadence. This avoids an occasional generation-2 scan on
one distributed rank delaying all peers at the next collective. The cadence is
counted in optimizer steps, so gradient accumulation does not increase the
collection frequency. Leave it ``null`` unless profiling shows GC-related rank
stragglers.

**Extra Automodel arguments, looped and nGPT LLMs:**

.. code-block:: yaml

    model:
      # Extra keyword arguments for NeMoAutoModelForCausalLM.from_pretrained / from_config. Automodel passes the
      # arguments a native LLM implementation's constructor declares to it, and applies keys that name HF config
      # fields as config overrides. Keys SALMAutomodel sets itself (e.g. dtype, backend, freeze_config) raise.
      # A value with `_target_` is built into that object. Only safe targets are allowed; from NeMo Automodel,
      # only config dataclasses.
      automodel_kwargs:
        use_liger_kernel: false
        qat_config:  # quantization-aware training
          _target_: nemo_automodel.components.quantization.qat.QATConfig
          quantizer_type: int8_dynact_int4weight

``SALMAutomodel`` also supports two optional NeMo Automodel interfaces of the LLM. Other LLMs are unaffected.

* Looped LLMs (``LoopScheduled``, e.g. Dory): the LLM's ``loop_schedule`` sets how many recurrent loops each
  training step runs. The ``num_loops`` metric reports that number.
* LLMs whose weights must keep unit norm (``UnitHypersphereWeights``, e.g. nGPT models): those weights keep unit
  norm throughout training.

**MoE training:**

.. code-block:: yaml

    model:
      # MoE auxiliary load-balancing loss coefficient. > 0 to enable.
      # Gradients are injected during backward; reported CE loss is unchanged.
      aux_loss_coeff: 0.0

      # When true, unfreezes Gate.weight so the router can adapt to new data.
      # Default false keeps pretrained routing frozen.
      train_gate: false

      # Per-step expert balance / utilization metrics.
      moe_metrics:
        enabled: true
        mode: brief                  # "brief" or "detailed"
        detailed_every_steps: null   # null = every step when mode=detailed
        top_k_experts: 5             # top/bottom utilization experts to report

When ``aux_loss_coeff > 0``, SALMAutomodel sets ``MoEAuxLossAutoScaler.main_loss_backward_scale``
to the DP group size at ``on_fit_start`` so FSDP's gradient averaging cancels out and the
net aux-loss gradient scale stays at 1.

**torch.compile:**

.. code-block:: yaml

    model:
      compile:
        enabled: false
        mode: default          # "default" | "reduce-overhead" | "max-autotune"
        fullgraph: false
        dynamic: true          # Recommended for variable-length audio
        backend: null          # null = inductor
        dynamo_cache_size_limit: 256

**Backend dispatch (attention / linear / norm / MoE kernels):**

.. code-block:: yaml

    model:
      automodel_backend:
        attn: te                  # "te" | "sdpa" | "flex"
        linear: te                # "torch" | "te"
        rms_norm: torch_fp32      # "torch" | "torch_fp32" | "te"
        rope_fusion: false          # Current Automodel main force-disables fused RoPE
        experts: torch_mm         # "torch" | "te" | "gmm" | "torch_mm"
        dispatcher: deepep        # "torch" | "deepep" | "hybridep" | "uccl_ep"
        dispatcher_num_sms: 20

      # Pin SDPA kernel when automodel_backend.attn=sdpa.
      # E.g. ["flash_attention"] forces FA2 and errors if unavailable.
      sdpa_method: null

Defaults come from Automodel's ``BackendConfig`` and select available kernels and
dispatchers; override here to pin a specific backend (for example, ``attn: sdpa``
to bypass TE). ``enable_deepep`` is no longer supported; set ``dispatcher`` and
``experts`` explicitly.

**Packed sequences (THD):**

.. code-block:: yaml

    model:
      packed_sequences: true   # default false (right-padded BSHD path)
      automodel_backend:
        attn: te               # THD path dispatches TE varlen FlashAttention

When ``packed_sequences`` is true, ``SALMAutomodel.prepare_inputs`` packs
each minibatch into a single flat ``[T_total, H]`` sequence with a
``cu_seqlens`` index instead of right-padding to ``[B, T_max, H]``.
``SALMAutomodel`` then forwards the THD metadata (``qkv_format``,
``cu_seqlens``, ``position_ids``, ``max_seqlen``) through ``forward()`` to
the LLM. The TE attention preprocessor splits the singular ``max_seqlen``
into the ``max_seqlen_q`` / ``max_seqlen_kv`` pair that
``DotProductAttention`` requires for ``qkv_format="thd"``. The packing also
rounds each utterance's flat length up to a multiple of ``2 * cp_size`` so
the same THD batch satisfies TE's CP DualChunkSwap contract — see the
"Context Parallelism (CP)" subsection in
:doc:`training_and_scaling` for the recommended pairing with ``cp_size > 1``.

Padding overhead drops from ``O(B * (T_max - T_avg))`` to
``O(per-utt rounding to 2*cp_size)``. Throughput improvement scales with
the variance of utterance lengths in your bucketing.

**Packed encoder sequences:**

.. code-block:: yaml

    model:
      packed_encoder_sequences: true   # default false (padded encoder batches)

With ``packed_encoder_sequences`` a ``ParallelExpertEncoder`` runs its ASR and
diarization branches over the utterances of a batch token-flat, without padding
between them, and ``encoder_chunk_size_seconds`` chunks both branches after
feature stacking (see above). The attention over the packed batch picks its
backend per branch, device and precision:

* ``rel_pos`` attention (FastConformer, Sortformer) runs a fused Triton kernel on
  CUDA in float32, bfloat16 and float16, with attention dropout (``dropout_att``,
  any value up to ``1.0``). Without Triton it runs FlexAttention, which computes in
  float32 and has no attention dropout.
* ``abs_pos`` and ``rope`` attention (Transformer) run variable-length
  FlashAttention in float16 or bfloat16. Otherwise they run FlexAttention when
  attention dropout is off, and variable-length memory-efficient attention when it
  is on, so they keep their attention dropout in every dtype.
* ``packed_rel_pos_attention: flex`` on a ``ConformerEncoder`` (the
  ``asr_encoder_cfg``, or the ``encoder`` of the ``diarization_model_cfg``) selects
  FlexAttention for ``rel_pos`` attention, the backend of packed runs before the
  kernel, which reproduces their outputs; it has no attention dropout. Keep it for a
  run that thresholds the diarization probabilities of a frozen Sortformer and has
  not been validated on the kernel. For an encoder mounted from a bundle
  (``pe_encoder_path``) the switch of the diarization branch is the override
  ``diar_packed_rel_pos_attention``, which leaves the bundle's architecture and
  weights as they are:

  .. code-block:: yaml

      model:
        pe_encoder_path: /path/to/parallel_expert_encoder.nemo
        pe_encoder_overrides:
          diar_packed_rel_pos_attention: flex

* A branch whose configuration has no packed form in training mode (attention
  dropout on a backend without it, among the cases
  ``ConformerEncoder.sequence_packed_unsupported_reason`` names) runs padded and
  is re-packed, so the step completes either way, with one exception: when
  ``encoder_chunk_size_seconds`` requires splitting an utterance of the batch into
  independent chunks, which has no padded form, the step raises ``TypeError`` with
  the reason instead. Independent post-stacking chunks also need
  ``subsampling: feature_stacking`` on the branch; a ``ConvSubsampling`` front end
  raises ``TypeError`` when such a split is needed, in training and in evaluation.
  Evaluation mode lifts the dropout condition only: every branch runs packed, and
  the other packed-mode restrictions (the reasons
  ``sequence_packed_unsupported_reason`` names, the chunking front end) hold in
  both modes.

Set ``model.balance_asr_encoder_chunks: true`` to distribute independent ASR
chunks more evenly within each FSDP shard group during training. This requires
a packed ``TransformerEncoder`` ASR branch with post-stacking chunking, a log-mel
frontend, and node-local FSDP shard groups. Set ``sync_max_audio_length: false``.
When tensor parallelism is enabled, each TP lane balances independently with
the same plan for its replicated inputs. With context parallelism, balancing
uses the per-rank audio slices before gathering embeddings back in original
utterance order. The option uses the backbone's data/context parallel sharding
layout for perception. Keep the setting fixed across continuations. A singleton
FSDP shard keeps its chunks local. With dropout
enabled, moving chunks changes which rank samples their dropout masks.

DuplexS2SModel Configuration
-----------------------------

The DuplexS2SModel adds speech generation capabilities to the configuration:

.. code-block:: yaml

    model:
      # Pretrained model paths
      pretrained_llm: "TinyLlama/TinyLlama_v1.1"
      pretrained_audio_codec: "path/to/audio_codec.nemo"
      pretrained_asr: "stt_en_fastconformer_hybrid_large_streaming_80ms"
      scoring_asr: "stt_en_fastconformer_transducer_large"  # used only in validation
      
      # Loss weights
      audio_loss_weight: 4
      text_loss_weight: 3
      
      # Perception module config (similar to SALM)
      perception:
        # ... (similar to SALM perception module)

DuplexS2SSpeechDecoderModel Configuration
-----------------------------------------

The DuplexS2SSpeechDecoderModel is similar to DuplexS2SModel, but focuses on an additional speech generation transformer decoder:

.. code-block:: yaml

    model:
      # Pretrained model paths
      pretrained_llm: "TinyLlama/TinyLlama_v1.1"
      pretrained_audio_codec: "path/to/audio_codec.nemo"
      pretrained_asr: "stt_en_fastconformer_hybrid_large_streaming_80ms"

      # Speech decoder settings
      speech_decoder:
        target: nemo.collections.speechlm2.modules.speech_generation.TransformerARSpeechDecoder
        d_model: 1024
        n_layers: 12
        n_heads: 16
        d_kv: 64
        d_ff: 4096
        max_seq_len: 2048
        dropout: 0.1
        layernorm_epsilon: 1e-5
        activation_function: "gelu_new"
        init_method_std: 0.02
        use_cache: True

      # ... other settings

DuplexSTTModel Configuration
--------------------------------------

The DuplexSTTModel is a speech-to-text model that processes duplex audio conversations and generates agent text responses:

.. code-block:: yaml

    model:
      # Pretrained model paths
      pretrained_llm: "TinyLlama/TinyLlama_v1.1"
      pretrained_asr: "stt_en_fastconformer_hybrid_large_streaming_80ms"
        
      # ... other settings

Trainer Configuration
---------------------

The trainer section contains PyTorch Lightning Trainer settings:

.. code-block:: yaml

    trainer:
      devices: 1
      num_nodes: 1
      accelerator: gpu
      precision: bf16-true
      logger: false
      enable_checkpointing: false  # handled by exp_manager
      replace_sampler_ddp: false   # handled by lhotse
      max_epochs: null
      max_steps: 100000
      log_every_n_steps: 10
      val_check_interval: 2000
      accumulate_grad_batches: 1
      gradient_clip_val: 1.0

Experiment Manager Configuration
--------------------------------

The exp_manager section contains settings for experiment logging and model checkpointing:

.. code-block:: yaml

    exp_manager:
      explicit_log_dir: path/to/output_dir
      exp_dir: null
      name: ${name}
      create_wandb_logger: false  # set to true if you want to use wandb
      wandb_logger_kwargs:
        project: null
        name: null
      resume_if_exists: true
      resume_ignore_no_checkpoint: true
      create_checkpoint_callback: true
      checkpoint_callback_params:
        monitor: val_loss
        filename: "{step}"  # checkpoint name will be step=<step>.ckpt
        save_top_k: 1
        mode: min
      create_tensorboard_logger: false  # set to true if you want to use tensorboard
      version: null

Data Configuration
------------------

The data section defines dataset paths, preprocessing, and data loading parameters:

.. code-block:: yaml

    data:
      train_ds:
        sample_rate: ${data.target_sample_rate}
        input_cfg:
          - type: lhotse_shar
            shar_path: /path/to/train_data
        seed: 42
        shard_seed: "randomized"
        num_workers: 4
        batch_size: 16
        # Optional bucketing settings
        # batch_duration: 100
        # bucket_duration_bins: [8.94766,10.1551,11.64118,19.30376,42.85]
        # use_bucketing: true
        # num_buckets: 5
        # bucket_buffer_size: 5000
    
      validation_ds:
        datasets:
          val_set_name:
            shar_path: /path/to/validation_data
        sample_rate: ${data.target_sample_rate}
        batch_size: 1
        seed: 42
        shard_seed: "randomized"

Depending on the model, there may be additional options available under ``data`` namespace that are passed to the corresponding Dataset class.
For example, S2S models have:

.. code-block:: yaml

    data:
      frame_length: 0.08
      source_sample_rate: 16000
      target_sample_rate: 22050
      input_roles: ["user", "User"]
      output_roles: ["agent", "Assistant"]

      train_ds: ...

Important Configuration Parameters
-----------------------------------

Model Parameters
^^^^^^^^^^^^^^^^

- **pretrained_llm**: Path to the pretrained HuggingFace LLM
- **pretrained_asr**: Name of the pretrained NeMo ASR model used for perception
- **encoder_chunk_size_seconds**: Speech-encoder chunk size in seconds for long audio inputs
  (supported by both ``SALM`` and ``SALMAutomodel``). Leave as ``null`` to encode each audio
  row directly
- **pretrained_audio_codec**: Path to the pretrained audio codec model (for speech generation)
- **init_from_checkpoint**: Path to a training checkpoint to initialize model weights from (see :ref:`fine-tuning-from-checkpoint` below)
- **freeze_params**: Regex patterns of parameters to freeze during training
- **prevent_freeze_params**: Regex patterns of parameters that must stay trainable. They take precedence
  over ``freeze_params`` and also over module-level freezing: a matching parameter is re-enabled even if
  its module was frozen during setup (for example, when LoRA adapters freeze the rest of the LLM).
- **lr_multipliers**: Optional. Gives some parameters a different learning rate or weight decay. Each key is a
  regex matched against parameter names; the first match wins. A number multiplies the learning rate:
  ``{"^perception\\.": 3.0}``. A mapping can also set weight decay:
  ``{"^perception\\.": {lr_multiplier: 3.0, weight_decay: 0.0}}``. Both keys are optional; a missing key keeps
  the optimizer's value. Parameters that match no regex use the optimizer's settings. Normalization and bias
  parameters of ``DuplexEARTTS`` (``exclude_norm_from_wd: true``, the default) never get weight decay.
- **pe_encoder_path**: Path to a standalone ParallelExpertEncoder ``.nemo`` bundle (or a pretrained model
  id) to mount as the perception encoder. Optional **pe_encoder_overrides** adjust the bundle's runtime
  settings, not its architecture: the speaker-feature contract, normalization, chunking, and
  ``diar_packed_rel_pos_attention``, the packed attention backend of the diarization branch (see
  "Packed encoder sequences" above).
- **pe_encoder_config**: Inline ParallelExpertEncoder config, as embedded in consolidated checkpoints.
  It constructs only the encoder architecture: the weights must come from the checkpoint loaded
  afterwards (e.g. via ``init_from_checkpoint``), otherwise the encoder keeps its random initialization.
  It is mutually exclusive with ``pe_encoder_path`` and cannot be combined with ``pe_encoder_overrides``.
- **audio_loss_weight/text_loss_weight**: Weighting of different loss components

Perception Module
^^^^^^^^^^^^^^^^^

- **self_attention_model**: Type of attention mechanism ("rel_pos" or "abs_pos")
- **att_context_size**: Context window size for attention ([left, right])
- **conv_context_size**: Context type for convolutions ("causal" or "regular")
- **n_layers**: Number of encoder layers
- **d_model**: Model dimension size
- **normalize_output** (``AudioPerceptionModule``, default ``false``): L2-normalize every output
  embedding to unit length, so each element lies in ``[-1, 1]``. Use it with LLMs whose input
  embedding rows have unit norm, such as nGPT models, so that audio and text embeddings have the
  same scale. It depends on the input only and has no learned or stored parameters.

Data Parameters
^^^^^^^^^^^^^^^

- **frame_length**: Frame duration in seconds
- **source_sample_rate/target_sample_rate**: Sample rates for input/output audio
- **input_roles/output_roles**: Speaker roles for input and output
- **batch_size**: Number of samples per batch
- **use_bucketing**: Whether to use length-based bucketing for efficient batching

Example Configuration Files
---------------------------

Example configurations for all model types can be found in the example directory:

- SALM: `examples/speechlm2/conf/salm.yaml`
- SALMAutomodel: `examples/speechlm2/conf/salm_automodel.yaml`
- SALMAutomodel, large-scale multi-node training: `examples/speechlm2/conf/salm_nemotron.yaml`
- SALMAutomodel with a Dory LLM, trained with Muon: `examples/speechlm2/conf/salm_dory.yaml`
- SALM DFlash draft training: ``examples/speechlm2/conf/dflash.yaml`` (launch with ``dflash_train.py``)
- DuplexS2SModel: `examples/speechlm2/conf/s2s_duplex.yaml`
- DuplexS2SSpeechDecoderModel: `examples/speechlm2/conf/s2s_duplex_speech_decoder.yaml`
- DuplexSTTModel: `examples/speechlm2/conf/duplex_stt.yaml`

Using Configuration Files
-------------------------

You can use these configurations with the training scripts by specifying the config path:

.. code-block:: bash

    # Train SALM model
    python examples/speechlm2/salm_train.py \
      --config-path=conf \
      --config-name=salm

    # Train SALMAutomodel
    python examples/speechlm2/salm_train.py \
      --config-name=salm_automodel

You can also override configuration values from the command line:

.. code-block:: bash

    python examples/speechlm2/salm_train.py \
      --config-path=conf \
      --config-name=salm \
      model.pretrained_llm="different/llm/path" \
      trainer.max_steps=1000 \
      data.train_ds.batch_size=8

.. _fine-tuning-from-checkpoint:

Fine-Tuning from a Previous Checkpoint
---------------------------------------

To start a new training run initialized from a previous checkpoint — with a fresh
optimizer, LR scheduler, and step counter — set ``model.init_from_checkpoint``:

.. code-block:: yaml

    model:
      init_from_checkpoint: /path/to/checkpoints/step=6375.ckpt

Or pass it as a Hydra override:

.. code-block:: bash

    python examples/speechlm2/salm_train.py \
      --config-name=salm_automodel \
      ++model.init_from_checkpoint=/path/to/checkpoints/step=6375.ckpt

This differs from ``exp_manager.resume_from_checkpoint`` which restores the
**full** training state (optimizer, scheduler, step counter) to continue an
interrupted run. ``init_from_checkpoint`` only loads model weights, giving you a
clean starting point for fine-tuning on different data or with different
hyperparameters.

Supported Checkpoint Formats
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Three checkpoint formats are supported:

* **Distributed checkpoints (DCP)**: Directories with a ``.metadata`` file, produced
  by ``ModelParallelStrategy`` / ``AutomodelParallelStrategy``. This is the default
  format when training with FSDP2 or TP. DCP loading handles automatic resharding
  when the parallelism configuration differs between the source and target runs.

* **HuggingFace model directories**: Directories containing ``model.safetensors``,
  such as the output of ``to_hf.py``.

* **Single-file checkpoints**: Standard ``.ckpt`` or ``.pt`` files with a
  ``state_dict`` key.

The model architecture is still defined by ``pretrained_llm`` and ``pretrained_asr``
(needed for config and tokenizer initialization), but all weights are overridden by
the checkpoint.

This feature works with both ``SALM`` and ``SALMAutomodel``.

.. note::
   ``init_from_checkpoint`` requires the source and target models to use the
   same model class (e.g., both ``SALMAutomodel``). Cross-model loading
   (e.g., ``SALM`` checkpoint into ``SALMAutomodel``) will encounter state dict
   key mismatches because the two classes structure the embedding layer differently.
