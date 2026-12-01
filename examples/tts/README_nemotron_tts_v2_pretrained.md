# Initializing Nemotron-TTS V2 from text checkpoints

`examples/tts/easy_magpietts.py` can initialize the native V2 backbone from a local
Hugging Face safetensors checkpoint. This is disabled when
`pretrained_text_model_path` is null. Loading changes only the backbone; codec,
CAS, speaker conditioning, and acoustic prediction weights are initialized by
their existing paths.

```yaml
pretrained_text_model_path: /path/to/huggingface/checkpoint
pretrained_text_model:
  layer_indices: null
  expert_indices: null
  use_shared_experts: false
```

The checkpoint must include `config.json` and either `model.safetensors` or
`model.safetensors.index.json` with its shards. Both plain language checkpoints
and wrappers with `llm_config` / `language_model.backbone` are supported.
Only the selected tensors are read, on CPU. The loader validates architecture
semantics, every target tensor, and its shape before updating the backbone.
Missing or incompatible weights raise an error. Restoration logs report target
parameter coverage, dropped source tensors, and the layer/expert mappings.

`layer_indices` lists the source layer for each target layer, in increasing order.
With `use_shared_experts: true`, a target dense FFN may load a source MoE layer's
shared FFN. `expert_indices` lists source expert IDs in target expert order; the
same selection is applied to each retained MoE, its router weights, and its
router correction biases.

Two backbone designs are supported by these mappings:

| Design | Layers | Backbone parameters | Active parameter estimate |
| --- | ---: | ---: | ---: |
| 4B-derived MoE: 15 Mamba, 15 MoE, 3 attention; 24 experts/top-5 | 33 | 968,969,480 | 408,636,680 |
| 30B-derived dense: 23 Mamba, 23 shared FFNs, 6 attention | 52 | 1,490,572,736 | 1,490,572,736 |

These counts exclude vocabulary tables and TTS-specific modules. Expert/layer
pruning changes the source model's behavior and requires further training and
evaluation. Selecting the first 24 experts is deterministic initialization,
not a calibrated expert-importance ranking.

Set `model.acoustic_codes_predictor_intermediate_size` to keep the acoustic FFN
width independent of the backbone. Its default, null, preserves inheritance
from `model.nemotron_h_config.intermediate_size`. For the two designs above,
4096 preserves the existing acoustic FFN width. Pretrained `relu2` activations
are supported by the native decoder.
