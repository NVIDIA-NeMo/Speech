# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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
from typing import Dict, Optional

import torch
from omegaconf import DictConfig, OmegaConf

from nemo.collections.asr.data.audio_to_text_lhotse_prompt_index import LhotseSpeechToTextBpeDatasetWithPromptIndex
from nemo.collections.asr.parts.utils.prompt_language_utils import AUTO_PROMPT_LANGUAGE, resolve_prompt_index
from nemo.collections.common.data.lhotse import get_lhotse_dataloader_from_config
from nemo.utils import logging

__all__ = ['LanguageConditionedModelMixin']

_LHOTSE_DATA_SOURCE_KEYS = ('manifest_filepath', 'cuts_path', 'shar_path', 'input_cfg')
# Language prompt modes and the names LhotseSpeechToTextBpeDatasetWithPromptIndex uses for them.
_LANGUAGE_PROMPT_MODES = {'language': 'langID', 'auto': 'auto', 'mixed': 'unified'}
_DATASET_LANGUAGE_PROMPT_KEYS = {
    'default_prompt_mode': 'language_prompt_mode',
    'unified_auto_ratio': 'auto_language_prompt_prob',
    'prompt_mode_field': 'language_prompt_mode_field',
}


class LanguageConditionedModelMixin:
    """Model-side language conditioning: language names in, rows of the encoder's language table out.

    The encoder (see :class:`~nemo.collections.asr.parts.mixins.language_conditioning.LanguageConditioningMixin`)
    deals only in integer rows. This mixin owns everything between the data and those rows:

    - ``model_defaults.language_dictionary``, the mapping from language names (``"en-US"``, ``"en"``,
      ``"auto"``, ...) to rows. Its ``"auto"`` entry must be the encoder's ``auto_language_id``.
    - The Lhotse dataloaders, which attach one row per utterance to every batch with
      :class:`LhotseSpeechToTextBpeDatasetWithPromptIndex`. The dataloader config chooses the language prompt
      of each utterance:

      - ``lang_field``: the manifest field with the utterance language.
      - ``language_prompt_mode``: ``language`` (the utterance language), ``auto`` (always ``"auto"``) or
        ``mixed`` (``"auto"`` with probability ``auto_language_prompt_prob``, else the utterance language).
      - ``language_prompt_mode_field``: the cut tag that overrides ``language_prompt_mode`` per data source,
        for example ``tags: {language_prompt_mode: auto}`` in a Lhotse ``input_cfg``.
    - :meth:`set_inference_language_prompt`, the language used where a batch names none: cache-aware
      streaming, export, and transcription of inputs without a language.

    Requires ``self.encoder`` to use the encoder mixin. Language conditioning is on when
    ``encoder.num_languages > 0``.
    """

    def validate_language_conditioning(self) -> None:
        """Check the language config against the built encoder; call from ``__init__`` once the encoder exists."""
        _read_language_dictionary(self.cfg)
        if self.encoder.num_languages != int(self.cfg.encoder.get('num_languages', 0) or 0):
            raise ValueError("encoder.num_languages does not match the language table of the built encoder.")

    @property
    def language_dictionary(self) -> Dict[str, int]:
        """Validated ``model_defaults.language_dictionary``; empty without language conditioning."""
        return _read_language_dictionary(self.cfg)

    def language_to_id(self, language: Optional[str]) -> int:
        """Map a language name to its row.

        Accepts an exact key (``"de-DE"``, ``"de"``) or a bare language code matching exactly one locale key.
        ``None`` selects ``"auto"``. Anything else raises.
        """
        return resolve_prompt_index(language, self.language_dictionary)

    def set_inference_language_prompt(self, language: Optional[str]) -> None:
        """Set the language used where a batch names none; ``None`` restores ``"auto"``.

        Applies to cache-aware streaming, export, and transcription of inputs without a language. Without language
        conditioning only ``None`` is accepted.
        """
        if not self.encoder.use_language_conditioning:
            if language is None:
                return
            raise ValueError(f"This model has no language conditioning, so the language '{language}' cannot be set.")
        language_id = self.language_to_id(language)
        self.encoder.set_inference_language(None if language is None else language_id)
        self._inference_language_prompt = language
        logging.info(
            f"Inference language prompt set to '{language or AUTO_PROMPT_LANGUAGE}' (language id {language_id})."
        )

    def _setup_dataloader_from_config(self, config: Optional[Dict]):
        """Use the prompt-index Lhotse dataset when the model conditions on language.

        Reads only ``self.cfg``: ``ModelPT.__init__`` builds the dataloaders before the encoder exists.
        """
        language_dictionary = _read_language_dictionary(self.cfg)
        if not language_dictionary:
            return super()._setup_dataloader_from_config(config)
        if not config.get("use_lhotse"):
            if config.get("manifest_filepath") or config.get("tarred_audio_filepaths"):
                raise ValueError(
                    "A language-conditioned model needs use_lhotse=true in every dataloader config, so that each "
                    f"utterance carries its language; got use_lhotse=false for {config.get('manifest_filepath')}."
                )
            return super()._setup_dataloader_from_config(config)
        if not any(config.get(key) for key in _LHOTSE_DATA_SOURCE_KEYS):
            # Like the non-Lhotse path: a split without data (typically test_ds) has no dataloader.
            return None

        dataset_config = (
            OmegaConf.to_container(config, resolve=True) if isinstance(config, DictConfig) else dict(config)
        )
        dataset_config.update(_language_prompt_dataset_options(dataset_config))
        dataset_config['prompt_dictionary'] = language_dictionary
        dataset_config['num_prompts'] = int(self.cfg.encoder.num_languages)
        do_transcribe = config.get("do_transcribe", False)
        return get_lhotse_dataloader_from_config(
            config,
            # During transcription the model may still be on the CPU; take the ranks from the config.
            global_rank=config.get("global_rank") if do_transcribe else self.global_rank,
            world_size=config.get("world_size") if do_transcribe else self.world_size,
            dataset=_LanguagePromptIndexDataset(tokenizer=self.tokenizer, cfg=dataset_config),
            tokenizer=self.tokenizer,
        )

    def _setup_transcribe_dataloader(self, config: Dict) -> 'torch.utils.data.DataLoader':
        """Transcription dataloader that conditions each utterance on its own language.

        The language is ``target_lang`` when set, else the utterance's ``lang_field``, else the language set with
        :meth:`set_inference_language_prompt`, else ``"auto"``.
        """
        if not self.encoder.use_language_conditioning:
            return super()._setup_transcribe_dataloader(config)
        if 'manifest_filepath' in config:
            manifest_filepath = config['manifest_filepath']
            batch_size = config['batch_size']
        else:
            manifest_filepath = os.path.join(config['temp_dir'], 'manifest.json')
            batch_size = min(config['batch_size'], len(config['paths2audio_files']))

        validation_ds = self.cfg.get('validation_ds') or {}
        dl_config = {
            'use_lhotse': config.get('use_lhotse', True),
            'manifest_filepath': manifest_filepath,
            'sample_rate': self.preprocessor._sample_rate,
            'batch_size': batch_size,
            'shuffle': False,
            'num_workers': config.get('num_workers', min(batch_size, os.cpu_count() - 1)),
            'pin_memory': True,
            'channel_selector': config.get('channel_selector', None),
            'use_start_end_token': validation_ds.get('use_start_end_token', False),
            # The training default "mixed" would replace the utterance language with "auto" at random.
            'language_prompt_mode': 'language',
            'target_lang': config.get('target_lang'),
            'default_lang': getattr(self, '_inference_language_prompt', None) or AUTO_PROMPT_LANGUAGE,
            'lang_field': config.get('lang_field', 'lang'),
        }
        if config.get("augmentor"):
            dl_config['augmentor'] = config.get("augmentor")
        return self._setup_dataloader_from_config(config=DictConfig(dl_config))

    def _transcribe_input_manifest_processing(self, audio_files, temp_dir: str, trcfg) -> Dict:
        """Carry ``target_lang`` into the transcription dataloader config."""
        ds_config = super()._transcribe_input_manifest_processing(audio_files, temp_dir, trcfg)
        ds_config['target_lang'] = getattr(trcfg, 'target_lang', None)
        return ds_config

    def _transcribe_chunk_batch(self, audio, lengths, cuts, trcfg):
        """Keep each utterance's language when its chunks share a planned-chunking batch."""
        batch = super()._transcribe_chunk_batch(audio, lengths, cuts, trcfg)
        if not self.encoder.use_language_conditioning:
            return batch
        target_lang = getattr(trcfg, 'target_lang', None)
        languages = [
            target_lang
            or (cut.supervisions[0].language if cut is not None and cut.supervisions else None)
            or getattr(self, '_inference_language_prompt', None)
            for cut in cuts
        ]
        language_ids = torch.tensor([self.language_to_id(lang) for lang in languages], dtype=torch.long)
        return (*batch, language_ids.to(audio.device))

    def _transcribe_language_ids(self, batch, trcfg) -> Optional[torch.Tensor]:
        """Language rows of a transcription batch, or ``None`` to let the encoder use its inference language."""
        if not self.encoder.use_language_conditioning:
            return None
        if len(batch) >= 5 and torch.is_tensor(batch[4]):
            return batch[4]
        target_lang = getattr(trcfg, 'target_lang', None)
        if target_lang is None:
            return None
        return torch.full(
            (batch[0].shape[0],), self.language_to_id(target_lang), dtype=torch.long, device=batch[0].device
        )


def _read_language_dictionary(cfg) -> Dict[str, int]:
    """Read ``model_defaults.language_dictionary`` and validate it against the encoder config."""
    raw = (cfg.get('model_defaults') or {}).get('language_dictionary')
    encoder_cfg = cfg.get('encoder') or {}
    num_languages = int(encoder_cfg.get('num_languages', 0) or 0)
    if num_languages == 0:
        if raw:
            raise ValueError(
                "model_defaults.language_dictionary was given, but the encoder has no language conditioning; "
                "set encoder.num_languages and encoder.auto_language_id."
            )
        return {}
    if not raw:
        raise ValueError("The encoder conditions on language, so model_defaults.language_dictionary is required.")

    raw = OmegaConf.to_container(raw, resolve=True) if isinstance(raw, DictConfig) else dict(raw)
    # YAML 1.1 parses bare ``no``, ``yes``, ``on`` and ``off`` as booleans, so an unquoted Norwegian ``no``
    # would silently become the key False.
    if any(isinstance(name, bool) for name in raw):
        raise ValueError(
            "language_dictionary keys were parsed as booleans, which happens when a YAML 1.1 reserved word is "
            "left unquoted. Quote the language code (for example 'no': 27)."
        )
    dictionary = {str(name): int(row) for name, row in raw.items()}
    out_of_range = {name: row for name, row in dictionary.items() if not 0 <= row < num_languages}
    if out_of_range:
        raise ValueError(
            f"language_dictionary rows must be in [0, encoder.num_languages={num_languages}); "
            f"out of range: {out_of_range}."
        )
    auto_language_id = encoder_cfg.get('auto_language_id')
    if dictionary.get(AUTO_PROMPT_LANGUAGE) != auto_language_id:
        raise ValueError(
            f"language_dictionary['{AUTO_PROMPT_LANGUAGE}'] must equal encoder.auto_language_id={auto_language_id}, "
            f"got {dictionary.get(AUTO_PROMPT_LANGUAGE)}."
        )
    return dictionary


def _language_prompt_dataset_options(config: Dict) -> Dict:
    """Translate the language prompt options of a dataloader config to the prompt-index dataset's options."""
    legacy = {key: new for key, new in _DATASET_LANGUAGE_PROMPT_KEYS.items() if key in config}
    if legacy:
        renames = ', '.join(f"{key} -> {new}" for key, new in legacy.items())
        raise ValueError(f"Language-conditioned models name the language prompt options differently: {renames}.")
    auto_prob = float(config.get('auto_language_prompt_prob', 0.5))
    if not 0.0 <= auto_prob <= 1.0:
        raise ValueError(f"auto_language_prompt_prob must be in [0, 1], got {auto_prob}.")
    return {
        'default_prompt_mode': _dataset_language_prompt_mode(
            config.get('language_prompt_mode', 'language'), 'language_prompt_mode'
        ),
        'unified_auto_ratio': auto_prob,
        'prompt_mode_field': config.get('language_prompt_mode_field', 'language_prompt_mode'),
    }


def _dataset_language_prompt_mode(mode: str, source: str) -> str:
    if mode not in _LANGUAGE_PROMPT_MODES:
        raise ValueError(f"{source} must be one of {list(_LANGUAGE_PROMPT_MODES)}, got '{mode}'.")
    return _LANGUAGE_PROMPT_MODES[mode]


class _LanguagePromptIndexDataset(LhotseSpeechToTextBpeDatasetWithPromptIndex):
    """The prompt-index dataset with the language prompt mode names, also in per-cut tags."""

    def _get_prompt_mode(self, cut) -> str:
        mode = cut.custom.get(self.prompt_mode_field) if cut.custom is not None else None
        if mode is None:
            return self.default_prompt_mode
        return _dataset_language_prompt_mode(mode, f"The cut tag '{self.prompt_mode_field}' of '{cut.id}'")
