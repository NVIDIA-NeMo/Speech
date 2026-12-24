# SPDX-License-Identifier: Apache-2.0
"""Frozen Nemotron 3.5 teacher for full word-end refinement."""

import json
import unicodedata
from collections import defaultdict
from pathlib import Path

import regex
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

FULL_REFINEMENT = 'nemotron_full_refinement'
_SOURCE_SPANS = regex.compile(r'<[^<>\s]+>|\X')


class NemotronRefinedTimestampAligner(nn.Module):
    """Align a supplied transcript with the checkpoint's ASR and Sortformer experts."""

    def __init__(self, config):
        super().__init__()
        from hydra.utils import instantiate
        from omegaconf import OmegaConf

        from nemo.collections.asr.modules.parallel_expert_encoder import ParallelExpertEncoderPT

        snapshot = Path(config['snapshot_path']).expanduser().resolve()
        checkpoint = json.loads((snapshot / 'config.json').read_text(encoding='utf-8'))
        frontend = dict(checkpoint['perception']['preprocessor'], dither=0.0)
        self.weights_path = snapshot / 'model.safetensors'
        self.preprocessor = instantiate(OmegaConf.create(frontend)).float()
        self.encoder = ParallelExpertEncoderPT.from_inline_config(checkpoint['pe_encoder_config'])
        _load_selected_weights(self.preprocessor, self.weights_path, 'perception.preprocessor.', 'float32')
        _load_selected_weights(self.encoder, self.weights_path, 'perception.encoder.', 'checkpoint')
        self.encoder.ctc_timestamp_model_path = str(self.weights_path)
        end_blend = config.get('refinement_end_blend', 1.0)
        self.encoder.ctc_timestamp_alignment = {} if end_blend is None else {'refinement_end_blend': float(end_blend)}
        self.max_batch_size = int(config.get('max_batch_size', 8))
        self.max_batch_duration = float(config.get('max_batch_duration', 120.0))
        if self.max_batch_size < 1 or self.max_batch_duration <= 0:
            raise ValueError('Refined timestamp teacher batch limits must be positive.')
        self.requires_grad_(False).eval()

    def align_waveforms(self, waveforms, sample_rate, metadata):
        """Align prepared turn waveforms with their transcript and language metadata."""
        if not waveforms:
            return []
        return self(
            pad_sequence(waveforms, batch_first=True),
            torch.tensor([waveform.numel() for waveform in waveforms], device=waveforms[0].device),
            sample_rate,
            [info["text"] for info in metadata],
            [info.get("language") for info in metadata],
        )

    @torch.inference_mode()
    def forward(self, audio, lengths, sample_rate, texts, languages=None):
        from nemo.collections.speechlm2.parts.ctc_timestamp_utils import get_ctc_timestamp_aligner

        _validate_batch(audio, lengths, sample_rate, texts, languages)
        self.eval()
        languages = languages if languages is not None else [None] * len(texts)
        source_lengths = lengths.cpu().tolist()
        results = [dict(words=[], error='invalid_input', boundary_policy=FULL_REFINEMENT) for _ in texts]
        groups = defaultdict(list)
        for index, (length, text, language) in enumerate(zip(source_lengths, texts, languages, strict=True)):
            if not (0 < length <= audio.shape[1] and isinstance(text, str) and text.strip()):
                continue
            groups[timestamp_language_policy(language)].append(index)

        with torch.autocast(audio.device.type, enabled=False):
            if not hasattr(self.encoder, '_ctc_timestamp_extractor_cache'):
                with torch.random.fork_rng(devices=[]):
                    aligner = get_ctc_timestamp_aligner(self.encoder, str(self.weights_path), audio.device)
            else:
                aligner = get_ctc_timestamp_aligner(self.encoder, str(self.weights_path), audio.device)
            if aligner.boundary_interpolation is None:
                raise ValueError('Refined timestamp training requires the checkpoint alignment calibration.')
            for policy, indices in groups.items():
                aligner.timestamp_language = policy
                group_lengths = [source_lengths[index] for index in indices]
                for start, end in _turn_batches(
                    group_lengths, sample_rate, self.max_batch_size, self.max_batch_duration
                ):
                    self._align_batch(audio, source_lengths, sample_rate, texts, results, aligner, indices[start:end])
        return results

    def _align_batch(self, audio, lengths, sample_rate, texts, results, aligner, indices):
        waveforms, wave_lengths = _resample_turns(audio, lengths, indices, sample_rate)
        features, feature_lengths = self.preprocessor(input_signal=waveforms, length=wave_lengths)
        valid = [index for index, length in enumerate(feature_lengths.tolist()) if length >= 2]
        if not valid:
            return
        keep = torch.tensor(valid, device=audio.device)
        indices = [indices[index] for index in valid]
        _, _, inputs = self.encoder(
            features.index_select(0, keep), feature_lengths.index_select(0, keep), return_ctc_timestamp_inputs=True
        )
        try:
            aligned = aligner.generate_from_inputs(
                inputs, [texts[index] for index in indices], [lengths[index] / sample_rate for index in indices]
            )
        except (ValueError, UnicodeError) as error:
            if len(indices) > 1:
                for index in indices:
                    self._align_batch(audio, lengths, sample_rate, texts, results, aligner, [index])
            else:
                results[indices[0]]['error'] = f'{type(error).__name__}: {error}'
            return

        for index, record in zip(indices, aligned, strict=True):
            words = [word for group in record['speaker_word_timestamps'].values() for word in group]
            failed = record['alignment_diagnostics'].get('failed_streams')
            error = 'no_legal_ctc_path' if failed else None if words else 'no_aligned_words'
            results[index] = dict(words=words if not error else [], error=error, boundary_policy=FULL_REFINEMENT)


def timestamp_unit_spans(text, language):
    """Reuse the CTC aligner's units and locate them in the original transcript."""
    from nemo.collections.speechlm2.parts.ctc_timestamp_utils import (
        MultiSpeakerSOTWordTimestampAligner,
        _timestamp_units,
    )

    words = MultiSpeakerSOTWordTimestampAligner.parse_sot_words(text)
    units = _timestamp_units(words, timestamp_language_policy(language) or 'auto')
    unit_types = {unit.get('alignment_unit') for unit in units}
    thai = 'word' in unit_types
    normalization = 'NFKC' if thai else 'NFC' if 'character' in unit_types else None

    # Preserve the source offsets when Unicode normalization changes a grapheme's length.
    source, lexical_source, offsets = [], [], []
    for match in _SOURCE_SPANS.finditer(text):
        value = match.group()
        is_tag = value.startswith('<') and value.endswith('>')
        if normalization is not None and not is_tag:
            value = unicodedata.normalize(normalization, value)
            if thai:
                value = ''.join(char for char in value.casefold() if unicodedata.category(char)[0] in 'LMN')
        source.append(value)
        lexical_source.append('\0' * len(value) if is_tag else value)
        offsets.extend([match.span()] * len(value))

    source, lexical_source = ''.join(source), ''.join(lexical_source)
    spans, cursor = [], 0
    for unit in units:
        word = unit['word']
        searchable = source if word.startswith('<') and word.endswith('>') else lexical_source
        start = searchable.find(word, cursor)
        if start < 0:
            raise RuntimeError(f'Cannot map CTC alignment unit {word!r} to source text for language {language!r}.')
        cursor = start + len(word)
        spans.append((word, offsets[start][0], offsets[cursor - 1][1]))
    return spans


def validate_teacher_units(info, words):
    expected = info["timestamp_units"]
    actual = [word["word"] for word in words]
    if expected != actual:
        raise RuntimeError(
            f"Teacher alignment units differ for language {info.get('language')!r}. "
            f"Expected {expected!r}, got {actual!r}."
        )


def timestamp_language_policy(language):
    language = _timestamp_language(language)
    return language if language in (None, 'zh', 'ja', 'th') else 'whitespace'


def _load_selected_weights(module, path, prefix, dtype_policy):
    """Read only this acoustic component's tensors, retaining checkpoint FP32 values."""
    from safetensors import safe_open

    with safe_open(str(path), framework='pt', device='cpu') as handle:
        available = {key[len(prefix) :] for key in handle.keys() if key.startswith(prefix)}
        expected = set(module.state_dict())
        if available != expected:
            raise ValueError(
                f'Checkpoint component {prefix!r} does not match its configuration: '
                f'missing={sorted(expected - available)}, unexpected={sorted(available - expected)}.'
            )
        state = {}
        for name in sorted(expected):
            tensor = handle.get_tensor(prefix + name)
            if tensor.is_floating_point():
                if dtype_policy == 'float32':
                    tensor = tensor.float()
                elif dtype_policy == 'bfloat16' and tensor.dtype != torch.float32:
                    tensor = tensor.bfloat16()
            state[name] = tensor
    module.load_state_dict(state, strict=True, assign=True)


def _resample_turns(audio, source_lengths, indices, sample_rate):
    if sample_rate != 16000:
        from torchaudio.functional import resample

    waveforms = []
    for index in indices:
        waveform = audio[index, : source_lengths[index]].detach().float()
        if sample_rate != 16000:
            waveform = resample(waveform, orig_freq=sample_rate, new_freq=16000)
        waveforms.append(waveform)
    lengths = torch.tensor([waveform.numel() for waveform in waveforms], device=audio.device, dtype=torch.long)
    return pad_sequence(waveforms, batch_first=True), lengths


def _timestamp_language(language):
    if language is None:
        return None
    language = str(language).lower().replace('_', '-').split('-')[0]
    if language in ('', 'und', 'unknown', 'auto'):
        return None
    return {
        'zho': 'zh',
        'cmn': 'zh',
        'chinese': 'zh',
        'jpn': 'ja',
        'japanese': 'ja',
        'tha': 'th',
        'thai': 'th',
        'kor': 'ko',
        'korean': 'ko',
    }.get(language, language)


def _turn_batches(lengths, sample_rate, max_batch_size, max_batch_duration):
    batches = []
    start = 0
    maximum = 0
    for end, length in enumerate(lengths):
        candidate = max(maximum, length)
        if end > start and (
            end - start >= max_batch_size or (end - start + 1) * candidate / sample_rate > max_batch_duration
        ):
            batches.append((start, end))
            start, maximum = end, 0
        maximum = max(maximum, length)
    if start < len(lengths):
        batches.append((start, len(lengths)))
    return batches


def _validate_batch(audio, lengths, sample_rate, texts, languages):
    if audio.ndim != 2 or not audio.is_floating_point():
        raise ValueError('audio must be floating-point mono audio shaped (batch, samples).')
    if lengths.ndim != 1 or lengths.shape[0] != audio.shape[0] or lengths.is_floating_point():
        raise ValueError('lengths must be integer sample counts shaped (batch,).')
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError('sample_rate must be a positive integer.')
    if isinstance(texts, str) or len(texts) != audio.shape[0]:
        raise ValueError('texts must contain one transcript per audio turn.')
    if languages is not None and (isinstance(languages, str) or len(languages) != audio.shape[0]):
        raise ValueError('languages must contain one language per audio turn.')
