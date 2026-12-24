# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fit the timestamp projection and blank score on a frozen Nemotron TTS."""

from collections import Counter
from contextlib import ExitStack

import torch
import torch.distributed as dist

from nemo.collections.tts.models.nemotron_tts.v2.model import NemotronTTSModel
from nemo.collections.tts.modules.nemotron_tts.v2.composed_timestamps import (
    AlignmentTurn,
    CompositionReadout,
    ctc_head_losses,
    frame_loss,
    frame_targets,
    phone_word_reader,
    rank_heads,
    select_qk,
)
from nemo.collections.tts.modules.nemotron_tts.v2.nemotron_refined_teacher import (
    timestamp_unit_spans,
    validate_teacher_units,
)
from nemo.collections.tts.modules.nemotron_tts.v2.timestamp_viterbi import decode_word_timestamps
from nemo.collections.tts.parts.utils.helpers import get_mask_from_lengths
from nemo.utils import logging

TEXT_PHONEME = "text_phoneme"
PHONEME_AUDIO = "phoneme_audio"

TURN_REJECTIONS = (
    "no_target_turns",
    "acoustic_loss_disabled",
    "invalid_audio_bounds",
    "no_phonemes",
    "no_audio_frames",
    "no_text_units",
    "text_token_mismatch",
    "unmapped_text_unit",
)
DISCOVERY_REJECTIONS = (*TURN_REJECTIONS, "ctc_input_too_short")
FIT_REJECTIONS = (*TURN_REJECTIONS, "teacher_error", "no_teacher_words", "no_word_frames")


def validate_heads(selected, candidates):
    if not selected or any(not selected.get(phase) for phase in (TEXT_PHONEME, PHONEME_AUDIO)):
        raise ValueError("Both alignment head lists are required in the checkpoint. Run timestamp discovery first.")
    groups = {}
    for phase in (TEXT_PHONEME, PHONEME_AUDIO):
        heads = [tuple(head) for head in selected[phase]]
        if len(set(heads)) != len(heads) or not set(heads).issubset(candidates):
            raise ValueError(f"{phase} must contain distinct (layer, query head) pairs from the checkpoint.")
        groups[phase] = heads
    return groups


class FrozenTimestampBackbone(NemotronTTSModel):
    """Expose the frozen decoder inputs and its attention Q/K projections."""

    _return_timestamp_supervision = True

    def __init__(self, cfg, trainer=None):
        if cfg.get("decoder_type") != "nemotron_h" or not cfg.get("phoneme_tokenizer"):
            raise ValueError("Timestamp alignment requires a Nemotron-H checkpoint with a phoneme stream.")
        super().__init__(cfg, trainer)
        if self.phoneme_tokenizer is None or self.phoneme_stacking_factor != 1:
            raise ValueError("Timestamp alignment requires an unstacked phoneme stream.")
        if self.phoneme_tokenizer.pad is None:
            raise ValueError("Timestamp alignment requires a phoneme padding token.")
        if len(self.training_modes) != 1 or self.training_modes[0].text_input_mode != "streaming":
            raise ValueError("Use the checkpoint's single streaming layout for timestamp alignment.")

        widths = set()
        self.candidate_heads = []
        for layer, block in enumerate(self.decoder.layers):
            mixer = block.mixer
            if hasattr(mixer, "q_proj") and hasattr(mixer, "k_proj"):
                widths.add(mixer.head_dim)
                self.candidate_heads.extend((layer, head) for head in range(mixer.num_heads))
        if len(widths) != 1 or not self.candidate_heads:
            raise ValueError("Timestamp alignment requires uniform-width backbone attention.")
        self.head_width = widths.pop()
        self.requires_grad_(False)
        super().train(False)

    def train(self, mode=True):
        return super().train(False)

    def make_readout(self, audio_heads):
        rank = self.cfg.get("composed_timestamps", {}).get("rank", 16)
        return CompositionReadout(self.head_width, rank, audio_heads=len(audio_heads))

    @torch.no_grad()
    def _capture(self, batch, layers):
        """Tap the existing Q/K projections for one frozen forward pass."""
        if not hasattr(self, "_codec_sil_codes_buffer"):
            self._generate_codec_silence_buffer()
        kwargs = self._prepare_training_inputs(batch, composition_inputs=True)
        kwargs["mode"] = "val"
        capture = self.process_batch(**kwargs, composition_inputs=True)
        qk = {}

        def tap(layer, key, width):
            def save(_module, _inputs, output):
                qk.setdefault(layer, {})[key] = output.detach().unflatten(-1, (-1, width))

            return save

        with ExitStack() as stack:
            for layer in layers:
                attention = self.decoder.layers[layer].mixer
                stack.enter_context(attention.q_proj.register_forward_hook(tap(layer, "q", attention.head_dim)))
                stack.enter_context(attention.k_proj.register_forward_hook(tap(layer, "k", attention.head_dim)))
            self.forward(capture.embeddings, get_mask_from_lengths(capture.lengths))
        return capture, qk

    @property
    def timestamp_frame_seconds(self):
        return self.codec_model_samples_per_frame * self.frame_stacking_factor / self.sample_rate

    def timestamp_turn_metadata(self, batch):
        metadata = batch.get("timestamp_turns")
        if metadata is not None:
            return metadata
        if batch.get("task") is not None and self.cfg.get("use_multiturn_dataset", False):
            raise ValueError("Multiturn composition training requires timestamp_turns.")
        texts = batch["raw_texts"]
        languages = batch.get("languages", [None] * len(texts))
        return [
            [
                dict(
                    text=text,
                    start=0.0,
                    end=samples / self.sample_rate,
                    start_frame=0,
                    end_frame=math_ceil_frames(samples, self.sample_rate, self.timestamp_frame_seconds),
                    text_token_start=0,
                    text_token_end=text_len,
                    language=language,
                )
            ]
            for text, language, samples, text_len in zip(
                texts, languages, batch["audio_lens"].tolist(), batch["text_lens"].tolist(), strict=True
            )
        ]

    def _turns(self, batch, capture, qk, rejected):
        if capture.phonemes is None:
            raise ValueError("Timestamp alignment requires phoneme tokens in the batch.")
        if "audio" not in batch:
            raise ValueError("Timestamp alignment requires audio waveforms in the batch.")
        tokenizer = self.tokenizer.tokenizers[self.text_conditioning_tokenizer_name]
        tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
        controls = {self.pad_id, self.bos_id, self.eos_id, getattr(self, "interruption_token_id", -1)}
        phoneme_pad = self.phoneme_tokenizer.pad
        phoneme_bos = self.phoneme_tokenizer.bos_token_id
        device = capture.embeddings.device
        frame_seconds = self.timestamp_frame_seconds
        counts = torch.stack(
            (
                capture.lengths,
                capture.text_delay,
                capture.phoneme_delay,
                capture.audio_delay,
                capture.audio_lengths,
                capture.phoneme_lengths,
                batch["audio_lens"],
                batch["text_lens"],
            ),
            dim=1,
        ).tolist()
        metadata = self.timestamp_turn_metadata(batch)
        for row, (length, text_delay, phone_delay, audio_delay, frames, phones, samples, text_len) in enumerate(
            counts
        ):
            turns = metadata[row]
            if not turns:
                rejected["no_target_turns"] += 1
                continue
            if "acoustic_loss_mask" in batch and not bool(batch["acoustic_loss_mask"][row]):
                rejected["acoustic_loss_disabled"] += len(turns)
                continue
            row_qk = {layer: (pair["q"][row, :length], pair["k"][row, :length]) for layer, pair in qk.items()}
            for index, info in enumerate(turns):
                start = int(info["start_frame"])
                end = min(int(info["end_frame"]), frames, capture.audio_codes.shape[-1])
                if capture.agent_mask is not None:
                    end = min(end, capture.agent_mask.shape[-1])
                first_sample = round(float(info["start"]) * self.sample_rate)
                last_sample = round(float(info["end"]) * self.sample_rate)
                if start < 0 or end <= start or not 0 <= first_sample < last_sample <= samples:
                    rejected["invalid_audio_bounds"] += 1
                    continue

                # The next turn can overwrite phoneme rows of the current turn.
                phone_end = phones if index + 1 == len(turns) else min(phones, turns[index + 1]["start_frame"])
                phonemes = capture.phonemes[row, :, start:phone_end]
                lexical = ((phonemes >= 0) & (phonemes < phoneme_bos) & (phonemes != phoneme_pad)).any(0)
                ph = lexical.nonzero().flatten() + start + phone_delay
                ph = ph[(ph > 0) & (ph < length) & (ph <= audio_delay + end - 1)]
                if not len(ph):
                    rejected["no_phonemes"] += 1
                    continue
                audio = torch.arange(start, end, device=device)
                real = (
                    (capture.audio_codes[row, :, start:end] >= 0)
                    & (capture.audio_codes[row, :, start:end] < self.codebook_size)
                ).all(0)
                if capture.agent_mask is not None:
                    real &= capture.agent_mask[row, start:end].bool()
                audio = audio[real]
                if not len(audio):
                    rejected["no_audio_frames"] += 1
                    continue

                text = info["text"]
                units = timestamp_unit_spans(text, info.get("language"))
                if not units:
                    rejected["no_text_units"] += 1
                    continue
                tokenized = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
                text_left, text_right = info["text_token_start"], min(info["text_token_end"], text_len)
                ids = batch["text"][row, text_left:text_right]
                lexical_tokens = [
                    (left, token) for left, token in enumerate(ids.tolist(), text_left) if token not in controls
                ]
                actual_ids = [token for _, token in lexical_tokens]
                if actual_ids != tokenized["input_ids"] or actual_ids != info.get("input_token_ids", actual_ids):
                    rejected["text_token_mismatch"] += 1
                    continue
                pooling = [
                    [max(0, min(end, unit_end) - max(start, unit_start)) for _, unit_start, unit_end in units]
                    for start, end in tokenized["offset_mapping"]
                ]
                pool = torch.tensor(pooling, dtype=torch.float32, device=device)
                if not pool.numel() or not (pool.sum(0) > 0).all():
                    rejected["unmapped_text_unit"] += 1
                    continue
                pool = pool / pool.sum(-1, keepdim=True).clamp_min(1)
                turn = AlignmentTurn(
                    torch.tensor([left for left, _ in lexical_tokens], device=device) + text_delay,
                    ph,
                    audio + audio_delay,
                    pool,
                )
                info = {**info, "row": row, "turn_index": index, "timestamp_units": [word for word, _, _ in units]}
                yield row_qk, turn, (audio + 0.5) * frame_seconds, batch["audio"][row, first_sample:last_sample], info


class TimestampHeadDiscovery(FrozenTimestampBackbone):
    """Score each backbone head on the two alignment paths."""

    def configure_discovery(self, choices, batches, min_turns):
        self.choices = choices
        self.discovery_batches = batches
        self.min_turns = min_turns
        self.alignment_heads = {}
        self._phase_totals = None
        self._phase_rejections = Counter()

    def predict_dataloader(self):
        if self.cfg.get("train_ds") is not None:
            self.setup_training_data(self.cfg.train_ds)
        loader = self.train_dataloader()
        if loader is None:
            raise ValueError("Configure model.train_ds with the data for timestamp discovery.")
        return loader

    def predict_step(self, batch, batch_idx):
        phase = TEXT_PHONEME if batch_idx < self.discovery_batches else PHONEME_AUDIO
        if phase in self.alignment_heads:
            return
        layers = {layer for layer, _ in self.candidate_heads}
        capture, qk = self._capture(batch, layers)
        if self._phase_totals is None:
            self._phase_totals = torch.zeros(len(self.candidate_heads) + 1, dtype=torch.float64, device=self.device)
        with torch.autocast(self.device.type, enabled=False):
            for row_qk, turn, *_ in self._turns(batch, capture, qk, self._phase_rejections):
                reader = None
                if phase == PHONEME_AUDIO:
                    reader = phone_word_reader(row_qk, turn, self.alignment_heads[TEXT_PHONEME])
                losses = ctc_head_losses(row_qk, turn, self.candidate_heads, reader)
                if losses is None:
                    self._phase_rejections["ctc_input_too_short"] += 1
                    continue
                self._phase_totals[:-1] += losses
                self._phase_totals[-1] += 1
        if (batch_idx + 1) % self.discovery_batches:
            return
        rejections = self._phase_totals.new_tensor([self._phase_rejections[name] for name in DISCOVERY_REJECTIONS])
        totals = torch.cat((self._phase_totals, rejections))
        self._phase_totals = None
        self._phase_rejections.clear()
        if dist.is_initialized():
            dist.all_reduce(totals)
        scores, coverage, rejections = totals.split((len(self.candidate_heads), 1, len(DISCOVERY_REJECTIONS)))
        turns = int(coverage.item())
        if turns < self.min_turns:
            raise RuntimeError(
                f"Only {turns} eligible turns for {phase} CTC discovery, need {self.min_turns}. "
                f"Rejections: {_rejection_summary(DISCOVERY_REJECTIONS, rejections)}."
            )
        ranked = rank_heads(self.candidate_heads, scores / turns)
        choice = self.choices[phase]
        selected = ranked[:choice] if isinstance(choice, int) else choice
        self.alignment_heads[phase] = selected
        logging.info(
            f"Timestamp discovery selected {phase} heads {selected} over {turns} turns. "
            f"Rejections: {_rejection_summary(DISCOVERY_REJECTIONS, rejections)}."
        )


class ComposedTimestampModel(FrozenTimestampBackbone):
    """Fit a Q/K readout and blank gate on the checkpoint's selected heads."""

    def __init__(self, cfg, trainer=None):
        settings = cfg.get("composed_timestamps", {})
        if not settings.get("alignment_heads"):
            raise ValueError("The checkpoint is missing alignment heads. Run timestamp discovery first.")
        super().__init__(cfg, trainer)
        self.composition = settings
        self.alignment_heads = validate_heads(settings.alignment_heads, self.candidate_heads)
        self.reader_heads = self.alignment_heads[TEXT_PHONEME]
        self.audio_heads = self.alignment_heads[PHONEME_AUDIO]
        self.readout = self.make_readout(self.audio_heads)
        self.train(False)

    def train(self, mode=True):
        super().train(False)
        if hasattr(self, "readout"):
            self.readout.train(mode)
        return self

    def configure_optimizers(self):
        return torch.optim.AdamW(self.readout.parameters(), lr=float(self.composition.get("lr", 1e-3)), weight_decay=0)

    def training_step(self, batch, batch_idx):
        return self._supervised_step(batch, validation=False)

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        self._supervised_step(batch, validation=True)

    def on_validation_epoch_start(self):
        self._validation_totals = torch.zeros(4 + len(FIT_REJECTIONS), dtype=torch.float64, device=self.device)

    def on_validation_epoch_end(self):
        totals = self._validation_totals
        if dist.is_initialized():
            dist.all_reduce(totals)
        tuned, count, _, unadapted = totals[:4]
        self._log_coverage("val", totals)
        if count.item() == 0:
            message = (
                "Timestamp validation received zero supervised frames. "
                f"Rejections: {_rejection_summary(FIT_REJECTIONS, totals[4:])}."
            )
            if self.trainer.sanity_checking:
                logging.warning(message)
                return
            raise RuntimeError(message)
        self.log("val/tuned_nll", tuned / count, prog_bar=True)
        self.log("val/unadapted_nll", unadapted / count)

    def _log_coverage(self, stage, totals):
        count, turns, rejections = totals[1], totals[2], totals[4:]
        self.log(f"{stage}/aligned_turns", turns, batch_size=1)
        self.log(f"{stage}/aligned_frames", count, batch_size=1)
        self.log(f"{stage}/turn_coverage", turns / (turns + rejections.sum()).clamp_min(1), batch_size=1)
        for reason, value in zip(FIT_REJECTIONS, rejections, strict=True):
            self.log(f"{stage}/rejected_{reason}", value, batch_size=1)

    @torch.no_grad()
    def predict_timestamps(self, batch, *, include_unadapted=False):
        """Decode the alignment on supplied audio without using teacher timestamps."""
        capture, qk = self._capture(batch, self._alignment_layers())
        predictions, rejected = {}, Counter()
        variants = (("tuned", True), ("unadapted", False)) if include_unadapted else (("tuned", True),)
        with torch.autocast(self.device.type, enabled=False):
            for row_qk, turn, centers, _, info in self._turns(batch, capture, qk, rejected):
                inputs = self._readout_inputs(row_qk, turn)
                predictions[info["row"], info["turn_index"]] = {
                    name: decode_word_timestamps(
                        self.readout(*inputs, tuned=tuned)[0],
                        info["timestamp_units"],
                        centers,
                        self.timestamp_frame_seconds,
                        start=float(info["start"]),
                        end=float(info["end"]),
                    )
                    for name, tuned in variants
                }
        return predictions, rejected

    def _alignment_layers(self):
        return {layer for layer, _ in [*self.reader_heads, *self.audio_heads]}

    def _readout_inputs(self, row_qk, turn):
        reader = phone_word_reader(row_qk, turn, self.reader_heads)
        pairs = [select_qk(row_qk, head) for head in self.audio_heads]
        query = torch.stack([query[turn.audio] for query, _ in pairs])
        key = torch.stack([key for _, key in pairs])
        return query, key, turn, reader

    def _get_teacher(self):
        from nemo.collections.tts.modules.nemotron_tts.v2.nemotron_refined_teacher import (
            NemotronRefinedTimestampAligner,
        )

        if not hasattr(self, "_frozen_teacher"):
            with torch.random.fork_rng(devices=[]):
                teacher = NemotronRefinedTimestampAligner(self.composition.teacher).to(self.device)
            object.__setattr__(self, "_frozen_teacher", teacher)
        return self._frozen_teacher

    def _supervised_step(self, batch, *, validation):
        capture, qk = self._capture(batch, self._alignment_layers())
        rejected = Counter()
        turns = list(self._turns(batch, capture, qk, rejected))
        numerator = sum(parameter.flatten()[0] * 0 for parameter in self.readout.parameters())
        unadapted_numerator = torch.zeros((), device=self.device)
        count = torch.zeros((), device=self.device)
        covered = 0
        if turns:
            results = self._get_teacher().align_waveforms(
                [entry[3] for entry in turns], self.sample_rate, [entry[4] for entry in turns]
            )
            with torch.autocast(self.device.type, enabled=False):
                for (row_qk, turn, centers, _, info), record in zip(turns, results, strict=True):
                    words = record.get("words", [])
                    if record.get("error"):
                        rejected["teacher_error"] += 1
                        continue
                    if not words:
                        rejected["no_teacher_words"] += 1
                        continue
                    validate_teacher_units(info, words)
                    labels = frame_targets(words, centers, turn_start=float(info["start"]), refined=True)
                    if not (labels > 0).any():
                        rejected["no_word_frames"] += 1
                        continue
                    inputs = self._readout_inputs(row_qk, turn)
                    probabilities, penalty = self.readout(*inputs)
                    loss, number = frame_loss(probabilities, labels)
                    numerator = numerator + loss
                    if not validation:
                        numerator = numerator + 0.001 * penalty * number
                    count += number
                    covered += 1
                    if validation:
                        unadapted, _ = self.readout(*inputs, tuned=False)
                        unadapted_numerator += frame_loss(unadapted, labels)[0]
        totals = torch.cat(
            (
                torch.stack((numerator.detach(), count, count.new_tensor(covered), unadapted_numerator)),
                count.new_tensor([rejected[name] for name in FIT_REJECTIONS]),
            )
        )
        if validation:
            self._validation_totals += totals
            return
        if dist.is_initialized():
            dist.all_reduce(totals)
        self._log_coverage("train", totals)
        global_count = totals[1]
        if global_count.item() == 0:
            raise RuntimeError(
                "Timestamp training batch received zero supervised frames. "
                f"Rejections: {_rejection_summary(FIT_REJECTIONS, totals[4:])}."
            )
        self.log("train/loss", totals[0] / global_count, prog_bar=True, batch_size=1)
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        return numerator * world_size / global_count


def math_ceil_frames(samples, sample_rate, frame_seconds):
    frame_samples = round(sample_rate * frame_seconds)
    return (samples + frame_samples - 1) // frame_samples


def _rejection_summary(reasons, counts):
    return (
        ", ".join(f"{name}={int(count)}" for name, count in zip(reasons, counts.tolist(), strict=True) if count)
        or "none"
    )
