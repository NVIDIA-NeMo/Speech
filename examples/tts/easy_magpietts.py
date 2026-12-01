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

import lightning.pytorch as pl
import torch.multiprocessing as mp
from omegaconf import OmegaConf, open_dict

from nemo.collections.tts.models import (
    EasyMagpieCFGDistillation,
    EasyMagpieTTSModel,
    EasyMagpieTTSModelOnlinePO,
    NemotronTTSModel,
    NemotronTTSModelOnlinePO,
)
from nemo.core.config import hydra_runner
from nemo.utils import logging
from nemo.utils.exp_manager import exp_manager

_TRAIN_MODES: list[str] = [
    "train",
    "online_cfg_distillation_train",
    "onlinepo_train",
]


@hydra_runner(config_path="conf/magpietts", config_name="easy_magpietts")
def main(cfg):
    logging.info('\nConfig Params:\n%s', OmegaConf.to_yaml(cfg, resolve=True))

    # forcing "spawn" method for multiprocessing over "fork" when choosing multiple
    # worker processes for dataloaders. By default, multiprocessing uses "fork" to create
    # worker processes, which inherit the memory state of the main process, including its
    # already initialized CUDA state. When the worker processes trieds to use
    # CUDA, it runs into conflicts with the inherited, now potentially invalid,
    # CUDA context, resuling in the CUDA initialization error. When
    # num_workers=0, all dataloading happens in the main process, so there is no
    # process forking and no CUDA context conflict. When num_workers>0, the standard way
    # to fix this is to use "spawn" to create a completely new and clean python process for
    # each worker, avoding the problematic CUDA state inheritance.
    mp.set_start_method("spawn", force=True)

    trainer = pl.Trainer(**cfg.trainer)
    trainer.callbacks.append(pl.callbacks.LearningRateMonitor(logging_interval='step', log_weight_decay=True))
    exp_manager(trainer, cfg.get("exp_manager", None))

    mode = cfg.get('mode', 'train')
    train_modes_msg = ", ".join(_TRAIN_MODES)

    if mode == 'train':
        model_cls = _select_model_class(cfg.model)
        model = model_cls(cfg=cfg.model, trainer=trainer)
    elif mode == "online_cfg_distillation_train":
        model = EasyMagpieCFGDistillation(cfg=cfg.model, trainer=trainer)
    elif mode == 'onlinepo_train':
        model_cfg = cfg.model
        with open_dict(model_cfg):
            model_cfg.reference_model_ckpt_path = cfg.init_from_ptl_ckpt
        model_cls = _select_model_class(model_cfg, mode=mode)
        model = model_cls(cfg=model_cfg, trainer=trainer)
    elif mode == 'test':
        model_cls = _select_model_class(cfg.model)
        model = model_cls(cfg=cfg.model, trainer=trainer)
    else:
        raise NotImplementedError(f"Only {train_modes_msg} and test modes are supported. Got {mode}.")

    if cfg.get("pretrained_model", None):
        model.restore_from_pretrained_checkpoint(cfg.pretrained_model)

    model.maybe_init_from_pretrained_checkpoint(cfg=cfg)

    text_checkpoint = cfg.get('pretrained_text_model_path')
    if text_checkpoint:
        if not hasattr(model, 'restore_from_text_pretrained_checkpoint'):
            raise ValueError('pretrained_text_model_path requires Nemotron-TTS V2')
        text_options = OmegaConf.to_container(cfg.get('pretrained_text_model', OmegaConf.create({})), resolve=True)
        model.restore_from_text_pretrained_checkpoint(text_checkpoint, **text_options)

    # Restore the acoustic teacher after initializing the TTS model.
    aligner_checkpoint = cfg.get('pretrained_model_text_speech_aligner') or cfg.model.get(
        'pretrained_model_text_speech_aligner'
    )
    if aligner_checkpoint:
        if not hasattr(model, 'restore_text_speech_aligner_from_pretrained_checkpoint'):
            raise ValueError('pretrained_model_text_speech_aligner requires Nemotron-TTS V2')
        model.restore_text_speech_aligner_from_pretrained_checkpoint(aligner_checkpoint)

    if mode in _TRAIN_MODES:
        trainer.fit(model)
    elif mode == 'test':
        trainer.test(model)


def _select_model_class(model_cfg, mode: str = 'train') -> type:
    """Select the v1 or v2 supervised or online policy model."""
    model_type = model_cfg.get('model_type', 'v1')
    if model_type == 'v1':
        return EasyMagpieTTSModelOnlinePO if mode == 'onlinepo_train' else EasyMagpieTTSModel
    if model_type == 'v2':
        return NemotronTTSModelOnlinePO if mode == 'onlinepo_train' else NemotronTTSModel
    raise ValueError(f"Unsupported model_type: {model_type!r}")


if __name__ == '__main__':
    main()  # noqa pylint: disable=no-value-for-parameter
