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

from typing import Optional

import torch
import torch.nn as nn

__all__ = ['LanguageConditioningMixin']


class LanguageConditioningMixin:
    """Encoder-side language conditioning: a language embedding table and the rules for reading it.

    An encoder conditions on language by adding a per-language bias to its activations. This mixin owns
    what is the same wherever that is done: the table, its initialization, the resolution of a batch's
    language IDs and the inference-time language. It does not own *where* a bias is injected; each encoder
    builds its own projections with :meth:`make_language_projection` and applies them with
    :meth:`language_bias` at the points of its topology it chooses.

    Usage::

        class MyEncoder(LanguageConditioningMixin, nn.Module):
            def __init__(self, d_model, num_languages=0, auto_language_id=None):
                super().__init__()
                self.init_language_conditioning(
                    d_model=d_model, num_languages=num_languages, auto_language_id=auto_language_id
                )
                self.output_language_proj = self.make_language_projection(d_model)

            def forward(self, x, language_ids=None):  # x: (B, T, D)
                language_ids = self.resolve_language_ids(language_ids, x.size(0), x.device)
                bias = self.language_bias(self.output_language_proj, language_ids)
                return x if bias is None else x + bias.unsqueeze(1)

    With ``num_languages=0`` nothing is built: the encoder has the parameters and the outputs it would have
    without this mixin.
    """

    def init_language_conditioning(
        self,
        d_model: int,
        num_languages: int = 0,
        auto_language_id: Optional[int] = None,
        language_embed_dim: Optional[int] = None,
        language_embed_init_std: float = 0.02,
    ) -> None:
        """Build the language embedding table, or record that there is none.

        Call from the encoder's ``__init__`` after ``nn.Module.__init__``.

        Args:
            d_model: Encoder width, used as the table width when ``language_embed_dim`` is None.
            num_languages: Rows in the table; ``0`` disables language conditioning.
            auto_language_id: Row standing for "language not specified". Used whenever a call carries no
                language and none was set with :meth:`set_inference_language`. Required when
                ``num_languages > 0``.
            language_embed_dim: Table width; ``None`` uses ``d_model``.
            language_embed_init_std: Standard deviation of the table's normal initialization.
        """
        if isinstance(num_languages, bool) or int(num_languages) != num_languages or num_languages < 0:
            raise ValueError(f"num_languages must be a non-negative integer, got {num_languages}.")
        self.num_languages = int(num_languages)
        self._inference_language_id = None
        if self.num_languages == 0:
            if auto_language_id is not None:
                raise ValueError("auto_language_id was given, but num_languages=0 disables language conditioning.")
            self.auto_language_id = None
            self.language_embed_dim = None
            self.language_embedding = None
            return

        if auto_language_id is None:
            raise ValueError("auto_language_id is required when num_languages > 0.")
        self.auto_language_id = self._check_language_id(auto_language_id, name="auto_language_id")
        self.language_embed_dim = int(language_embed_dim) if language_embed_dim else int(d_model)
        self.language_embedding = nn.Embedding(self.num_languages, self.language_embed_dim)
        nn.init.normal_(self.language_embedding.weight, mean=0.0, std=float(language_embed_init_std))

    @property
    def use_language_conditioning(self) -> bool:
        """Whether this encoder was built with a language embedding table."""
        return self.language_embedding is not None

    @property
    def inference_language_id(self) -> Optional[int]:
        """Row set by :meth:`set_inference_language`, or ``None`` for ``auto_language_id``."""
        return self._inference_language_id

    def make_language_projection(self, out_dim: int) -> Optional[nn.Linear]:
        """Build one injection site's ``embedding -> activation`` projection.

        The projection is zero-initialized, so a new site starts as an exact identity and adding it to a
        recipe does not change the model at step 0. Returns ``None`` when there is no table, which keeps the
        site out of the state dict.
        """
        if not self.use_language_conditioning:
            return None
        projection = nn.Linear(self.language_embed_dim, out_dim)
        nn.init.zeros_(projection.weight)
        nn.init.zeros_(projection.bias)
        return projection

    def set_inference_language(self, language_id: Optional[int]) -> None:
        """Set the row used by calls that carry no language, such as streaming steps and export.

        ``None`` restores the fallback to ``auto_language_id``.
        """
        if language_id is None:
            self._inference_language_id = None
            return
        if not self.use_language_conditioning:
            raise ValueError(f"Language id {language_id} was given, but this encoder has no language conditioning.")
        self._inference_language_id = self._check_language_id(language_id, name="language id")

    def resolve_language_ids(self, language_ids, batch_size: int, device) -> Optional[torch.Tensor]:
        """Validate the language IDs of a call and fill in the default ones.

        Args:
            language_ids: ``(B,)`` rows of the table, or ``None`` to use the inference language (or
                ``auto_language_id`` when none is set).
            batch_size: Batch size of the call.
            device: Device of the call.

        Returns:
            ``(B,)`` long tensor of rows, or ``None`` when the encoder has no language conditioning.
        """
        if not self.use_language_conditioning:
            if language_ids is not None:
                raise ValueError(
                    "language_ids were given, but this encoder has no language conditioning; "
                    "set num_languages to build the language embedding table."
                )
            return None

        if language_ids is None:
            fill = self.auto_language_id if self._inference_language_id is None else self._inference_language_id
            return torch.full((batch_size,), fill, dtype=torch.long, device=device)

        language_ids = torch.as_tensor(language_ids).reshape(-1)
        if language_ids.is_floating_point() or language_ids.is_complex() or language_ids.dtype == torch.bool:
            raise ValueError(f"language_ids must be integers, got dtype {language_ids.dtype}.")
        if language_ids.numel() != batch_size:
            raise ValueError(
                f"language_ids must have one entry per batch element ({batch_size}), got {language_ids.numel()}."
            )
        # Range-checked only on the host: on an accelerator the check would synchronize every call, and the
        # embedding lookup rejects rows out of range anyway.
        if language_ids.device.type == 'cpu' and bool(
            ((language_ids < 0) | (language_ids >= self.num_languages)).any()
        ):
            raise ValueError(f"language_ids must be in [0, {self.num_languages}), got {language_ids.tolist()}.")
        return language_ids.to(device=device, dtype=torch.long)

    def language_bias(self, projection: Optional[nn.Linear], language_ids: Optional[torch.Tensor]):
        """``(B, out_dim)`` bias of one injection site, or ``None`` when the site is inactive."""
        if projection is None or language_ids is None:
            return None
        return projection(self.language_embedding(language_ids))

    def _check_language_id(self, language_id, name: str) -> int:
        if isinstance(language_id, bool) or int(language_id) != language_id:
            raise ValueError(f"{name} must be an integer, got {language_id}.")
        language_id = int(language_id)
        if not 0 <= language_id < self.num_languages:
            raise ValueError(f"{name} must be in [0, {self.num_languages}), got {language_id}.")
        return language_id
