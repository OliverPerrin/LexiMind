"""
Tokenizer facade for LexiMind.

Wraps HuggingFace tokenizers with a simplified interface that handles
special token management, batch encoding, and T5-specific conventions
for decoder input preparation.

Author: Oliver Perrin
Date: December 2025
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence, cast

import torch
from transformers import AutoTokenizer, PreTrainedTokenizerBase


@dataclass
class TokenizerConfig:
    pretrained_model_name: str = "google/flan-t5-base"
    max_length: int = 512
    padding: str = "max_length"
    truncation: bool = True
    lower: bool = False


class Tokenizer:
    """Lightweight façade over a HuggingFace tokenizer."""

    def __init__(self, config: TokenizerConfig | None = None) -> None:
        cfg = config or TokenizerConfig()
        self.config = cfg
        self._tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(
            cfg.pretrained_model_name
        )
        self._pad_token_id = self._resolve_id(self._tokenizer.pad_token_id)

        eos_id = self._tokenizer.eos_token_id
        bos_id = self._tokenizer.bos_token_id
        # T5 has no bos token; its decoder starts from the pad token.
        self._bos_token_id = self._pad_token_id if bos_id is None else self._resolve_id(bos_id)
        self._eos_token_id = self._resolve_id(
            eos_id if eos_id is not None else self._tokenizer.sep_token_id
        )

    @property
    def tokenizer(self) -> PreTrainedTokenizerBase:
        return self._tokenizer

    @property
    def pad_token_id(self) -> int:
        return self._pad_token_id

    @property
    def bos_token_id(self) -> int:
        return self._bos_token_id

    @property
    def eos_token_id(self) -> int:
        return self._eos_token_id

    @property
    def vocab_size(self) -> int:
        return int(self._tokenizer.vocab_size)

    @staticmethod
    def _resolve_id(value) -> int:
        if value is None:
            raise ValueError("Tokenizer is missing required special token ids")
        return int(value)

    def batch_encode(
        self,
        texts: Sequence[str],
        *,
        max_length: int | None = None,
        padding: str | None = None,
        pad_to_multiple_of: int | None = None,
    ) -> dict[str, torch.Tensor]:
        normalized = [text.lower() for text in texts] if self.config.lower else texts
        encoded = self._tokenizer(
            normalized if isinstance(normalized, (list, tuple)) else list(normalized),
            padding=padding if padding is not None else self.config.padding,
            truncation=self.config.truncation,
            max_length=self.config.max_length if max_length is None else max_length,
            pad_to_multiple_of=pad_to_multiple_of,
            return_tensors="pt",
        )
        input_ids = cast(torch.Tensor, encoded["input_ids"])
        attention_mask = cast(torch.Tensor, encoded["attention_mask"])
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask.to(dtype=torch.bool),
        }

    def decode(self, token_ids: Iterable[int]) -> str:
        return cast(
            str,
            self._tokenizer.decode(
                token_ids if isinstance(token_ids, (list, tuple)) else list(token_ids),
                skip_special_tokens=True,
            ),
        )

    def decode_batch(self, sequences: Sequence[Sequence[int]]) -> List[str]:
        prepared = [seq if isinstance(seq, (list, tuple)) else list(seq) for seq in sequences]
        return cast(List[str], self._tokenizer.batch_decode(prepared, skip_special_tokens=True))

    def prepare_decoder_inputs(self, labels: torch.Tensor) -> torch.Tensor:
        """Shift decoder labels to create input ids prefixed by BOS."""

        bos = self.bos_token_id
        pad = self.pad_token_id
        decoder_inputs = torch.full_like(labels, pad)
        decoder_inputs[:, 0] = bos
        decoder_inputs[:, 1:] = labels[:, :-1]
        decoder_inputs.masked_fill_(decoder_inputs == -100, pad)
        return decoder_inputs
