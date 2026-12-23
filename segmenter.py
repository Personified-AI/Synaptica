from __future__ import annotations

from typing import List, Protocol, Tuple

from torch import Tensor

__all__ = ["Segmenter", "BlockSegmenter"]


class Segmenter(Protocol):
    def segment(
        self, hidden: Tensor, mask: Tensor, *, is_final: bool
    ) -> List[Tuple[int, int]]: ...


class BlockSegmenter:
    def __init__(self, segment_tokens: int) -> None:
        if int(segment_tokens) <= 0:
            raise ValueError("segment_tokens must be a positive integer")
        self.segment_tokens = int(segment_tokens)

    def segment(
        self, hidden: Tensor, mask: Tensor = None, *, is_final: bool = True
    ) -> List[Tuple[int, int]]:
        return self.spans_for_length(int(hidden.shape[0]))

    def spans_for_length(self, t: int) -> List[Tuple[int, int]]:
        if t <= 0:
            return []
        w = self.segment_tokens
        if t % w != 0:
            raise ValueError(f"Block length {t} is not a multiple of segment_tokens {w}")
        return [(s, s + w) for s in range(0, t, w)]

    def __repr__(self) -> str:
        return f"BlockSegmenter(segment_tokens={self.segment_tokens})"
