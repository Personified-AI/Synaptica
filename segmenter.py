
from __future__ import annotations

from typing import Callable, List, Optional, Protocol, Sequence, Tuple

from torch import Tensor

__all__ = [
    "Segmenter",
    "BlockSegmenter",
    "partition_slot_subspans",
    "span_overlap_submask",
]

_PRIMARY_BREAK_CHARS = frozenset("\n\r。！？；…!?;")
_SECONDARY_BREAK_CHARS = frozenset(",，:：、—)）】]》>")


class Segmenter(Protocol):

    def segment(
        self, hidden: Tensor, mask: Tensor, *, is_final: bool
    ) -> List[Tuple[int, int]]: ...


class BlockSegmenter:

    def __init__(self, segment_tokens: int) -> None:
        if int(segment_tokens) <= 0:
            raise ValueError("segment_tokens 必须是正整数")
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
            raise ValueError(f"块长 {t} 不是段长 {w} 的整数倍（余 {t % w}）")
        return [(s, s + w) for s in range(0, t, w)]

    def __repr__(self) -> str:
        return f"BlockSegmenter(segment_tokens={self.segment_tokens})"


def _piece_break_priority(piece: str, next_piece: str = "") -> int:
    if not piece:
        return 0
    if any(ch in _PRIMARY_BREAK_CHARS for ch in piece):
        return 2
    if "." in piece:
        stripped = piece.rstrip()
        if stripped.endswith(".") and not (next_piece and next_piece[:1].isdigit()):
            core = stripped[:-1]
            if not core or not core[-1:].isdigit():
                return 2
    if any(ch in _SECONDARY_BREAK_CHARS for ch in piece):
        return 1
    return 0


def partition_slot_subspans(
    token_ids: Sequence[int],
    *,
    valid_mask: Optional[Sequence[bool]] = None,
    decode_piece: Optional[Callable[[int], str]] = None,
    pad_token_id: Optional[int] = None,
    max_subspans: int = 8,
    min_sub_tokens: int = 5,
    target_sub_tokens: int = 20,
) -> List[Tuple[int, int]]:
    n_total = len(token_ids)
    if n_total <= 0:
        return []
    cap = max(1, min(8, int(max_subspans)))
    if cap == 1:
        return [(0, n_total)]

    pid = None if pad_token_id is None else int(pad_token_id)
    vlen = n_total
    if pid is not None:
        while vlen > 0 and int(token_ids[vlen - 1]) == pid:
            vlen -= 1
    if vlen <= 0:
        return [(0, n_total)]

    if valid_mask is not None:
        vm = [bool(valid_mask[i]) and i < vlen for i in range(n_total)]
    else:
        vm = [i < vlen for i in range(n_total)]

    sem_prefix = [0] * (n_total + 1)
    for i in range(n_total):
        sem_prefix[i + 1] = sem_prefix[i] + (1 if vm[i] else 0)

    def _sem_cnt(a: int, b: int) -> int:
        return sem_prefix[b] - sem_prefix[a]

    min_tok = max(2, int(min_sub_tokens))
    tgt_tok = max(min_tok * 2, int(target_sub_tokens))
    if _sem_cnt(0, vlen) < min_tok * 2:
        return [(0, n_total)]

    if decode_piece is None:
        n_parts = min(cap, max(1, round(vlen / float(tgt_tok))))
        if n_parts <= 1:
            return [(0, n_total)]
        out_u: List[Tuple[int, int]] = []
        for k in range(n_parts):
            a = (k * vlen) // n_parts
            b = n_total if k == n_parts - 1 else ((k + 1) * vlen) // n_parts
            if b > a:
                out_u.append((a, b))
        return out_u or [(0, n_total)]

    pieces = [str(decode_piece(int(token_ids[i]))) for i in range(vlen)]
    raw_spans: List[List[int]] = []
    start = 0
    for i in range(vlen - 1):
        nxt = pieces[i + 1]
        prio = _piece_break_priority(pieces[i], nxt)
        if prio == 2:
            raw_spans.append([start, i + 1, 2])
            start = i + 1
        elif prio == 1 and _sem_cnt(start, i + 1) >= min_tok:
            raw_spans.append([start, i + 1, 1])
            start = i + 1
    raw_spans.append([start, n_total, 2])

    merged: List[List[int]] = []
    for a, b, pr in raw_spans:
        if not merged:
            merged.append([a, b, pr])
            continue
        if _sem_cnt(a, b) == 0:
            merged[-1][1] = b
            merged[-1][2] = max(merged[-1][2], pr)
        elif _sem_cnt(merged[-1][0], merged[-1][1]) == 0:
            merged[-1][1] = b
            merged[-1][2] = pr
        elif _sem_cnt(a, b) < min_tok and merged[-1][2] < 2:
            merged[-1][1] = b
            merged[-1][2] = max(merged[-1][2], pr)
        else:
            merged.append([a, b, pr])

    if len(merged) >= 2 and _sem_cnt(merged[-1][0], merged[-1][1]) < min_tok and merged[-2][2] < 2:
        merged[-2][1] = merged[-1][1]
        merged.pop()

    max_span_toks = max(tgt_tok + min_tok, 28)
    while len(merged) < cap:
        idx = max(range(len(merged)), key=lambda k: _sem_cnt(merged[k][0], merged[k][1]))
        a, b, pr = merged[idx]
        if _sem_cnt(a, b) <= max_span_toks:
            break
        eff_b = min(b, vlen)
        sem_pos = [p for p in range(a, eff_b) if vm[p]]
        if len(sem_pos) < min_tok * 2:
            break
        mid = sem_pos[len(sem_pos) // 2]
        if mid <= a or mid >= b:
            break
        merged[idx : idx + 1] = [[a, mid, 1], [mid, b, pr]]

    while len(merged) > cap:
        best = min(
            range(len(merged) - 1),
            key=lambda k: (
                merged[k][2],
                _sem_cnt(merged[k][0], merged[k + 1][1]),
                merged[k + 1][1] - merged[k][0],
            ),
        )
        merged[best][1] = merged[best + 1][1]
        merged[best][2] = merged[best + 1][2]
        merged.pop(best + 1)

    merged[0][0] = 0
    merged[-1][1] = n_total
    return [(int(s[0]), int(s[1])) for s in merged if int(s[1]) > int(s[0])]


def span_overlap_submask(
    subspans: Sequence[Tuple[int, int]],
    start: int,
    end: int,
) -> int:
    if not subspans:
        return 0xFF
    full_mask = (1 << min(8, len(subspans))) - 1
    a, b = int(start), int(end)
    if b <= a:
        return full_mask
    mask = 0
    for bit, (sa, sb) in enumerate(subspans[:8]):
        if int(sa) < b and int(sb) > a:
            mask |= 1 << bit
    return mask if mask != 0 else full_mask
