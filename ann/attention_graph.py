from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor

Span = Tuple[int, int]
EdgeRow = List[Tuple[int, float]]
_MAX_DEFERRED_ELEMENTS = 4 * 1024 * 1024


@dataclass
class AttentionGraphConfig:
    pos_debias: float = 1.0
    out_degree: int = 3
    max_in_degree: int = 4
    causal: bool = True
    sym_debias: bool = False
    mutual_boost: float = 0.0


class AttentionGraph:

    def __init__(self, rows: Sequence[EdgeRow], spans: Sequence[Span],
                 *, meta: Optional[Dict[str, Any]] = None) -> None:
        if len(rows) != len(spans):
            raise ValueError("rows 数量必须等于 spans 数量")
        self.rows: List[EdgeRow] = [list(r) for r in rows]
        self.spans: List[Span] = [(int(a), int(b)) for a, b in spans]
        self.meta: Dict[str, Any] = dict(meta or {})

    @property
    def num_slots(self) -> int:
        return len(self.spans)

    @property
    def num_edges(self) -> int:
        return sum(len(r) for r in self.rows)

    def edges(self) -> List[Tuple[int, int, float]]:
        out: List[Tuple[int, int, float]] = []
        for dest, row in enumerate(self.rows):
            for src, w in row:
                out.append((dest, int(src), float(w)))
        return out

    def row_max(self) -> Tensor:
        vals = []
        for row in self.rows:
            vals.append(max((float(w) for _s, w in row), default=0.0))
        return torch.tensor(vals, dtype=torch.float32)

    def __repr__(self) -> str:
        return (f"AttentionGraph(slots={self.num_slots}, edges={self.num_edges})")


def validate_span_intervals(spans: Sequence[Span], T: int) -> List[Span]:
    spans = [(int(a), int(b)) for a, b in spans]
    if len(spans) == 0:
        raise ValueError("spans 不能为空")
    for (a, b) in spans:
        if not (0 <= a < b <= T):
            raise ValueError(f"非法 span ({a},{b})，T={T}")
    ordered = sorted(spans)
    for (a1, b1), (a2, b2) in zip(ordered, ordered[1:]):
        if a2 < b1:
            raise ValueError(f"spans 重叠：({a1},{b1}) 与 ({a2},{b2})")
    return spans


def validate_spans(spans: Sequence[Span], T: int) -> List[Span]:
    spans = validate_span_intervals(spans, T)
    ordered = sorted(spans)
    if ordered[0][0] != 0:
        raise ValueError(f"spans 未覆盖 [0,{ordered[0][0]})，T={T}")
    if ordered[-1][1] != T:
        raise ValueError(f"spans 未覆盖 [{ordered[-1][1]},{T})，T={T}")
    for (a1, b1), (a2, b2) in zip(ordered, ordered[1:]):
        if a2 > b1:
            raise ValueError(f"spans 在 [{b1},{a2}) 有缺口，T={T}")
    return spans


class SegmentAggregator:

    def __init__(self, spans: Sequence[Span], cfg: Optional[AttentionGraphConfig] = None,
                 *, num_rows: int, defer_host: bool = False) -> None:
        self.cfg = cfg or AttentionGraphConfig()
        self.spans = validate_spans(spans, int(num_rows))
        self.T = int(num_rows)
        self.M = len(self.spans)
        self.W = torch.zeros(self.M, self.M, dtype=torch.float32)
        seg = torch.full((self.T,), -1, dtype=torch.long)
        for j, (c, d) in enumerate(self.spans):
            seg[c:d] = j
        self._col_seg = seg
        self._sum_hi = torch.tensor([d - 1 for _c, d in self.spans], dtype=torch.long)
        self._first_segment = next(i for i, (c, _d) in enumerate(self.spans) if c == 0)
        ends = {d: j for j, (_c, d) in enumerate(self.spans)}
        # A segment's left prefix is its predecessor's right prefix.
        self._sum_prev = torch.tensor([ends.get(c, 0) for c, _d in self.spans],
                                      dtype=torch.long)
        self._sum_indices = {self._sum_hi.device: (self._sum_hi, self._sum_prev)}
        self._defer_host = defer_host
        self._pending_rows: List[Tuple[Tensor, Tensor]] = []
        self._pending_elements = 0
        self._rows_seen = 0

    def _col_sum(self, rows: Tensor, *, causal_prefix: bool) -> Tensor:
        indices = self._sum_indices.get(rows.device)
        if indices is None:
            indices = self._sum_hi.to(rows.device), self._sum_prev.to(rows.device)
            self._sum_indices[rows.device] = indices
        hi, prev = indices
        if causal_prefix and rows.shape[1] < self.T:
            # Causal blocks omit trailing zeros. Their prefix sums are constant there.
            last = rows.shape[1] - 1
            hi = hi.clamp_max(last)
        cs = torch.cumsum(rows, dim=1, dtype=torch.float32)
        out = cs.index_select(1, hi)
        if self.M > 1:
            previous = out.index_select(1, prev)
            previous[:, self._first_segment] = 0.0
            out.sub_(previous)
        return out

    def add_rows(self, rows: Tensor, offset: int = 0) -> None:
        self._add_rows(rows, offset, causal_prefix=False)

    def add_causal_rows(self, rows: Tensor, offset: int = 0) -> None:
        self._add_rows(rows, offset, causal_prefix=True)

    def _add_rows(self, rows: Tensor, offset: int, *, causal_prefix: bool) -> None:
        n = int(rows.shape[0])
        if n == 0:
            return
        rseg = self._col_seg[offset:offset + n]
        if rseg.numel() == 0:
            self._rows_seen += n
            return
        colred = self._col_sum(rows.detach(), causal_prefix=causal_prefix)
        if rseg.numel() != n:
            raise IndexError("注意力行超出段范围")
        size = colred.numel()
        if self._defer_host and colred.is_cuda and size <= _MAX_DEFERRED_ELEMENTS:
            if self._pending_elements + size > _MAX_DEFERRED_ELEMENTS:
                self._flush_rows()
            self._pending_rows.append((rseg, colred))
            self._pending_elements += size
        else:
            self._flush_rows()
            self.W.index_add_(0, rseg, colred.cpu())
        self._rows_seen += n

    def _flush_rows(self) -> None:
        if not self._pending_rows:
            return
        indices, parts = zip(*self._pending_rows)
        if all(part.device == parts[0].device for part in parts):
            combined = torch.cat(parts).cpu() if len(parts) > 1 else parts[0].cpu()
            parts = combined.split([part.shape[0] for part in parts])
        for index, part in zip(indices, parts):
            self.W.index_add_(0, index, part.cpu())
        self._pending_rows.clear()
        self._pending_elements = 0

    def finalize(self, *, meta: Optional[Dict[str, Any]] = None) -> AttentionGraph:
        self._flush_rows()
        return graph_from_W(self.W, self.spans, self.cfg, meta=meta, T=self.T)


def apply_baseline_and_causal(W: Tensor, spans: Sequence[Span],
                              *, T: Optional[int] = None,
                              causal: bool = True) -> Tensor:
    spans = validate_spans(spans, int(T) if T is not None else max(b for _a, b in spans))
    if not causal:
        W = W.float().clone()
        W.fill_diagonal_(0.0)
        return W
    starts = torch.tensor([a for a, _b in spans], dtype=torch.float32)
    ends = torch.tensor([b for _a, b in spans], dtype=torch.float32)
    W = W.float().masked_fill(starts.view(1, -1) >= ends.view(-1, 1), 0.0)
    W.fill_diagonal_(0.0)
    return W


def graph_from_W(W: Tensor, spans: Sequence[Span],
                 cfg: Optional[AttentionGraphConfig] = None,
                 *, T: Optional[int] = None,
                 meta: Optional[Dict[str, Any]] = None) -> AttentionGraph:
    cfg = cfg or AttentionGraphConfig()
    spans = validate_spans(spans, int(T) if T is not None else max(b for _a, b in spans))
    M = len(spans)
    is_causal = bool(getattr(cfg, "causal", True))
    W = apply_baseline_and_causal(W, spans, T=T, causal=is_causal)
    M0 = int(W.shape[1])

    if not is_causal and float(getattr(cfg, "mutual_boost", 0.0)) > 0.0 and M0 > 1:
        W = W + float(cfg.mutual_boost) * torch.sqrt((W * W.t()).clamp_min(0.0))
        W.fill_diagonal_(0.0)

    if float(cfg.pos_debias) > 0 and M0 > 1:
        _ar = torch.arange(M0)
        if not is_causal or bool(getattr(cfg, "sym_debias", False)):
            _dist = (_ar.view(-1, 1) - _ar.view(1, -1)).abs()
            _prof_db = torch.zeros(M0)
            for _d in range(1, M0):
                _mask_d = _dist == _d
                if bool(_mask_d.any()):
                    _prof_db[_d] = W[_mask_d].mean()
            W = (W - float(cfg.pos_debias) * _prof_db[_dist]).clamp_min(0.0)
            W.fill_diagonal_(0.0)
        else:
            _dist = (_ar.view(-1, 1) - _ar.view(1, -1)).clamp_min(0)
            _prof_db = torch.zeros(M0)
            for _d in range(1, M0):
                _prof_db[_d] = W.diagonal(offset=-_d).contiguous().mean()
            _pos = _prof_db[_dist]
            W = (W - float(cfg.pos_debias) * _pos).clamp_min(0.0)

    _W_base = W if is_causal else W.clone()
    _src_mat = W

    _k = int(cfg.out_degree)
    _kin = int(cfg.max_in_degree)
    if _kin < 0 or (_k < M0 and _kin < M0):
        _col_top = torch.topk(W, _kin, dim=0).indices
        _discard = torch.ones_like(W, dtype=torch.bool)
        _discard.scatter_(0, _col_top, False)
        _src_mat = W.masked_fill(_discard, 0.0)
    if _k < M0:
        # Rank by the column-filtered scores, then read the original weights
        # in row-major order, including ties selected at the zero boundary.
        cols = torch.topk(_src_mat, _k, dim=1).indices.sort(dim=1).values
        selected = W.gather(1, cols)
        row_ids, positions = torch.nonzero(selected, as_tuple=True)
        col_ids = cols[row_ids, positions]
        weights = selected[row_ids, positions]
    else:
        row_ids, col_ids = torch.nonzero(W, as_tuple=True)
        weights = W[row_ids, col_ids]

    _cand: List[Tuple[float, int, int]] = []
    if is_causal:
        for _i, _j, _w2 in zip(row_ids.tolist(), col_ids.tolist(), weights.tolist()):
            if _i == _j or _w2 <= 0.0:
                continue
            _cand.append((_w2, int(_j), int(_i)))
            _cand.append((_w2, int(_i), int(_j)))
    else:
        for _i, _j, _w2 in zip(row_ids.tolist(), col_ids.tolist(), weights.tolist()):
            if _i == _j or _w2 <= 0.0:
                continue
            _cand.append((_w2, int(_i), int(_j)))
    _oc: Dict[int, int] = {}
    _ic: Dict[int, int] = {}
    _sel: List[Tuple[int, int, float]] = []
    _ord = sorted(_cand, key=lambda t: (-t[0], t[1], t[2]))
    for _w3, _d3, _s3 in _ord:
        if _oc.get(_s3, 0) >= _k or _ic.get(_d3, 0) >= _kin:
            continue
        _oc[_s3] = _oc.get(_s3, 0) + 1
        _ic[_d3] = _ic.get(_d3, 0) + 1
        _sel.append((_d3, _s3, _w3))
    rows: List[EdgeRow] = [[] for _ in range(M)]
    for _d3, _s3, _w3 in _sel:
        rows[_d3].append((_s3, _w3))

    merged: List[EdgeRow] = []
    for row in rows:
        acc: Dict[int, float] = {}
        for src, w in row:
            acc[int(src)] = acc.get(int(src), 0.0) + float(w)
        merged.append(sorted(acc.items(), key=lambda kv: -kv[1]))
    if meta is None:
        meta = {}
    pairs = [(dest, src) for dest, row in enumerate(merged) for src, _w in row]
    _raw_pairs: Dict[tuple, float] = {}
    if pairs:
        dest, src = torch.tensor(pairs, dtype=torch.long).unbind(1)
        if is_causal:
            forward = _W_base[dest, src].tolist()
            reverse = _W_base[src, dest].tolist()
            _raw_pairs = {pair: max(a, b) for pair, a, b in zip(pairs, forward, reverse)}
        else:
            direct = _W_base[dest, src].tolist()
            _raw_pairs = {pair: float(a) for pair, a in zip(pairs, direct)}

    meta["raw_pairs"] = _raw_pairs
    return AttentionGraph(merged, spans, meta=meta)
