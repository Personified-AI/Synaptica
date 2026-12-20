from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor

Span = Tuple[int, int]
EdgeRow = List[Tuple[int, float]]
SubspanEdge = Tuple[int, int, float, int, int]
_MAX_DEFERRED_ELEMENTS = 4 * 1024 * 1024


@dataclass
class AttentionGraphConfig:
    pos_debias: float = 1.0
    out_degree: int = 3
    max_in_degree: int = 4
    causal: bool = True
    sym_debias: bool = False
    mutual_boost: float = 0.0
    subspan_routing: bool = False
    renyi_alpha: float = 3.0
    sub_out_degree: int = 3
    sub_max_in_degree: int = 6
    outlier_z: float = 1.15
    min_norm_weight: float = 0.50
    peak_quantile: float = 0.60
    n_prefix_slots: int = 0
    n_sem_prefix_slots: int = 0


class AttentionGraph:

    def __init__(
        self,
        rows: Sequence[EdgeRow],
        spans: Sequence[Span],
        *,
        meta: Optional[Dict[str, Any]] = None,
        sub_edges: Optional[Sequence[SubspanEdge]] = None,
    ) -> None:
        if len(rows) != len(spans):
            raise ValueError("rows 数量必须等于 spans 数量")
        self.rows: List[EdgeRow] = [list(r) for r in rows]
        self.spans: List[Span] = [(int(a), int(b)) for a, b in spans]
        self.meta: Dict[str, Any] = dict(meta or {})
        self._sub_edges: List[SubspanEdge] = [
            (int(d), int(s), float(w), int(dm) & 0xFF, int(sm) & 0xFF)
            for d, s, w, dm, sm in (sub_edges or ())
        ]

    @property
    def num_slots(self) -> int:
        return len(self.spans)

    @property
    def num_edges(self) -> int:
        if self._sub_edges:
            return len(self._sub_edges)
        return sum(len(r) for r in self.rows)

    @property
    def has_subspan_masks(self) -> bool:
        return bool(self._sub_edges)

    def edges(self) -> List[Tuple[int, int, float]]:
        out: List[Tuple[int, int, float]] = []
        for dest, row in enumerate(self.rows):
            for src, w in row:
                out.append((dest, int(src), float(w)))
        return out

    def subspan_edges(self) -> List[SubspanEdge]:
        if self._sub_edges:
            return list(self._sub_edges)
        return [(int(d), int(s), float(w), 0xFF, 0xFF) for d, s, w in self.edges()]

    def row_max(self) -> Tensor:
        vals = []
        for row in self.rows:
            vals.append(max((float(w) for _s, w in row), default=0.0))
        return torch.tensor(vals, dtype=torch.float32)

    def __repr__(self) -> str:
        return f"AttentionGraph(slots={self.num_slots}, edges={self.num_edges})"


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

    def __init__(
        self,
        spans: Sequence[Span],
        cfg: Optional[AttentionGraphConfig] = None,
        *,
        num_rows: int,
        defer_host: bool = False,
        sub_spans: Optional[Sequence[Span]] = None,
        sub_owners: Optional[Sequence[int]] = None,
        sub_bits: Optional[Sequence[int]] = None,
        token_valid_mask: Optional[Sequence[bool]] = None,
        kv_collector: Optional[Any] = None,
    ) -> None:
        self.cfg = cfg or AttentionGraphConfig()
        self.spans = validate_spans(spans, int(num_rows))
        self.T = int(num_rows)
        self.M = len(self.spans)
        self.kv_collector = kv_collector
        self._use_subspans = bool(self.cfg.subspan_routing) and bool(sub_spans)
        self.accepts_head_rows = self._use_subspans

        self.W = torch.zeros(self.M, self.M, dtype=torch.float32)
        seg = torch.full((self.T,), -1, dtype=torch.long)
        for j, (c, d) in enumerate(self.spans):
            seg[c:d] = j
        self._col_seg = seg
        self._sum_hi = torch.tensor([d - 1 for _c, d in self.spans], dtype=torch.long)
        self._first_segment = next(i for i, (c, _d) in enumerate(self.spans) if c == 0)
        ends = {d: j for j, (_c, d) in enumerate(self.spans)}
        self._sum_prev = torch.tensor([ends.get(c, 0) for c, _d in self.spans], dtype=torch.long)
        self._sum_indices = {self._sum_hi.device: (self._sum_hi, self._sum_prev)}
        self._defer_host = defer_host
        self._pending_rows: List[Tuple[Tensor, Tensor]] = []
        self._pending_elements = 0
        self._rows_seen = 0

        if self._use_subspans:
            subs = validate_spans(list(sub_spans or ()), self.T)
            u_cnt = len(subs)
            if sub_owners is None or len(sub_owners) != u_cnt:
                raise ValueError("sub_owners 长度必须等于 sub_spans 数量")
            if sub_bits is None or len(sub_bits) != u_cnt:
                raise ValueError("sub_bits 长度必须等于 sub_spans 数量")
            self.sub_spans = subs
            self.U = u_cnt
            self.sub_owners = [int(x) for x in sub_owners]
            self.sub_bits = [int(x) for x in sub_bits]
            if token_valid_mask is not None:
                if len(token_valid_mask) != self.T:
                    raise ValueError("token_valid_mask 长度必须等于 num_rows")
                vm_cpu = torch.tensor([bool(x) for x in token_valid_mask], dtype=torch.bool)
            else:
                vm_cpu = torch.ones((self.T,), dtype=torch.bool)
            self._valid_mask_cpu = vm_cpu
            self._valid_mask_by_dev: Dict[torch.device, Tensor] = {vm_cpu.device: vm_cpu}

            row_sub = torch.full((self.T,), u_cnt, dtype=torch.long)
            sub_sem_len = []
            for u, (c, d) in enumerate(subs):
                row_sub[c:d] = u
                cnt = int(vm_cpu[c:d].sum().item())
                sub_sem_len.append(float(max(1, cnt)))
            row_sub = torch.where(vm_cpu, row_sub, torch.full_like(row_sub, u_cnt))
            self._row_sub_cpu = row_sub
            self._sub_sem_len = torch.tensor(sub_sem_len, dtype=torch.float32)
            self._sub_hi_cpu = torch.tensor([d - 1 for _c, d in subs], dtype=torch.long)
            self._sub_lo_cpu = torch.tensor([c - 1 if c > 0 else -1 for c, _d in subs], dtype=torch.long)
            self._sub_indices: Dict[torch.device, Tuple[Tensor, Tensor, Tensor]] = {}
            self.W_sub = torch.zeros((u_cnt + 1, u_cnt), dtype=torch.float32)

    def _col_sum(self, rows: Tensor, *, causal_prefix: bool) -> Tensor:
        indices = self._sum_indices.get(rows.device)
        if indices is None:
            indices = self._sum_hi.to(rows.device), self._sum_prev.to(rows.device)
            self._sum_indices[rows.device] = indices
        hi, prev = indices
        if causal_prefix and rows.shape[1] < self.T:
            last = rows.shape[1] - 1
            hi = hi.clamp_max(last)
        cs = torch.cumsum(rows, dim=1, dtype=torch.float32)
        out = cs.index_select(1, hi)
        if self.M > 1:
            previous = out.index_select(1, prev)
            previous[:, self._first_segment] = 0.0
            out.sub_(previous)
        return out

    def _subspan_col_renyi(self, head_rows: Tensor, *, causal_prefix: bool) -> Tensor:
        dev = head_rows.device
        idx_t = self._sub_indices.get(dev)
        if idx_t is None:
            hi_d = self._sub_hi_cpu.to(dev)
            lo_d = self._sub_lo_cpu.to(dev)
            has_lo_d = (lo_d >= 0).view(1, 1, -1)
            idx_t = (hi_d, lo_d, has_lo_d)
            self._sub_indices[dev] = idx_t
        hi, lo, has_lo = idx_t
        vm = self._valid_mask_by_dev.get(dev)
        if vm is None:
            vm = self._valid_mask_cpu.to(dev)
            self._valid_mask_by_dev[dev] = vm

        n_cols = int(head_rows.shape[-1])
        masked = torch.where(vm[:n_cols].view(1, 1, n_cols), head_rows, torch.zeros_like(head_rows))
        if causal_prefix and n_cols < self.T:
            last = max(0, n_cols - 1)
            eff_hi = hi.clamp_max(last)
            eff_lo = lo.clamp(min=0, max=last)
        else:
            eff_hi = hi
            eff_lo = lo.clamp_min(0)
        cs = torch.cumsum(masked, dim=-1, dtype=torch.float32)
        s_h = cs.index_select(2, eff_hi)
        if bool(has_lo.any()):
            lo_vals = cs.index_select(2, eff_lo)
            s_h = s_h - torch.where(has_lo, lo_vals, torch.zeros_like(lo_vals))
        alpha = float(self.cfg.renyi_alpha)
        if alpha == 3.0:
            return (s_h * s_h * s_h).mean(dim=0)
        if alpha == 1.0:
            return s_h.mean(dim=0)
        return s_h.clamp_min(0.0).pow(alpha).mean(dim=0)

    def add_rows(self, rows: Tensor, offset: int = 0) -> None:
        if self._use_subspans:
            hr = rows.unsqueeze(0) if rows.dim() == 2 else rows
            self._add_head_rows(hr, offset, causal_prefix=False)
            return
        self._add_rows(rows, offset, causal_prefix=False)

    def add_causal_rows(self, rows: Tensor, offset: int = 0) -> None:
        if self._use_subspans:
            hr = rows.unsqueeze(0) if rows.dim() == 2 else rows
            self._add_head_rows(hr, offset, causal_prefix=True)
            return
        self._add_rows(rows, offset, causal_prefix=True)

    def add_head_rows(self, head_rows: Tensor, offset: int = 0) -> None:
        self._add_head_rows(head_rows, offset, causal_prefix=False)

    def add_causal_head_rows(self, head_rows: Tensor, offset: int = 0) -> None:
        self._add_head_rows(head_rows, offset, causal_prefix=True)

    def _add_head_rows(self, head_rows: Tensor, offset: int, *, causal_prefix: bool) -> None:
        if not self._use_subspans:
            reduced = head_rows.mean(dim=0) if head_rows.dim() == 3 else head_rows
            self._add_rows(reduced, offset, causal_prefix=causal_prefix)
            return
        n = int(head_rows.shape[1])
        if n == 0:
            return
        rsub = self._row_sub_cpu[offset : offset + n]
        if rsub.numel() == 0:
            self._rows_seen += n
            return
        if rsub.numel() != n:
            raise IndexError("注意力行超出段范围")
        colred = self._subspan_col_renyi(head_rows.detach(), causal_prefix=causal_prefix)
        size = colred.numel()
        if self._defer_host and colred.is_cuda and size <= _MAX_DEFERRED_ELEMENTS:
            if self._pending_elements + size > _MAX_DEFERRED_ELEMENTS:
                self._flush_rows()
            self._pending_rows.append((rsub, colred))
            self._pending_elements += size
        else:
            self._flush_rows()
            self.W_sub.index_add_(0, rsub, colred.cpu())
        self._rows_seen += n

    def _add_rows(self, rows: Tensor, offset: int, *, causal_prefix: bool) -> None:
        n = int(rows.shape[0])
        if n == 0:
            return
        rseg = self._col_seg[offset : offset + n]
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
        target = self.W_sub if self._use_subspans else self.W
        for index, part in zip(indices, parts):
            target.index_add_(0, index, part.cpu())
        self._pending_rows.clear()
        self._pending_elements = 0

    def finalize(self, *, meta: Optional[Dict[str, Any]] = None) -> AttentionGraph:
        self._flush_rows()
        if self._use_subspans:
            return subspan_graph_from_W(
                self.W_sub[: self.U],
                self.spans,
                self.sub_owners,
                self.sub_bits,
                self._sub_sem_len,
                self.cfg,
                meta=meta,
            )
        return graph_from_W(self.W, self.spans, self.cfg, meta=meta, T=self.T)


def _subspan_idf_peak_norm(
    W_raw: Tensor,
    owner_slot: Tensor,
    sub_sem_len: Tensor,
    *,
    is_causal: bool,
    peak_quantile: float,
) -> Tensor:
    u_cnt = int(W_raw.size(0))
    if u_cnt <= 1:
        return W_raw.float().clone()
    out = W_raw.float() / sub_sem_len.clamp_min(1.0).unsqueeze(1)
    if is_causal:
        valid_pairs = owner_slot[:, None] > owner_slot[None, :]
    else:
        valid_pairs = owner_slot[:, None] != owner_slot[None, :]
    out = out.masked_fill(~valid_pairs, 0.0)

    has_valid_row = valid_pairs.any(dim=1)
    counts = valid_pairs.float().sum(dim=0).clamp_min(1.0)
    col_mean = out.sum(dim=0) / counts
    pos_c = col_mean[col_mean > 0]
    c_floor = float(pos_c.median().item()) * 0.35 if pos_c.numel() > 0 else 1e-6
    out = out / (col_mean.unsqueeze(0) + max(c_floor, 1e-8))
    out = out.masked_fill(~valid_pairs, 0.0)

    row_peaks = out.amax(dim=1)
    active_peaks = row_peaks[has_valid_row & (row_peaks > 0)]
    q = min(max(float(peak_quantile), 0.0), 1.0)
    tau_ref = float(torch.quantile(active_peaks, q).item()) if active_peaks.numel() > 0 else 1.0
    denom = torch.clamp(row_peaks, min=max(tau_ref, 1e-8)).unsqueeze(1)
    return out / denom


def subspan_graph_from_W(
    W_sub: Tensor,
    spans: Sequence[Span],
    sub_owners: Sequence[int],
    sub_bits: Sequence[int],
    sub_sem_len: Tensor,
    cfg: Optional[AttentionGraphConfig] = None,
    *,
    meta: Optional[Dict[str, Any]] = None,
) -> AttentionGraph:
    cfg = cfg or AttentionGraphConfig(subspan_routing=True)
    m_slots = len(spans)
    u_cnt = int(W_sub.size(0))
    meta_out = dict(meta or {})
    if u_cnt <= 1 or m_slots <= 1:
        meta_out["raw_pairs"] = {}
        return AttentionGraph([[] for _ in range(m_slots)], spans, meta=meta_out, sub_edges=[])

    is_causal = bool(getattr(cfg, "causal", True))
    owner = torch.tensor([int(x) for x in sub_owners], dtype=torch.long)
    W_norm = _subspan_idf_peak_norm(
        W_sub,
        owner,
        sub_sem_len,
        is_causal=is_causal,
        peak_quantile=float(getattr(cfg, "peak_quantile", 0.60)),
    )
    S = torch.maximum(W_norm, W_norm.T)
    mb = float(getattr(cfg, "mutual_boost", 0.0))
    if not is_causal and mb > 0.0:
        S = S + mb * torch.sqrt((W_norm * W_norm.T).clamp_min(0.0))

    n_sem_pre = max(0, int(getattr(cfg, "n_sem_prefix_slots", 0)))
    n_pre = max(0, int(getattr(cfg, "n_prefix_slots", 0)))
    if float(cfg.pos_debias) > 0.0:
        dist = (owner[:, None] - owner[None, :]).abs()
        is_contig = (owner[:, None] >= n_sem_pre) & (owner[None, :] >= n_sem_pre) & (dist > 0)
        if bool(is_contig.any()):
            counts = torch.bincount(dist[is_contig], minlength=m_slots).to(S.dtype).clamp_min(1.0)
            prof = torch.bincount(dist[is_contig], weights=S[is_contig], minlength=m_slots).to(S.dtype) / counts
            prof[0] = 0.0
            far_vals = prof[3 : max(4, m_slots - n_sem_pre)]
            far_base = float(far_vals[far_vals > 0].median().item()) if bool((far_vals > 0).any()) else 0.0
            for d_fill in range(3, m_slots):
                if float(prof[d_fill].item()) <= 0.0:
                    prof[d_fill] = far_base
            if n_sem_pre > 0:
                is_cross = (owner[:, None] < n_sem_pre) ^ (owner[None, :] < n_sem_pre)
                eff_dist = torch.where(is_cross, dist.clamp(min=min(3, m_slots - 1)), dist)
            else:
                eff_dist = dist
            S = (S - float(cfg.pos_debias) * prof[eff_dist]).clamp_min(0.0)

    S.masked_fill_(owner[:, None] == owner[None, :], 0.0)
    if n_pre > 0:
        S.masked_fill_((owner[:, None] < n_pre) & (owner[None, :] < n_pre), 0.0)

    sub_kin = int(getattr(cfg, "sub_max_in_degree", 6))
    if 0 < sub_kin < u_cnt:
        col_top = torch.topk(S, sub_kin, dim=0).indices
        keep_c = torch.zeros_like(S, dtype=torch.bool).scatter_(0, col_top, True)
        S_filt = torch.where(keep_c, S, torch.zeros_like(S))
    else:
        S_filt = S

    row_peaks = S.amax(dim=1)
    new_mask = (owner >= n_pre) & (row_peaks > 0)
    pos_peaks = row_peaks[new_mask] if bool(new_mask.any()) else row_peaks[row_peaks > 0]
    tau_ref = 0.80 * float(pos_peaks.median().item()) if pos_peaks.numel() > 0 else 1.0

    sub_kout = max(1, int(getattr(cfg, "sub_out_degree", 3)))
    outlier_z = float(getattr(cfg, "outlier_z", 1.15))
    min_w = float(getattr(cfg, "min_norm_weight", 0.50))
    k_bg = min(14, max(1, u_cnt - 1))

    pair_agg: Dict[Tuple[int, int], List[int | float]] = {}
    raw_pairs: Dict[Tuple[int, int], float] = {}
    owners_l = [int(x) for x in sub_owners]
    bits_l = [int(x) for x in sub_bits]

    for u_src in range(u_cnt):
        pk_val = float(row_peaks[u_src].item())
        if pk_val <= 0.0:
            continue
        full_row = S[u_src]
        top_all = torch.topk(full_row, k_bg).values
        bg_vals = top_all[2:] if top_all.numel() > 4 else top_all
        mu = float(bg_vals.mean().item())
        sd = float(bg_vals.std(unbiased=False).item())
        raw_cut = mu + outlier_z * sd if outlier_z > 0.0 else 0.0
        denom = max(0.85 * pk_val, tau_ref, 1e-8)

        c_vals, c_dsts = torch.topk(S_filt[u_src], min(max(sub_kout * 2, 6), u_cnt))
        s_slot = owners_l[u_src]
        s_bit = 1 << (bits_l[u_src] & 7)
        kept = 0
        for raw_v, v_dst in zip(c_vals.tolist(), c_dsts.tolist()):
            d_slot = owners_l[int(v_dst)]
            if d_slot == s_slot or (s_slot < n_pre and d_slot < n_pre):
                continue
            if raw_v <= 0.0 or raw_v < raw_cut:
                continue
            w_norm = min(1.0, float(raw_v) / denom)
            if w_norm < min_w:
                continue
            d_bit = 1 << (bits_l[int(v_dst)] & 7)
            key = (d_slot, s_slot)
            cur = pair_agg.get(key)
            if cur is None:
                pair_agg[key] = [w_norm, d_bit, s_bit]
            else:
                if w_norm > float(cur[0]):
                    cur[0] = w_norm
                cur[1] = int(cur[1]) | d_bit
                cur[2] = int(cur[2]) | s_bit
            if float(raw_v) > raw_pairs.get(key, 0.0):
                raw_pairs[key] = float(raw_v)
            kept += 1
            if kept >= sub_kout:
                break

    rows: List[EdgeRow] = [[] for _ in range(m_slots)]
    sub_edges: List[SubspanEdge] = []
    for (d_slot, s_slot), (w_val, d_mask, s_mask) in pair_agg.items():
        rows[d_slot].append((s_slot, float(w_val)))
        sub_edges.append((int(d_slot), int(s_slot), float(w_val), int(d_mask), int(s_mask)))
    for r in rows:
        r.sort(key=lambda kv: -kv[1])

    meta_out["raw_pairs"] = raw_pairs
    return AttentionGraph(rows, spans, meta=meta_out, sub_edges=sub_edges)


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
