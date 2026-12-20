from __future__ import annotations

import unicodedata
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

_LEN_GATE_L0 = 5.0
_POOL_SCORE_ELEMENTS = 8 * 1024 * 1024
_TIE_TOL = 1e-5
__all__ = [
    "SeqMatcher",
    "dedup_anchors",
    "kadane_diagonals",
    "kadane_rows",
    "len_gate",
    "merge_topk_newest_ties",
    "token_effective_len",
    "topk_newest_ties",
]


def merge_topk_newest_ties(
    items: Sequence[Tuple[int, float, int]],
    k: int,
    *,
    tol: float = _TIE_TOL,
) -> List[Tuple[int, float, int]]:
    kk = min(max(0, int(k)), len(items))
    if kk <= 0:
        return []
    ordered = sorted(items, key=lambda x: (-float(x[1]), -int(x[0])))
    if tol <= 0.0 or len(ordered) <= 1:
        return ordered[:kk]
    out: List[Tuple[int, float, int]] = []
    cluster: List[Tuple[int, float, int]] = [ordered[0]]
    anchor = float(ordered[0][1])
    for it in ordered[1:]:
        sc = float(it[1])
        if anchor - sc <= tol:
            cluster.append(it)
            continue
        if len(cluster) > 1:
            cluster.sort(key=lambda x: (-int(x[0]), -float(x[1])))
        out.extend(cluster)
        if len(out) >= kk:
            return out[:kk]
        cluster = [it]
        anchor = sc
    if len(cluster) > 1:
        cluster.sort(key=lambda x: (-int(x[0]), -float(x[1])))
    out.extend(cluster)
    return out[:kk]


def topk_newest_ties(
    scores: Tensor,
    slots: Sequence[int],
    lens: Tensor,
    k: int,
    *,
    tol: float = _TIE_TOL,
) -> List[Tuple[int, float, int]]:
    n = int(scores.numel())
    kk = min(max(0, int(k)), n)
    if kk <= 0:
        return []
    sc_cpu = scores.detach().to(device="cpu", dtype=torch.float32)
    ln_cpu = lens.detach().to(device="cpu")
    vals, _ = torch.topk(sc_cpu, kk)
    cut = float(vals[-1])
    if cut > 0.0:
        thresh = max(cut - tol, 1e-12) if tol > 0.0 else cut
        band = torch.nonzero(sc_cpu >= thresh, as_tuple=False).flatten()
        if int(band.numel()) <= 4096:
            cands = [(int(slots[i]), float(sc_cpu[i]), int(ln_cpu[i])) for i in band.tolist()]
            return merge_topk_newest_ties(cands, kk, tol=tol)
        b_idx = band.tolist()
        b_sc = sc_cpu[band].to(torch.float64)
        b_sl = torch.tensor([int(slots[i]) for i in b_idx], dtype=torch.float64)
        denom = float(b_sl.max().item()) + 1.0
        q_sc = torch.round(b_sc / tol) if tol > 0.0 else b_sc
        key = q_sc + b_sl / max(denom, 1.0)
        _, rel = torch.topk(key, kk)
        return [
            (int(slots[b_idx[j]]), float(sc_cpu[b_idx[j]]), int(ln_cpu[b_idx[j]]))
            for j in rel.tolist()
        ]
    pos = torch.nonzero(sc_cpu > 0.0, as_tuple=False).flatten().tolist()
    pos_items = [(int(slots[i]), float(sc_cpu[i]), int(ln_cpu[i])) for i in pos]
    out = merge_topk_newest_ties(pos_items, kk, tol=tol)
    rem = kk - len(out)
    if rem > 0:
        nonpos = torch.nonzero(sc_cpu <= 0.0, as_tuple=False).flatten().tolist()
        if nonpos:
            np_items = [(int(slots[i]), float(sc_cpu[i]), int(ln_cpu[i])) for i in nonpos]
            out.extend(merge_topk_newest_ties(np_items, rem, tol=tol))
    return out[:kk]


def dedup_anchors(
    items: Sequence[Tuple[int, float, int]],
    slot_tokens_fn: Any,
    k: int,
    *,
    jaccard_threshold: float = 0.20,
    min_slot_gap: int = 0,
    query_spans: Optional[Any] = None,
    query_weights: Optional[Sequence[float]] = None,
    tie_tol: float = 1e-4,
) -> List[Tuple[int, float, int]]:
    kk = max(0, int(k))
    if kk == 0 or not items:
        return []
    gap = max(0, int(min_slot_gap))
    jth = float(jaccard_threshold)
    if kk == 1 or (jth <= 0.0 and gap <= 0 and not query_spans):
        return list(items[:kk])

    tol = max(0.0, float(tie_tol))
    best_sc = float(items[0][1])
    div_floor = 0.35 * best_sc
    qw = [max(0.0, float(x)) for x in query_weights] if query_weights is not None else None
    n_qw = len(qw) if qw is not None else 0
    picked: List[Tuple[int, float, int]] = []
    picked_sets: List[set] = []
    tok_cache: Dict[int, set] = {}

    def _tok_set(sl: int) -> set:
        if jth <= 0.0:
            return set()
        s = tok_cache.get(sl)
        if s is None:
            s = set(slot_tokens_fn(sl))
            tok_cache[sl] = s
        return s

    def _is_dup(sl: int, cur_set: set) -> bool:
        if gap > 0 and any(abs(sl - int(p[0])) <= gap for p in picked):
            return True
        if jth > 0.0 and cur_set:
            for ps in picked_sets:
                if not ps:
                    continue
                u = len(cur_set | ps)
                if u > 0 and (len(cur_set & ps) / u) >= jth:
                    return True
        return False

    def _span_w(lo: int, hi: int) -> float:
        if qw is None:
            return float(max(0, hi - lo))
        a = max(0, lo)
        b = min(n_qw, hi)
        return sum(qw[a:b]) if b > a else 0.0

    def _spans_overlap(sp_a: Tuple[int, int], sp_b: Tuple[int, int]) -> bool:
        a0, a1 = sp_a
        b0, b1 = sp_b
        o0 = max(a0, b0)
        o1 = min(a1, b1)
        if o1 <= o0:
            return False
        wa = _span_w(a0, a1)
        if wa <= 0.0:
            wa = float(max(1, a1 - a0))
        wb = _span_w(b0, b1)
        if wb <= 0.0:
            wb = float(max(1, b1 - b0))
        w_ov = _span_w(o0, o1)
        if w_ov <= 0.0 and qw is None:
            w_ov = float(o1 - o0)
        return (w_ov / min(wa, wb)) >= 0.5

    def _group_bands(seq: Sequence[Tuple[int, float, int]]) -> List[List[Tuple[int, float, int]]]:
        bands: List[List[Tuple[int, float, int]]] = []
        if not seq:
            return bands
        cur = [seq[0]]
        ref = float(seq[0][1])
        for it in seq[1:]:
            if abs(float(it[1]) - ref) <= tol:
                cur.append(it)
            else:
                bands.append(cur)
                cur = [it]
                ref = float(it[1])
        bands.append(cur)
        return bands

    cluster_reps: List[Optional[Tuple[int, int]]] = []
    cluster_raw: List[List[Tuple[int, float, int]]] = []
    if not query_spans:
        cluster_reps.append(None)
        cluster_raw.append(list(items))
    else:
        for it in items:
            sl = int(it[0])
            q_sp = query_spans.get(sl)
            matched_c = -1
            for ci, rep in enumerate(cluster_reps):
                if q_sp is None and rep is None:
                    matched_c = ci
                    break
                if q_sp is not None and rep is not None and _spans_overlap(q_sp, rep):
                    matched_c = ci
                    break
            if matched_c >= 0:
                cluster_raw[matched_c].append(it)
            else:
                cluster_reps.append(q_sp)
                cluster_raw.append([it])

    n_clusters = len(cluster_raw)
    cluster_bands: List[List[List[Tuple[int, float, int]]]] = [_group_bands(c) for c in cluster_raw]
    cluster_picked: List[List[int]] = [[] for _ in range(n_clusters)]

    def _peek_quota_score(ci: int) -> Optional[Tuple[float, float]]:
        b_list = cluster_bands[ci]
        while b_list and not b_list[0]:
            b_list.pop(0)
        if not b_list:
            return None
        top_it = b_list[0][0]
        raw_sc = float(top_it[1])
        q_sc = raw_sc if int(top_it[2]) >= 2 else (raw_sc * 0.55)
        return raw_sc, q_sc

    def _pop_next(ci: int) -> Optional[Tuple[Tuple[int, float, int], set]]:
        b_list = cluster_bands[ci]
        refs = cluster_picked[ci]
        while b_list:
            rem = b_list[0]
            if not rem:
                b_list.pop(0)
                continue
            if not refs:
                best_idx = 0
            else:
                best_idx = 0
                best_dist = -1
                for idx, cand in enumerate(rem):
                    csl = int(cand[0])
                    d = min(abs(csl - r) for r in refs)
                    if d > best_dist:
                        best_dist = d
                        best_idx = idx
            it = rem.pop(best_idx)
            if not rem:
                b_list.pop(0)
            sl = int(it[0])
            cur_set = _tok_set(sl)
            if _is_dup(sl, cur_set):
                continue
            return it, cur_set
        return None

    use_floor = bool(query_spans) and n_clusters > 1
    while len(picked) < kk:
        active: List[Tuple[int, float, float]] = []
        for ci in range(n_clusters):
            qs = _peek_quota_score(ci)
            if qs is not None:
                active.append((ci, qs[0], qs[1]))
        if not active:
            break
        if use_floor:
            above = [(ci, rsc, qsc) for ci, rsc, qsc in active if rsc >= div_floor]
            pool_c = above if above else active
        else:
            pool_c = active
        best_ci = max(
            pool_c,
            key=lambda x: (x[2] / float(len(cluster_picked[x[0]]) + 1), x[1], -x[0]),
        )[0]
        got = _pop_next(best_ci)
        if got is None:
            continue
        it, cur_set = got
        picked.append(it)
        picked_sets.append(cur_set)
        cluster_picked[best_ci].append(int(it[0]))
    return picked


def token_effective_len(piece: str) -> int:
    return sum(1 for ch in piece if unicodedata.category(ch)[0] in ("L", "N"))


def len_gate(lens: Optional[Tensor]) -> Optional[Tensor]:
    if lens is None:
        return None
    return (lens.float() / _LEN_GATE_L0).clamp(max=1.0)


def kadane_diagonals(
    S: Tensor,
    *,
    bridge_mask: Optional[Tensor] = None,
    return_index: bool = False,
) -> Tuple[Tensor, ...]:
    if S.dim() != 3:
        raise ValueError(f"kadane_diagonals 需要三维张量 (B, Nq, M)，收到 {tuple(S.shape)}")
    B, Nq, M = int(S.shape[0]), int(S.shape[1]), int(S.shape[2])
    dev = S.device
    best = S.new_zeros(B)
    best_len = torch.zeros((B,), dtype=torch.long, device=dev)
    if B == 0 or Nq == 0 or M == 0:
        if return_index:
            neg = torch.full((B,), -1, dtype=torch.long, device=dev)
            return best, best_len, neg, neg.clone()
        return best, best_len

    cur = S.new_zeros(B, M)
    cur_len = torch.zeros((B, M), dtype=torch.long, device=dev)
    cur_gap = torch.zeros((B, M), dtype=torch.long, device=dev) if bridge_mask is not None else None
    zero_f = S.new_zeros(B, M)
    zero_l = torch.zeros((B, M), dtype=torch.long, device=dev)
    if return_index:
        best_ei = torch.full((B,), -1, dtype=torch.long, device=dev)
        best_ej = torch.full((B,), -1, dtype=torch.long, device=dev)

    for i in range(Nq):
        row = S[:, i, :]
        pos = row > 0
        if i == 0:
            cur = torch.where(pos, row, zero_f)
            cur_len = pos.to(torch.long)
            if cur_gap is not None:
                cur_gap = zero_l
        else:
            prev = F.pad(cur[:, :-1], (1, 0))
            prev_l = F.pad(cur_len[:, :-1], (1, 0))
            if bridge_mask is not None and cur_gap is not None:
                prev_g = F.pad(cur_gap[:, :-1], (1, 0))
                br = (~pos) & bridge_mask[:, i, :] & (prev > 0) & (prev_g < 2)
                cur = torch.where(pos, prev + row, torch.where(br, prev, zero_f))
                cur_len = torch.where(pos | br, prev_l + 1, zero_l)
                cur_gap = torch.where(br, prev_g + 1, zero_l)
            else:
                cur = torch.where(pos, prev + row, zero_f)
                cur_len = torch.where(pos, prev_l + 1, zero_l)
        rmax, rj = cur.max(dim=1)
        better = rmax > best
        best = torch.where(better, rmax, best)
        chosen_len = cur_len.gather(1, rj.unsqueeze(1)).squeeze(1)
        best_len = torch.where(better, chosen_len, best_len)
        if return_index:
            best_ei = torch.where(better, torch.full_like(best_ei, i), best_ei)
            best_ej = torch.where(better, rj, best_ej)

    if return_index:
        has_run = best_len > 0
        neg = torch.full((B,), -1, dtype=torch.long, device=dev)
        best_i0 = torch.where(has_run, best_ei - best_len + 1, neg)
        best_j0 = torch.where(has_run, best_ej - best_len + 1, neg)
        return best, best_len, best_i0, best_j0
    return best, best_len


def _positive_runs_cpu(x: np.ndarray, valid: Optional[np.ndarray], return_index: bool):
    batch, steps = x.shape
    cur = np.zeros(batch, dtype=x.dtype)
    best = np.zeros_like(cur)
    start = np.zeros(batch, dtype=np.int64)
    best_len = np.zeros_like(start)
    best_start = np.full_like(start, -1)
    with np.errstate(over="ignore", invalid="ignore"):
        for t in range(steps):
            column = x[:, t]
            positive = column > 0
            if valid is not None:
                positive &= valid[:, t]
            reset = ~positive
            np.copyto(cur, 0, where=reset)
            np.copyto(start, t + 1, where=reset)
            np.add(cur, column, out=cur, where=positive)
            better = cur > best
            np.copyto(best, cur, where=better)
            np.copyto(best_len, t + 1 - start, where=better)
            if return_index:
                np.copyto(best_start, start, where=better)
    result = torch.from_numpy(best), torch.from_numpy(best_len)
    return (*result, torch.from_numpy(best_start)) if return_index else result


def kadane_rows(
    X: Tensor,
    valid: Optional[Tensor] = None,
    *,
    return_index: bool = False,
) -> Tuple[Tensor, Tensor]:
    if X.dim() != 2:
        raise ValueError(f"kadane_rows 需要二维矩阵，收到 {tuple(X.shape)}")
    if (type(X) is Tensor and X.device.type == "cpu" and X.layout == torch.strided
            and X.dtype in (torch.float32, torch.float64) and not X.requires_grad
            and not X.is_neg()
            and (valid is None or (type(valid) is Tensor and valid.device == X.device
                                   and valid.layout == torch.strided
                                   and valid.dtype == torch.bool and valid.shape == X.shape))):
        return _positive_runs_cpu(X.numpy(), None if valid is None else valid.numpy(),
                                  return_index)
    B, T = int(X.shape[0]), int(X.shape[1])
    dev = X.device
    zero = X.new_zeros(B)
    best = zero.clone()
    best_s = torch.full((B,), -1, dtype=torch.long, device=dev)
    best_n = torch.zeros(B, dtype=torch.long, device=dev)
    cur = zero.clone()
    cur_s = torch.zeros(B, dtype=torch.long, device=dev)
    floating = X.is_floating_point()
    for t in range(T):
        x = X[:, t]
        if valid is not None:
            x = torch.where(valid[:, t], x, zero)
        pos = x > 0
        if floating:
            cur = torch.where(pos, cur + x, zero)
            cur_s = torch.where(pos, cur_s, t + 1)
        else:
            # An overflowing integer sum can become non-positive mid-run.
            restart = (~pos) | (cur <= 0)
            cur = torch.where(restart, x.clamp_min(0.0), cur + x)
            cur = torch.where(pos, cur, zero)
            cur_s = torch.where(restart, t, cur_s)
        better = pos & (cur > best)
        best = torch.where(better, cur, best)
        if return_index:
            best_s = torch.where(better, cur_s, best_s)
        best_n = torch.where(better, (t - cur_s + 1).to(torch.long), best_n)
    if return_index:
        return best, best_n, best_s
    return best, best_n

class SeqMatcher:

    def __init__(self, *, theta: float = 0.4, normalize: bool = True) -> None:
        if not 0.0 <= float(theta) < 1.0:
            raise ValueError(f"theta 必须在 [0, 1)，收到 {theta!r}")
        self.theta = float(theta)
        self.normalize = bool(normalize)

        self._cand_cache: dict = {}
        self._cand_hit = 0
        self._cand_miss = 0

        self._cand_max = 8

        self.score_device: Optional[torch.device] = None

        self._sp_cache: dict = {}
        self._sp_max = 4

        if not self.normalize:

            import warnings

            warnings.warn(
                "SeqMatcher(normalize=False)：调用方必须保证传入的每行特征已是"
                "单位长度，否则打分不是余弦且会静默失真（近零行会被放大）。"
                "不确定就保持 normalize=True。",
                RuntimeWarning,
                stacklevel=2,
            )

    @staticmethod
    def _cand_key_ok(entry, feats) -> bool:
        refs = entry[3] if len(entry) > 3 else None
        if refs is None or len(refs) != len(feats):
            return False
        return all(a is b for a, b in zip(refs, feats))

    def _prep(self, tokens: Tensor) -> Tensor:
        x = torch.as_tensor(tokens, dtype=torch.float32)
        if x.dim() != 2:
            raise ValueError(f"token 特征必须是 (n, k)，收到 {tuple(x.shape)}")
        if self.normalize:
            x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        return x

    def score_matrix(
        self,
        ref_feat: Tensor,
        b_feat: Tensor,
        freq_a: Optional[Tensor] = None,
        freq_b: Optional[Tensor] = None,
    ) -> Tensor:
        A = self._prep(ref_feat)
        B = self._prep(b_feat)
        C = A @ B.t()
        th = float(self.theta)
        # Tiny thresholds can round to zero in the matmul dtype.
        if not (th >= torch.finfo(C.dtype).tiny):
            C = C.clamp_min(0.0)
        if th > 0.0:
            C.masked_fill_(~(C >= th), 0.0)
        ga = len_gate(freq_a)
        gb = len_gate(freq_b)
        if ga is not None and gb is not None:
            C = C * torch.minimum(
                ga.reshape(-1, 1).to(C.device),
                gb.reshape(1, -1).to(C.device),
            )
        elif ga is not None:
            C = C * ga.reshape(-1, 1).to(C.device)
        elif gb is not None:
            C = C * gb.reshape(1, -1).to(C.device)
        return C

    def score(
        self,
        ref_feat: Tensor,
        b_feat: Tensor,
        *,
        freq_a: Optional[Tensor] = None,
        freq_b: Optional[Tensor] = None,
    ) -> Tuple[float, int]:
        raw, L, _i = self.align(ref_feat, b_feat, freq_a=freq_a, freq_b=freq_b)
        return (float(raw) if L > 0 else 0.0), int(L)

    def align(
        self,
        ref_feat: Tensor,
        b_feat: Tensor,
        *,
        freq_a: Optional[Tensor] = None,
        freq_b: Optional[Tensor] = None,
    ) -> Tuple[float, int, int]:
        S = self.score_matrix(ref_feat, b_feat, freq_a, freq_b)
        if int(S.shape[0]) == 0 or int(S.shape[1]) == 0:
            return 0.0, 0, -1
        _sum, _len, _i0, _j0 = kadane_diagonals(S.unsqueeze(0), return_index=True)
        return float(_sum[0]) if int(_len[0]) > 0 else 0.0, int(_len[0]), int(_i0[0])

    def best_of(
        self,
        query_feat: Tensor,
        pool: Sequence[Any],
        *,
        freq_q: Optional[Tensor] = None,
        query_valid: Optional[int] = None,
        cand_valid: Optional[Sequence[int]] = None,
        exclude_slot: Optional[int] = None,
        cand_ids: Optional[Sequence[Sequence[int]]] = None,
        bad_ids: Optional[set] = None,
    ) -> Optional[Tuple[int, float, int]]:
        got = self.top_of(query_feat, pool, k=1, freq_q=freq_q, query_valid=query_valid,
                          cand_valid=cand_valid, exclude_slot=exclude_slot,
                          cand_ids=cand_ids, bad_ids=bad_ids)
        return got[0] if got else None

    def top_of(
        self,
        query_feat: Tensor,
        pool: Sequence[Any],
        *,
        k: int = 1,
        freq_q: Optional[Tensor] = None,
        query_valid: Optional[int] = None,
        cand_valid: Optional[Sequence[int]] = None,
        exclude_slot: Optional[int] = None,
        cand_ids: Optional[Sequence[Sequence[int]]] = None,
        bad_ids: Optional[set] = None,
    ) -> List[Tuple[int, float, int]]:
        out = self._score_pool(query_feat, pool, freq_q=freq_q, query_valid=query_valid,
                               cand_valid=cand_valid, exclude_slot=exclude_slot,
                               cand_ids=cand_ids, bad_ids=bad_ids)
        if out is None:
            return []
        slots, scores, lens = out
        kk = max(0, int(k))
        if kk == 0:
            return []
        kk = min(kk, int(scores.numel()))
        if kk <= 0:
            return []
        return topk_newest_ties(scores, slots, lens, kk)

    def premove_freqs(self, freqs: Sequence[Optional[Tensor]], *, device) -> List[Optional[Tensor]]:
        idx = [i for i, f in enumerate(freqs) if f is not None]
        out: List[Optional[Tensor]] = list(freqs)
        if not idx:
            return out
        lens = [int(torch.as_tensor(freqs[i]).numel()) for i in idx]
        n = max(lens)
        buf = torch.zeros(len(idx), n, dtype=torch.float32)
        for j, i in enumerate(idx):
            f = torch.as_tensor(freqs[i]).reshape(-1).float()
            buf[j, : int(f.numel())] = f
        buf = buf.to(device)
        for j, i in enumerate(idx):
            out[i] = buf[j, : lens[j]].contiguous()
        return out

    def _score_pool(
        self,
        query_feat: Tensor,
        pool: Sequence[Any],
        *,
        freq_q: Optional[Tensor] = None,
        query_valid: Optional[int] = None,
        cand_valid: Optional[Sequence[int]] = None,
        exclude_slot: Optional[int] = None,
        cand_ids: Optional[Sequence[Sequence[int]]] = None,
        bad_ids: Optional[set] = None,
    ):
        if not pool:
            return None
        slots = [int(it[0]) for it in pool]
        feats = [it[1] for it in pool]
        freqs = [it[2] if len(it) > 2 else None for it in pool]
        qp = self._prep(query_feat)
        if self.score_device is not None:
            qp = qp.to(self.score_device)

        lengths = [int(f.shape[0]) for f in feats]
        kdim = int(qp.shape[1])
        for f, ln in zip(feats, lengths):
            if int(f.shape[1]) != kdim:
                raise ValueError(f"候选的每 token 维度 {int(f.shape[1])} 与查询的 {kdim} 不一致")
        nq = int(qp.shape[0])
        m_max = max(lengths) if lengths else 0
        B = len(feats)
        if nq == 0 or m_max == 0 or B == 0:
            return None

        T = max(nq, m_max)
        _nq_v = int(nq) if query_valid is None else max(0, min(int(query_valid), int(nq)))
        _ckey = (tuple(id(f) for f in feats), int(T), int(_nq_v),
                 None if cand_valid is None else tuple(cand_valid))
        _cgot = self._cand_cache.get(_ckey)
        if _cgot is not None and self._cand_key_ok(_cgot, feats):
            self._cand_hit += 1
            cols, mask, gb_pad = _cgot[0], _cgot[1], _cgot[2]
        else:
            self._cand_miss += 1
            cols = qp.new_zeros(B, m_max, kdim)
            for b, (f, ln) in enumerate(zip(feats, lengths)):
                cols[b, :ln] = self._prep(f)

            valid_lengths = lengths.copy()
            for b, ln in enumerate(lengths):
                if cand_valid is not None and b < len(cand_valid) and cand_valid[b] is not None:
                    valid_lengths[b] = min(ln, max(0, int(cand_valid[b])))
            valid_cols = torch.tensor(valid_lengths, device=qp.device)
            mask = torch.arange(m_max, device=qp.device) < valid_cols[:, None]
            _gb_list = [len_gate(fq) for fq in freqs]
            gb_pad = None
            if any(g is not None for g in _gb_list):
                gb_pad = qp.new_ones(B, m_max)
                for b, (g, ln) in enumerate(zip(_gb_list, lengths)):
                    if g is not None:
                        gb_pad[b, :ln] = g.to(gb_pad.device).reshape(-1)
            if len(self._cand_cache) >= self._cand_max:
                self._cand_cache.clear()

            self._cand_cache[_ckey] = (cols, mask, gb_pad, list(feats))

        _mkey = (
            _ckey,
            id(query_feat),
            (None if freq_q is None else id(freq_q)),
            (None if exclude_slot is None else int(exclude_slot)),
            (None if not bad_ids else frozenset(int(x) for x in bad_ids)),
            (None if cand_ids is None else id(cand_ids)),
        )
        _mhit = self._sp_cache.get(_mkey)
        if _mhit is not None and self._sp_key_ok(_mhit, query_feat, feats, freq_q):
            return _mhit[0], _mhit[1], _mhit[2]

        gq_v = len_gate(freq_q)
        if gq_v is not None:
            gq_v = gq_v.reshape(-1)
            if int(gq_v.numel()) < _nq_v:
                raise ValueError(f"freq_q 长度 {int(gq_v.numel())} 小于有效查询长度 {_nq_v}")
            gq_v = gq_v[:_nq_v].to(device=qp.device, dtype=qp.dtype)

        if cand_ids is not None and bad_ids:
            for _b, _ids in enumerate(cand_ids):
                if not _ids:
                    continue
                for _j, _tid in enumerate(_ids):
                    if int(_tid) in bad_ids and _j < m_max:
                        mask[_b, _j] = False

        excluded = None
        if exclude_slot is not None:
            excluded_slot = int(exclude_slot)
            excluded = next((b for b, slot in enumerate(slots) if slot == excluded_slot), None)

        # Each candidate shares the same query. Bound the temporary similarity
        # matrix independently of the outer recall chunk and its ranking order.
        scores = qp.new_empty(B)
        lens = torch.empty((B,), dtype=torch.long, device=qp.device)
        chunk = max(1, _POOL_SCORE_ELEMENTS // max(1, _nq_v * m_max))
        for start in range(0, B, chunk):
            end = min(start + chunk, B)
            rows = qp[:_nq_v].expand(end - start, -1, -1)
            similarities = torch.bmm(rows, cols[start:end].transpose(1, 2))
            if self.theta > 0.0:
                similarities.masked_fill_(~(similarities >= self.theta), 0.0)
            else:
                similarities.clamp_min_(0.0)
            if gq_v is not None and gb_pad is not None:
                similarities.mul_(torch.minimum(gq_v[None, :, None], gb_pad[start:end, None, :]))
            elif gb_pad is not None:
                similarities.mul_(gb_pad[start:end, None, :])
            elif gq_v is not None:
                similarities.mul_(gq_v[None, :, None])
            similarities.masked_fill_(~mask[start:end, None, :], 0.0)
            if excluded is not None and start <= excluded < end:
                similarities[excluded - start].zero_()
            sc_s, ln_s = kadane_diagonals(similarities)
            scores[start:end] = sc_s
            lens[start:end] = ln_s
            del similarities

        if len(self._sp_cache) >= int(self._sp_max):
            self._sp_cache.clear()
        self._sp_cache[_mkey] = (slots, scores, lens, query_feat, list(feats), freq_q)
        return slots, scores, lens

    @staticmethod
    def _sp_key_ok(entry, query_feat, feats, freq_q=None) -> bool:
        if entry[3] is not query_feat:
            return False
        if len(entry) > 5 and entry[5] is not freq_q:
            return False
        refs = entry[4]
        if len(refs) != len(feats):
            return False
        return all(a is b for a, b in zip(refs, feats))

    def score_one(
        self,
        query_feat: Tensor,
        cand_feat: Tensor,
        *,
        freq_q: Optional[Tensor] = None,
        freq_c: Optional[Tensor] = None,
    ) -> float:
        return float(self.score(query_feat, cand_feat, freq_a=freq_q, freq_b=freq_c)[0])

    def __repr__(self) -> str:
        return f"SeqMatcher(theta={self.theta})"
