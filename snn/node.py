
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
from torch import Tensor

from ..ann.attention_graph import AttentionGraph


def dest_in_prefix_is_attended(dest: int, src: int, prefix_len: int) -> bool:
    return int(dest) < int(prefix_len) <= int(src)


def _coalesce_uint8_or(masks_ord: Tensor, inv: Tensor, n_uniq: int) -> Tensor:
    if n_uniq <= 0 or masks_ord.numel() == 0:
        return torch.empty((0,), dtype=torch.uint8, device=masks_ord.device)
    dev = masks_ord.device
    bits8 = torch.arange(8, device=dev, dtype=torch.uint8)
    bit_mat = ((masks_ord.unsqueeze(1) >> bits8) & 1).to(torch.int32)
    acc = torch.zeros((int(n_uniq), 8), dtype=torch.int32, device=dev)
    acc.index_add_(0, inv, bit_mat)
    packed = ((acc > 0).to(torch.int32) << bits8.to(torch.int32)).sum(dim=1)
    out = packed.to(torch.uint8)
    return torch.where(out == 0, torch.full_like(out, 0xFF), out)


@dataclass
class LateralConfig:

    alpha: float = 1.0
    max_weight: float = 2.0

    max_out_degree: int = 6
    max_new_edges_per_segment: int = 2

    lr: float = 10.0

    decay: float = 0.01

    neg_gain: float = 0.0

    attn_q: float = 0.25

    recall_fire_theta: Optional[float] = 0.7

    mem_beta: Optional[float] = 0.5

    pfc_z_coef: float = 0.40

    def __post_init__(self) -> None:
        if float(self.alpha) < 0.0:
            raise ValueError("alpha 不能为负")
        if int(self.max_out_degree) < 0:
            raise ValueError("max_out_degree 不能为负")
        if float(self.max_weight) <= 0.0:
            raise ValueError("max_weight 必须为正")
        if int(self.max_new_edges_per_segment) < 0:
            raise ValueError("max_new_edges_per_segment 不能为负")
        if not 0.0 < float(self.attn_q) <= 1.0:
            raise ValueError("attn_q 必须在 (0, 1]")
        if float(self.neg_gain) < 0.0:
            raise ValueError("neg_gain 不能为负")

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, sort_keys=True)

    @classmethod
    def from_json(cls, s: str) -> "LateralConfig":
        raw = json.loads(s)
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in raw.items() if k in valid})

class LateralState:

    def __init__(
        self,
        index: Tensor,
        values: Tensor,
        cfg: Optional[LateralConfig] = None,
        *,
        node: Optional[Any] = None,
        src_masks: Optional[Tensor] = None,
        dst_masks: Optional[Tensor] = None,
    ) -> None:
        cfg = cfg or LateralConfig()
        if index.dim() != 2 or index.shape[0] != 2:
            raise ValueError("index 必须是 (2, E)")
        if values.dim() != 1 or values.numel() != index.shape[1]:
            raise ValueError("values 必须是 (E,)")
        self.cfg = cfg
        self.node = node
        self.device = index.device
        self.index = index.long().to(self.device)
        self.values = values.float().to(self.device)
        n_e = int(self.values.numel())
        if src_masks is None:
            self.src_masks = torch.full((n_e,), 0xFF, dtype=torch.uint8, device=self.device)
        else:
            sm = torch.as_tensor(src_masks, dtype=torch.uint8, device=self.device).reshape(-1)
            if int(sm.numel()) != n_e:
                raise ValueError("src_masks 长度必须等于 values")
            self.src_masks = torch.where(sm == 0, torch.full_like(sm, 0xFF), sm)
        if dst_masks is None:
            self.dst_masks = torch.full((n_e,), 0xFF, dtype=torch.uint8, device=self.device)
        else:
            dm = torch.as_tensor(dst_masks, dtype=torch.uint8, device=self.device).reshape(-1)
            if int(dm.numel()) != n_e:
                raise ValueError("dst_masks 长度必须等于 values")
            self.dst_masks = torch.where(dm == 0, torch.full_like(dm, 0xFF), dm)

        self.weak = torch.zeros(n_e, dtype=torch.bool, device=self.device)

        self.neg_index = torch.zeros(2, 0, dtype=torch.long, device=self.device)
        self.neg_values = torch.zeros(0, dtype=torch.float32, device=self.device)
        self._csr_cache: Optional[Tuple[Tensor, Tensor, Tensor]] = None
        self._csr_mask_cache: Optional[Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]] = None
        self._neg_csr_cache: Optional[Tuple[Tensor, Tensor, Tensor]] = None
        self._standalone_slots = (
            (int(self.index.max().item()) + 1) if self.index.numel() else 1
        )

    @property
    def num_slots(self) -> int:
        if self.node is not None:
            return int(self.node.output_size)
        return int(self._standalone_slots)

    @property
    def num_edges(self) -> int:
        return int(self.index.shape[1])

    @property
    def mean_degree(self) -> float:
        if self.num_edges == 0:
            return 0.0
        return float(self.num_edges) / max(1, self.num_slots)

    def _neg_merge_add(self, dest: Tensor, src: Tensor, vals: Tensor) -> int:
        dest = dest.to(dtype=torch.long, device=self.device).reshape(-1)
        src = src.to(dtype=torch.long, device=self.device).reshape(-1)
        vals = vals.to(dtype=torch.float32, device=self.device).reshape(-1)
        if dest.numel() == 0:
            return int(self.neg_index.shape[1])

        _cap = float(self._neg_cap())
        _n = max(int(self.num_slots), int(dest.max().item()) + 1, int(src.max().item()) + 1)

        if self.neg_index.shape[1] == 0 or min(int(dest.min().item()), int(src.min().item())) > int(self.neg_index.max().item()):
            new_keys = src * _n + dest
            ord_new = torch.argsort(new_keys, stable=True)
            uk_new, inv_new = torch.unique_consecutive(new_keys[ord_new], return_inverse=True)
            uv_new = torch.zeros(int(uk_new.numel()), dtype=torch.float32, device=self.device)
            uv_new.index_add_(0, inv_new, vals[ord_new])
            uv_new = uv_new.clamp(-_cap, -1e-12)
            ns_new = torch.div(uk_new, _n, rounding_mode="floor")
            nd_new = uk_new % _n
            new_pair = torch.stack([ns_new, nd_new], dim=0)
            if self.neg_index.shape[1] == 0:
                self.neg_index = new_pair
                self.neg_values = uv_new
            else:
                self.neg_index = torch.cat([self.neg_index, new_pair], dim=1)
                self.neg_values = torch.cat([self.neg_values, uv_new], dim=0)
            self._neg_csr_cache = None
            return int(self.neg_values.numel())

        if self.neg_index.shape[1] <= 8192:
            _cur: Dict[int, float] = {}
            for _a, _b, _v in zip(self.neg_index[0].tolist(),
                                  self.neg_index[1].tolist(),
                                  self.neg_values.tolist()):
                _cur[int(_a) * _n + int(_b)] = float(_v)
            for _d, _s, _v in zip(dest.tolist(), src.tolist(), vals.tolist()):
                _k = int(_s) * _n + int(_d)
                _nv = _cur.get(_k, 0.0) + float(_v)
                _nv = min(-1e-12, max(-_cap, _nv))
                _cur[_k] = _nv
            _ks = list(_cur)
            self.neg_index = torch.tensor(
                [[_k // _n for _k in _ks], [_k % _n for _k in _ks]],
                dtype=torch.long, device=self.device,
            ) if _ks else torch.zeros(2, 0, dtype=torch.long, device=self.device)
            self.neg_values = torch.tensor(
                [_cur[_k] for _k in _ks], dtype=torch.float32, device=self.device
            ) if _ks else torch.zeros(0, dtype=torch.float32, device=self.device)
            self._neg_csr_cache = None
            return len(_ks)

        new_keys = src * _n + dest
        ord_new = torch.argsort(new_keys, stable=True)
        uk_new, inv_new = torch.unique_consecutive(new_keys[ord_new], return_inverse=True)
        uv_new = torch.zeros(int(uk_new.numel()), dtype=torch.float32, device=self.device)
        uv_new.index_add_(0, inv_new, vals[ord_new])
        uv_new = uv_new.clamp(-_cap, -1e-12)
        old_keys = self.neg_index[0] * _n + self.neg_index[1]
        all_keys = torch.cat([old_keys, uk_new], dim=0)
        all_vals = torch.cat([self.neg_values, uv_new], dim=0)
        order = torch.argsort(all_keys, stable=True)
        uk, inv = torch.unique_consecutive(all_keys[order], return_inverse=True)
        uv = torch.zeros(int(uk.numel()), dtype=torch.float32, device=self.device)
        uv.index_add_(0, inv, all_vals[order])
        uv = uv.clamp(-_cap, -1e-12)
        self.neg_index = torch.stack([torch.div(uk, _n, rounding_mode="floor"), uk % _n], dim=0)
        self.neg_values = uv
        self._neg_csr_cache = None
        return int(uv.numel())

    def _neg_cap(self) -> float:
        return float(self.cfg.max_weight)

    def fanin(self) -> Tensor:
        out = torch.zeros(self.num_slots, device=self.device)
        if self.num_edges:
            out.scatter_add_(0, self.index[1], self.values.abs())
        return out

    def count_edges(self, dest: Sequence[int], src: Sequence[int]) -> int:
        if self.num_edges == 0 or not dest or not src:
            return 0
        ds = torch.tensor(sorted({int(x) for x in dest}), dtype=torch.long, device=self.device)
        ss = torch.tensor(sorted({int(x) for x in src}), dtype=torch.long, device=self.device)
        return int((torch.isin(self.index[1], ds) & torch.isin(self.index[0], ss)).sum().item())

    def edges(self) -> List[Tuple[int, int, float]]:
        return [
            (int(d), int(s), 1.0)
            for s, d in zip(self.index[0].tolist(), self.index[1].tolist())
        ]

    def _invalidate_pos_csr(self) -> None:
        self._csr_cache = None
        self._csr_mask_cache = None

    def _csr_masked(self) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        if self._csr_mask_cache is None:
            if self.num_edges == 0:
                z_u8 = torch.zeros(0, dtype=torch.uint8, device=self.device)
                self._csr_mask_cache = (
                    torch.zeros(self.num_slots + 1, dtype=torch.long, device=self.device),
                    torch.zeros(0, dtype=torch.long, device=self.device),
                    torch.zeros(0, dtype=self.values.dtype, device=self.device),
                    z_u8,
                    z_u8.clone(),
                )
            else:
                order = torch.argsort(self.index[0], stable=True)
                src = self.index[0][order]
                indptr = torch.cat([
                    torch.zeros(1, dtype=torch.long, device=self.device),
                    torch.bincount(src, minlength=self.num_slots).cumsum(0),
                ])
                self._csr_mask_cache = (
                    indptr,
                    self.index[1][order],
                    self.values[order],
                    self.src_masks[order],
                    self.dst_masks[order],
                )
            self._csr_cache = self._csr_mask_cache[:3]
        return self._csr_mask_cache

    def _csr(self) -> Tuple[Tensor, Tensor, Tensor]:
        if self._csr_cache is None:
            self._csr_masked()
        return self._csr_cache

    def _neg_csr(self) -> Tuple[Tensor, Tensor, Tensor]:
        if self._neg_csr_cache is None:
            if self.neg_index.shape[1] == 0:
                self._neg_csr_cache = (
                    torch.zeros(self.num_slots + 1, dtype=torch.long, device=self.device),
                    torch.zeros(0, dtype=torch.long, device=self.device),
                    torch.zeros(0, dtype=self.neg_values.dtype, device=self.device),
                )
            else:
                order = torch.argsort(self.neg_index[0], stable=True)
                src = self.neg_index[0][order]
                indptr = torch.cat([
                    torch.zeros(1, dtype=torch.long, device=self.device),
                    torch.bincount(src, minlength=self.num_slots).cumsum(0),
                ])
                self._neg_csr_cache = (
                    indptr, self.neg_index[1][order], self.neg_values[order],
                )
        return self._neg_csr_cache

    def gather(self, frontier: Tensor, *, table: str = "pos") -> Tuple[Tensor, Tensor, Tensor]:
        indptr, dest, vals = self._csr() if table == "pos" else self._neg_csr()
        if int(frontier.numel()) == 0 or int(dest.numel()) == 0:
            z = torch.zeros(0, dtype=torch.long, device=self.device)
            return z, z, torch.zeros(0, dtype=self.values.dtype, device=self.device)
        lo = indptr[frontier]
        hi = indptr[frontier + 1]
        cnt = hi - lo
        total = int(cnt.sum())
        if total == 0:
            z = torch.zeros(0, dtype=torch.long, device=self.device)
            return z, z, torch.zeros(0, dtype=self.values.dtype, device=self.device)
        owner = torch.repeat_interleave(cnt, output_size=total)
        base = torch.cumsum(cnt, 0) - cnt
        flat = (lo - base)[owner] + torch.arange(total, device=self.device)
        return dest[flat], frontier[owner], vals[flat]

    def spread(
        self,
        frontier: Tensor,
        driver: Tensor,
        *,
        positive_only: bool = False,
        negative_only: bool = False,
        gain: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        num = int(self.num_slots)
        if self.num_edges == 0:
            return (
                torch.zeros(0, dtype=torch.long, device=self.device),
                torch.zeros(0, dtype=self.values.dtype, device=self.device),
            )
        parts: List[Tuple[Tensor, Tensor]] = []
        d_p, s_p, w_p = self.gather(frontier, table="pos")
        if d_p.numel():
            if bool(positive_only):
                _m = w_p > 0
            elif bool(negative_only):
                _m = w_p < 0
            else:
                _m = None
            if _m is not None:
                d_p, s_p, w_p = d_p[_m], s_p[_m], w_p[_m]
            if d_p.numel():
                drv = driver[s_p]
                if gain is not None:
                    drv = drv * gain[s_p]
                parts.append(self._accumulate(d_p, s_p, w_p * drv, num))
        if not bool(positive_only):
            d_n, s_n, w_n = self.gather(frontier, table="neg")
            if d_n.numel():
                parts.append(self._accumulate(d_n, s_n, w_n * driver[s_n], num))
        return self._merge(parts)

    def _merge(self, parts: Sequence[Tuple[Tensor, Tensor]]) -> Tuple[Tensor, Tensor]:
        if not parts:
            return (
                torch.zeros(0, dtype=torch.long, device=self.device),
                torch.zeros(0, dtype=self.values.dtype, device=self.device),
            )
        idx = torch.cat([p[0] for p in parts])
        val = torch.cat([p[1] for p in parts])
        if len(parts) == 1:
            return idx, val
        order = torch.argsort(idx, stable=True)
        idx, val = idx[order], val[order]
        uniq, inv = torch.unique_consecutive(idx, return_inverse=True)
        acc = torch.zeros(int(uniq.numel()), dtype=self.values.dtype, device=self.device)
        acc.index_add_(0, inv, val)
        keep = acc != 0
        return uniq[keep], acc[keep]

    def _accumulate(self, dest: Tensor, src: Tensor, val: Tensor,
                    num: int) -> Tuple[Tensor, Tensor]:
        order = torch.argsort(dest * num + src, stable=True)
        dest, val = dest[order], val[order]
        uniq, inv = torch.unique_consecutive(dest, return_inverse=True)
        acc = torch.zeros(int(uniq.numel()), dtype=self.values.dtype, device=self.device)
        acc.index_add_(0, inv, val)
        keep = acc != 0
        return uniq[keep], acc[keep]

    @torch.no_grad()
    def merge_edges(
        self,
        graph: AttentionGraph,
        *,
        slot_index: Sequence[int],
        alpha: Optional[float] = None,
        mode: str = "create_only",
        prefix_len: int = 0,
        max_new_per_segment: int = 0,
    ) -> Dict[str, int]:
        slot_index = [int(s) for s in slot_index]
        if len(slot_index) != int(graph.num_slots):
            raise ValueError(f"slot_index 长度 {len(slot_index)} 与图的段数 {graph.num_slots} 不一致")
        pl = int(prefix_len)
        if not 0 <= pl <= len(slot_index):
            raise ValueError(f"prefix_len={pl} 不在 [0, {len(slot_index)}]")
        a = float(self.cfg.alpha if alpha is None else alpha)

        dest: List[int] = []
        src: List[int] = []
        vals: List[float] = []
        d_masks: List[int] = []
        s_masks: List[int] = []
        sub_edges = (
            graph.subspan_edges()
            if callable(getattr(graph, "subspan_edges", None))
            else [(d, s, w, 0xFF, 0xFF) for d, s, w in graph.edges()]
        )
        for d, s, w, dm, sm in sub_edges:
            gd, gs = slot_index[int(d)], slot_index[int(s)]
            if gd == gs:
                continue
            dest.append(gd)
            src.append(gs)
            vals.append(float(w) * a)
            d_masks.append(int(dm) & 0xFF)
            s_masks.append(int(sm) & 0xFF)

        if not dest:
            return {"created": 0, "skipped_existing": 0, "capped": 0}

        capped = 0
        if int(max_new_per_segment) > 0 and pl > 0 and pl < len(slot_index):
            loc_pos = {slot_index[i]: i for i in range(len(slot_index))}
            keep_d, keep_s, keep_v, keep_dm, keep_sm = [], [], [], [], []
            per_new: Dict[int, List[Tuple[float, int, int, float, int, int]]] = {}
            for d, s, v, dm, sm in zip(dest, src, vals, d_masks, s_masks):
                ld = loc_pos.get(d, pl)
                ls = loc_pos.get(s, 0)
                if dest_in_prefix_is_attended(ld, ls, pl):
                    per_new.setdefault(int(s), []).append((abs(float(v)), d, s, v, dm, sm))
                else:
                    keep_d.append(d)
                    keep_s.append(s)
                    keep_v.append(v)
                    keep_dm.append(dm)
                    keep_sm.append(sm)
            cap = int(max_new_per_segment)
            for _src, items in per_new.items():
                if len(items) <= cap:
                    for x in items:
                        keep_d.append(x[1])
                        keep_s.append(x[2])
                        keep_v.append(x[3])
                        keep_dm.append(x[4])
                        keep_sm.append(x[5])
                else:
                    items.sort(key=lambda kv: -kv[0])
                    capped += len(items) - cap
                    for x in items[:cap]:
                        keep_d.append(x[1])
                        keep_s.append(x[2])
                        keep_v.append(x[3])
                        keep_dm.append(x[4])
                        keep_sm.append(x[5])
            dest, src, vals, d_masks, s_masks = keep_d, keep_s, keep_v, keep_dm, keep_sm

        st = self.add_laterals(
            dest,
            src,
            vals,
            mode=mode,
            src_masks=s_masks,
            dst_masks=d_masks,
        )
        st["capped"] = int(capped)
        return st

    @torch.no_grad()
    def add_laterals(
        self,
        dest,
        src,
        values,
        *,
        mode: str = "add",
        weak: bool = False,
        src_masks: Optional[Any] = None,
        dst_masks: Optional[Any] = None,
    ) -> Dict[str, int]:
        if mode not in ("add", "create_only"):
            raise ValueError("mode 必须是 'add' | 'create_only'")
        _neg_n = 0
        dest = torch.as_tensor(dest, dtype=torch.long, device=self.device).reshape(-1)
        src = torch.as_tensor(src, dtype=torch.long, device=self.device).reshape(-1)
        vals = torch.as_tensor(values, dtype=torch.float32, device=self.device).reshape(-1)
        if dest.numel() == 0:
            return {"created": 0, "skipped_existing": 0}
        if not (dest.numel() == src.numel() == vals.numel()):
            raise ValueError("dest / src / values 长度必须一致")
        n_in = int(dest.numel())
        if src_masks is None:
            sm = torch.full((n_in,), 0xFF, dtype=torch.uint8, device=self.device)
        else:
            sm = torch.as_tensor(src_masks, dtype=torch.uint8, device=self.device).reshape(-1)
            if int(sm.numel()) != n_in:
                raise ValueError("src_masks 长度不匹配")
            sm = torch.where(sm == 0, torch.full_like(sm, 0xFF), sm)
        if dst_masks is None:
            dm = torch.full((n_in,), 0xFF, dtype=torch.uint8, device=self.device)
        else:
            dm = torch.as_tensor(dst_masks, dtype=torch.uint8, device=self.device).reshape(-1)
            if int(dm.numel()) != n_in:
                raise ValueError("dst_masks 长度不匹配")
            dm = torch.where(dm == 0, torch.full_like(dm, 0xFF), dm)

        self.ensure_slots(max(int(dest.max()), int(src.max())) + 1)
        old_max = int(self.index.max().item()) if self.num_edges > 0 else -1
        new_min = min(int(dest.min().item()), int(src.min().item()))
        has_neg_in_add = (mode == "add") and bool((vals < 0).any())

        if new_min > old_max and not has_neg_in_add:
            skipped = 0
            if mode == "create_only":
                seen: Dict[Tuple[int, int], int] = {}
                keep_new: List[int] = []
                sm_l = sm.tolist()
                dm_l = dm.tolist()
                for i, k in enumerate(zip(src.tolist(), dest.tolist())):
                    prev_i = seen.get(k)
                    if prev_i is not None:
                        skipped += 1
                        sm_l[prev_i] = int(sm_l[prev_i]) | int(sm_l[i])
                        dm_l[prev_i] = int(dm_l[prev_i]) | int(dm_l[i])
                        continue
                    seen[k] = i
                    keep_new.append(i)
                if not keep_new:
                    return {"created": 0, "skipped_existing": skipped}
                sm = torch.tensor([sm_l[i] for i in keep_new], dtype=torch.uint8, device=self.device)
                dm = torch.tensor([dm_l[i] for i in keep_new], dtype=torch.uint8, device=self.device)
                dest, src, vals = dest[keep_new], src[keep_new], vals[keep_new]

            created_n = int(dest.numel())
            n_loc = max(int(dest.max().item()), int(src.max().item())) + 1
            keys = src * n_loc + dest
            order = torch.argsort(keys, stable=True)
            uk, inv = torch.unique_consecutive(keys[order], return_inverse=True)
            n_uk = int(uk.numel())
            uv = torch.zeros(n_uk, dtype=torch.float32, device=self.device)
            uv.index_add_(0, inv, vals[order])
            uv = uv.clamp(-self._neg_cap(), self.cfg.max_weight)
            uw = torch.full((n_uk,), bool(weak), dtype=torch.bool, device=self.device)
            usm = _coalesce_uint8_or(sm[order], inv, n_uk)
            udm = _coalesce_uint8_or(dm[order], inv, n_uk)

            nz = uv != 0
            uk, uv, uw, usm, udm = uk[nz], uv[nz], uw[nz], usm[nz], udm[nz]
            us = torch.div(uk, n_loc, rounding_mode="floor")
            ud = uk % n_loc

            cap_deg = int(self.cfg.max_out_degree)
            if cap_deg > 0 and uk.numel() > 0:
                rows: Dict[int, List[Tuple[int, int, float, bool, int, int]]] = {}
                for s_i, d_i, v_i, w_i, sm_i, dm_i in zip(
                    us.tolist(), ud.tolist(), uv.tolist(), uw.tolist(), usm.tolist(), udm.tolist()
                ):
                    rows.setdefault(int(s_i), []).append(
                        (int(d_i), int(s_i), float(v_i), bool(w_i), int(sm_i), int(dm_i))
                    )
                kd, ks, kv, kw, ksm, kdm = [], [], [], [], [], []
                for _s, row in rows.items():
                    pos = [t for t in row if t[2] > 0]
                    neg = [t for t in row if t[2] <= 0]
                    pos.sort(key=lambda kv_t: -abs(kv_t[2]))
                    neg.sort(key=lambda kv_t: -abs(kv_t[2]))
                    for d_i, s_i, v_i, w_i, sm_i, dm_i in pos[:cap_deg] + neg:
                        kd.append(d_i)
                        ks.append(s_i)
                        kv.append(v_i)
                        kw.append(w_i)
                        ksm.append(sm_i)
                        kdm.append(dm_i)
                new_idx = torch.tensor([ks, kd], dtype=torch.long, device=self.device)
                new_val = torch.tensor(kv, dtype=torch.float32, device=self.device)
                new_wk = torch.tensor(kw, dtype=torch.bool, device=self.device)
                new_sm = torch.tensor(ksm, dtype=torch.uint8, device=self.device)
                new_dm = torch.tensor(kdm, dtype=torch.uint8, device=self.device)
            else:
                new_idx = torch.stack([us, ud], dim=0)
                new_val = uv
                new_wk = uw
                new_sm = usm
                new_dm = udm

            if self.num_edges == 0:
                self.index = new_idx
                self.values = new_val
                self.weak = new_wk
                self.src_masks = new_sm
                self.dst_masks = new_dm
            else:
                self.index = torch.cat([self.index, new_idx], dim=1)
                self.values = torch.cat([self.values, new_val], dim=0)
                self.weak = torch.cat([self.weak, new_wk], dim=0)
                self.src_masks = torch.cat([self.src_masks, new_sm], dim=0)
                self.dst_masks = torch.cat([self.dst_masks, new_dm], dim=0)
            self._invalidate_pos_csr()
            return {"created": created_n, "skipped_existing": int(skipped)}

        if mode == "add" and bool((vals < 0).any()):
            _m2 = vals < 0
            _neg_n = self._neg_merge_add(dest[_m2], src[_m2], vals[_m2])
            keep_p = ~_m2
            dest, src, vals, sm, dm = dest[keep_p], src[keep_p], vals[keep_p], sm[keep_p], dm[keep_p]
            if dest.numel() == 0:
                return {"created": 0, "skipped_existing": 0, "neg_total": _neg_n}

        skipped = 0
        if mode == "create_only":
            have_idx = {
                (int(s_), int(d_)): idx_e
                for idx_e, (s_, d_) in enumerate(zip(self.index[0].tolist(), self.index[1].tolist()))
            }
            seen_new: Dict[Tuple[int, int], int] = {}
            keep_new = []
            sm_l = sm.tolist()
            dm_l = dm.tolist()
            for i, k in enumerate(zip(src.tolist(), dest.tolist())):
                ex_e = have_idx.get(k)
                if ex_e is not None:
                    skipped += 1
                    self.src_masks[ex_e] = self.src_masks[ex_e] | int(sm_l[i])
                    self.dst_masks[ex_e] = self.dst_masks[ex_e] | int(dm_l[i])
                    continue
                prev_new = seen_new.get(k)
                if prev_new is not None:
                    skipped += 1
                    sm_l[prev_new] = int(sm_l[prev_new]) | int(sm_l[i])
                    dm_l[prev_new] = int(dm_l[prev_new]) | int(dm_l[i])
                    continue
                seen_new[k] = i
                keep_new.append(i)
            if not keep_new:
                self._invalidate_pos_csr()
                return {"created": 0, "skipped_existing": skipped}
            sm = torch.tensor([sm_l[i] for i in keep_new], dtype=torch.uint8, device=self.device)
            dm = torch.tensor([dm_l[i] for i in keep_new], dtype=torch.uint8, device=self.device)
            dest, src, vals = dest[keep_new], src[keep_new], vals[keep_new]

        all_src = torch.cat([self.index[0], src], dim=0)
        all_dst = torch.cat([self.index[1], dest], dim=0)
        all_val = torch.cat([self.values, vals], dim=0)
        all_wf = torch.cat([
            self.weak.to(torch.int32),
            torch.full((int(vals.numel()),), int(bool(weak)), dtype=torch.int32, device=self.device),
        ], dim=0)
        all_sm = torch.cat([self.src_masks, sm], dim=0)
        all_dm = torch.cat([self.dst_masks, dm], dim=0)

        n_tot = max(int(self.num_slots), int(all_src.max().item()) + 1, int(all_dst.max().item()) + 1)
        keys = all_src * n_tot + all_dst
        order = torch.argsort(keys, stable=True)
        uk, inv = torch.unique_consecutive(keys[order], return_inverse=True)
        n_uk = int(uk.numel())

        uv = torch.zeros(n_uk, dtype=torch.float32, device=self.device)
        uv.index_add_(0, inv, all_val[order])
        uv = uv.clamp(-self._neg_cap(), self.cfg.max_weight)
        uw_acc = torch.zeros(n_uk, dtype=torch.int32, device=self.device)
        uw_acc.index_add_(0, inv, all_wf[order])

        us = torch.div(uk, n_tot, rounding_mode="floor")
        ud = uk % n_tot
        self.index = torch.stack([us, ud], dim=0)
        self.values = uv
        self.weak = uw_acc > 0
        self.src_masks = _coalesce_uint8_or(all_sm[order], inv, n_uk)
        self.dst_masks = _coalesce_uint8_or(all_dm[order], inv, n_uk)
        self._invalidate_pos_csr()
        self._prune_zero()
        self.enforce_degree()
        return {"created": int(dest.numel()), "skipped_existing": int(skipped)}

    @torch.no_grad()
    def modulate(
        self,
        edges: Sequence[Tuple[int, int, float]],
        mod,
        *,
        lr: float,
        decay: Optional[float] = None,
        drop_below: float = 0.0,
    ) -> Dict[str, float]:
        stats: Dict[str, float] = {
            "n_edges_in": float(len(edges)),
            "n_edges_touched": 0.0,
            "n_edges_missing": 0.0,
            "n_dest": 0.0,
            "pair_pos": 0.0,
            "pair_neg": 0.0,
            "mod_abs_sum": 0.0,
            "upd_abs_sum": 0.0,
            "n_dropped": 0.0,
            "sign_flips": 0.0,
        }
        if self.num_edges == 0:
            return stats
        rate = float(self.cfg.decay if decay is None else decay)
        if isinstance(mod, dict):

            def _mod(slot: int) -> float:
                return float(mod.get(int(slot), 0.0))

        else:
            vec = torch.as_tensor(mod, dtype=torch.float32, device=self.device).reshape(
                -1
            )
            if vec.numel() != self.num_slots:
                raise ValueError(f"mod 向量长度 {vec.numel()} 与 num_slots {self.num_slots} 不一致")

            def _mod(slot: int) -> float:
                return float(vec[int(slot)])

        pos = {
            (int(d), int(s)): i
            for i, (s, d) in enumerate(
                zip(self.index[0].tolist(), self.index[1].tolist())
            )
        }

        npos_map: Dict[Tuple[int, int], int] = {}
        if int(self.neg_index.numel()):
            npos_map = {
                (int(d), int(s_)): i
                for i, (s_, d) in enumerate(
                    zip(self.neg_index[0].tolist(), self.neg_index[1].tolist())
                )
            }
        hits: List[Tuple[str, int, float, int, float]] = []
        wsum: Dict[int, float] = {}
        _vals = self.values.tolist()
        _nvals = self.neg_values.tolist()
        for d, src, pair in edges:
            key = (int(d), int(src))
            if key in pos:
                p_ = pos[key]
                hits.append(("pos", p_, _vals[p_], int(d), float(pair)))
            elif key in npos_map:
                p_ = npos_map[key]
                hits.append(("neg", p_, _nvals[p_], int(d), float(pair)))
            else:
                stats["n_edges_missing"] += 1.0
                continue
            _w = hits[-1][2]
            dd, pp = int(d), float(pair)

            wsum[dd] = wsum.get(dd, 0.0) + abs(_w)
            stats["mod_abs_sum"] += abs(_mod(dd))
            stats["pair_pos" if pp >= 0 else "pair_neg"] += abs(pp)

        sign_flips = 0.0
        if hits:
            before = torch.cat([self.values, self.neg_values])
            _hp: List[int] = []
            _hd: List[float] = []
            _hn: List[int] = []
            _hnd: List[float] = []
            for tbl, p_, w, dd, pp in hits:
                tot = wsum[dd]
                share = (abs(w) / tot) if tot > 0.0 else 0.0

                delta = float(lr) * _mod(dd) * pp * share
                if tbl == "pos":
                    _hp.append(p_)
                    _hd.append(delta)
                else:
                    _hn.append(p_)
                    _hnd.append(delta)
            upd_pos = torch.zeros_like(self.values)
            upd_neg = torch.zeros_like(self.neg_values)
            if _hp:
                upd_pos.index_add_(0, torch.tensor(_hp, dtype=torch.long, device=self.device),
                                   torch.tensor(_hd, dtype=upd_pos.dtype, device=self.device))
            if _hn:
                upd_neg.index_add_(0, torch.tensor(_hn, dtype=torch.long, device=self.device),
                                   torch.tensor(_hnd, dtype=upd_neg.dtype, device=self.device))
            stats["upd_abs_sum"] = float(upd_pos.abs().sum() + upd_neg.abs().sum())
            self.values = self.values + upd_pos
            self.neg_values = self.neg_values + upd_neg
            after = torch.cat([self.values, self.neg_values])
            active = after != 0
            sign_flips = float(
                ((torch.sign(before) != torch.sign(after)) & active
                 & (torch.sign(before) != 0)).sum()
            )
        stats["n_edges_touched"] = float(len(hits))
        stats["n_dest"] = float(len(wsum))
        stats["sign_flips"] = sign_flips

        if rate > 0.0:
            self.values = self.values * (1.0 - rate)
            if self.neg_values.numel():
                self.neg_values = self.neg_values * (1.0 - rate)
        self.values = self.values.clamp(-self._neg_cap(), self.cfg.max_weight)
        if self.neg_values.numel():
            self.neg_values = self.neg_values.clamp(-self._neg_cap(), 0.0)

        n_to_neg = 0
        if bool((self.values < 0).any()):
            _mv = self.values < 0
            _d = self.index[1][_mv]; _s2 = self.index[0][_mv]; _v = self.values[_mv]
            n_to_neg = self._neg_merge_add(_d, _s2, _v)
            keep = ~_mv
            self.index = self.index[:, keep]
            self.values = self.values[keep]
            self.weak = self.weak[keep]
            self.src_masks = self.src_masks[keep]
            self.dst_masks = self.dst_masks[keep]
        n_to_pos = 0
        if int(self.neg_values.numel()) and bool((self.neg_values > 0).any()):
            _mv = self.neg_values > 0
            _d = self.neg_index[1][_mv]; _s2 = self.neg_index[0][_mv]; _v = self.neg_values[_mv]
            _keep_n = ~_mv
            self.neg_index = self.neg_index[:, _keep_n]
            self.neg_values = self.neg_values[_keep_n]
            _keys = set(zip(self.index[0].tolist(), self.index[1].tolist()))
            _new_d, _new_s, _new_v = [], [], []
            for _dd, _ss, _vv in zip(_d.tolist(), _s2.tolist(), _v.tolist()):
                if (int(_dd), int(_ss)) in _keys:
                    _idx = pos.get((int(_dd), int(_ss)))
                    if _idx is None:
                        _idx = int(((self.index[1] == _dd) & (self.index[0] == _ss)).nonzero()[0, 0])
                    self.values[_idx] = self.values[_idx] + float(_vv)
                else:
                    _new_d.append(int(_dd)); _new_s.append(int(_ss)); _new_v.append(float(_vv))
            if _new_d:
                self.index = torch.cat([self.index,
                                        torch.tensor([_new_s, _new_d], dtype=self.index.dtype,
                                                     device=self.device)], dim=1)
                self.values = torch.cat([self.values,
                                         torch.tensor(_new_v, dtype=self.values.dtype,
                                                      device=self.device)])
                self.weak = torch.cat([self.weak,
                                       torch.zeros(len(_new_d), dtype=self.weak.dtype,
                                                   device=self.device)])
                full_m = torch.full((len(_new_d),), 0xFF, dtype=torch.uint8, device=self.device)
                self.src_masks = torch.cat([self.src_masks, full_m])
                self.dst_masks = torch.cat([self.dst_masks, full_m.clone()])
            n_to_pos = len(_new_d)
        stats["n_flipped_to_neg"] = float(n_to_neg)
        stats["n_flipped_to_pos"] = float(n_to_pos)

        if float(drop_below) > 0.0 and hits:
            keep = torch.ones_like(self.values, dtype=torch.bool)
            for tbl, p_, _w, dd, _pp in hits:
                if tbl != "pos" or p_ >= int(self.values.numel()):
                    continue
                if _mod(dd) < 0.0 and abs(float(self.values[p_])) < float(drop_below):
                    keep[p_] = False
            n = int((~keep).sum())
            if n:
                self.index = self.index[:, keep]
                self.values = self.values[keep]
                self.weak = self.weak[keep]
                self.src_masks = self.src_masks[keep]
                self.dst_masks = self.dst_masks[keep]
            stats["n_dropped"] = float(n)
        self._invalidate_pos_csr()
        self._neg_csr_cache = None
        return stats

    @torch.no_grad()
    def add_negative_edges(
        self,
        u: Dict[int, float],
        *,
        attended: Optional[Sequence[int]],
        gain: float,
        dead_zone: float = 0.0,
        exclude: Sequence[int] = (),
        q: Optional[float] = None,
        max_per_dest: int = 0,
    ) -> int:
        if float(gain) <= 0.0 or not u:
            return 0
        excl = {int(s) for s in exclude}
        uu = {int(k): float(v) for k, v in u.items() if int(k) not in excl}
        if not uu:
            return 0
        if attended is None:
            if q is None:
                raise ValueError("add_negative_edges 需要 attended 或 q")
            n_top = max(1, int(round(float(q) * len(uu))))
            tops = [s for s, _v in sorted(uu.items(), key=lambda kv: -kv[1])[:n_top]]
            att = [s for s in tops]
            tset = set(tops)
            un = [s for s in uu if s not in tset]
        else:
            aset = {int(s) for s in attended}
            att = [s for s in uu if s in aset]
            un = [
                s
                for s, v in uu.items()
                if s not in aset and (float(dead_zone) <= 0.0 or v < float(dead_zone))
            ]
        if not att or not un:
            return 0

        def _competition(j: int, i: int) -> float:
            us = float(uu.get(int(i), 0.0))
            ud = float(uu.get(int(j), 0.0))
            if us <= 0.0:
                return 0.0
            return max(0.0, min(1.0, (us - ud) / us))

        fanin = self.fanin()
        cap = int(max_per_dest)
        # Each eligible destination has the same ordered source list.
        sources = att[:cap] if cap > 0 else att
        per = float(gain) / float(len(att))
        dest: List[int] = []
        src: List[int] = []
        vals: List[float] = []
        for j in un:
            fj = float(fanin[int(j)]) if 0 <= int(j) < fanin.numel() else 0.0
            if fj <= 0.0:
                continue
            scale = (-float(gain) * fj / float(len(sources))
                     if cap > 0 else -per * fj)
            for i in sources:
                dest.append(j)
                src.append(i)
                vals.append(scale * _competition(j, i))
        if not dest:
            return 0
        st = self.add_laterals(dest, src, vals, mode="add")
        return int(st.get("created", 0))

    def _prune_zero(self) -> None:
        if self.neg_index.shape[1]:
            _k = self.neg_values != 0
            if int((~_k).sum()):
                self.neg_index = self.neg_index[:, _k]
                self.neg_values = self.neg_values[_k]
        keep = self.values != 0
        if int((~keep).sum()):
            self.index = self.index[:, keep]
            self.values = self.values[keep]
            self.weak = self.weak[keep]
            self.src_masks = self.src_masks[keep]
            self.dst_masks = self.dst_masks[keep]
        self._invalidate_pos_csr()
        self._neg_csr_cache = None

    def enforce_degree(self, max_out_degree: Optional[int] = None) -> None:
        cap = int(self.cfg.max_out_degree if max_out_degree is None else max_out_degree)
        if cap <= 0 or self.num_edges == 0:
            return
        rows: Dict[int, List[Tuple[int, int, float, bool, int, int]]] = {}
        for s, d, v, wk, sm, dm in zip(
            self.index[0].tolist(),
            self.index[1].tolist(),
            self.values.tolist(),
            self.weak.tolist(),
            self.src_masks.tolist(),
            self.dst_masks.tolist(),
        ):
            rows.setdefault(int(s), []).append((int(d), int(s), float(v), bool(wk), int(sm), int(dm)))
        keep_d, keep_s, keep_v, keep_w, keep_sm, keep_dm = [], [], [], [], [], []
        for _s, row in rows.items():
            pos = [t for t in row if t[2] > 0]
            neg = [t for t in row if t[2] <= 0]
            pos.sort(key=lambda kv: -abs(kv[2]))
            neg.sort(key=lambda kv: -abs(kv[2]))
            for d, s, v, wk, sm, dm in pos[:cap] + neg:
                keep_d.append(d)
                keep_s.append(s)
                keep_v.append(v)
                keep_w.append(wk)
                keep_sm.append(sm)
                keep_dm.append(dm)
        self.index = torch.tensor([keep_s, keep_d], dtype=torch.long, device=self.device)
        self.values = torch.tensor(keep_v, dtype=torch.float32, device=self.device)
        self.weak = torch.tensor(keep_w, dtype=torch.bool, device=self.device)
        self.src_masks = torch.tensor(keep_sm, dtype=torch.uint8, device=self.device)
        self.dst_masks = torch.tensor(keep_dm, dtype=torch.uint8, device=self.device)
        self._invalidate_pos_csr()

    def ensure_slots(self, num_slots: int) -> None:
        if self.node is not None:
            return
        n = int(num_slots)
        if n > int(self._standalone_slots):
            self._standalone_slots = n
            self._invalidate_pos_csr()
            self._neg_csr_cache = None

    def state_dict(self) -> Dict[str, Any]:
        return {
            "index": self.index.detach().cpu(),
            "values": self.values.detach().cpu(),
            "src_masks": self.src_masks.detach().cpu(),
            "dst_masks": self.dst_masks.detach().cpu(),
            "neg_index": self.neg_index.detach().cpu(),
            "neg_values": self.neg_values.detach().cpu(),
            "edge_order": "src_dest",
            "config": self.cfg.to_json(),
        }

    @classmethod
    def load_state_dict(
        cls, state: Dict[str, Any], *, node: Optional[Any] = None
    ) -> "LateralState":
        cfg = (
            LateralConfig.from_json(state["config"])
            if "config" in state
            else LateralConfig()
        )
        index = state["index"]
        neg_index = state.get("neg_index")
        if str(state.get("edge_order", "")) != "src_dest":
            index = index.flip(0)
            if neg_index is not None and int(neg_index.shape[1]):
                neg_index = neg_index.flip(0)
        lat = cls(
            index,
            state["values"],
            cfg,
            node=node,
            src_masks=state.get("src_masks"),
            dst_masks=state.get("dst_masks"),
        )
        if neg_index is not None and int(neg_index.shape[1]):
            lat.neg_index = neg_index.long().to(lat.device)
            lat.neg_values = state["neg_values"].float().to(lat.device)
        return lat

    def __repr__(self) -> str:
        return (
            f"LateralState(slots={self.num_slots}, edges={self.num_edges}, "
            f"mean_degree={self.mean_degree:.2f})"
        )

class SynapticaNode:

    def __init__(
        self,
        input_size: int,
        output_size: int,
        *,
        dtype: torch.dtype = torch.float32,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        if int(input_size) <= 0:
            raise ValueError(f"input_size 必须是正整数，收到 {input_size}")
        if int(output_size) <= 0:
            raise ValueError(f"output_size 必须是正整数，收到 {output_size}")

        self.input_size = int(input_size)
        self.output_size = int(output_size)

        self.mem = torch.zeros(self.output_size, dtype=dtype, device=device)

        self.lateral: Optional["LateralState"] = None

    def attach_lateral(
        self,
        lateral: Optional["LateralState"] = None,
        cfg: Optional[LateralConfig] = None,
    ) -> "LateralState":
        if lateral is None:
            lateral = LateralState(
                torch.zeros(2, 0, dtype=torch.long, device=self.mem.device),
                torch.zeros(0, device=self.mem.device),
                cfg,
                node=self,
            )
        else:
            lateral.node = self
            if lateral.device != self.mem.device:
                lateral.index = lateral.index.to(self.mem.device)
                lateral.values = lateral.values.to(self.mem.device)
                lateral.weak = lateral.weak.to(self.mem.device)
                lateral.src_masks = lateral.src_masks.to(self.mem.device)
                lateral.dst_masks = lateral.dst_masks.to(self.mem.device)
                lateral.neg_index = lateral.neg_index.to(self.mem.device)
                lateral.neg_values = lateral.neg_values.to(self.mem.device)
                lateral.device = self.mem.device
                lateral._invalidate_pos_csr()
                lateral._neg_csr_cache = None
        self.lateral = lateral
        return lateral

    def state_dict(self) -> Dict[str, Any]:
        return {
            "input_size": int(self.input_size),
            "output_size": int(self.output_size),
            "lateral": (
                self.lateral.state_dict() if self.lateral is not None else None
            ),
        }

    def load_state_dict(
        self,
        state: Dict[str, Any],
        *,
        device: Optional[Union[str, torch.device]] = None,
    ) -> "SynapticaNode":
        n_out = int(state["output_size"])
        if n_out != int(self.output_size):
            self.grow(n_out)
        self.lateral = None
        lat_state = state.get("lateral")
        if lat_state is not None:
            self.lateral = LateralState.load_state_dict(lat_state, node=self)
        return self

    def __repr__(self) -> str:
        n_lat = 0 if self.lateral is None else int(self.lateral.num_edges)
        return (
            f"SynapticaNode(input={self.input_size}, slots={self.output_size}, "
            f"l_edges={n_lat})"
        )

    def grow(self, new_size: int) -> bool:
        new_size = int(new_size)
        if new_size <= self.output_size:
            return False
        n_new = new_size - self.output_size
        self.mem = torch.cat(
            [self.mem, torch.zeros(n_new, dtype=self.mem.dtype, device=self.mem.device)]
        )
        self.output_size = new_size
        if self.lateral is not None:
            self.lateral._invalidate_pos_csr()
            self.lateral._neg_csr_cache = None
        return True

    def reset(self) -> None:
        self.mem = torch.zeros_like(self.mem)


__all__ = [
    "SynapticaNode",
    "LateralConfig",
    "LateralState",
    "dest_in_prefix_is_attended",
]
