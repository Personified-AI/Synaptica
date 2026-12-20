from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import struct
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F

__all__ = [
    "KVPrototypeConfig",
    "KVLayerCollector",
    "KVPrototypeIndex",
    "invert_rotary_pos_emb",
]

_KV_MAGIC = b"SYNKV001"
_U32 = struct.Struct("<I")


def _rotate_half(x: Tensor) -> Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def invert_rotary_pos_emb(
    q: Tensor,
    k: Tensor,
    cos: Tensor,
    sin: Tensor,
) -> Tuple[Tensor, Tensor]:
    rotary_dim = int(cos.shape[-1])
    if rotary_dim <= 0 or rotary_dim > int(q.shape[-1]) or rotary_dim > int(k.shape[-1]):
        return q, k
    c = cos.to(device=q.device, dtype=torch.float32)
    s = sin.to(device=q.device, dtype=torch.float32)
    if c.dim() == 2:
        c = c.unsqueeze(0).unsqueeze(0)
        s = s.unsqueeze(0).unsqueeze(0)
    elif c.dim() == 3:
        c = c.unsqueeze(1)
        s = s.unsqueeze(1)
    seq_len = int(q.shape[2])
    if int(c.shape[2]) > seq_len:
        c = c[:, :, :seq_len, :]
        s = s[:, :, :seq_len, :]
    scale2 = (c * c + s * s).clamp_min(1e-12)

    q_rot = q[..., :rotary_dim].float()
    k_rot = k[..., :rotary_dim].float()
    q_unrot = ((q_rot * c) - (_rotate_half(q_rot) * s)) / scale2
    k_unrot = ((k_rot * c) - (_rotate_half(k_rot) * s)) / scale2
    q_out = torch.cat((q_unrot.to(q.dtype), q[..., rotary_dim:]), dim=-1)
    k_out = torch.cat((k_unrot.to(k.dtype), k[..., rotary_dim:]), dim=-1)
    return q_out, k_out


@dataclass
class KVPrototypeConfig:
    max_protos_per_subspan: int = 4
    reservoir_size: int = 32
    reservoir_max_tokens: int = 16
    temperature: float = 0.08
    top_heads: int = 3
    refresh_growth_ratio: float = 1.05
    pre_rope: bool = True
    seed: int = 20240315


def _strided_positions(positions: Sequence[int], cap: int) -> List[int]:
    n = len(positions)
    if n <= cap:
        return [int(x) for x in positions]
    if cap <= 1:
        return [int(positions[n // 2])]
    return [int(positions[min(n - 1, round(i * (n - 1) / float(cap - 1)))]) for i in range(cap)]


class KVLayerCollector:

    def __init__(
        self,
        *,
        pre_rope: bool = True,
        mode: str = "subspans",
        sub_spans: Optional[Sequence[Tuple[int, int]]] = None,
        sub_global_slots: Optional[Sequence[int]] = None,
        sub_bits: Optional[Sequence[int]] = None,
        keep_sub_mask: Optional[Sequence[bool]] = None,
        token_valid_mask: Optional[Sequence[bool]] = None,
        max_protos_per_subspan: int = 4,
        reservoir_max_tokens: int = 16,
    ) -> None:
        self.pre_rope = bool(pre_rope)
        self.mode = str(mode)
        self.sub_spans = list(sub_spans or ())
        self.sub_global_slots = [int(x) for x in (sub_global_slots or ())]
        self.sub_bits = [int(x) for x in (sub_bits or ())]
        self.keep_sub_mask = [bool(x) for x in (keep_sub_mask or ())]
        self.token_valid_mask = [bool(x) for x in (token_valid_mask or ())]
        self.max_protos = max(1, int(max_protos_per_subspan))
        self.res_max_tokens = max(1, int(reservoir_max_tokens))

        self.rotary_cos_sin: Optional[Tuple[Tensor, Tensor]] = None
        self.captured: bool = False
        self.query_q: Optional[Tensor] = None
        self.extracted_subspans: List[Tuple[int, int, Tensor, Tensor]] = []

    def set_rotary(self, out: Any) -> None:
        if isinstance(out, (tuple, list)) and len(out) >= 2:
            c, s = out[0], out[1]
            if isinstance(c, Tensor) and isinstance(s, Tensor):
                self.rotary_cos_sin = (c.detach(), s.detach())

    @torch.no_grad()
    def observe(self, _module: Any, query: Tensor, key: Tensor) -> None:
        if self.captured or query.dim() != 4 or key.dim() != 4:
            return
        q_cur = query.detach()
        k_cur = key.detach()
        if self.pre_rope and self.rotary_cos_sin is not None:
            cos, sin = self.rotary_cos_sin
            if int(cos.shape[-2]) == int(q_cur.shape[2]):
                q_cur, k_cur = invert_rotary_pos_emb(q_cur, k_cur, cos, sin)

        h_q = int(q_cur.shape[1])
        h_kv = int(k_cur.shape[1])
        t_len = int(q_cur.shape[2])
        d_dim = int(q_cur.shape[3])
        if h_kv <= 0 or h_q < h_kv or (h_q % h_kv) != 0:
            return
        groups = h_q // h_kv
        q_t = q_cur[0].permute(1, 0, 2).reshape(t_len, h_kv, groups, d_dim)
        k_t = k_cur[0].permute(1, 0, 2).contiguous()

        vm = self.token_valid_mask
        has_vm = len(vm) == t_len

        if self.mode == "query":
            pos = [i for i in range(t_len) if (not has_vm or vm[i])]
            if not pos:
                pos = list(range(t_len))
            pos_t = torch.tensor(pos, dtype=torch.long, device=q_t.device)
            self.query_q = q_t.index_select(0, pos_t).to("cpu", torch.float16).contiguous()
            self.captured = True
            return

        u_cnt = len(self.sub_spans)
        for u in range(u_cnt):
            if self.keep_sub_mask and not self.keep_sub_mask[u]:
                continue
            a, b = int(self.sub_spans[u][0]), int(self.sub_spans[u][1])
            a = max(0, min(a, t_len))
            b = max(a, min(b, t_len))
            if b <= a:
                continue
            sem_pos = [p for p in range(a, b) if (not has_vm or vm[p])]
            if not sem_pos:
                continue
            k_pos = _strided_positions(sem_pos, self.max_protos)
            q_pos = _strided_positions(sem_pos, self.res_max_tokens)
            kp_t = torch.tensor(k_pos, dtype=torch.long, device=k_t.device)
            qp_t = torch.tensor(q_pos, dtype=torch.long, device=q_t.device)
            k_sub = k_t.index_select(0, kp_t).to("cpu", torch.float16).contiguous()
            q_sub = q_t.index_select(0, qp_t).to("cpu", torch.float16).contiguous()
            g_slot = self.sub_global_slots[u] if u < len(self.sub_global_slots) else u
            s_bit = self.sub_bits[u] if u < len(self.sub_bits) else 0
            self.extracted_subspans.append((int(g_slot), int(s_bit), k_sub, q_sub))
        self.captured = True


class KVPrototypeIndex:

    def __init__(self, cfg: Optional[KVPrototypeConfig] = None) -> None:
        self.cfg = cfg or KVPrototypeConfig()
        self.kv_heads: int = 0
        self.gqa_groups: int = 0
        self.head_dim: int = 0

        self._mu_0: Optional[Tensor] = None
        self._running_sk: Optional[Tensor] = None

        self._r_chunks: List[Tensor] = []
        self._alpha_chunks: List[Tensor] = []
        self._proto_u_chunks: List[Tensor] = []
        self._r_flat: Optional[Tensor] = None
        self._alpha_flat: Optional[Tensor] = None
        self._proto_u_flat: Optional[Tensor] = None

        self._sub_owner_slot: List[int] = []
        self._sub_bit: List[int] = []
        self._sub_proto_count: List[int] = []
        self._indexed_slots: Set[int] = set()
        self._num_protos: int = 0

        self._reservoir_q: List[Tensor] = []
        self._seen_subspans: int = 0
        self._rng = np.random.default_rng(int(self.cfg.seed))

        self._dirty: bool = False
        self._calibrated_protos: int = 0
        self._calibrated_subspans: int = 0
        self._b_hu: Optional[Tensor] = None
        self._floors: Optional[Tensor] = None
        self._zbar_lme: List[Tensor] = []
        self._cal_delta_mu: Optional[Tensor] = None

    @property
    def num_subspans(self) -> int:
        return len(self._sub_owner_slot)

    @property
    def num_prototypes(self) -> int:
        return int(self._num_protos)

    @property
    def num_query_heads(self) -> int:
        return int(self.kv_heads * self.gqa_groups)

    def clear(self) -> None:
        self.__init__(self.cfg)

    def ram_bytes(self) -> int:
        if self._num_protos <= 0:
            return 0
        proto_bytes = self._num_protos * (self.kv_heads * self.head_dim + self.kv_heads * 2 + 4)
        res_bytes = sum(int(q.numel()) * int(q.element_size()) for q in self._reservoir_q)
        cal_bytes = 0 if self._b_hu is None else int(self._b_hu.numel()) * 4
        return int(proto_bytes + res_bytes + cal_bytes + self.num_subspans * 16)

    def _consolidate(self) -> Tuple[Tensor, Tensor, Tensor]:
        if self._r_flat is None or len(self._r_chunks) > 0:
            if self._r_flat is not None and self._r_chunks:
                self._r_flat = torch.cat([self._r_flat, *self._r_chunks], dim=0)
                self._alpha_flat = torch.cat([self._alpha_flat, *self._alpha_chunks], dim=0)
                self._proto_u_flat = torch.cat([self._proto_u_flat, *self._proto_u_chunks], dim=0)
            elif self._r_chunks:
                self._r_flat = torch.cat(self._r_chunks, dim=0)
                self._alpha_flat = torch.cat(self._alpha_chunks, dim=0)
                self._proto_u_flat = torch.cat(self._proto_u_chunks, dim=0)
            else:
                self._r_flat = torch.empty((0, self.kv_heads, self.head_dim), dtype=torch.int8)
                self._alpha_flat = torch.empty((0, self.kv_heads, 1), dtype=torch.float16)
                self._proto_u_flat = torch.empty((0,), dtype=torch.long)
            self._r_chunks.clear()
            self._alpha_chunks.clear()
            self._proto_u_chunks.clear()
        return self._r_flat, self._alpha_flat, self._proto_u_flat

    @torch.no_grad()
    def ingest_extracted(
        self,
        items: Sequence[Tuple[int, int, Tensor, Tensor]],
    ) -> int:
        kept: List[Tuple[int, int, Tensor, Tensor]] = []
        new_slots: Set[int] = set()
        for g_slot, s_bit, k_sub, q_sub in items:
            sl = int(g_slot)
            if sl in self._indexed_slots:
                continue
            if k_sub.numel() == 0 or q_sub.numel() == 0:
                continue
            kept.append((sl, int(s_bit), k_sub, q_sub))
            new_slots.add(sl)
        if not kept:
            return 0

        _, _, k0, q0 = kept[0]
        h_kv = int(k0.shape[1])
        d_dim = int(k0.shape[2])
        groups = int(q0.shape[2])
        if self.kv_heads == 0:
            self.kv_heads = h_kv
            self.gqa_groups = groups
            self.head_dim = d_dim
            self._running_sk = torch.zeros((1, h_kv, d_dim), dtype=torch.float64)
        elif (h_kv, groups, d_dim) != (self.kv_heads, self.gqa_groups, self.head_dim):
            raise ValueError(
                f"KV 几何形状不匹配：收到 {(h_kv, groups, d_dim)}，索引为 {(self.kv_heads, self.gqa_groups, self.head_dim)}"
            )

        raw_k_batch = torch.cat([it[2].float() for it in kept], dim=0)
        if self._mu_0 is None:
            self._mu_0 = raw_k_batch.mean(dim=0, keepdim=True).contiguous()

        res_batch = raw_k_batch - self._mu_0
        alp = res_batch.norm(dim=-1, keepdim=True).clamp_min(1e-6).to(torch.float16)
        ri8 = torch.round((res_batch / alp.float()) * 127.0).clamp(-127, 127).to(torch.int8)
        self._running_sk = self._running_sk + res_batch.double().sum(dim=0, keepdim=True)

        u_indices: List[int] = []
        res_cap = max(4, int(self.cfg.reservoir_size))
        for sl, s_bit, k_sub, q_sub in kept:
            u_id = len(self._sub_owner_slot)
            p_cnt = int(k_sub.shape[0])
            self._sub_owner_slot.append(sl)
            self._sub_bit.append(s_bit)
            self._sub_proto_count.append(p_cnt)
            u_indices.extend([u_id] * p_cnt)

            qv = q_sub.to("cpu", torch.float16).contiguous()
            if len(self._reservoir_q) < res_cap:
                self._reservoir_q.append(qv)
            else:
                j_rep = int(self._rng.integers(0, self._seen_subspans + 1))
                if j_rep < res_cap:
                    self._reservoir_q[j_rep] = qv
            self._seen_subspans += 1

        self._r_chunks.append(ri8.contiguous())
        self._alpha_chunks.append(alp.contiguous())
        self._proto_u_chunks.append(torch.tensor(u_indices, dtype=torch.long))
        self._num_protos += int(raw_k_batch.shape[0])
        self._indexed_slots.update(new_slots)
        self._dirty = True
        return len(kept)

    def _reconstruct_unit_k(
        self,
        r_i8: Tensor,
        alpha_f16: Tensor,
        delta_mu: Tensor,
        *,
        device: torch.device,
    ) -> Tensor:
        r_d = r_i8.to(device=device, dtype=torch.float32) / 127.0
        a_d = alpha_f16.to(device=device, dtype=torch.float32)
        dm = delta_mu.to(device=device, dtype=torch.float32)
        return F.normalize(a_d * r_d - dm, p=2, dim=-1, eps=1e-6)

    def _intensive_renyi3(
        self,
        k_unit: Tensor,
        proto_u: Tensor,
        sub_counts: Tensor,
        queries: Sequence[Tensor],
        *,
        u_total: int,
        frozen_lme: Optional[Sequence[Tensor]] = None,
    ) -> Tuple[Tensor, List[Tensor]]:
        dev = k_unit.device
        p_cnt = int(k_unit.shape[0])
        h_q = self.num_query_heads
        tau = max(1e-4, float(self.cfg.temperature))
        pu = proto_u.to(device=dev, dtype=torch.long)
        inv_sqrt = (1.0 / torch.sqrt(sub_counts.to(device=dev, dtype=torch.float32).clamp_min(1.0)))
        ln_p = math.log(max(1, p_cnt))

        out_p3: List[Tensor] = []
        out_lme: List[Tensor] = []
        for idx, qt in enumerate(queries):
            qg = F.normalize(qt.to(device=dev, dtype=torch.float32), p=2, dim=-1, eps=1e-6)
            t_q = int(qg.shape[0])
            sims = torch.einsum("qghd,pgd->ghqp", qg, k_unit).reshape(h_q, t_q, p_cnt) / tau
            if frozen_lme is not None:
                lme = frozen_lme[idx].to(device=dev, dtype=torch.float32)
            else:
                lme = torch.logsumexp(sims, dim=-1) - ln_p
            ratios = torch.exp(sims - lme.unsqueeze(-1))
            mh = torch.zeros((h_q, t_q, u_total), device=dev, dtype=torch.float32)
            mh.index_add_(2, pu, ratios)
            mh.mul_(inv_sqrt[None, None, :])
            out_p3.append((mh * mh * mh).mean(dim=1).cpu())
            out_lme.append(lme.cpu())
        return torch.stack(out_p3, dim=0), out_lme

    def _trimmed_background(self, ref_p3: Tensor) -> Tuple[Tensor, Tensor]:
        n_r = int(ref_p3.shape[0])
        if n_r <= 2:
            b_hu = ref_p3.mean(dim=0)
        else:
            lo = max(1, n_r // 8)
            hi = max(lo + 1, n_r - lo)
            b_hu = torch.sort(ref_p3, dim=0).values[lo:hi].mean(dim=0)
        floors = torch.zeros((b_hu.shape[0],), dtype=torch.float32)
        for h in range(int(b_hu.shape[0])):
            pos_h = b_hu[h][b_hu[h] > 0]
            fl = 0.25 * float(pos_h.median().item()) if pos_h.numel() > 0 else 1e-12
            floors[h] = max(fl, 1e-12)
            b_hu[h].clamp_(min=float(floors[h].item()))
        return b_hu, floors

    @torch.no_grad()
    def ensure_calibrated(
        self,
        *,
        device: Optional[torch.device | str] = None,
        force: bool = False,
    ) -> None:
        u_total = self.num_subspans
        p_total = self.num_prototypes
        if u_total <= 0 or p_total <= 0 or not self._reservoir_q or self._running_sk is None:
            return
        if not self._dirty and not force and self._b_hu is not None and int(self._b_hu.shape[1]) == u_total:
            return

        dev = torch.device(device) if device is not None else torch.device("cpu")
        r_all, a_all, pu_all = self._consolidate()
        growth = float(self.cfg.refresh_growth_ratio)
        need_full = (
            force
            or self._b_hu is None
            or self._floors is None
            or self._cal_delta_mu is None
            or len(self._zbar_lme) != len(self._reservoir_q)
            or self._calibrated_protos <= 0
            or p_total >= int(math.ceil(self._calibrated_protos * max(1.0, growth)))
        )

        if need_full:
            delta_mu = (self._running_sk / float(p_total)).float()
            k_unit = self._reconstruct_unit_k(r_all, a_all, delta_mu, device=dev)
            counts_t = torch.tensor(self._sub_proto_count, dtype=torch.float32)
            rp3, lme_list = self._intensive_renyi3(
                k_unit, pu_all, counts_t, self._reservoir_q, u_total=u_total
            )
            b_hu, floors = self._trimmed_background(rp3)
            self._b_hu = b_hu
            self._floors = floors
            self._zbar_lme = lme_list
            self._cal_delta_mu = delta_mu
            self._calibrated_protos = p_total
            self._calibrated_subspans = u_total
            self._dirty = False
            return

        u_old = int(self._calibrated_subspans)
        p_old = int(self._calibrated_protos)
        if u_total > u_old and p_total > p_old:
            k_inc = self._reconstruct_unit_k(
                r_all[p_old:], a_all[p_old:], self._cal_delta_mu, device=dev
            )
            pu_inc = pu_all[p_old:] - u_old
            counts_inc = torch.tensor(self._sub_proto_count[u_old:], dtype=torch.float32)
            inc_rp3, _ = self._intensive_renyi3(
                k_inc,
                pu_inc,
                counts_inc,
                self._reservoir_q,
                u_total=u_total - u_old,
                frozen_lme=self._zbar_lme,
            )
            n_r = int(inc_rp3.shape[0])
            if n_r <= 2:
                b_inc = inc_rp3.mean(dim=0)
            else:
                lo = max(1, n_r // 8)
                hi = max(lo + 1, n_r - lo)
                b_inc = torch.sort(inc_rp3, dim=0).values[lo:hi].mean(dim=0)
            for h in range(int(b_inc.shape[0])):
                b_inc[h].clamp_(min=float(self._floors[h].item()))
            self._b_hu = torch.cat((self._b_hu[:, :u_old], b_inc), dim=1)
            self._calibrated_subspans = u_total

    @torch.no_grad()
    def score_query(
        self,
        q_tokens: Tensor,
        *,
        allowed_slots: Optional[Set[int]] = None,
        slot_upper_bound: Optional[int] = None,
        top_k: int = 6,
        min_slot_gap: int = 16,
        exclude_slots: Optional[Set[int]] = None,
        device: Optional[torch.device | str] = None,
    ) -> Dict[str, Any]:
        u_total = self.num_subspans
        p_total = self.num_prototypes
        if u_total <= 0 or p_total <= 0 or q_tokens is None or q_tokens.numel() == 0:
            return {"anchors": [], "slot_scores": {}, "slot_masks": {}}

        dev = torch.device(device) if device is not None else torch.device("cpu")
        self.ensure_calibrated(device=dev, force=False)
        if self._b_hu is None or self._running_sk is None:
            return {"anchors": [], "slot_scores": {}, "slot_masks": {}}

        r_all, a_all, pu_all = self._consolidate()
        delta_mu = (self._running_sk / float(p_total)).float()
        k_unit = self._reconstruct_unit_k(r_all, a_all, delta_mu, device=dev)
        counts_t = torch.tensor(self._sub_proto_count, dtype=torch.float32)
        ep3, _ = self._intensive_renyi3(k_unit, pu_all, counts_t, [q_tokens], u_total=u_total)
        norm_scores = ep3[0] / self._b_hu[:, :u_total]
        k_heads = min(max(1, int(self.cfg.top_heads)), int(norm_scores.shape[0]))
        sub_scores = norm_scores.topk(k_heads, dim=0).values.mean(dim=0).tolist()

        ub = None if slot_upper_bound is None else int(slot_upper_bound)
        slot_best: Dict[int, float] = {}
        slot_mask: Dict[int, int] = {}
        for u_id, sc_val in enumerate(sub_scores):
            sl = int(self._sub_owner_slot[u_id])
            if ub is not None and sl >= ub:
                continue
            if allowed_slots is not None and sl not in allowed_slots:
                continue
            sc_f = float(sc_val)
            prev = slot_best.get(sl)
            if prev is None or sc_f > prev:
                slot_best[sl] = sc_f
                slot_mask[sl] = 1 << (int(self._sub_bit[u_id]) & 7)

        excl = set(int(s) for s in (exclude_slots or ()))
        gap = max(0, int(min_slot_gap))
        want = max(0, int(top_k))
        ranked = sorted(slot_best.items(), key=lambda kv: (-kv[1], -kv[0]))
        picked: List[Tuple[int, int, float]] = []
        picked_slots: List[int] = []
        for sl, sc_f in ranked:
            if len(picked) >= want:
                break
            if sc_f <= 0.0 or sl in excl:
                continue
            if gap > 0 and any(abs(sl - ps) <= gap for ps in picked_slots):
                continue
            picked.append((sl, int(slot_mask.get(sl, 0xFF)), sc_f))
            picked_slots.append(sl)

        return {
            "anchors": picked,
            "slot_scores": slot_best,
            "slot_masks": slot_mask,
        }

    def to_bytes(self) -> bytes:
        if self.num_prototypes <= 0 or self._mu_0 is None or self._running_sk is None:
            return b""
        r_all, a_all, pu_all = self._consolidate()
        res_lens = [int(q.shape[0]) for q in self._reservoir_q]
        header = {
            "cfg": asdict(self.cfg),
            "kv_heads": int(self.kv_heads),
            "gqa_groups": int(self.gqa_groups),
            "head_dim": int(self.head_dim),
            "num_subspans": int(self.num_subspans),
            "num_protos": int(self.num_prototypes),
            "seen_subspans": int(self._seen_subspans),
            "reservoir_lengths": res_lens,
        }
        hdr_raw = json.dumps(header, ensure_ascii=False, sort_keys=True).encode("utf-8")

        mu_np = self._mu_0.detach().cpu().numpy().astype("<f4", copy=False)
        sk_np = self._running_sk.detach().cpu().numpy().astype("<f8", copy=False)
        own_np = np.asarray(self._sub_owner_slot, dtype="<i4")
        bit_np = np.asarray(self._sub_bit, dtype="<u1")
        cnt_np = np.asarray(self._sub_proto_count, dtype="<i4")
        pu_np = pu_all.detach().cpu().numpy().astype("<i4", copy=False)
        r_np = r_all.detach().cpu().numpy().astype("<i1", copy=False)
        a_np = a_all.detach().cpu().numpy().astype("<f2", copy=False)
        if self._reservoir_q:
            res_cat = torch.cat(self._reservoir_q, dim=0).detach().cpu().numpy().astype("<f2", copy=False)
            res_bytes = res_cat.tobytes()
        else:
            res_bytes = b""

        return b"".join((
            _KV_MAGIC,
            _U32.pack(len(hdr_raw)),
            hdr_raw,
            mu_np.tobytes(),
            sk_np.tobytes(),
            own_np.tobytes(),
            bit_np.tobytes(),
            cnt_np.tobytes(),
            pu_np.tobytes(),
            r_np.tobytes(),
            a_np.tobytes(),
            res_bytes,
        ))

    @classmethod
    def from_bytes(cls, data: bytes | memoryview, *, cfg: Optional[KVPrototypeConfig] = None) -> "KVPrototypeIndex":
        mv = memoryview(data)
        if len(mv) == 0:
            return cls(cfg)
        if len(mv) < len(_KV_MAGIC) + _U32.size or bytes(mv[: len(_KV_MAGIC)]) != _KV_MAGIC:
            raise ValueError("非法的 KVPrototypeIndex 数据块")
        off = len(_KV_MAGIC)
        hdr_len = _U32.unpack_from(mv, off)[0]
        off += _U32.size
        header = json.loads(bytes(mv[off : off + hdr_len]).decode("utf-8"))
        off += hdr_len

        saved_cfg = KVPrototypeConfig(**header.get("cfg", {}))
        inst = cls(cfg or saved_cfg)
        h_kv = int(header["kv_heads"])
        groups = int(header["gqa_groups"])
        d_dim = int(header["head_dim"])
        u_cnt = int(header["num_subspans"])
        p_cnt = int(header["num_protos"])
        res_lens = [int(x) for x in header.get("reservoir_lengths", [])]

        inst.kv_heads = h_kv
        inst.gqa_groups = groups
        inst.head_dim = d_dim
        inst._seen_subspans = int(header.get("seen_subspans", u_cnt))

        def _take(nbytes: int) -> memoryview:
            nonlocal off
            if off + nbytes > len(mv):
                raise ValueError("KVPrototypeIndex 数据块截断")
            seg = mv[off : off + nbytes]
            off += nbytes
            return seg

        mu_b = _take(h_kv * d_dim * 4)
        inst._mu_0 = torch.from_numpy(
            np.frombuffer(mu_b, dtype="<f4").astype(np.float32, copy=True).reshape(1, h_kv, d_dim)
        )
        sk_b = _take(h_kv * d_dim * 8)
        inst._running_sk = torch.from_numpy(
            np.frombuffer(sk_b, dtype="<f8").astype(np.float64, copy=True).reshape(1, h_kv, d_dim)
        )
        inst._sub_owner_slot = np.frombuffer(_take(u_cnt * 4), dtype="<i4").astype(np.int64).tolist()
        inst._sub_bit = np.frombuffer(_take(u_cnt), dtype="<u1").astype(np.int64).tolist()
        inst._sub_proto_count = np.frombuffer(_take(u_cnt * 4), dtype="<i4").astype(np.int64).tolist()
        inst._indexed_slots = set(int(s) for s in inst._sub_owner_slot)

        pu_b = _take(p_cnt * 4)
        inst._proto_u_flat = torch.from_numpy(
            np.frombuffer(pu_b, dtype="<i4").astype(np.int64, copy=True)
        )
        r_b = _take(p_cnt * h_kv * d_dim)
        inst._r_flat = torch.from_numpy(
            np.frombuffer(r_b, dtype="<i1").astype(np.int8, copy=True).reshape(p_cnt, h_kv, d_dim)
        )
        a_b = _take(p_cnt * h_kv * 2)
        inst._alpha_flat = torch.from_numpy(
            np.frombuffer(a_b, dtype="<f2").astype(np.float16, copy=True).reshape(p_cnt, h_kv, 1)
        )
        inst._num_protos = p_cnt

        tot_res_toks = sum(res_lens)
        if tot_res_toks > 0:
            res_b = _take(tot_res_toks * h_kv * groups * d_dim * 2)
            res_all = torch.from_numpy(
                np.frombuffer(res_b, dtype="<f2")
                .astype(np.float16, copy=True)
                .reshape(tot_res_toks, h_kv, groups, d_dim)
            )
            cur = 0
            for ln in res_lens:
                inst._reservoir_q.append(res_all[cur : cur + ln].contiguous())
                cur += ln
        inst._dirty = p_cnt > 0
        return inst
