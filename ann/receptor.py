from __future__ import annotations

from collections import defaultdict
import json
import math
import random
import struct
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F

from ..snn.dynamics import ConductanceSNN, MicroGrid, SNNConfig, SpikeTrace

__all__ = [
    "ProtoPackBuffer",
    "Receptor",
    "ReceptorArchive",
    "SynapticaSNN",
    "as_gqa_4d",
    "batched_pos_median",
    "bmm_gqa",
    "invert_rotary_pos_emb",
    "pack_i8",
    "renyi_envelope",
    "renyi_envelope_dim0",
    "sidak_multiplicity",
    "strided_positions",
    "sublinear_tail_cap",
    "trimmed_ref_base",
    "unpack_i8",
    "weibull_nls_batched",
]

_ARCHIVE_MAGIC = b"SYNARC01"
_U32 = struct.Struct("<I")


def _rotate_half(x: Tensor) -> Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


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


def strided_positions(positions: Sequence[int], cap: int) -> List[int]:
    n = len(positions)
    c = max(1, int(cap))
    if n <= c:
        return [int(x) for x in positions]
    if c == 1:
        return [int(positions[n // 2])]
    return [int(positions[min(n - 1, round(i * (n - 1) / float(c - 1)))]) for i in range(c)]


def pack_i8(x: Tensor, mu_0: Optional[Tensor] = None) -> Dict[str, Tensor]:
    xf = x.detach().to("cpu", dtype=torch.float32)
    if mu_0 is None:
        mu = xf.mean(dim=0, keepdim=True).to(torch.float16)
    else:
        mu = mu_0.detach().to("cpu", dtype=torch.float16)
    res = xf - mu.float()
    alpha = res.abs().amax(dim=-1).clamp(min=1e-7, max=65504.0).to(torch.float16)
    r_i8 = torch.round((res / alpha.float().unsqueeze(-1)) * 127.0).clamp(-127.0, 127.0).to(torch.int8)
    return {"mu_0": mu.contiguous(), "r_i8": r_i8.contiguous(), "alpha_f16": alpha.contiguous()}


def unpack_i8(pack: Dict[str, Tensor]) -> Tensor:
    return (
        pack["mu_0"].float()
        + pack["r_i8"].float() * (1.0 / 127.0) * pack["alpha_f16"].float().unsqueeze(-1)
    )


def as_gqa_4d(q: Tensor, h_kv: int) -> Tensor:
    if q.dim() == 4:
        return q
    t_len, h_q, d_dim = q.shape
    if h_kv <= 0 or h_q < h_kv or (h_q % h_kv) != 0:
        raise ValueError(f"Incompatible query/key head counts: h_q={h_q}, h_kv={h_kv}")
    return q.reshape(t_len, h_kv, h_q // h_kv, d_dim)


def bmm_gqa(q_bhgd: Tensor, k_hdp: Tensor) -> Tensor:
    bsz, h_kv, grp, d_dim = q_bhgd.shape
    n_p = int(k_hdp.size(2))
    q_flat = q_bhgd.permute(1, 0, 2, 3).reshape(h_kv, bsz * grp, d_dim)
    lg = torch.bmm(q_flat, k_hdp)
    return lg.view(h_kv, bsz, grp, n_p).permute(0, 2, 1, 3).reshape(h_kv * grp, bsz, n_p)


def renyi_envelope_dim0(x: Tensor, alpha: float) -> Tensor:
    st = torch.relu(x) * alpha
    mx = st.amax(dim=0, keepdim=True)
    s_sh = torch.exp(st - mx).sum(dim=0) + (1.0 - float(st.size(0))) * torch.exp(-mx.squeeze(0))
    return torch.relu((mx.squeeze(0) + torch.log(s_sh.clamp_min(1e-12))) / alpha)


def renyi_envelope(channels: Sequence[Tensor], alpha: float) -> Tensor:
    if len(channels) == 1:
        return torch.relu(channels[0])
    return renyi_envelope_dim0(torch.stack(list(channels), dim=0), alpha)


def trimmed_ref_base(ref_nhm: Tensor) -> Tensor:
    sv = torch.sort(ref_nhm, dim=0).values
    n_r = int(ref_nhm.size(0))
    if n_r <= 2:
        cb = sv.mean(dim=0)
    else:
        lo = max(1, int(0.12 * n_r))
        hi = max(lo + 1, int(0.88 * n_r))
        cb = sv[lo:hi].mean(dim=0)
    for h in range(int(cb.size(0))):
        pos = cb[h][cb[h] > 0]
        fl = max(0.25 * float(pos.median().item()) if pos.numel() else 1e-12, 1e-12)
        cb[h].clamp_(min=fl)
    return cb


def batched_pos_median(r_hbm: Tensor) -> Tensor:
    sub = r_hbm if int(r_hbm.size(-1)) <= 8192 else r_hbm[:, :, ::4]
    sc = int(sub.size(-1))
    if sc <= 0:
        return torch.ones((*r_hbm.shape[:2], 1), dtype=r_hbm.dtype, device=r_hbm.device)
    sv = torch.sort(sub, dim=-1).values
    mp = (sub > 0.0).sum(dim=-1)
    idx = (sc - mp.clamp_min(1) + ((mp.float().clamp_min(1.0) - 1.0) * 0.5).long()).clamp(0, sc - 1).unsqueeze(-1)
    med = sv.gather(2, idx)
    return torch.where((mp > 0).unsqueeze(-1), med.clamp_min(1e-12), torch.ones_like(med))


def sublinear_tail_cap(m_base: int, k_ref: float) -> int:
    if m_base <= 0:
        return 0
    return min(m_base, max(32, int(round(k_ref * math.sqrt(2.0 * float(max(1, m_base)))))))


def weibull_nls_batched(
    x_bm: Tensor,
    m_base: int,
    m_eff: int,
    k_ref: float,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    bsz = int(x_bm.size(0))
    dev = x_bm.device
    if m_base <= 1 or int(x_bm.size(-1)) == 0:
        z_col = torch.zeros((bsz, 1), dtype=torch.float32, device=dev)
        o_col = torch.ones((bsz, 1), dtype=torch.float32, device=dev)
        v_col = torch.zeros((bsz, 1), dtype=torch.bool, device=dev)
        return torch.zeros_like(x_bm, dtype=torch.float32), z_col, o_col, o_col, o_col, v_col

    sub = x_bm[:, :m_base].float()
    k_cap = sublinear_tail_cap(m_base, k_ref)
    s_vals = torch.topk(sub, k=k_cap, dim=-1, largest=True, sorted=True).values.flip(-1)
    m_tail = (s_vals > 0.0).sum(dim=-1)
    min_tail = min(16, max(2, m_base // 2))
    valid = (m_tail >= min_tail).unsqueeze(-1)
    mt_f = m_tail.float().clamp_min(float(min_tail))
    base_i = k_cap - m_tail.clamp_min(1)

    rho = k_ref ** (-1.0 / 3.0)
    i0 = (base_i + (0.50 * (mt_f - 1.0)).long()).clamp(0, k_cap - 1).unsqueeze(-1)
    i1 = (base_i + ((1.0 - 0.50 * rho) * (mt_f - 1.0)).long()).clamp(0, k_cap - 1).unsqueeze(-1)
    i2 = (base_i + ((1.0 - 0.50 * (rho ** 2)) * (mt_f - 1.0)).long()).clamp(0, k_cap - 1).unsqueeze(-1)

    q0 = s_vals.gather(1, i0)
    q1 = s_vals.gather(1, i1)
    q2 = s_vals.gather(1, i2)
    d1 = (q1 - q0).clamp_min(1e-4)
    d2 = torch.maximum(q2 - q0, d1 + 1e-4)
    gamma = (math.log(2.0) / torch.log((d2 / d1).clamp_min(math.sqrt(2.0)))).clamp(1.0, 2.0)

    pi_tail = (m_tail.float() / float(max(1, m_eff))).clamp_min(1e-12).unsqueeze(-1)
    lam1 = (1.0 / 3.0) * math.log(max(k_ref, 2.0))
    nls = -torch.log(0.5 * pi_tail) + lam1 * torch.pow(torch.relu(x_bm.float() - q0) / d1, gamma)
    nls_out = torch.where((x_bm.float() > q0) & valid, nls, torch.zeros_like(nls))
    return nls_out, q0, d1, gamma, pi_tail, valid


def sidak_multiplicity(nls_list: Sequence[Tensor], m_base: int, k_ref: float) -> float:
    if len(nls_list) <= 1 or m_base <= 1:
        return 1.0
    k_cap = sublinear_tail_cap(m_base, k_ref)
    rho = k_ref ** (-1.0 / 3.0)
    r1_floor = float(min(16, max(1, m_base // 2)))
    r1 = max(r1_floor, 0.50 * rho * float(k_cap))
    th = math.log(max(1.0, float(m_base) / r1))
    masks = torch.stack([(nl[..., :m_base] > th).reshape(-1) for nl in nls_list], dim=0).float()
    p_c = masks.mean(dim=-1)
    keep = p_c > 1e-6
    if not bool(keep.any()):
        return 1.0
    p_c = p_c[keep].clamp(1e-6, 0.95)
    p_u = (masks[keep].amax(dim=0) > 0.0).float().mean().clamp(1e-6, 0.995)
    denom = float(torch.log(1.0 - p_c).mean().item())
    if abs(denom) < 1e-9:
        return 1.0
    return max(1.0, min(float(len(nls_list)), float(math.log(1.0 - float(p_u.item())) / denom)))


class ProtoPackBuffer:
    def __init__(self) -> None:
        self.mu_0: Optional[Tensor] = None
        self._r_chunks: List[Tensor] = []
        self._a_chunks: List[Tensor] = []
        self._count: int = 0
        self.n_heads: int = 0
        self.head_dim: int = 0

    @property
    def count(self) -> int:
        return self._count

    def append(self, x: Tensor) -> None:
        if x.numel() == 0:
            return
        if x.dim() == 4:
            t_len, h_kv, grp, d_dim = x.shape
            x3 = x.reshape(t_len, h_kv * grp, d_dim)
        elif x.dim() == 3:
            x3 = x
        else:
            raise ValueError(f"Expected 3D or 4D prototype tensor, got shape {tuple(x.shape)}")

        n_p, n_h, d_dim = int(x3.size(0)), int(x3.size(1)), int(x3.size(2))
        if self._count > 0 and (n_h != self.n_heads or d_dim != self.head_dim):
            raise ValueError(
                f"Prototype geometry mismatch: got ({n_h}, {d_dim}), expected ({self.n_heads}, {self.head_dim})"
            )
        packed = pack_i8(x3, self.mu_0)
        if self.mu_0 is None:
            self.mu_0 = packed["mu_0"]
            self.n_heads = n_h
            self.head_dim = d_dim
        self._r_chunks.append(packed["r_i8"])
        self._a_chunks.append(packed["alpha_f16"])
        self._count += n_p

    def as_pack(self) -> Dict[str, Tensor]:
        if self._count == 0 or self.mu_0 is None:
            raise RuntimeError("ProtoPackBuffer is empty")
        if len(self._r_chunks) > 1:
            self._r_chunks = [torch.cat(self._r_chunks, dim=0).contiguous()]
            self._a_chunks = [torch.cat(self._a_chunks, dim=0).contiguous()]
        return {
            "mu_0": self.mu_0,
            "r_i8": self._r_chunks[0],
            "alpha_f16": self._a_chunks[0],
        }

    def unpack_slice(self, start: int = 0, end: Optional[int] = None) -> Tensor:
        pack = self.as_pack()
        s = int(start)
        e = self._count if end is None else int(end)
        sub = {
            "mu_0": pack["mu_0"],
            "r_i8": pack["r_i8"][s:e],
            "alpha_f16": pack["alpha_f16"][s:e],
        }
        return unpack_i8(sub)

    def ram_bytes(self) -> int:
        if self._count == 0 or self.mu_0 is None:
            return 0
        total = int(self.mu_0.numel()) * 2
        for r, a in zip(self._r_chunks, self._a_chunks):
            total += int(r.numel()) + int(a.numel()) * 2
        return total

    @classmethod
    def from_pack(cls, pack: Dict[str, Tensor]) -> "ProtoPackBuffer":
        buf = cls()
        mu = pack["mu_0"].detach().to("cpu", dtype=torch.float16).contiguous()
        r = pack["r_i8"].detach().to("cpu", dtype=torch.int8).contiguous()
        a = pack["alpha_f16"].detach().to("cpu", dtype=torch.float16).contiguous()
        buf.mu_0 = mu
        buf._r_chunks = [r]
        buf._a_chunks = [a]
        buf._count = int(r.size(0))
        buf.n_heads = int(r.size(1))
        buf.head_dim = int(r.size(2))
        return buf


class Receptor:
    def __init__(self, layer: int, cfg: SNNConfig) -> None:
        self.layer = int(layer)
        self.cfg = cfg

    @staticmethod
    def _mask_tokens(t: Tensor, sm: Sequence[bool]) -> Tensor:
        idx = [i for i, fl in enumerate(sm) if fl and i < int(t.size(0))]
        return t[idx].float() if idx else t.float()

    def _pool_directional(self, lr_hbm: Tensor, h_fwd: int, h_tot: int) -> Tensor:
        a = self.cfg.alpha
        if h_tot > h_fwd:
            return torch.maximum(renyi_envelope_dim0(lr_hbm[:h_fwd], a), renyi_envelope_dim0(lr_hbm[h_fwd:], a))
        return renyi_envelope_dim0(lr_hbm, a)

    @torch.inference_mode()
    def prepare_consolidation(
        self,
        num_m: int,
        pm: Tensor,
        cnt: Tensor,
        inv_sq: Tensor,
        ref_rows: Tensor,
        layer_pack: Dict[str, Any],
        dev: torch.device,
        *,
        keep_online: bool = False,
    ) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
        pk = unpack_i8(layer_pack["pk_pack"]).to(dev)
        n_p, h_kv, d_dim = pk.shape
        sqrt_d = math.sqrt(float(d_dim))
        ln_p = math.log(max(1, n_p))

        qf = as_gqa_4d(unpack_i8(layer_pack["qfwd_pack"]).to(dev), h_kv)
        g_fwd = int(qf.size(2))
        has_rev = "qrev_pack" in layer_pack and layer_pack["qrev_pack"] is not None
        qr = as_gqa_4d(unpack_i8(layer_pack["qrev_pack"]).to(dev), h_kv) if has_rev else None
        g_rev = int(qr.size(2)) if qr is not None else 0

        cnt_4d = cnt.view(num_m, 1, 1, 1)
        qfr = torch.zeros((num_m, h_kv, g_fwd, d_dim), device=dev)
        qfr.index_add_(0, pm, qf)
        qfr.div_(cnt_4d)
        q_raw_parts = [qfr]
        if qr is not None:
            qrr = torch.zeros((num_m, h_kv, g_rev, d_dim), device=dev)
            qrr.index_add_(0, pm, qr)
            qrr.div_(cnt_4d)
            q_raw_parts.append(qrr)
        q_raw = (torch.cat(q_raw_parts, dim=2) / sqrt_d).contiguous().to(torch.float16)
        k_raw = pk.permute(1, 2, 0).contiguous().to(torch.float16)
        del qfr, q_raw_parts

        mu_pk = pk.mean(dim=0, keepdim=True)
        mu_qf = qf.mean(dim=0, keepdim=True)
        pk_c = F.normalize(pk - mu_pk, p=2, dim=-1, eps=1e-6)
        qf_c = F.normalize(qf - mu_qf, p=2, dim=-1, eps=1e-6)
        qfs = torch.zeros((num_m, h_kv, g_fwd, d_dim), device=dev)
        qfs.index_add_(0, pm, qf_c)
        qfs = F.normalize(qfs, p=2, dim=-1, eps=1e-6)
        q_sph_parts = [qfs]
        mu_qr: Optional[Tensor] = None
        if qr is not None:
            mu_qr = qr.mean(dim=0, keepdim=True)
            qr_c = F.normalize(qr - mu_qr, p=2, dim=-1, eps=1e-6)
            qrs = torch.zeros((num_m, h_kv, g_rev, d_dim), device=dev)
            qrs.index_add_(0, pm, qr_c)
            qrs = F.normalize(qrs, p=2, dim=-1, eps=1e-6)
            q_sph_parts.append(qrs)
            del qr_c, qrs
        q_sph = (torch.cat(q_sph_parts, dim=2) * sqrt_d).contiguous().to(torch.float16)
        k_sph = pk_c.permute(1, 2, 0).contiguous().to(torch.float16)
        del pk, qf, qr, pk_c, qf_c, qfs, q_sph_parts

        h_fwd = h_kv * g_fwd
        h_tot = h_kv * (g_fwd + g_rev)
        n_ref = int(ref_rows.numel())
        rr_c, rs_c = [], []
        for r0 in range(0, n_ref, 128):
            rr = ref_rows[r0 : r0 + 128]
            bc = int(rr.numel())
            cols = rr.view(1, bc, 1).expand(h_tot, -1, -1)

            lg1 = bmm_gqa(q_raw.index_select(0, rr), k_raw).float()
            mh1 = torch.zeros((h_tot, bc, num_m), device=dev)
            mh1.index_add_(2, pm, torch.exp(lg1 - torch.logsumexp(lg1, dim=-1, keepdim=True)))
            mh1.scatter_(2, cols, 0.0)
            rr_c.append(mh1.permute(1, 0, 2).cpu())
            del lg1, mh1

            lg2 = bmm_gqa(q_sph.index_select(0, rr), k_sph).float()
            mh2 = torch.zeros((h_tot, bc, num_m), device=dev)
            mh2.index_add_(2, pm, torch.exp(lg2 - torch.logsumexp(lg2, dim=-1, keepdim=True) + ln_p))
            mh2 = (mh2 * inv_sq).pow(2.0 * self.cfg.alpha)
            mh2.scatter_(2, cols, 0.0)
            rs_c.append(mh2.permute(1, 0, 2).cpu())
            del lg2, mh2

        cb_raw = trimmed_ref_base(torch.cat(rr_c, dim=0)).to(dev)
        cb_sph = trimmed_ref_base(torch.cat(rs_c, dim=0)).to(dev)
        del rr_c, rs_c

        gpu_st = {
            "q_raw": q_raw,
            "k_raw": k_raw,
            "cb_raw": cb_raw,
            "q_sph": q_sph,
            "k_sph": k_sph,
            "cb_sph": cb_sph,
            "n_p": n_p,
            "ln_p": ln_p,
            "h_kv": h_kv,
            "g_fwd": g_fwd,
            "g_rev": g_rev,
            "d_dim": d_dim,
            "sqrt_d": sqrt_d,
            "h_fwd": h_fwd,
            "h_tot": h_tot,
        }
        online_st = None
        if keep_online:
            online_st = {
                "mu_pk": mu_pk.cpu(),
                "mu_qf": mu_qf.cpu(),
                "mu_qr": None if mu_qr is None else mu_qr.cpu(),
                "q_raw": q_raw.cpu(),
                "k_raw": k_raw.cpu(),
                "cb_raw": cb_raw.cpu(),
                "q_sph": q_sph.cpu(),
                "k_sph": k_sph.cpu(),
                "cb_sph": cb_sph.cpu(),
                "n_p": n_p,
                "h_kv": h_kv,
                "g_fwd": g_fwd,
                "g_rev": g_rev,
                "d_dim": d_dim,
                "sqrt_d": sqrt_d,
                "h_fwd": h_fwd,
                "h_tot": h_tot,
                "lse_raw": torch.empty((h_tot, num_m), dtype=torch.float32),
                "lse_sph": torch.empty((h_tot, num_m), dtype=torch.float32),
                "med_raw": torch.empty((h_tot, num_m), dtype=torch.float32),
                "med_sph": torch.empty((h_tot, num_m), dtype=torch.float32),
                "q0_r": torch.empty((num_m, 1), dtype=torch.float32),
                "d1_r": torch.empty((num_m, 1), dtype=torch.float32),
                "gam_r": torch.empty((num_m, 1), dtype=torch.float32),
                "pit_r": torch.empty((num_m, 1), dtype=torch.float32),
                "val_r": torch.empty((num_m, 1), dtype=torch.bool),
                "q0_s": torch.empty((num_m, 1), dtype=torch.float32),
                "d1_s": torch.empty((num_m, 1), dtype=torch.float32),
                "gam_s": torch.empty((num_m, 1), dtype=torch.float32),
                "pit_s": torch.empty((num_m, 1), dtype=torch.float32),
                "val_s": torch.empty((num_m, 1), dtype=torch.bool),
                "ln_beff": torch.empty((num_m, 1), dtype=torch.float32),
            }
        return gpu_st, online_st

    @torch.inference_mode()
    def score_consolidation_chunk(
        self,
        rows: Tensor,
        u0: int,
        u1: int,
        num_m: int,
        pm: Tensor,
        inv_sq: Tensor,
        st: Dict[str, Any],
        online_st: Optional[Dict[str, Any]],
        dev: torch.device,
    ) -> Tensor:
        bc = u1 - u0
        h_tot, h_fwd = int(st["h_tot"]), int(st["h_fwd"])
        cols = rows.view(1, bc, 1).expand(h_tot, -1, -1)

        lg1 = bmm_gqa(st["q_raw"].index_select(0, rows), st["k_raw"]).float()
        lse1 = torch.logsumexp(lg1, dim=-1, keepdim=True)
        mh1 = torch.zeros((h_tot, bc, num_m), device=dev)
        mh1.index_add_(2, pm, torch.exp(lg1 - lse1))
        mh1.scatter_(2, cols, 0.0)
        r1 = mh1 / st["cb_raw"].unsqueeze(1)
        med1 = batched_pos_median(r1)
        x1 = self._pool_directional(torch.log1p(torch.relu(r1 / med1 - 1.0)), h_fwd, h_tot)
        del lg1, mh1, r1

        lg2 = bmm_gqa(st["q_sph"].index_select(0, rows), st["k_sph"]).float()
        lse2 = torch.logsumexp(lg2, dim=-1, keepdim=True)
        mh2 = torch.zeros((h_tot, bc, num_m), device=dev)
        mh2.index_add_(2, pm, torch.exp(lg2 - lse2 + float(st["ln_p"])))
        mh2 = (mh2 * inv_sq).pow(2.0 * self.cfg.alpha)
        mh2.scatter_(2, cols, 0.0)
        r2 = mh2 / st["cb_sph"].unsqueeze(1)
        med2 = batched_pos_median(r2)
        x2 = self._pool_directional(torch.log1p(torch.relu(r2 / med2 - 1.0)), h_fwd, h_tot)
        del lg2, mh2, r2

        nls_r, q0_r, d1_r, gam_r, pit_r, val_r = weibull_nls_batched(x1, num_m - 1, num_m - 1, self.cfg.k_ref)
        nls_s, q0_s, d1_s, gam_s, pit_s, val_s = weibull_nls_batched(x2, num_m - 1, num_m - 1, self.cfg.k_ref)
        b_eff = sidak_multiplicity([nls_r, nls_s], num_m, self.cfg.k_ref)
        ln_beff = math.log(b_eff)
        nls = torch.relu(torch.maximum(nls_r, nls_s) - ln_beff)
        if online_st is not None:
            online_st["lse_raw"][:, u0:u1] = lse1.squeeze(-1).cpu()
            online_st["lse_sph"][:, u0:u1] = lse2.squeeze(-1).cpu()
            online_st["med_raw"][:, u0:u1] = med1.squeeze(-1).cpu()
            online_st["med_sph"][:, u0:u1] = med2.squeeze(-1).cpu()
            online_st["q0_r"][u0:u1] = q0_r.cpu()
            online_st["d1_r"][u0:u1] = d1_r.cpu()
            online_st["gam_r"][u0:u1] = gam_r.cpu()
            online_st["pit_r"][u0:u1] = pit_r.cpu()
            online_st["val_r"][u0:u1] = val_r.cpu()
            online_st["q0_s"][u0:u1] = q0_s.cpu()
            online_st["d1_s"][u0:u1] = d1_s.cpu()
            online_st["gam_s"][u0:u1] = gam_s.cpu()
            online_st["pit_s"][u0:u1] = pit_s.cpu()
            online_st["val_s"][u0:u1] = val_s.cpu()
            online_st["ln_beff"][u0:u1] = ln_beff
        return nls

    @torch.inference_mode()
    def score_online_extension(
        self,
        num_m: int,
        n_new: int,
        pm_loc: Tensor,
        pm_ext: Tensor,
        cnt_new: Tensor,
        inv_sq_new: Tensor,
        inv_sq_ext: Tensor,
        ref_rows: Tensor,
        ost: Dict[str, Any],
        d_tb: Dict[str, Any],
        dev: torch.device,
    ) -> Tuple[Tensor, Tensor]:
        h_kv = int(ost["h_kv"])
        g_fwd = int(ost["g_fwd"])
        g_rev = int(ost["g_rev"])
        d_dim = int(ost["d_dim"])
        sqrt_d = float(ost["sqrt_d"])
        h_fwd = int(ost["h_fwd"])
        h_tot = int(ost["h_tot"])

        pk_new = d_tb["pk"].to(dev, dtype=torch.float32)
        qf_new = as_gqa_4d(d_tb["qfwd"].to(dev, dtype=torch.float32), h_kv)
        qr_new = (
            as_gqa_4d(d_tb["qrev"].to(dev, dtype=torch.float32), h_kv)
            if (g_rev > 0 and "qrev" in d_tb and d_tb["qrev"] is not None)
            else None
        )
        p_new = int(pk_new.size(0))
        ln_p_tot = math.log(max(1, int(ost["n_p"]) + p_new))

        k_raw_new = pk_new.permute(1, 2, 0).contiguous().to(torch.float16)
        pk_c_new = F.normalize(pk_new - ost["mu_pk"].to(dev), p=2, dim=-1, eps=1e-6)
        k_sph_new = pk_c_new.permute(1, 2, 0).contiguous().to(torch.float16)

        q_raw_m = ost["q_raw"].to(dev)
        lg1_in = bmm_gqa(q_raw_m, k_raw_new).float()
        lse1_tot = torch.logaddexp(
            ost["lse_raw"].to(dev).unsqueeze(-1),
            torch.logsumexp(lg1_in, dim=-1, keepdim=True),
        )
        mh1_in = torch.zeros((h_tot, num_m, n_new), device=dev)
        mh1_in.index_add_(2, pm_loc, torch.exp(lg1_in - lse1_tot))
        cb1_new = trimmed_ref_base(mh1_in.index_select(1, ref_rows).permute(1, 0, 2)).to(dev)
        r1_in = mh1_in / cb1_new.unsqueeze(1)
        x1_in = self._pool_directional(
            torch.log1p(torch.relu(r1_in / ost["med_raw"].to(dev).unsqueeze(-1) - 1.0)), h_fwd, h_tot
        )
        del q_raw_m, lg1_in, mh1_in, r1_in

        q_sph_m = ost["q_sph"].to(dev)
        lg2_in = bmm_gqa(q_sph_m, k_sph_new).float()
        lse2_tot = torch.logaddexp(
            ost["lse_sph"].to(dev).unsqueeze(-1),
            torch.logsumexp(lg2_in, dim=-1, keepdim=True),
        )
        mh2_in = torch.zeros((h_tot, num_m, n_new), device=dev)
        mh2_in.index_add_(2, pm_loc, torch.exp(lg2_in - lse2_tot + ln_p_tot))
        mh2_in = (mh2_in * inv_sq_new).pow(2.0 * self.cfg.alpha)
        cb2_new = trimmed_ref_base(mh2_in.index_select(1, ref_rows).permute(1, 0, 2)).to(dev)
        r2_in = mh2_in / cb2_new.unsqueeze(1)
        x2_in = self._pool_directional(
            torch.log1p(torch.relu(r2_in / ost["med_sph"].to(dev).unsqueeze(-1) - 1.0)), h_fwd, h_tot
        )
        del q_sph_m, lg2_in, mh2_in, r2_in

        lam1 = (1.0 / 3.0) * math.log(max(self.cfg.k_ref, 2.0))

        def _apply_stored_nls(x_mat: Tensor, pfx: str) -> Tensor:
            q0_m = ost[f"q0_{pfx}"].to(dev)
            d1_m = ost[f"d1_{pfx}"].to(dev)
            gam_m = ost[f"gam_{pfx}"].to(dev)
            pit_m = ost[f"pit_{pfx}"].to(dev)
            val_m = ost[f"val_{pfx}"].to(dev)
            raw_n = -torch.log((0.5 * pit_m).clamp_min(1e-12)) + lam1 * torch.pow(
                torch.relu(x_mat - q0_m) / d1_m, gam_m
            )
            return torch.where((x_mat > q0_m) & val_m, raw_n, torch.zeros_like(x_mat))

        nls_in = torch.relu(
            torch.maximum(_apply_stored_nls(x1_in, "r"), _apply_stored_nls(x2_in, "s")) - ost["ln_beff"].to(dev)
        )

        cnt_4d = cnt_new.view(n_new, 1, 1, 1)
        qfr_n = torch.zeros((n_new, h_kv, g_fwd, d_dim), device=dev)
        qfr_n.index_add_(0, pm_loc, qf_new)
        qfr_n.div_(cnt_4d)
        qr_parts = [qfr_n]
        if qr_new is not None:
            qrr_n = torch.zeros((n_new, h_kv, g_rev, d_dim), device=dev)
            qrr_n.index_add_(0, pm_loc, qr_new)
            qrr_n.div_(cnt_4d)
            qr_parts.append(qrr_n)
        q_raw_new = (torch.cat(qr_parts, dim=2) / sqrt_d).to(torch.float16)

        qf_c_n = F.normalize(qf_new - ost["mu_qf"].to(dev), p=2, dim=-1, eps=1e-6)
        qfs_n = torch.zeros((n_new, h_kv, g_fwd, d_dim), device=dev)
        qfs_n.index_add_(0, pm_loc, qf_c_n)
        qfs_n = F.normalize(qfs_n, p=2, dim=-1, eps=1e-6)
        qs_parts = [qfs_n]
        if qr_new is not None and ost["mu_qr"] is not None:
            qr_c_n = F.normalize(qr_new - ost["mu_qr"].to(dev), p=2, dim=-1, eps=1e-6)
            qrs_n = torch.zeros((n_new, h_kv, g_rev, d_dim), device=dev)
            qrs_n.index_add_(0, pm_loc, qr_c_n)
            qrs_n = F.normalize(qrs_n, p=2, dim=-1, eps=1e-6)
            qs_parts.append(qrs_n)
        q_sph_new = (torch.cat(qs_parts, dim=2) * sqrt_d).to(torch.float16)

        k_raw_ext = torch.cat([ost["k_raw"].to(dev), k_raw_new], dim=2)
        k_sph_ext = torch.cat([ost["k_sph"].to(dev), k_sph_new], dim=2)
        cb1_ext = torch.cat([ost["cb_raw"].to(dev), cb1_new], dim=1)
        cb2_ext = torch.cat([ost["cb_sph"].to(dev), cb2_new], dim=1)
        cols_new = torch.arange(num_m, num_m + n_new, device=dev).view(1, n_new, 1).expand(h_tot, -1, -1)

        lg1_o = bmm_gqa(q_raw_new, k_raw_ext).float()
        mh1_o = torch.zeros((h_tot, n_new, num_m + n_new), device=dev)
        mh1_o.index_add_(2, pm_ext, torch.exp(lg1_o - torch.logsumexp(lg1_o, dim=-1, keepdim=True)))
        mh1_o.scatter_(2, cols_new, 0.0)
        r1_o = mh1_o / cb1_ext.unsqueeze(1)
        med1_o = batched_pos_median(r1_o[:, :, :num_m])
        x1_o = self._pool_directional(torch.log1p(torch.relu(r1_o / med1_o - 1.0)), h_fwd, h_tot)
        del k_raw_ext, lg1_o, mh1_o, r1_o

        lg2_o = bmm_gqa(q_sph_new, k_sph_ext).float()
        mh2_o = torch.zeros((h_tot, n_new, num_m + n_new), device=dev)
        mh2_o.index_add_(2, pm_ext, torch.exp(lg2_o - torch.logsumexp(lg2_o, dim=-1, keepdim=True) + ln_p_tot))
        mh2_o = (mh2_o * inv_sq_ext).pow(2.0 * self.cfg.alpha)
        mh2_o.scatter_(2, cols_new, 0.0)
        r2_o = mh2_o / cb2_ext.unsqueeze(1)
        med2_o = batched_pos_median(r2_o[:, :, :num_m])
        x2_o = self._pool_directional(torch.log1p(torch.relu(r2_o / med2_o - 1.0)), h_fwd, h_tot)
        del k_sph_ext, lg2_o, mh2_o, r2_o

        nls_out_r, _, _, _, _, _ = weibull_nls_batched(x1_o, num_m, num_m, self.cfg.k_ref)
        nls_out_s, _, _, _, _, _ = weibull_nls_batched(x2_o, num_m, num_m, self.cfg.k_ref)
        b_eff_o = sidak_multiplicity([nls_out_r, nls_out_s], num_m, self.cfg.k_ref)
        nls_out = torch.relu(torch.maximum(nls_out_r, nls_out_s) - math.log(b_eff_o))
        return nls_in, nls_out

    @torch.inference_mode()
    def transduce_nls(
        self,
        num_m: int,
        m_base: int,
        pm_cpu: Tensor,
        pk_cpu: Tensor,
        qrev_cpu: Optional[Tensor],
        refs: Sequence[Dict[str, Any]],
        evals: Sequence[Dict[str, Any]],
        dev: torch.device,
    ) -> Tensor:
        if num_m <= 0 or m_base <= 1 or pk_cpu.numel() == 0 or not evals:
            return torch.zeros((len(evals), max(0, num_m)), dtype=torch.float32)

        cfg = self.cfg
        pm = pm_cpu.long().to(dev)
        cnt = torch.bincount(pm, minlength=num_m).float().clamp_min(1.0)
        inv_sq = (1.0 / torch.sqrt(cnt)).view(1, 1, num_m)
        n_p, h_kv, d_dim = pk_cpu.shape
        sqrt_d = math.sqrt(float(d_dim))
        ln_p = math.log(max(1, n_p))

        pk_t = pk_cpu.permute(1, 2, 0).contiguous().to(dev, dtype=torch.float16)
        mu_pk = pk_cpu[:n_p].mean(dim=0, keepdim=True)
        pk_c_t = (
            F.normalize(pk_cpu - mu_pk, p=2, dim=-1, eps=1e-6)
            .permute(1, 2, 0)
            .contiguous()
            .to(dev, dtype=torch.float16)
        )

        has_rev = (
            qrev_cpu is not None
            and qrev_cpu.numel() > 0
            and all(("k_user" in e and e["k_user"] is not None) for e in evals)
            and all(("k_user" in r and r["k_user"] is not None) for r in refs)
        )
        if has_rev:
            assert qrev_cpu is not None
            qr_4d = as_gqa_4d(qrev_cpu, h_kv)
            g_rev = int(qr_4d.size(2))
            qr_t = qr_4d.reshape(n_p, h_kv * g_rev, d_dim).permute(1, 2, 0).contiguous().to(dev, dtype=torch.float16)
            qr_c_t = (
                F.normalize(qr_4d - qr_4d.mean(dim=0, keepdim=True), p=2, dim=-1, eps=1e-6)
                .reshape(n_p, h_kv * g_rev, d_dim)
                .permute(1, 2, 0)
                .contiguous()
                .to(dev, dtype=torch.float16)
            )
            mu_pk_d = mu_pk.to(dev)
        else:
            g_rev = 0
            qr_t = qr_c_t = mu_pk_d = None

        def _score_raw(q_list: Sequence[Tensor], proto_hdp: Tensor, h_proto: int, agg: str) -> Tensor:
            q_gs = [as_gqa_4d(qt.to(dev, dtype=torch.float32) / sqrt_d, h_proto).to(torch.float16) for qt in q_list]
            h_tot = h_proto * int(q_gs[0].size(2))
            lses = [torch.full((h_tot, int(qg.size(0))), float("-inf"), device=dev) for qg in q_gs]
            for p0 in range(0, n_p, 65536):
                pc_s = proto_hdp[:, :, p0 : p0 + 65536]
                for i, qg in enumerate(q_gs):
                    lses[i] = torch.logaddexp(lses[i], torch.logsumexp(bmm_gqa(qg, pc_s).float(), dim=-1))
            mhs = [torch.zeros((h_tot, int(qg.size(0)), num_m), device=dev) for qg in q_gs]
            for p0 in range(0, n_p, 65536):
                pc_s = proto_hdp[:, :, p0 : p0 + 65536]
                pm_s = pm[p0 : p0 + 65536]
                for i, qg in enumerate(q_gs):
                    mhs[i].index_add_(2, pm_s, torch.exp(bmm_gqa(qg, pc_s).float() - lses[i].unsqueeze(-1)))
            outs: List[Tensor] = []
            for mh in mhs:
                if agg == "renyi":
                    red = torch.pow(mh.clamp_min(1e-12).pow(cfg.alpha).mean(dim=1), 1.0 / cfg.alpha)
                else:
                    red = mh.amax(dim=1)
                outs.append(red.cpu())
            return torch.stack(outs, dim=0)

        def _score_sph(
            q_list: Sequence[Tensor],
            proto_c_hdp: Tensor,
            h_proto: int,
            sub_mu: Optional[Tensor],
            agg: str,
        ) -> Tensor:
            q_gs = []
            for qt in q_list:
                qg = qt.to(dev, dtype=torch.float32)
                if sub_mu is not None:
                    qg = qg - sub_mu
                qg = F.normalize(qg, p=2, dim=-1, eps=1e-6) * sqrt_d
                q_gs.append(as_gqa_4d(qg, h_proto).to(torch.float16))
            h_tot = h_proto * int(q_gs[0].size(2))
            lses = [torch.full((h_tot, int(qg.size(0))), float("-inf"), device=dev) for qg in q_gs]
            for p0 in range(0, n_p, 65536):
                pc_s = proto_c_hdp[:, :, p0 : p0 + 65536]
                for i, qg in enumerate(q_gs):
                    lses[i] = torch.logaddexp(lses[i], torch.logsumexp(bmm_gqa(qg, pc_s).float(), dim=-1))
            mhs = [torch.zeros((h_tot, int(qg.size(0)), num_m), device=dev) for qg in q_gs]
            for p0 in range(0, n_p, 65536):
                pc_s = proto_c_hdp[:, :, p0 : p0 + 65536]
                pm_s = pm[p0 : p0 + 65536]
                for i, qg in enumerate(q_gs):
                    mhs[i].index_add_(2, pm_s, torch.exp(bmm_gqa(qg, pc_s).float() - lses[i].unsqueeze(-1) + ln_p))
            outs_s: List[Tensor] = []
            for mh in mhs:
                mp = (mh * inv_sq).pow(2.0 * cfg.alpha)
                outs_s.append((mp.mean(dim=1) if agg == "mean" else mp.amax(dim=1)).cpu())
            return torch.stack(outs_s, dim=0)

        def _cb(rf_m: Tensor) -> Tensor:
            cb = trimmed_ref_base(rf_m)
            if num_m > m_base:
                cb[:, m_base:] = cb[:, :m_base].median(dim=-1, keepdim=True).values
            return cb

        def _lr_pos(ev_hm: Tensor, cb_hm: Tensor) -> Tensor:
            rat = ev_hm / cb_hm
            out = torch.zeros_like(rat)
            for h in range(int(rat.size(0))):
                rh = rat[h, :m_base]
                pos = rh[rh > 0.0]
                med = float(pos.median().item()) if pos.numel() else 1.0
                out[h] = torch.log1p(torch.relu(rat[h] / max(med, 1e-12) - 1.0))
            return out

        qfu_r = [self._mask_tokens(r["q_fwd_user"], r["sem_mask"]) for r in refs]
        qfu_e = [self._mask_tokens(e["q_fwd_user"], e["sem_mask"]) for e in evals]
        mu_qf_d = as_gqa_4d(torch.cat(qfu_r, dim=0), h_kv).mean(dim=0, keepdim=True)
        mu_qf_flat = mu_qf_d.reshape(1, -1, d_dim).to(dev)
        mu_qf_eval = mu_qf_d.to(dev) if qfu_r[0].dim() == 4 else mu_qf_flat

        cbfs = _cb(_score_raw(qfu_r, pk_t, h_kv, "renyi"))
        ev_fs = _score_raw(qfu_e, pk_t, h_kv, "renyi")
        cbfr = _cb(_score_sph(qfu_r, pk_c_t, h_kv, mu_qf_eval, "mean"))
        ev_fr = _score_sph(qfu_e, pk_c_t, h_kv, mu_qf_eval, "mean")

        if has_rev and qr_t is not None and qr_c_t is not None:
            ku_r = [
                self._mask_tokens(r["k_user"], r["sem_mask"])
                .unsqueeze(2)
                .expand(-1, -1, g_rev, -1)
                .reshape(-1, h_kv * g_rev, d_dim)
                for r in refs
            ]
            ku_e = [
                self._mask_tokens(e["k_user"], e["sem_mask"])
                .unsqueeze(2)
                .expand(-1, -1, g_rev, -1)
                .reshape(-1, h_kv * g_rev, d_dim)
                for e in evals
            ]
            mu_ku_exp = (
                mu_pk_d.unsqueeze(2).expand(-1, -1, g_rev, -1).reshape(1, h_kv * g_rev, d_dim)
                if mu_pk_d is not None
                else None
            )
            cbrs = _cb(_score_raw(ku_r, qr_t, h_kv * g_rev, "max"))
            ev_rs = _score_raw(ku_e, qr_t, h_kv * g_rev, "max")
            cbrr = _cb(_score_sph(ku_r, qr_c_t, h_kv * g_rev, mu_ku_exp, "mean"))
            ev_rr = _score_sph(ku_e, qr_c_t, h_kv * g_rev, mu_ku_exp, "mean")
        else:
            cbrs = ev_rs = cbrr = ev_rr = None

        has_ho = all(("q_fwd_handoff" in e and e["q_fwd_handoff"] is not None) for e in evals) and all(
            ("q_fwd_handoff" in r and r["q_fwd_handoff"] is not None) for r in refs
        )
        if has_ho:
            qh_r = [r["q_fwd_handoff"].float() for r in refs]
            qh_e = [e["q_fwd_handoff"].float() for e in evals]
            mu_qh = mu_qf_d.to(dev) if qh_r[0].dim() == 4 else mu_qf_flat
            cbhs = _cb(_score_raw(qh_r, pk_t, h_kv, "max"))
            ev_hs = _score_raw(qh_e, pk_t, h_kv, "max")
            cbhr = _cb(_score_sph(qh_r, pk_c_t, h_kv, mu_qh, "max"))
            ev_hr = _score_sph(qh_e, pk_c_t, h_kv, mu_qh, "max")
        else:
            cbhs = ev_hs = cbhr = ev_hr = None

        del pk_t, pk_c_t, qr_t, qr_c_t, mu_pk_d, mu_qf_d, pm

        xr_rows: List[Tensor] = []
        xs_rows: List[Tensor] = []
        for qi in range(len(evals)):
            r_parts = [renyi_envelope_dim0(_lr_pos(ev_fs[qi], cbfs), cfg.alpha)]
            s_parts = [renyi_envelope_dim0(_lr_pos(ev_fr[qi], cbfr), cfg.alpha)]
            if has_rev and ev_rs is not None and cbrs is not None and ev_rr is not None and cbrr is not None:
                r_parts.append(renyi_envelope_dim0(_lr_pos(ev_rs[qi], cbrs), cfg.alpha))
                s_parts.append(renyi_envelope_dim0(_lr_pos(ev_rr[qi], cbrr), cfg.alpha))
            if has_ho and ev_hs is not None and cbhs is not None and ev_hr is not None and cbhr is not None:
                r_parts.append(renyi_envelope_dim0(_lr_pos(ev_hs[qi], cbhs), cfg.alpha))
                s_parts.append(renyi_envelope_dim0(_lr_pos(ev_hr[qi], cbhr), cfg.alpha))
            xr_rows.append(torch.stack(r_parts, dim=0).amax(dim=0))
            xs_rows.append(torch.stack(s_parts, dim=0).amax(dim=0))

        nls_r, _, _, _, _, _ = weibull_nls_batched(torch.stack(xr_rows, dim=0).to(dev), m_base, m_base, cfg.k_ref)
        nls_s, _, _, _, _, _ = weibull_nls_batched(torch.stack(xs_rows, dim=0).to(dev), m_base, m_base, cfg.k_ref)
        nls_out: List[Tensor] = []
        for qi in range(len(evals)):
            b_eff = sidak_multiplicity([nls_r[qi], nls_s[qi]], m_base, cfg.k_ref)
            nls_out.append(torch.relu(torch.maximum(nls_r[qi], nls_s[qi]) - math.log(b_eff)).cpu())
        return torch.stack(nls_out, dim=0)


class ReceptorArchive:
    def __init__(self, *, reservoir_size: int = 32, seed: int = 0) -> None:
        self.reservoir_size = max(4, int(reservoir_size))
        self.seed = int(seed)
        self._rng = random.Random(self.seed)

        self.proto_micro: List[int] = []
        self.layers: Dict[int, Dict[str, ProtoPackBuffer]] = {}

        self.reservoir_spans: List[List[int]] = []
        self.reservoir_seen: int = 0
        self.reservoir_version: int = 0

        self.ref_cache_key: Optional[str] = None
        self.ref_queries: Dict[int, List[Dict[str, Any]]] = {}

        self.online_ctx: Optional[Dict[str, Any]] = None
        self.consolidated_micros: int = 0
        self.consolidated_protos: int = 0

    @property
    def num_prototypes(self) -> int:
        return len(self.proto_micro)

    def clear(self) -> None:
        self.proto_micro.clear()
        self.layers.clear()
        self.reservoir_spans.clear()
        self.reservoir_seen = 0
        self.reservoir_version = 0
        self.ref_cache_key = None
        self.ref_queries.clear()
        self.online_ctx = None
        self.consolidated_micros = 0
        self.consolidated_protos = 0
        self._rng = random.Random(self.seed)

    def observe_reservoir_span(self, token_ids: Sequence[int]) -> None:
        seq = [int(x) for x in token_ids]
        if not seq:
            return
        self.reservoir_seen += 1
        if len(self.reservoir_spans) < self.reservoir_size:
            self.reservoir_spans.append(seq)
            self.reservoir_version += 1
            return
        j = self._rng.randrange(self.reservoir_seen)
        if j < self.reservoir_size:
            self.reservoir_spans[j] = seq
            self.reservoir_version += 1

    def append_prototypes(
        self,
        proto_micros: Sequence[int],
        layer_tensors: Dict[int, Dict[str, Optional[Tensor]]],
    ) -> None:
        n_add = len(proto_micros)
        if n_add == 0:
            return
        for l_idx, entry in layer_tensors.items():
            li = int(l_idx)
            pk = entry.get("pk")
            if pk is None or int(pk.size(0)) != n_add:
                raise ValueError(f"Layer {li} pk prototype count mismatch (expected {n_add})")
            l_bufs = self.layers.setdefault(li, {})
            l_bufs.setdefault("pk", ProtoPackBuffer()).append(pk)

            qf = entry.get("qfwd")
            if qf is not None:
                if int(qf.size(0)) != n_add:
                    raise ValueError(f"Layer {li} qfwd prototype count mismatch (expected {n_add})")
                l_bufs.setdefault("qfwd", ProtoPackBuffer()).append(qf)

            qr = entry.get("qrev")
            if qr is not None:
                if int(qr.size(0)) != n_add:
                    raise ValueError(f"Layer {li} qrev prototype count mismatch (expected {n_add})")
                l_bufs.setdefault("qrev", ProtoPackBuffer()).append(qr)

        self.proto_micro.extend(int(m) for m in proto_micros)

    def layer_pack(self, layer: int) -> Dict[str, Any]:
        l_bufs = self.layers[int(layer)]
        out: Dict[str, Any] = {"pk_pack": l_bufs["pk"].as_pack()}
        if "qfwd" in l_bufs and l_bufs["qfwd"].count > 0:
            out["qfwd_pack"] = l_bufs["qfwd"].as_pack()
        if "qrev" in l_bufs and l_bufs["qrev"].count > 0:
            out["qrev_pack"] = l_bufs["qrev"].as_pack()
        return out

    def ram_bytes(self) -> int:
        total = len(self.proto_micro) * 8
        for l_bufs in self.layers.values():
            for buf in l_bufs.values():
                total += buf.ram_bytes()
        for sp in self.reservoir_spans:
            total += len(sp) * 8
        for q_list in self.ref_queries.values():
            for q in q_list:
                for val in q.values():
                    if isinstance(val, Tensor):
                        total += int(val.numel()) * int(val.element_size())
        return total

    def to_bytes(self, grid: MicroGrid) -> bytes:
        chunks: List[bytes] = []

        def _put_arr(arr: np.ndarray) -> Tuple[int, int]:
            raw = arr.tobytes()
            off = sum(len(c) for c in chunks)
            chunks.append(raw)
            return off, len(raw)

        owner_arr = np.asarray(grid.micro_owner_slot, dtype=np.int32)
        bin_arr = np.asarray(grid.micro_bin, dtype=np.uint8)
        pm_arr = np.asarray(self.proto_micro, dtype=np.int32)

        owner_span = _put_arr(owner_arr)
        bin_span = _put_arr(bin_arr)
        pm_span = _put_arr(pm_arr)

        layers_meta: Dict[str, Any] = {}
        for li in sorted(self.layers):
            l_bufs = self.layers[li]
            entry_meta: Dict[str, Any] = {}
            for kind in ("pk", "qfwd", "qrev"):
                buf = l_bufs.get(kind)
                if buf is None or buf.count == 0:
                    continue
                pack = buf.as_pack()
                mu_np = pack["mu_0"].numpy().astype("<f2", copy=False)
                r_np = pack["r_i8"].numpy().astype("i1", copy=False)
                a_np = pack["alpha_f16"].numpy().astype("<f2", copy=False)
                entry_meta[kind] = {
                    "shape": list(r_np.shape),
                    "mu": list(_put_arr(mu_np)),
                    "r": list(_put_arr(r_np)),
                    "a": list(_put_arr(a_np)),
                }
            layers_meta[str(li)] = entry_meta

        refs_meta: Dict[str, Any] = {}
        if self.ref_cache_key and self.ref_queries:
            for li, q_list in sorted(self.ref_queries.items()):
                q_entries: List[Dict[str, Any]] = []
                for q in q_list:
                    qm: Dict[str, Any] = {"sem_mask": [bool(b) for b in q["sem_mask"]]}
                    for tk in ("q_fwd_user", "k_user", "q_fwd_handoff"):
                        tv = q.get(tk)
                        if isinstance(tv, Tensor):
                            t_np = tv.detach().to("cpu", dtype=torch.float16).contiguous().numpy().astype("<f2", copy=False)
                            qm[tk] = {"shape": list(t_np.shape), "span": list(_put_arr(t_np))}
                    q_entries.append(qm)
                refs_meta[str(li)] = q_entries

        header = {
            "segment_tokens": grid.segment_tokens,
            "micro_tokens": grid.micro_tokens,
            "num_micros": int(owner_arr.size),
            "num_protos": int(pm_arr.size),
            "owner_span": list(owner_span),
            "bin_span": list(bin_span),
            "pm_span": list(pm_span),
            "reservoir_size": self.reservoir_size,
            "seed": self.seed,
            "reservoir_spans": self.reservoir_spans,
            "reservoir_seen": self.reservoir_seen,
            "reservoir_version": self.reservoir_version,
            "ref_cache_key": self.ref_cache_key,
            "layers": layers_meta,
            "refs": refs_meta,
        }
        hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        return b"".join([_ARCHIVE_MAGIC, _U32.pack(len(hdr_bytes)), hdr_bytes, *chunks])

    @classmethod
    def from_bytes(cls, raw: bytes) -> Tuple[MicroGrid, "ReceptorArchive"]:
        mv = memoryview(raw)
        if len(mv) < 12 or bytes(mv[:8]) != _ARCHIVE_MAGIC:
            raise ValueError("Invalid ReceptorArchive binary header")
        hdr_len = _U32.unpack_from(mv, 8)[0]
        body_off = 12 + int(hdr_len)
        header = json.loads(bytes(mv[12:body_off]).decode("utf-8"))

        def _slice(span: Sequence[int]) -> memoryview:
            off, n = int(span[0]), int(span[1])
            return mv[body_off + off : body_off + off + n]

        grid = MicroGrid(
            segment_tokens=int(header["segment_tokens"]),
            micro_tokens=int(header["micro_tokens"]),
        )
        n_m = int(header["num_micros"])
        if n_m > 0:
            owners = np.frombuffer(_slice(header["owner_span"]), dtype="<i4").astype(np.int64)
            bins = np.frombuffer(_slice(header["bin_span"]), dtype=np.uint8).astype(np.int64)
            grid.load_arrays(owners.tolist(), bins.tolist())

        arc = cls(
            reservoir_size=int(header.get("reservoir_size", 32)),
            seed=int(header.get("seed", 0)),
        )
        n_p = int(header["num_protos"])
        if n_p > 0:
            pm = np.frombuffer(_slice(header["pm_span"]), dtype="<i4")
            arc.proto_micro = [int(x) for x in pm.tolist()]

        arc.reservoir_spans = [[int(t) for t in sp] for sp in header.get("reservoir_spans", ())]
        arc.reservoir_seen = int(header.get("reservoir_seen", len(arc.reservoir_spans)))
        arc.reservoir_version = int(header.get("reservoir_version", 0))
        arc.ref_cache_key = header.get("ref_cache_key")

        for li_str, l_meta in header.get("layers", {}).items():
            li = int(li_str)
            l_bufs: Dict[str, ProtoPackBuffer] = {}
            for kind, km in l_meta.items():
                p_cnt, n_h, d_dim = (int(x) for x in km["shape"])
                mu_np = np.frombuffer(_slice(km["mu"]), dtype="<f2").reshape(1, n_h, d_dim).copy()
                r_np = np.frombuffer(_slice(km["r"]), dtype=np.int8).reshape(p_cnt, n_h, d_dim).copy()
                a_np = np.frombuffer(_slice(km["a"]), dtype="<f2").reshape(p_cnt, n_h).copy()
                l_bufs[kind] = ProtoPackBuffer.from_pack(
                    {
                        "mu_0": torch.from_numpy(mu_np),
                        "r_i8": torch.from_numpy(r_np),
                        "alpha_f16": torch.from_numpy(a_np),
                    }
                )
            arc.layers[li] = l_bufs

        refs_meta = header.get("refs") or {}
        for li_str, q_entries in refs_meta.items():
            li = int(li_str)
            loaded_qs: List[Dict[str, Any]] = []
            for qm in q_entries:
                q_item: Dict[str, Any] = {"sem_mask": [bool(b) for b in qm["sem_mask"]]}
                for tk in ("q_fwd_user", "k_user", "q_fwd_handoff"):
                    tm = qm.get(tk)
                    if tm is not None:
                        t_np = np.frombuffer(_slice(tm["span"]), dtype="<f2").reshape(*tm["shape"]).copy()
                        q_item[tk] = torch.from_numpy(t_np)
                loaded_qs.append(q_item)
            arc.ref_queries[li] = loaded_qs

        return grid, arc


class SynapticaSNN:
    def __init__(
        self,
        cfg: SNNConfig,
        synapse_layers: Sequence[int],
        sensory_layers: Optional[Sequence[int]] = None,
    ) -> None:
        self.cfg = cfg
        self.synapse_layers = tuple(int(l) for l in synapse_layers)
        if not self.synapse_layers:
            raise ValueError("synapse_layers cannot be empty")
        self.sensory_layers = (
            self.synapse_layers if sensory_layers is None else tuple(int(l) for l in sensory_layers)
        )
        if not self.sensory_layers:
            raise ValueError("sensory_layers cannot be empty")
        self.active_layers = tuple(dict.fromkeys((*self.synapse_layers, *self.sensory_layers)))
        rec_pool = {l: Receptor(l, cfg) for l in self.active_layers}
        self.receptors = rec_pool
        self.synapse_receptors = tuple(rec_pool[l] for l in self.synapse_layers)
        self.sensory_receptors = tuple(rec_pool[l] for l in self.sensory_layers)
        self.solver = ConductanceSNN(cfg)

    def _combine_nls(self, nls_per_layer: Sequence[Tensor], m_eff: int, m_base_sidak: int) -> Tensor:
        cfg = self.cfg
        l_eff = sidak_multiplicity(nls_per_layer, m_base_sidak, cfg.k_ref)
        k_layer = cfg.k_ref * (l_eff ** (-1.0 / cfg.alpha))
        shift = math.log(max(k_layer, 1e-6)) - math.log(max(1, m_eff))
        ev_list = [torch.where(nl > 0.0, torch.relu(nl + shift), torch.zeros_like(nl)) for nl in nls_per_layer]
        return renyi_envelope(ev_list, cfg.alpha)

    @torch.inference_mode()
    def consolidate(
        self,
        grid: MicroGrid,
        pm_cpu: Tensor,
        layer_packs: Dict[int, Dict[str, Any]],
        dev: torch.device,
        *,
        keep_online_state: bool = False,
    ) -> Tuple[Dict[int, Dict[int, float]], Dict[str, Any], Optional[Dict[str, Any]]]:
        t0 = time.time()
        num_m = grid.num_micros
        if num_m <= 1 or pm_cpu.numel() == 0:
            stats = {
                "synapse_layers": list(self.synapse_layers),
                "sensory_layers": list(self.sensory_layers),
                "micros": num_m,
                "edges": 0,
                "intra_edges": 0,
                "cross_edges": 0,
                "mean_deg": 0.0,
                "wall_s": round(time.time() - t0, 4),
            }
            return {}, stats, None

        pm = pm_cpu.long().to(dev)
        cnt = torch.bincount(pm, minlength=num_m).float().clamp_min(1.0)
        inv_sq = (1.0 / torch.sqrt(cnt)).view(1, 1, num_m)

        n_target = min(num_m, 512)
        ref_rows = torch.arange(0, num_m, max(1, num_m // n_target), device=dev)[:n_target]

        ly_gpu: Dict[int, Dict[str, Any]] = {}
        online_ly: Dict[int, Dict[str, Any]] = {}
        for rec in self.synapse_receptors:
            gst, ost = rec.prepare_consolidation(
                num_m,
                pm,
                cnt,
                inv_sq,
                ref_rows,
                layer_packs[rec.layer],
                dev,
                keep_online=keep_online_state,
            )
            ly_gpu[rec.layer] = gst
            if ost is not None:
                online_ly[rec.layer] = ost

        adj: Dict[int, Dict[int, float]] = defaultdict(dict)
        chunk = 128 if num_m > 8192 else 256
        for u0 in range(0, num_m, chunk):
            u1 = min(num_m, u0 + chunk)
            rows = torch.arange(u0, u1, device=dev)
            bc = u1 - u0

            nls_ls = [
                rec.score_consolidation_chunk(
                    rows, u0, u1, num_m, pm, inv_sq, ly_gpu[rec.layer], online_ly.get(rec.layer), dev
                )
                for rec in self.synapse_receptors
            ]
            ec = self._combine_nls(nls_ls, num_m - 1, num_m)
            for loc_i in range(bc):
                ec[loc_i, u0 + loc_i] = 0.0
            hits = (ec > self.cfg.theta_0).nonzero(as_tuple=False)
            if hits.numel() > 0:
                vals = ec[hits[:, 0], hits[:, 1]].cpu().tolist()
                for (lr_i, dst), ev in zip(hits.cpu().tolist(), vals):
                    src = u0 + lr_i
                    if ev > adj[src].get(dst, 0.0):
                        adj[src][dst] = ev
                        adj[dst][src] = max(adj[dst].get(src, 0.0), ev)

        del ly_gpu
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        degs = [len(adj.get(m, {})) for m in range(num_m)]
        intra_e, cross_e = 0, 0
        all_w: List[float] = []
        for u, nbrs in adj.items():
            su = grid.micro_owner_slot[u]
            for v, w in nbrs.items():
                if u < v:
                    all_w.append(w)
                    if grid.micro_owner_slot[v] == su:
                        intra_e += 1
                    else:
                        cross_e += 1
        stats = {
            "synapse_layers": list(self.synapse_layers),
            "sensory_layers": list(self.sensory_layers),
            "micros": num_m,
            "edges": len(all_w),
            "intra_edges": intra_e,
            "cross_edges": cross_e,
            "mean_deg": round(sum(degs) / max(1, num_m), 2),
            "wall_s": round(time.time() - t0, 4),
        }

        online_ctx = None
        if keep_online_state:
            online_ctx = {
                "num_m": num_m,
                "pm": pm_cpu.long(),
                "inv_sq": inv_sq.cpu(),
                "ref_rows": ref_rows.cpu(),
                "layers": online_ly,
            }
        return dict(adj), stats, online_ctx

    @torch.inference_mode()
    def extend_online(
        self,
        adj_base: Dict[int, Dict[int, float]],
        online_ctx: Dict[str, Any],
        delta_entry: Dict[str, Any],
        dev: torch.device,
        *,
        allow_base: Optional[np.ndarray] = None,
    ) -> Tuple[Dict[int, Dict[int, float]], int]:
        num_m = int(online_ctx["num_m"])
        n_new = int(delta_entry["n_new_micros"])
        if n_new <= 0:
            return dict(adj_base), 0

        pm_base = online_ctx["pm"].to(dev)
        inv_sq_base = online_ctx["inv_sq"].to(dev)
        ref_rows = online_ctx["ref_rows"].to(dev)

        pm_loc = delta_entry["proto_loc_micro"].long().to(dev)
        pm_ext = torch.cat([pm_base, pm_loc + num_m], dim=0)
        cnt_new = torch.bincount(pm_loc, minlength=n_new).float().clamp_min(1.0)
        inv_sq_new = (1.0 / torch.sqrt(cnt_new)).view(1, 1, n_new)
        inv_sq_ext = torch.cat([inv_sq_base, inv_sq_new], dim=2)

        nls_in_ls: List[Tensor] = []
        nls_out_ls: List[Tensor] = []
        for rec in self.synapse_receptors:
            ni, no = rec.score_online_extension(
                num_m,
                n_new,
                pm_loc,
                pm_ext,
                cnt_new,
                inv_sq_new,
                inv_sq_ext,
                ref_rows,
                online_ctx["layers"][rec.layer],
                delta_entry["layers"][rec.layer],
                dev,
            )
            nls_in_ls.append(ni)
            nls_out_ls.append(no)

        l_eff = sidak_multiplicity(nls_out_ls, num_m, self.cfg.k_ref)
        k_layer = self.cfg.k_ref * (l_eff ** (-1.0 / self.cfg.alpha))
        sh_in = math.log(max(k_layer, 1e-6)) - math.log(max(1, num_m - 1))
        sh_out = math.log(max(k_layer, 1e-6)) - math.log(max(1, num_m))

        ec_in = renyi_envelope(
            [torch.where(nl > 0.0, torch.relu(nl + sh_in), torch.zeros_like(nl)) for nl in nls_in_ls],
            self.cfg.alpha,
        ).cpu()
        ec_out = renyi_envelope(
            [torch.where(nl > 0.0, torch.relu(nl + sh_out), torch.zeros_like(nl)) for nl in nls_out_ls],
            self.cfg.alpha,
        ).cpu()

        adj_out: Dict[int, Dict[int, float]] = defaultdict(
            dict,
            {
                u: {v: w for v, w in nb.items() if u < num_m and v < num_m}
                for u, nb in adj_base.items()
                if u < num_m
            },
        )
        added = 0
        for i in range(n_new):
            ui = num_m + i
            for j in range(i + 1, n_new):
                uj = num_m + j
                g_ij = max(float(ec_out[i, uj].item()), float(ec_out[j, ui].item()))
                if g_ij > self.cfg.theta_0:
                    adj_out[ui][uj] = g_ij
                    adj_out[uj][ui] = g_ij
                    added += 1

            comb_v = torch.maximum(ec_out[i, :num_m], ec_in[:, i])
            for m_c in (comb_v > self.cfg.theta_0).nonzero(as_tuple=False).flatten().tolist():
                if allow_base is None or bool(allow_base[m_c]):
                    gw = float(comb_v[m_c].item())
                    adj_out[ui][m_c] = max(adj_out[ui].get(m_c, 0.0), gw)
                    adj_out[m_c][ui] = max(adj_out[m_c].get(ui, 0.0), gw)
                    added += 1

        return dict(adj_out), added

    @torch.inference_mode()
    def transduce_queries(
        self,
        num_m: int,
        m_base: int,
        pm_cpu: Tensor,
        archive: ReceptorArchive,
        refs_by_layer: Dict[int, Sequence[Dict[str, Any]]],
        evals_by_layer: Dict[int, Sequence[Dict[str, Any]]],
        dev: torch.device,
    ) -> List[Tensor]:
        if num_m <= 0:
            n_q = len(next(iter(evals_by_layer.values()), ()))
            return [torch.zeros(0, dtype=torch.float32) for _ in range(n_q)]

        nls_seq: List[Tensor] = []
        for rec in self.sensory_receptors:
            l_bufs = archive.layers[rec.layer]
            pk_cpu = unpack_i8(l_bufs["pk"].as_pack())
            qr_cpu = (
                unpack_i8(l_bufs["qrev"].as_pack())
                if ("qrev" in l_bufs and l_bufs["qrev"].count > 0)
                else None
            )
            nl = rec.transduce_nls(
                num_m,
                m_base,
                pm_cpu,
                pk_cpu,
                qr_cpu,
                refs_by_layer[rec.layer],
                evals_by_layer[rec.layer],
                dev,
            )
            nls_seq.append(nl)

        n_q = int(nls_seq[0].size(0))
        outs: List[Tensor] = []
        for qi in range(n_q):
            q_ls = [nl[qi] for nl in nls_seq]
            outs.append(self._combine_nls(q_ls, m_base, m_base))
        return outs

    def recall_trace(
        self,
        b: Tensor,
        adj: Dict[int, Dict[int, float]],
        owner_slots: Sequence[int],
        *,
        allowed_mask: Optional[np.ndarray] = None,
    ) -> SpikeTrace:
        return self.solver.solve_trace(b, adj, owner_slots, allowed_mask=allowed_mask)
