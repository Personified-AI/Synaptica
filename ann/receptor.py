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
    "chibar_folded_nls",
    "invert_rotary_pos_emb",
    "pack_i8",
    "renyi_envelope",
    "renyi_envelope_dim0",
    "solve_positive_cone_kkt",
    "strided_positions",
    "sublinear_tail_cap",
    "tail_copula_correlation",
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


def unpack_i8_slice(
    pack: Dict[str, Tensor],
    start: int,
    end: int,
    device: Optional[torch.device] = None,
) -> Tensor:
    mu = pack["mu_0"]
    r = pack["r_i8"][start:end]
    a = pack["alpha_f16"][start:end]
    if device is not None:
        mu = mu.to(device, non_blocking=True)
        r = r.to(device, non_blocking=True)
        a = a.to(device, non_blocking=True)
    return mu.float() + r.float() * (1.0 / 127.0) * a.float().unsqueeze(-1)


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


def bmm_softmax_micro_mass(
    q_bhgd: Tensor,
    k_hdp: Tensor,
    pm: Tensor,
    num_m: int,
    *,
    shift_log: float = 0.0,
    tile_p: int = 262144,
) -> Tuple[Tensor, Tensor]:
    bsz, h_kv, grp, _ = q_bhgd.shape
    h_tot = h_kv * grp
    n_p = int(k_hdp.size(2))
    dev = q_bhgd.device
    if n_p <= tile_p:
        lg = bmm_gqa(q_bhgd, k_hdp).float()
        lse = torch.logsumexp(lg, dim=-1, keepdim=True)
        mh = torch.zeros((h_tot, bsz, num_m), dtype=torch.float32, device=dev)
        mh.index_add_(2, pm, torch.exp(lg - lse + shift_log))
        return mh, lse

    mh = torch.zeros((h_tot, bsz, num_m), dtype=torch.float32, device=dev)
    lse_run = torch.full((h_tot, bsz, 1), float("-inf"), dtype=torch.float32, device=dev)
    for p0 in range(0, n_p, tile_p):
        p1 = min(n_p, p0 + tile_p)
        lg_t = bmm_gqa(q_bhgd, k_hdp[:, :, p0:p1]).float()
        lse_t = torch.logsumexp(lg_t, dim=-1, keepdim=True)
        if p0 == 0:
            lse_new = lse_t
        else:
            lse_new = torch.logaddexp(lse_run, lse_t)
            mh.mul_(torch.exp(lse_run - lse_new))
        mh.index_add_(2, pm[p0:p1], torch.exp(lg_t - lse_new + shift_log))
        lse_run = lse_new
    return mh, lse_run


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


def tail_copula_correlation(st_sub: Tensor, m_base: int, k_ref: float = 36.0) -> Tensor:
    n_l = int(st_sub.size(0))
    n_tot_i = int(st_sub.size(-1))
    dev = st_sub.device
    if n_l <= 1 or m_base <= 1 or n_tot_i <= 2:
        return torch.eye(n_l, dtype=torch.float32, device=dev)

    k_cap = sublinear_tail_cap(m_base, k_ref)
    rho_anchor = k_ref ** (-1.0 / 3.0)
    r1 = max(float(min(16, max(1, m_base // 2))), 0.50 * rho_anchor * float(k_cap))
    p_target = min(0.45, max(1e-5, r1 / float(m_base)))
    k_rank = max(1, min(n_tot_i - 1, int(round(p_target * float(n_tot_i)))))

    th_vec = torch.topk(st_sub, k=k_rank + 1, dim=-1, largest=True, sorted=True).values[:, -1:].clamp_min(1e-6)
    masks = (st_sub > th_vec).float()
    p_vec = masks.mean(dim=-1)
    p_joint = (masks @ masks.T) / float(n_tot_i)

    pi = p_vec.unsqueeze(1)
    pj = p_vec.unsqueeze(0)
    p_ind = pi * pj
    p_min = torch.minimum(pi, pj)
    pij_c = torch.minimum(p_joint, p_min * 0.9999).clamp_min(1e-12)
    ln_pij = torch.log(pij_c).clamp_max(-1e-9)
    ln_ind = torch.log(p_ind.clamp_min(1e-15))
    r_raw = (ln_ind / ln_pij - 1.0).clamp(0.0, 0.98)

    valid = (pi > 1e-7) & (pi < 0.95) & (pj > 1e-7) & (pj < 0.95) & (p_joint > p_ind + 1e-12)
    r_mat = torch.where(valid, r_raw, torch.zeros_like(r_raw))
    r_mat.fill_diagonal_(1.0)

    if n_l > 2:
        evals, evecs = torch.linalg.eigh(r_mat)
        r_psd = (evecs * evals.clamp_min(1e-3).unsqueeze(0)) @ evecs.T
        d_inv = torch.rsqrt(torch.diagonal(r_psd).clamp_min(1e-6))
        r_mat = (r_psd * d_inv.unsqueeze(0) * d_inv.unsqueeze(1)).clamp(0.0, 1.0)
        r_mat.fill_diagonal_(1.0)
    return r_mat


def solve_positive_cone_kkt(u_flat: Tensor, r_mat: Tensor) -> Tensor:
    n_l = int(u_flat.size(0))
    if n_l == 1:
        return u_flat
    if n_l == 2:
        rho = r_mat[0, 1].clamp(0.0, 0.98)
        u0, u1 = u_flat[0], u_flat[1]
        inv_det = 1.0 / (1.0 - rho * rho).clamp_min(1e-4)
        c0 = u0 > rho * u1
        c1 = u1 > rho * u0
        both = c0 & c1
        t0 = torch.where(both, (u0 - rho * u1) * inv_det, torch.where(c0, u0, torch.zeros_like(u0)))
        t1 = torch.where(both, (u1 - rho * u0) * inv_det, torch.where(c1, u1, torch.zeros_like(u1)))
        return torch.stack([t0, t1], dim=0)

    r_off = r_mat - torch.eye(n_l, dtype=r_mat.dtype, device=r_mat.device)
    theta = u_flat.clone()
    for _ in range(8):
        for l_idx in range(n_l):
            inh = r_off[l_idx : l_idx + 1, :] @ theta
            theta[l_idx : l_idx + 1, :] = 0.5 * theta[l_idx : l_idx + 1, :] + 0.5 * torch.relu(
                u_flat[l_idx : l_idx + 1, :] - inh
            )
    for l_idx in range(n_l):
        inh = r_off[l_idx : l_idx + 1, :] @ theta
        theta[l_idx : l_idx + 1, :] = torch.relu(u_flat[l_idx : l_idx + 1, :] - inh)
    return theta


def chibar_folded_nls(nls_list: Sequence[Tensor], m_base: int, k_ref: float = 36.0) -> Tensor:
    n_l = len(nls_list)
    if n_l == 1:
        return torch.relu(nls_list[0]).float()

    orig_shape = nls_list[0].shape
    st = torch.relu(torch.stack([x.float() for x in nls_list], dim=0))
    u = torch.sqrt(2.0 * st)

    st_sub = st[..., :m_base].reshape(n_l, -1)
    r_mat = tail_copula_correlation(st_sub, m_base, k_ref)
    frob2 = (r_mat * r_mat).sum().clamp_min(1.0)
    l_eff = (float(n_l * n_l) / frob2).clamp(1.0, float(n_l))
    ln_le = torch.log(l_eff)

    st_flat = st.reshape(n_l, -1)
    u_flat = u.reshape(n_l, -1)
    theta = solve_positive_cone_kkt(u_flat, r_mat)

    e_coord = 0.5 * (theta * u_flat).clamp_min(0.0)
    q = e_coord.sum(dim=0)
    z_max = st_flat.amax(dim=0)

    sum_e2 = (e_coord * e_coord).sum(dim=0)
    kappa = torch.where(sum_e2 > 1e-16, (q * q) / sum_e2.clamp_min(1e-16), torch.ones_like(q)).clamp(
        1.0, float(n_l)
    )
    eta_dof = (l_eff - 1.0) / float(max(1, n_l - 1))
    m_eff = torch.minimum(1.0 + eta_dof * (kappa - 1.0), l_eff).clamp_min(1.0)

    m_d = m_eff.double()
    q_d = q.double().clamp_min(1e-30)
    surv_d = torch.special.gammaincc(m_d, q_d)
    corr_d = (
        1.0
        + (m_d - 1.0) / q_d
        + (m_d - 1.0) * (m_d - 2.0) / (q_d * q_d)
        + (m_d - 1.0) * (m_d - 2.0) * (m_d - 3.0) / (q_d * q_d * q_d)
    ).clamp_min(1e-12)
    nlog_asym = q_d - (m_d - 1.0) * torch.log(q_d) + torch.lgamma(m_d) - torch.log(corr_d)
    nlog_q = torch.where(q_d < 250.0, -torch.log(surv_d.clamp_min(1e-300)), nlog_asym).float()

    j_cone = torch.relu(nlog_q - ln_le)
    j_1sp = torch.relu(z_max - ln_le)
    j_surv = torch.where(q > 0.0, torch.maximum(j_cone, j_1sp), torch.zeros_like(q))
    return j_surv.reshape(orig_shape)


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
        proto_step: int = 65536,
        tile_p: int = 262144,
    ) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
        pk_pack = layer_pack["pk_pack"]
        qf_pack = layer_pack["qfwd_pack"]
        qr_pack = layer_pack.get("qrev_pack") if "qrev_pack" in layer_pack else None

        n_p, h_kv, d_dim = (int(x) for x in pk_pack["r_i8"].shape)
        h_qf = int(qf_pack["r_i8"].size(1))
        if h_kv <= 0 or h_qf < h_kv or (h_qf % h_kv) != 0:
            raise ValueError(f"Incompatible query/key head counts: h_q={h_qf}, h_kv={h_kv}")
        g_fwd = h_qf // h_kv
        has_rev = qr_pack is not None
        g_rev = (int(qr_pack["r_i8"].size(1)) // h_kv) if (has_rev and qr_pack is not None) else 0

        sqrt_d = math.sqrt(float(d_dim))
        ln_p = math.log(max(1, n_p))
        keep_q_cpu = dev.type == "cuda" and num_m > 131072
        q_store_dev = torch.device("cpu") if keep_q_cpu else dev

        cnt_4d = cnt.view(num_m, 1, 1, 1)
        k_raw = torch.empty((h_kv, d_dim, n_p), dtype=torch.float16, device=dev)
        qfr = torch.zeros((num_m, h_kv, g_fwd, d_dim), dtype=torch.float32, device=dev)
        qrr = torch.zeros((num_m, h_kv, g_rev, d_dim), dtype=torch.float32, device=dev) if g_rev > 0 else None

        sum_pk = torch.zeros((1, h_kv, d_dim), dtype=torch.float64, device=dev)
        sum_qf = torch.zeros((1, h_kv, g_fwd, d_dim), dtype=torch.float64, device=dev)
        sum_qr = torch.zeros((1, h_kv, g_rev, d_dim), dtype=torch.float64, device=dev) if g_rev > 0 else None

        step = max(1, int(proto_step))
        for p0 in range(0, n_p, step):
            p1 = min(n_p, p0 + step)
            pm_s = pm[p0:p1]

            pk_s = unpack_i8_slice(pk_pack, p0, p1, dev)
            k_raw[:, :, p0:p1] = pk_s.permute(1, 2, 0).to(torch.float16)
            sum_pk.add_(pk_s.double().sum(dim=0, keepdim=True))
            del pk_s

            qf_s = as_gqa_4d(unpack_i8_slice(qf_pack, p0, p1, dev), h_kv)
            qfr.index_add_(0, pm_s, qf_s)
            sum_qf.add_(qf_s.double().sum(dim=0, keepdim=True))
            del qf_s

            if g_rev > 0 and qr_pack is not None and qrr is not None and sum_qr is not None:
                qr_s = as_gqa_4d(unpack_i8_slice(qr_pack, p0, p1, dev), h_kv)
                qrr.index_add_(0, pm_s, qr_s)
                sum_qr.add_(qr_s.double().sum(dim=0, keepdim=True))
                del qr_s

        qfr.div_(cnt_4d)
        q_raw_parts = [qfr]
        if qrr is not None:
            qrr.div_(cnt_4d)
            q_raw_parts.append(qrr)
        q_raw = (torch.cat(q_raw_parts, dim=2) / sqrt_d).to(dtype=torch.float16, device=q_store_dev).contiguous()
        del qfr, qrr, q_raw_parts

        inv_np = 1.0 / float(max(1, n_p))
        mu_pk = (sum_pk * inv_np).float()
        mu_qf = (sum_qf * inv_np).float()
        mu_qr = (sum_qr * inv_np).float() if sum_qr is not None else None
        del sum_pk, sum_qf, sum_qr

        k_sph = torch.empty((h_kv, d_dim, n_p), dtype=torch.float16, device=dev)
        qfs = torch.zeros((num_m, h_kv, g_fwd, d_dim), dtype=torch.float32, device=dev)
        qrs = torch.zeros((num_m, h_kv, g_rev, d_dim), dtype=torch.float32, device=dev) if g_rev > 0 else None

        for p0 in range(0, n_p, step):
            p1 = min(n_p, p0 + step)
            pm_s = pm[p0:p1]

            pk_c = F.normalize(unpack_i8_slice(pk_pack, p0, p1, dev) - mu_pk, p=2, dim=-1, eps=1e-6)
            k_sph[:, :, p0:p1] = pk_c.permute(1, 2, 0).to(torch.float16)
            del pk_c

            qf_c = F.normalize(as_gqa_4d(unpack_i8_slice(qf_pack, p0, p1, dev), h_kv) - mu_qf, p=2, dim=-1, eps=1e-6)
            qfs.index_add_(0, pm_s, qf_c)
            del qf_c

            if g_rev > 0 and qr_pack is not None and qrs is not None and mu_qr is not None:
                qr_c = F.normalize(
                    as_gqa_4d(unpack_i8_slice(qr_pack, p0, p1, dev), h_kv) - mu_qr, p=2, dim=-1, eps=1e-6
                )
                qrs.index_add_(0, pm_s, qr_c)
                del qr_c

        qfs = F.normalize(qfs, p=2, dim=-1, eps=1e-6)
        q_sph_parts = [qfs]
        if qrs is not None:
            qrs = F.normalize(qrs, p=2, dim=-1, eps=1e-6)
            q_sph_parts.append(qrs)
        q_sph = (torch.cat(q_sph_parts, dim=2) * sqrt_d).to(dtype=torch.float16, device=q_store_dev).contiguous()
        del qfs, qrs, q_sph_parts

        h_fwd = h_kv * g_fwd
        h_tot = h_kv * (g_fwd + g_rev)
        n_ref = int(ref_rows.numel())
        rr_c, rs_c = [], []
        for r0 in range(0, n_ref, 128):
            rr = ref_rows[r0 : r0 + 128]
            rr_q = rr.cpu() if keep_q_cpu else rr
            bc = int(rr.numel())
            cols = rr.view(1, bc, 1).expand(h_tot, -1, -1)

            qr_sub = q_raw.index_select(0, rr_q).to(dev, non_blocking=True)
            mh1, _ = bmm_softmax_micro_mass(qr_sub, k_raw, pm, num_m, tile_p=tile_p)
            mh1.scatter_(2, cols, 0.0)
            rr_c.append(mh1.permute(1, 0, 2).cpu())
            del qr_sub, mh1

            qs_sub = q_sph.index_select(0, rr_q).to(dev, non_blocking=True)
            mh2, _ = bmm_softmax_micro_mass(qs_sub, k_sph, pm, num_m, shift_log=ln_p, tile_p=tile_p)
            mh2 = (mh2 * inv_sq).pow(2.0 * self.cfg.alpha)
            mh2.scatter_(2, cols, 0.0)
            rs_c.append(mh2.permute(1, 0, 2).cpu())
            del qs_sub, mh2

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
            "q_on_cpu": keep_q_cpu,
            "tile_p": int(tile_p),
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
        tile_p = int(st.get("tile_p", 262144))
        q_on_cpu = bool(st.get("q_on_cpu", False))
        cols = rows.view(1, bc, 1).expand(h_tot, -1, -1)

        qr_sub = st["q_raw"][u0:u1].to(dev, non_blocking=True) if q_on_cpu else st["q_raw"].index_select(0, rows)
        mh1, lse1 = bmm_softmax_micro_mass(qr_sub, st["k_raw"], pm, num_m, tile_p=tile_p)
        mh1.scatter_(2, cols, 0.0)
        r1 = mh1 / st["cb_raw"].unsqueeze(1)
        med1 = batched_pos_median(r1)
        x1 = self._pool_directional(torch.log1p(torch.relu(r1 / med1 - 1.0)), h_fwd, h_tot)
        del qr_sub, mh1, r1

        qs_sub = st["q_sph"][u0:u1].to(dev, non_blocking=True) if q_on_cpu else st["q_sph"].index_select(0, rows)
        mh2, lse2 = bmm_softmax_micro_mass(
            qs_sub, st["k_sph"], pm, num_m, shift_log=float(st["ln_p"]), tile_p=tile_p
        )
        mh2 = (mh2 * inv_sq).pow(2.0 * self.cfg.alpha)
        mh2.scatter_(2, cols, 0.0)
        r2 = mh2 / st["cb_sph"].unsqueeze(1)
        med2 = batched_pos_median(r2)
        x2 = self._pool_directional(torch.log1p(torch.relu(r2 / med2 - 1.0)), h_fwd, h_tot)
        del qs_sub, mh2, r2

        nls_r, q0_r, d1_r, gam_r, pit_r, val_r = weibull_nls_batched(x1, num_m - 1, num_m - 1, self.cfg.k_ref)
        nls_s, q0_s, d1_s, gam_s, pit_s, val_s = weibull_nls_batched(x2, num_m - 1, num_m - 1, self.cfg.k_ref)
        nls = chibar_folded_nls([nls_r, nls_s], num_m, self.cfg.k_ref)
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

        nls_in = chibar_folded_nls(
            [_apply_stored_nls(x1_in, "r").T, _apply_stored_nls(x2_in, "s").T], num_m, self.cfg.k_ref
        ).T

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
        nls_out = chibar_folded_nls([nls_out_r, nls_out_s], num_m, self.cfg.k_ref)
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

        def _score_stream(
            q_all: Sequence[Tensor],
            proto_hdp: Tensor,
            h_proto: int,
            sub_mu: Optional[Tensor],
            norm_sph: bool,
            agg: str,
        ) -> Tensor:
            parts: List[Tensor] = []
            spans: List[Tuple[int, int]] = []
            off = 0
            for qt in q_all:
                qg = qt.to(dev, dtype=torch.float32)
                if sub_mu is not None:
                    qg = qg - sub_mu
                qg = (F.normalize(qg, p=2, dim=-1, eps=1e-6) * sqrt_d) if norm_sph else (qg / sqrt_d)
                qg4 = as_gqa_4d(qg, h_proto).to(torch.float16)
                nt = int(qg4.size(0))
                parts.append(qg4)
                spans.append((off, off + nt))
                off += nt
            q_packed = torch.cat(parts, dim=0)
            sh = ln_p if norm_sph else 0.0
            outs: List[Tensor] = []
            for s0, s1 in spans:
                mh, _ = bmm_softmax_micro_mass(
                    q_packed[s0:s1], proto_hdp, pm, num_m, shift_log=sh, tile_p=262144
                )
                if norm_sph:
                    mh = (mh * inv_sq).pow(2.0 * cfg.alpha)
                if agg == "renyi":
                    red = torch.pow(mh.clamp_min(1e-12).pow(cfg.alpha).mean(dim=1), 1.0 / cfg.alpha)
                else:
                    red = mh.amax(dim=1)
                outs.append(red)
            return torch.stack(outs, dim=0)

        def _stream_envelopes(all_qhm: Tensor, n_r: int) -> Tensor:
            cb = trimmed_ref_base(all_qhm[:n_r])
            if num_m > m_base:
                cb[:, m_base:] = cb[:, :m_base].median(dim=-1, keepdim=True).values
            ev_qhm = all_qhm[n_r:]
            rat_hbm = (ev_qhm / cb.unsqueeze(0)).permute(1, 0, 2)
            med_hb1 = batched_pos_median(rat_hbm[:, :, :m_base])
            lr_hbm = torch.log1p(torch.relu(rat_hbm / med_hb1 - 1.0))
            return renyi_envelope_dim0(lr_hbm, cfg.alpha)

        n_r = len(refs)
        all_items = list(refs) + list(evals)
        qfu_all = [self._mask_tokens(q["q_fwd_user"], q["sem_mask"]) for q in all_items]
        mu_qf_d = as_gqa_4d(torch.cat(qfu_all[:n_r], dim=0), h_kv).mean(dim=0, keepdim=True)
        mu_qf_flat = mu_qf_d.reshape(1, -1, d_dim).to(dev)
        mu_qf_eval = mu_qf_d.to(dev) if qfu_all[0].dim() == 4 else mu_qf_flat

        stream_envs: List[Tensor] = [
            _stream_envelopes(_score_stream(qfu_all, pk_t, h_kv, None, False, "renyi"), n_r),
            _stream_envelopes(_score_stream(qfu_all, pk_c_t, h_kv, mu_qf_eval, True, "renyi"), n_r),
        ]

        if has_rev and qr_t is not None and qr_c_t is not None:
            ku_all = [
                self._mask_tokens(q["k_user"], q["sem_mask"])
                .unsqueeze(2)
                .expand(-1, -1, g_rev, -1)
                .reshape(-1, h_kv * g_rev, d_dim)
                for q in all_items
            ]
            mu_ku_exp = (
                mu_pk_d.unsqueeze(2).expand(-1, -1, g_rev, -1).reshape(1, h_kv * g_rev, d_dim)
                if mu_pk_d is not None
                else None
            )
            stream_envs.append(_stream_envelopes(_score_stream(ku_all, qr_t, h_kv * g_rev, None, False, "renyi"), n_r))
            stream_envs.append(
                _stream_envelopes(_score_stream(ku_all, qr_c_t, h_kv * g_rev, mu_ku_exp, True, "renyi"), n_r)
            )

        has_ho = all(("q_fwd_handoff" in q and q["q_fwd_handoff"] is not None) for q in all_items)
        if has_ho:
            qh_all = [q["q_fwd_handoff"].float() for q in all_items]
            mu_qh = mu_qf_d.to(dev) if qh_all[0].dim() == 4 else mu_qf_flat
            stream_envs.append(_stream_envelopes(_score_stream(qh_all, pk_t, h_kv, None, False, "max"), n_r))
            stream_envs.append(_stream_envelopes(_score_stream(qh_all, pk_c_t, h_kv, mu_qh, True, "max"), n_r))

        del pk_t, pk_c_t, qr_t, qr_c_t, mu_pk_d, mu_qf_d, pm

        n_q = len(evals)
        n_s = len(stream_envs)
        st_flat = torch.stack(stream_envs, dim=0).reshape(n_s * n_q, num_m)
        z_all, _, _, _, _, _ = weibull_nls_batched(st_flat, m_base, m_base, cfg.k_ref)
        z_sq = z_all.view(n_s, n_q, num_m)
        return torch.stack(
            [chibar_folded_nls([z_sq[s_i, qi] for s_i in range(n_s)], m_base, cfg.k_ref).cpu() for qi in range(n_q)],
            dim=0,
        )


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
        j_surv = chibar_folded_nls(nls_per_layer, m_base_sidak, self.cfg.k_ref)
        shift = math.log(max(self.cfg.k_ref, 1e-6)) - math.log(float(max(1, m_eff)))
        return torch.where(j_surv > 0.0, torch.relu(j_surv + shift), torch.zeros_like(j_surv))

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

        ec_in = self._combine_nls([ni.T for ni in nls_in_ls], num_m - 1, num_m).T.cpu()
        ec_out = self._combine_nls(nls_out_ls, num_m, num_m).cpu()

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
