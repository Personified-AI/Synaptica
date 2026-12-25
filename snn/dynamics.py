from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from torch import Tensor

__all__ = [
    "SNNConfig",
    "MicroGrid",
    "SpikeTrace",
    "ConductanceSNN",
]


@dataclass(frozen=True)
class SNNConfig:
    k_ref: float = 36.0
    theta_0: float = 1.66
    kappa: float = 0.025
    alpha: float = 1.60

    def __post_init__(self) -> None:
        if float(self.k_ref) <= 1.0:
            raise ValueError(f"k_ref must be > 1.0, got {self.k_ref}")
        if float(self.theta_0) <= 0.0:
            raise ValueError(f"theta_0 must be > 0.0, got {self.theta_0}")
        if float(self.kappa) < 0.0:
            raise ValueError(f"kappa must be >= 0.0, got {self.kappa}")
        if float(self.alpha) <= 0.0:
            raise ValueError(f"alpha must be > 0.0, got {self.alpha}")

    @property
    def leak(self) -> float:
        return float(self.theta_0) + math.log(2.0)

    @property
    def e_exc(self) -> float:
        return 0.5 * (3.0 * float(self.theta_0) + math.log(2.0))

    @property
    def e_soma(self) -> float:
        return 2.0 * self.e_exc


class MicroGrid:
    def __init__(self, segment_tokens: int = 64, micro_tokens: int = 16) -> None:
        seg = int(segment_tokens)
        mic = int(micro_tokens)
        if seg <= 0 or mic <= 0 or (seg % mic) != 0:
            raise ValueError(
                f"segment_tokens ({seg}) must be a positive multiple of micro_tokens ({mic})"
            )
        self.segment_tokens = seg
        self.micro_tokens = mic
        self.bins_per_slot = seg // mic
        self.micro_owner_slot: List[int] = []
        self.micro_bin: List[int] = []
        self.slot_bin_to_micro: Dict[Tuple[int, int], int] = {}
        self.slot_micros: Dict[int, List[int]] = {}

    @property
    def num_micros(self) -> int:
        return len(self.micro_owner_slot)

    def clear(self) -> None:
        self.micro_owner_slot.clear()
        self.micro_bin.clear()
        self.slot_bin_to_micro.clear()
        self.slot_micros.clear()

    def register_slot(
        self,
        slot: int,
        valid_mask: Sequence[bool],
    ) -> List[Tuple[int, int, int, int]]:
        s = int(slot)
        existing = self.slot_micros.get(s)
        if existing is not None:
            out_prev: List[Tuple[int, int, int, int]] = []
            for mu in existing:
                b = self.micro_bin[mu]
                out_prev.append((mu, b, b * self.micro_tokens, (b + 1) * self.micro_tokens))
            return out_prev

        n_tok = len(valid_mask)
        created: List[Tuple[int, int, int, int]] = []
        mu_ids: List[int] = []
        for b in range(self.bins_per_slot):
            t0 = b * self.micro_tokens
            t1 = min(n_tok, (b + 1) * self.micro_tokens)
            if t0 >= n_tok:
                break
            if any(bool(valid_mask[p]) for p in range(t0, t1)):
                mu = len(self.micro_owner_slot)
                self.micro_owner_slot.append(s)
                self.micro_bin.append(b)
                self.slot_bin_to_micro[(s, b)] = mu
                mu_ids.append(mu)
                created.append((mu, b, t0, t1))
        self.slot_micros[s] = mu_ids
        return created

    def load_arrays(self, owner_slots: Sequence[int], bins: Sequence[int]) -> None:
        if len(owner_slots) != len(bins):
            raise ValueError("owner_slots and bins length mismatch")
        self.clear()
        for mu, (s_raw, b_raw) in enumerate(zip(owner_slots, bins)):
            s = int(s_raw)
            b = int(b_raw)
            self.micro_owner_slot.append(s)
            self.micro_bin.append(b)
            self.slot_bin_to_micro[(s, b)] = mu
            self.slot_micros.setdefault(s, []).append(mu)

    def ram_bytes(self) -> int:
        n = len(self.micro_owner_slot)
        return n * 48 + len(self.slot_micros) * 64


@dataclass
class SpikeTrace:
    fired_micros: List[int]
    recalled_slots: List[int]
    slot_edges: List[Tuple[int, int, float]]
    slot_drives: List[float]


class ConductanceSNN:
    def __init__(self, cfg: SNNConfig) -> None:
        self.cfg = cfg

    def solve(
        self,
        b: Tensor,
        adj: Dict[int, Dict[int, float]],
        *,
        owner_slots: Optional[Sequence[int]] = None,
        allowed_mask: Optional[np.ndarray] = None,
    ) -> List[int]:
        fired_order, _, _ = self._integrate(
            b, adj, owner_slots=owner_slots, allowed_mask=allowed_mask
        )
        return fired_order

    def solve_trace(
        self,
        b: Tensor,
        adj: Dict[int, Dict[int, float]],
        owner_slots: Sequence[int],
        *,
        allowed_mask: Optional[np.ndarray] = None,
    ) -> SpikeTrace:
        fired_micros, best_pre, fired_drives = self._integrate(
            b, adj, owner_slots=owner_slots, allowed_mask=allowed_mask
        )
        recalled_slots: List[int] = []
        slot_drives: List[float] = []
        seen_slots: set[int] = set()
        slot_edges: List[Tuple[int, int, float]] = []
        best_slot_parent: Dict[int, Tuple[int, float]] = {}

        for idx, mu in enumerate(fired_micros):
            sl = int(owner_slots[mu])
            drv = fired_drives[idx]
            pre_mu = best_pre[mu]
            if pre_mu >= 0:
                pre_sl = int(owner_slots[pre_mu])
                if pre_sl != sl:
                    g_w = float(adj.get(pre_mu, {}).get(mu, 0.0))
                    prev = best_slot_parent.get(sl)
                    if g_w > 0.0 and (prev is None or g_w > prev[1]):
                        best_slot_parent[sl] = (pre_sl, g_w)
            if sl not in seen_slots:
                seen_slots.add(sl)
                recalled_slots.append(sl)
                slot_drives.append(drv)

        for dst_sl, (src_sl, g_w) in best_slot_parent.items():
            if src_sl in seen_slots and dst_sl in seen_slots:
                slot_edges.append((src_sl, dst_sl, g_w))

        return SpikeTrace(
            fired_micros=fired_micros,
            recalled_slots=recalled_slots,
            slot_edges=slot_edges,
            slot_drives=slot_drives,
        )

    def _integrate(
        self,
        b: Tensor,
        adj: Dict[int, Dict[int, float]],
        *,
        owner_slots: Optional[Sequence[int]] = None,
        allowed_mask: Optional[np.ndarray] = None,
    ) -> Tuple[List[int], np.ndarray, List[float]]:
        n_m = int(b.numel())
        if n_m <= 0:
            return [], np.empty(0, dtype=np.int64), []

        b_arr = b.detach().cpu().numpy().astype(np.float64)
        if allowed_mask is not None:
            b_arr = np.where(allowed_mask, b_arr, 0.0)

        g_den = np.zeros(n_m, dtype=np.float64)
        fired = np.zeros(n_m, dtype=np.bool_)
        v_mem = np.zeros(n_m, dtype=np.float64)
        in_act = np.zeros(n_m, dtype=np.bool_)
        best_pre = np.full(n_m, -1, dtype=np.int64)
        best_pre_g = np.zeros(n_m, dtype=np.float64)

        act_list: List[int] = []
        fired_order: List[int] = []
        fired_drives: List[float] = []
        fired_slots: set[int] = set()

        cfg = self.cfg
        th0 = float(cfg.theta_0)
        kap = float(cfg.kappa)
        leak = float(cfg.leak)
        e_exc = float(cfg.e_exc)
        e_soma = float(cfg.e_soma)
        k_soma = e_soma - th0

        b_soma = np.where(b_arr > 0.0, (e_soma * b_arr) / (k_soma + b_arr), 0.0)

        for i in range(n_m):
            if (allowed_mask is None or bool(allowed_mask[i])) and b_soma[i] > 0.0:
                in_act[i] = True
                act_list.append(i)

        def drive(i: int) -> float:
            gd = g_den[i]
            return b_soma[i] + ((e_exc * gd) / (leak + gd) if gd > 0.0 else 0.0)

        while True:
            th_eff = th0 + kap * float(len(fired_slots))
            best_dt = float("inf")
            best_i = -1
            best_drv = -1.0

            for i in act_list:
                if fired[i]:
                    continue
                drv = drive(i)
                if drv <= th_eff + 1e-9:
                    continue
                vi = v_mem[i]
                dt = 0.0 if vi >= th_eff else math.log((drv - vi) / (drv - th_eff))
                if dt < best_dt - 1e-12 or (abs(dt - best_dt) <= 1e-12 and drv > best_drv):
                    best_dt = dt
                    best_i = i
                    best_drv = drv

            if best_i < 0 or not math.isfinite(best_dt):
                break

            if best_dt > 0.0:
                decay = math.exp(-best_dt)
                for i in act_list:
                    if not fired[i]:
                        drv = drive(i)
                        v_mem[i] = drv - (drv - v_mem[i]) * decay

            cand = best_i
            fired[cand] = True
            if b_soma[cand] > th_eff:
                best_pre[cand] = -1
            fired_order.append(cand)
            gd_cand = g_den[cand]
            v_den_cand = (e_exc * gd_cand) / (leak + gd_cand) if gd_cand > 0.0 else 0.0
            fired_drives.append(float(b_arr[cand] + v_den_cand))
            fired_slots.add(int(owner_slots[cand]) if owner_slots is not None else cand)

            for nb, g_syn in adj.get(cand, {}).items():
                if fired[nb] or (allowed_mask is not None and not bool(allowed_mask[nb])):
                    continue
                if not in_act[nb]:
                    in_act[nb] = True
                    act_list.append(nb)
                g_den[nb] += g_syn
                if g_syn > best_pre_g[nb]:
                    best_pre_g[nb] = g_syn
                    best_pre[nb] = cand

        return fired_order, best_pre, fired_drives
