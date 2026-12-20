
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import math
import os
from array import array
from collections import OrderedDict
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import torch
from torch import Tensor

from ..ann.kv_index import KVPrototypeConfig, KVPrototypeIndex
from ..ann.seq_match import (
    SeqMatcher,
    dedup_anchors,
    kadane_diagonals,
    len_gate,
    merge_topk_newest_ties,
    topk_newest_ties,
)
from ..ann.vocab_index import LexiconPostingIndex, VocabIndex
from ..segmenter import partition_slot_subspans, span_overlap_submask
from .memfile import pack_edge_slots_and_masks, unpack_edge_slots_and_masks
from .node import LateralConfig, LateralState, SynapticaNode
from .store import SegmentStore, as_token_ids

__all__ = ["RecallResult", "WriteStats", "PatternPrep", "SynapticaMemory"]

_POOL_CHUNK = 8192


def _sparse_add(ai: Tensor, av: Tensor, bi: Tensor,
                bv: Tensor) -> Tuple[Tensor, Tensor]:
    if int(ai.numel()) == 0:
        return bi, bv
    if int(bi.numel()) == 0:
        return ai, av
    k = torch.cat([ai, bi])
    v = torch.cat([av, bv])
    order = torch.argsort(k, stable=True)
    k, v = k[order], v[order]
    uniq, inv = torch.unique_consecutive(k, return_inverse=True)
    acc = torch.zeros(int(uniq.numel()), dtype=v.dtype, device=v.device)
    acc.index_add_(0, inv, v)
    keep = acc != 0
    return uniq[keep], acc[keep]

class PatternPrep:

    def __call__(self, pattern: Tensor) -> Tensor:
        p = torch.as_tensor(pattern).float().reshape(-1)
        return p / p.sum().clamp_min(1.0)

@dataclass
class RecallResult:

    order: List[int] = field(default_factory=list)
    scores: List[float] = field(default_factory=list)
    spikes: Optional[Tensor] = None
    membrane: Optional[Tensor] = None

@dataclass
class WriteStats:

    index: int
    reward: float
    repeats: int
    eligibility_norm: float
    delta_abs_mean: float
    skipped: bool = False

    def as_dict(self) -> dict:
        return asdict(self)

class SynapticaMemory:

    def __init__(
        self,
        input_size: int,
        num_slots: int,
        *,
        device: Optional[Union[str, torch.device]] = None,
        lateral_cfg: Optional[LateralConfig] = None,
        store: Optional[SegmentStore] = None,
        max_cached_segments: int = 0,
        path: Optional[str] = None,
    ) -> None:
        if int(input_size) <= 0:
            raise ValueError(f"input_size 必须是正整数，收到 {input_size}")
        if int(num_slots) <= 0:
            raise ValueError(f"num_slots 必须是正整数，收到 {num_slots}")
        self.input_size = int(input_size)
        self.num_slots = int(num_slots)
        self.prepare = PatternPrep()

        self.lateral_cfg = lateral_cfg or LateralConfig()

        self.segment_store = store
        self.file: Optional[Any] = None
        self._file_ids: Dict[int, List[int]] = {}
        self._file_dirty: Set[int] = set()

        self.max_cached_segments = int(max_cached_segments)
        self._cache_order: OrderedDict[int, None] = OrderedDict()

        self.node = SynapticaNode(
            input_size=self.input_size,
            output_size=self.num_slots,
            device=device,
        )

        self.node.attach_lateral(cfg=self.lateral_cfg)

        self._pattern_index: Dict[int, int] = {}

        self.n_pattern_hits: int = 0

        self.n_pattern_encode_errors: int = 0
        self._pattern_encode_error_note: Optional[str] = None
        self.payloads: Dict[int, Any] = {}

        self.embedding_dim: int = 0
        self.token_dim: int = 0

        self.pattern_len: int = 0

        self._token_dims: int = 0
        self._slot_ver: Dict[int, int] = {}

        self.segment_encoder: Optional[Any] = None
        self.encoder_fp: str = ""
        self.vocab_index: Optional[VocabIndex] = None
        self._lex_index: Optional[LexiconPostingIndex] = None

        self.pad_token_id: Optional[int] = None

        self.special_token_ids: set = set()
        self.token_mask_fn: Optional[Callable[..., Sequence[bool]]] = None
        self.decode_piece_fn: Optional[Callable[[int], str]] = None

        self.kv_index: Optional[KVPrototypeIndex] = None
        self._kv_blob_span: Optional[Tuple[int, int, int]] = None
        self._kv_blob_saved_ver: Tuple[int, int] = (-1, -1)
        self._slot_subspans: Dict[int, Tuple[int, List[Tuple[int, int]]]] = {}

        self.token_counts: Dict[int, int] = {}
        self.token_total: int = 0

        self._state_version: int = 0

        self._c_slots: Tuple[int, List[int]] = (-1, [])

        self._c_segments: Tuple[int, List[int]] = (-1, [])

        self._c_written: Tuple[int, Optional[Tensor]] = (-1, None)

        self._c_pool_item: Dict[int, Tuple[int, Tuple[int, Tensor, Tensor]]] = {}

        self._c_pool_aux: Dict[Any, Tuple[List[Any], List[Any], set]] = {}

        self._slot_cursor: int = 0
        self._meta_cap: int = 0
        self._meta_seg_tokens: int = 64
        self._meta_ids: np.ndarray = np.empty((0, 0), dtype=np.int32)
        self._meta_valid: np.ndarray = np.empty((0, 0), dtype=np.bool_)
        self._meta_ready: np.ndarray = np.empty((0,), dtype=np.bool_)
        self._last_query_spans: Dict[int, Tuple[int, int]] = {}
        self._last_cand_spans: Dict[int, Tuple[int, int]] = {}
        self._last_query_weights: Optional[List[float]] = None

        if path is not None:
            self._open_file(str(path))

    def _open_file(self, path: str) -> None:
        from .memfile import MemoryFile

        mf = MemoryFile.open(path) if os.path.exists(path) else MemoryFile.create(path)
        self.file = mf
        meta = dict(mf.meta or {})
        self.encoder_fp = str(meta.get("encoder", "") or "")
        if meta:
            self.embedding_dim = int(meta.get("embedding_dim", 0))
            self.token_dim = int(meta.get("token_dim", 0))
            self.pattern_len = int(meta.get("pattern_len", 0))
            self._token_dims = int(meta.get("token_dims", 0))
            if meta.get("attn_u_b64"):
                import base64
                import zlib

                raw_au = zlib.decompress(base64.b64decode(meta["attn_u_b64"]))
                self.attn_u = torch.from_numpy(
                    np.frombuffer(raw_au, dtype=np.float32).copy()
                ).to(self.node.mem.device)
            kv_meta = meta.get("kv_blob")
            if isinstance(kv_meta, (list, tuple)) and len(kv_meta) == 3 and int(kv_meta[1]) > 0:
                kv_off, kv_n, kv_crc = int(kv_meta[0]), int(kv_meta[1]), int(kv_meta[2])
                kv_raw = mf.read_blob(kv_off, kv_n, kv_crc)
                self.kv_index = KVPrototypeIndex.from_bytes(kv_raw)
                self._kv_blob_span = (kv_off, kv_n, kv_crc)
                self._kv_blob_saved_ver = (
                    self.kv_index.num_subspans,
                    self.kv_index.num_prototypes,
                )
        self._slot_cursor = 0
        self._meta_cap = 0
        self._slot_subspans.clear()
        if self._lex_index is not None:
            self._lex_index.clear()
        n = int(mf.num_slots)
        if n > 0:
            self.ensure_slots(n)
            mem = mf.mem()
            if mem is not None and int(mem.size) >= int(self.num_slots):
                self.node.mem = torch.from_numpy(
                    np.asarray(mem[: int(self.num_slots)], dtype=np.float32).copy()
                ).to(self.node.mem.device)
            (pos_s, pos_d, pos_v), (neg_s, neg_d, neg_v) = mf.edges()
            pos_src, pos_sm = unpack_edge_slots_and_masks(pos_s)
            pos_dst, pos_dm = unpack_edge_slots_and_masks(pos_d)
            neg_src, _ = unpack_edge_slots_and_masks(neg_s)
            neg_dst, _ = unpack_edge_slots_and_masks(neg_d)
            pos_i = torch.stack([
                torch.from_numpy(pos_src).long(),
                torch.from_numpy(pos_dst).long(),
            ])
            neg_i = torch.stack([
                torch.from_numpy(neg_src).long(),
                torch.from_numpy(neg_dst).long(),
            ])
            if int(pos_i.shape[1]) > 0 or int(neg_i.shape[1]) > 0:
                self.node.attach_lateral(cfg=self.lateral_cfg)
                state: Dict[str, Any] = {
                    "index": pos_i,
                    "values": torch.from_numpy(np.asarray(pos_v).copy().astype("float32")),
                    "src_masks": torch.from_numpy(pos_sm.copy()),
                    "dst_masks": torch.from_numpy(pos_dm.copy()),
                    "edge_order": "src_dest",
                    "config": self.lateral_cfg.to_json(),
                }
                if int(neg_i.shape[1]) > 0:
                    state["neg_index"] = neg_i
                    state["neg_values"] = torch.from_numpy(np.asarray(neg_v).copy().astype("float32"))
                self.node.lateral = LateralState.load_state_dict(
                    state, node=self.node
                )
        self._bump()

    def check_encoder(self, fingerprint: str) -> None:
        if fingerprint:
            self.encoder_fp = str(fingerprint)

    def bind_vocab_index(self, vocab_index: VocabIndex, *, segment_tokens: int = 64) -> None:
        self.vocab_index = vocab_index
        self._meta_seg_tokens = max(1, int(segment_tokens))
        self._lex_index = LexiconPostingIndex(vocab_index)
        self._meta_cap = 0

    def save(self, path: Optional[str] = None, **meta: Any) -> int:
        if self.file is None:
            if path is None:
                raise RuntimeError("未配置文件：构造时传 path，或调用 save(path=...)")
            self._open_file(str(path))
        for sid in sorted(self._file_dirty):
            ids = self._file_ids.get(int(sid), [])
            if ids:
                self.file.append_segment(int(sid), ids, None)
        self._file_dirty.clear()
        self._file_ids.clear()

        lat = self.node.lateral
        if lat is None:
            pos_s_u64 = np.empty(0, dtype=np.uint64)
            pos_d_u64 = np.empty(0, dtype=np.uint64)
            pos_v = torch.zeros(0)
            neg_i = torch.zeros(2, 0, dtype=torch.long)
            neg_v = torch.zeros(0)
        else:
            pos_i = lat.index.detach().cpu().long()
            pos_s_u64 = pack_edge_slots_and_masks(pos_i[0], lat.src_masks)
            pos_d_u64 = pack_edge_slots_and_masks(pos_i[1], lat.dst_masks)
            pos_v = lat.values.detach().cpu().float()
            neg_i = lat.neg_index.detach().cpu().long()
            neg_v = lat.neg_values.detach().cpu().float()
        epos = (pos_s_u64, pos_d_u64, pos_v)
        eneg = (neg_i[0], neg_i[1], neg_v)
        mem = self.node.mem.detach().cpu().float().numpy()
        out_meta: Dict[str, Any] = {
            "input_size": int(self.input_size),
            "embedding_dim": int(self.embedding_dim),
            "token_dim": int(self.token_dim),
            "pattern_len": int(self.pattern_len),
            "token_dims": int(self._token_dims),
            "encoder": str(meta.get("encoder", "")),
        }
        au = getattr(self, "attn_u", None)
        if au is not None and int(au.numel()) > 0:
            import base64
            import zlib

            au_np = au.detach().to("cpu", torch.float32).numpy().astype(np.float32, copy=False)
            out_meta["attn_u_b64"] = base64.b64encode(
                zlib.compress(au_np.tobytes(), level=1)
            ).decode("ascii")
        if self.kv_index is not None and self.kv_index.num_prototypes > 0:
            cur_ver = (self.kv_index.num_subspans, self.kv_index.num_prototypes)
            if self._kv_blob_span is not None and self._kv_blob_saved_ver == cur_ver:
                kv_span = self._kv_blob_span
            else:
                kv_span = self.file.append_blob(self.kv_index.to_bytes())
                self._kv_blob_span = kv_span
                self._kv_blob_saved_ver = cur_ver
            out_meta["kv_blob"] = [int(kv_span[0]), int(kv_span[1]), int(kv_span[2])]
        self.file.save(out_meta, epos, eneg, mem)
        self._bump()
        return int(self.file.seq)

    def close(self) -> None:
        if self.file is not None:
            try:
                self.file.close()
            finally:
                self.file = None

    def ram_bytes(self) -> int:
        total = 0
        if int(getattr(self, "_meta_cap", 0)) > 0:
            cap = int(self._meta_cap)
            st = int(getattr(self, "_meta_seg_tokens", 64))
            total += cap * (st * 5 + 1)
        if self._lex_index is not None:
            for arr in self._lex_index.postings.values():
                total += len(arr) * 4 + 64
        for arr in self.payloads.values():
            total += len(arr) * 4
        for lst in self._file_ids.values():
            total += len(lst) * 8
        lat = self.node.lateral
        if lat is not None:
            total += int(lat.index.numel()) * 8 + int(lat.values.numel()) * 4
            total += int(lat.src_masks.numel()) + int(lat.dst_masks.numel())
            total += int(lat.neg_index.numel()) * 8 + int(lat.neg_values.numel()) * 4
            if getattr(lat, "_csr_cache", None) is not None:
                indptr, dest, vals = lat._csr_cache
                total += int(indptr.numel() + dest.numel()) * 8 + int(vals.numel()) * 4
        if self.kv_index is not None:
            total += int(self.kv_index.ram_bytes())
        return int(total)

    def compact(self, path: Optional[str] = None, **meta: Any) -> Dict[str, int]:
        from .memfile import MemoryFile

        target = str(path) if path is not None else (
            str(self.file.path) if self.file is not None else str(getattr(self, "_file_path", "") or "")
        )
        if not target:
            raise RuntimeError("未配置文件：构造时传 path，或调用 compact(path=...)")
        enc_fp = str(meta.get("encoder", "") or self.encoder_fp or "")
        before_bytes = os.path.getsize(target) if os.path.isfile(target) else 0

        if self._file_dirty or self.file is None:
            self.save(target, encoder=enc_fp)

        slots = sorted(int(s) for s in self.stored_slots())
        tmp_path = target + ".compact.tmp"
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

        new_kv_span: Optional[Tuple[int, int, int]] = None
        fresh = MemoryFile.create(tmp_path)
        try:
            for sid in slots:
                ids = self.segment_token_ids(sid) or []
                if not ids:
                    continue
                fresh.append_segment(sid, [int(x) for x in ids], None)

            lat = self.node.lateral
            if lat is None:
                pos_s_u64 = np.empty(0, dtype=np.uint64)
                pos_d_u64 = np.empty(0, dtype=np.uint64)
                pos_v = torch.zeros(0)
                neg_i = torch.zeros(2, 0, dtype=torch.long)
                neg_v = torch.zeros(0)
            else:
                pos_i = lat.index.detach().cpu().long()
                pos_s_u64 = pack_edge_slots_and_masks(pos_i[0], lat.src_masks)
                pos_d_u64 = pack_edge_slots_and_masks(pos_i[1], lat.dst_masks)
                pos_v = lat.values.detach().cpu().float()
                neg_i = lat.neg_index.detach().cpu().long()
                neg_v = lat.neg_values.detach().cpu().float()
            epos = (pos_s_u64, pos_d_u64, pos_v)
            eneg = (neg_i[0], neg_i[1], neg_v)
            mem = self.node.mem.detach().cpu().float().numpy()
            out_meta: Dict[str, Any] = {
                "input_size": int(self.input_size),
                "embedding_dim": int(self.embedding_dim),
                "token_dim": int(self.token_dim),
                "pattern_len": int(self.pattern_len),
                "token_dims": int(self._token_dims),
                "encoder": enc_fp,
            }
            au = getattr(self, "attn_u", None)
            if au is not None and int(au.numel()) > 0:
                import base64
                import zlib

                au_np = au.detach().to("cpu", torch.float32).numpy().astype(np.float32, copy=False)
                out_meta["attn_u_b64"] = base64.b64encode(
                    zlib.compress(au_np.tobytes(), level=1)
                ).decode("ascii")
            if self.kv_index is not None and self.kv_index.num_prototypes > 0:
                new_kv_span = fresh.append_blob(self.kv_index.to_bytes())
                out_meta["kv_blob"] = [int(new_kv_span[0]), int(new_kv_span[1]), int(new_kv_span[2])]
            fresh.save(out_meta, epos, eneg, mem)
        finally:
            fresh.close()

        if self.file is not None:
            self.file.close()
            self.file = None
        os.replace(tmp_path, target)
        self._file_path = target
        self.file = MemoryFile.open(target)
        self._kv_blob_span = new_kv_span
        if new_kv_span is not None and self.kv_index is not None:
            self._kv_blob_saved_ver = (self.kv_index.num_subspans, self.kv_index.num_prototypes)
        else:
            self._kv_blob_saved_ver = (-1, -1)
        self._file_dirty.clear()
        self._file_ids.clear()
        self._bump()
        after_bytes = os.path.getsize(target) if os.path.isfile(target) else 0
        return {
            "before_bytes": int(before_bytes),
            "after_bytes": int(after_bytes),
            "saved_bytes": max(0, int(before_bytes) - int(after_bytes)),
        }

    def _bump(self) -> int:
        self._state_version = int(self._state_version) + 1
        self._c_slots = (-1, [])
        self._c_segments = (-1, [])
        self._c_written = (-1, None)
        self._c_pool_item.clear()
        self._c_pool_aux.clear()
        return self._state_version

    def payload(self, index: int) -> Any:
        return self.segment_token_ids(index) or []

    def written_mask(self) -> Tensor:
        _ver, _cached = self._c_written
        if _cached is not None and int(_ver) == int(self._state_version):
            return _cached.clone()
        m = torch.zeros(
            self.num_slots, dtype=torch.bool, device=self.node.mem.device
        )
        keys = self.stored_slots()
        if keys:
            m[torch.tensor(sorted(set(keys)), device=m.device)] = True
        self._c_written = (int(self._state_version), m)
        return m.clone()

    def ensure_slots(self, n: int) -> int:
        n = int(n)
        if n > self.num_slots:
            self.node.grow(n)
            self.num_slots = int(self.node.output_size)
            if self.node.lateral is not None:
                self.node.lateral.ensure_slots(self.num_slots)

            self._bump()
        return self.num_slots

    def ensure_laterals_slots(self) -> int:
        lat = self.node.lateral
        if lat is None:
            raise RuntimeError("侧向突触未初始化")
        return int(lat.num_slots)

    @property
    def num_laterals_edges(self) -> int:
        lat = self.node.lateral
        if self.node.lateral is not None and self.node.lateral.neg_index.shape[1]:
            return int(self.node.lateral.num_edges + self.node.lateral.neg_index.shape[1])
        return 0 if lat is None else int(lat.num_edges)

    @property
    def mean_laterals_slots(self) -> float:
        lat = self.node.lateral
        return 0.0 if lat is None else float(lat.mean_degree)

    @property
    def laterals_index(self) -> Tensor:
        lat = self.node.lateral
        if lat is None:
            return torch.zeros(2, 0, dtype=torch.long)
        if lat.neg_index.shape[1]:
            return torch.cat([lat.index, lat.neg_index], dim=1)
        return lat.index

    @property
    def laterals_values(self) -> Tensor:
        lat = self.node.lateral
        if lat is None:
            return torch.zeros(0)
        if lat.neg_values.numel():
            return torch.cat([lat.values, lat.neg_values])
        return lat.values

    def note_attention_u(self, u_by_slot: Dict[int, float]) -> None:
        if not u_by_slot:
            return
        _n = max(int(k) for k in u_by_slot) + 1
        _cur = getattr(self, "attn_u", None)
        if _cur is None or int(_cur.numel()) < _n:
            _new = torch.zeros(max(_n, int(_cur.numel()) if _cur is not None else 0),
                               dtype=torch.float32)
            if _cur is not None:
                _new[:int(_cur.numel())] = _cur
            self.attn_u = _new
            _cur = _new
        for _k, _v in u_by_slot.items():
            _i = int(_k)
            if _i < int(_cur.numel()) and float(_v) > float(_cur[_i]):
                _cur[_i] = float(_v)

    def attention_marge_laterals(
        self, graph: Any, *, slot_index: Sequence[int], prefix_len: int
    ) -> Tuple[int, int]:
        lat = self.node.lateral
        if lat is None:
            raise RuntimeError("侧向突触未初始化")
        self.ensure_laterals_slots()
        before = int(lat.num_edges)
        lat.merge_edges(
            graph,
            slot_index=list(slot_index),
            prefix_len=int(prefix_len),
            alpha=float(self.lateral_cfg.alpha),
            max_new_per_segment=int(self.lateral_cfg.max_new_edges_per_segment),
        )
        after = int(lat.num_edges)
        n_cross = int(
            lat.count_edges(
                dest=list(slot_index[: int(prefix_len)]),
                src=list(slot_index[int(prefix_len) :]),
            )
        )
        return after - before, n_cross

    def add_laterals(
        self,
        dest: Sequence[int],
        src: Sequence[int],
        values: Sequence[float],
        *,
        weak: bool = False,
        src_masks: Optional[Sequence[int]] = None,
        dst_masks: Optional[Sequence[int]] = None,
    ) -> int:
        lat = self.node.lateral
        if lat is None:
            raise RuntimeError("侧向突触未初始化")
        st = lat.add_laterals(
            list(dest),
            list(src),
            list(values),
            mode="create_only",
            weak=bool(weak),
            src_masks=src_masks,
            dst_masks=dst_masks,
        )
        return int(st.get("created", 0))

    def has_lateral(self, dest: int, src: int) -> bool:
        lat = self.node.lateral
        if lat is None or lat.num_edges == 0:
            return False
        m = (lat.index[1] == int(dest)) & (lat.index[0] == int(src))
        return bool(m.any())

    def add_negative_laterals(
        self,
        u: Dict[int, float],
        *,
        attended: Optional[Sequence[int]] = None,
        exclude: Sequence[int] = (),
        max_per_dest: Optional[int] = None,
    ) -> int:
        lat = self.node.lateral
        if lat is None:
            raise RuntimeError("侧向突触未初始化")
        cfg = self.lateral_cfg
        return int(
            lat.add_negative_edges(
                u,
                attended=attended,
                gain=float(cfg.neg_gain),
                exclude=exclude,
                q=float(cfg.attn_q),

                max_per_dest=int(max_per_dest or 0),
            )
        )

    def walked_laterals(self) -> List[Tuple[int, int, float]]:
        lat = self.node.lateral
        return [] if lat is None else list(lat.edges())

    def modulate_laterals(
        self, edges: Sequence[Tuple[int, int, float]], mod: Dict[int, float]
    ) -> Dict[str, Any]:
        lat = self.node.lateral
        if lat is None:
            raise RuntimeError("侧向突触未初始化")
        cfg = self.lateral_cfg
        return dict(
            lat.modulate(
                list(edges),
                mod,
                lr=float(cfg.lr),
                decay=float(cfg.decay),
            )
        )

    def state_dict(self) -> Dict[str, Any]:
        st: Dict[str, Any] = {
            "input_size": int(self.input_size),
            "num_slots": int(self.num_slots),

            "payloads": {
                int(s): tuple(self.segment_token_ids(s) or [])
                for s in self.stored_slots()
            },

            "embedding_dim": int(self.embedding_dim),
            "token_dim": int(self.token_dim),

            "pattern_len": int(self.pattern_len),
            "token_dims": int(self._token_dims),
            "token_counts": {int(k): int(v) for k, v in self.token_counts.items()},
            "token_total": int(self.token_total),
            "node": self.node.state_dict(),
        }
        au = getattr(self, "attn_u", None)
        if au is not None:
            st["attn_u"] = au.detach().cpu().clone()
        if self.kv_index is not None and self.kv_index.num_prototypes > 0:
            st["kv_index_bytes"] = self.kv_index.to_bytes()
        return st

    @staticmethod
    def _as_token_ids(p: Any) -> List[int]:
        return as_token_ids(p)

    def load_state_dict(
        self,
        state: Dict[str, Any],
        *,
        device: Optional[Union[str, torch.device]] = None,
    ) -> "SynapticaMemory":
        if int(state["input_size"]) != int(self.input_size):
            raise ValueError(f"input_size 不一致：存档 {state['input_size']} vs 当前 {self.input_size}")
        dev = torch.device(device) if device is not None else self.node.mem.device
        self.payloads = {
            int(k): array("i", (int(x) for x in v))
            for k, v in state["payloads"].items()
        }

        self._cache_order = OrderedDict.fromkeys(sorted(self.payloads))
        self._pattern_index.clear()
        self._slot_ver.clear()
        self._slot_cursor = 0
        self._meta_cap = 0
        if self._lex_index is not None:
            self._lex_index.clear()
        for sl, arr in self.payloads.items():
            self.index_ids(arr, int(sl))
        self.embedding_dim = int(state["embedding_dim"])
        self.token_dim = int(state["token_dim"])
        self.pattern_len = int(state.get("pattern_len", 0))
        self._token_dims = int(state.get("token_dims", 0))
        self.token_counts = {int(k): int(v) for k, v in state["token_counts"].items()}
        self.token_total = int(state["token_total"])
        self.num_slots = int(state["num_slots"])

        self.node = SynapticaNode(
            input_size=self.input_size, output_size=max(1, self.num_slots), device=dev
        )
        self.node.load_state_dict(state["node"], device=dev)
        self.num_slots = int(self.node.output_size)

        if self.node.lateral is not None:
            self.lateral_cfg = self.node.lateral.cfg
        if "attn_u" in state and state["attn_u"] is not None:
            self.attn_u = state["attn_u"].clone().to(dev)
        self._slot_subspans.clear()
        kv_raw = state.get("kv_index_bytes")
        if kv_raw:
            self.kv_index = KVPrototypeIndex.from_bytes(kv_raw)
        else:
            self.kv_index = None

        self._bump()
        return self

    def store(self, payload: Any, index: Optional[int] = None, *,
              pattern: Optional[Tensor] = None) -> int:
        if index is not None and 0 <= int(index) < int(self._meta_cap):
            self._meta_ready[int(index)] = False
        idx = self.store_payload_only(payload, index, pattern=pattern)
        ids = self.segment_token_ids(idx) or []
        if ids:
            self.observe_tokens(ids)
        return idx

    def store_payload_only(self, payload: Any, index: Optional[int] = None, *,
                           pattern: Optional[Tensor] = None) -> int:
        _ = pattern
        _auto_slot = index is None
        ids = self._as_token_ids(payload)
        if _auto_slot and ids:
            _hit = self.find_by_ids(ids)
            if _hit is not None:
                self.n_pattern_hits = int(getattr(self, "n_pattern_hits", 0)) + 1
                return int(_hit)
        if index is None:
            index = self._next_free_slot()
        index = int(index)
        if index < 0:
            raise ValueError(f"槽号不能为负：{index}")
        if index >= self.num_slots:
            self.ensure_slots(index + 1)

        if self.file is not None:
            self._file_ids[index] = [int(x) for x in ids]
            self._file_dirty.add(index)
        else:
            self.payloads[index] = array("i", (int(x) for x in ids))
        self._slot_ver[index] = int(self._slot_ver.get(index, 0)) + 1
        self._slot_subspans.pop(index, None)
        if 0 <= index < int(self._meta_cap):
            self._meta_ready[index] = False
        if self._lex_index is not None and index in self._lex_index.slot_tokens:
            self._lex_index.remove_slot(index)
        self._touch_cache(index)
        if ids:
            self.index_ids(ids, int(index))
        if self.segment_store is not None:
            self.segment_store.append(index, ids)

        self._bump()
        return index

    def _next_free_slot(self) -> int:
        i = int(self._slot_cursor)
        if self.file is None and self.segment_store is None:
            if i > 0 and (i - 1) not in self.payloads:
                i = 0
            while i in self.payloads:
                i += 1
            self._slot_cursor = i
            return i
        if i > 0 and not self.has_slot(i - 1):
            i = 0
        while self.has_slot(i):
            i += 1
        self._slot_cursor = i
        return i

    def _require_encoder(self) -> Any:
        if self.segment_encoder is None:
            raise RuntimeError("缺少段编码器：需先注入 token_ids -> (base, feat) 的可调用对象")
        return self.segment_encoder

    def _encode(self, token_ids: Sequence[int]) -> Tuple[Tensor, Tensor]:
        enc = self._require_encoder()
        ids = [int(x) for x in token_ids]
        out = enc(ids)
        if not isinstance(out, (tuple, list)) or len(out) != 2:
            raise RuntimeError(f"segment_encoder 应返回 (base, pattern)，收到 {type(out).__name__}")
        base = torch.as_tensor(out[0], dtype=torch.float32).reshape(-1)
        pat = torch.as_tensor(out[1], dtype=torch.float32).reshape(-1)
        n = len(ids)
        if base.numel() == 0:
            raise ValueError(f"encoder 对 {n} 个 token 返回了空的段级表示")
        if pat.numel() == 0:
            raise ValueError(f"encoder 对 {n} 个 token 返回了空模式")
        if self.pattern_len and int(pat.numel()) != int(self.pattern_len):
            raise ValueError(f"模式长度 {int(pat.numel())} 与已记录的 {int(self.pattern_len)} 不一致")
        dev = self.node.mem.device
        if int(self.embedding_dim) and base.numel() != int(self.embedding_dim):
            raise ValueError(f"段级表示维度 {base.numel()} 与已记录的 {int(self.embedding_dim)} 不一致")
        self.pattern_len = int(pat.numel())
        self.embedding_dim = int(base.numel())
        return base.to(dev), pat.to(dev)

    def segment_tokens(self, slot: int) -> Optional[Tensor]:
        ids = self.segment_token_ids(slot)
        if not ids:
            return None
        if self.vocab_index is not None:
            self.vocab_index.ensure_tokens(ids)
            v = self.vocab_index.vocab_size
            idx = torch.as_tensor([int(t) for t in ids], dtype=torch.long).clamp(0, max(0, v - 1))
            return self.vocab_index.e_iso_f16.index_select(0, idx).float()
        if self.segment_encoder is not None:
            k = self.token_dims
            if k <= 0:
                raise RuntimeError("token_dims 未确定")
            pat = self._encode(ids)[1]
            need = len(ids) * int(k)
            return pat[:need].reshape(len(ids), int(k))
        return None

    @property
    def token_dims(self) -> int:
        return int(self._token_dims)

    def set_token_dims(self, k: int) -> None:
        if int(k) <= 0:
            raise ValueError("token_dims 必须是正整数")
        self._token_dims = int(k)

    def bind_encoder(self, encoder_fn: Any, shape: Any) -> None:
        seg, k, n = int(shape[0]), int(shape[1]), int(shape[2])
        if seg <= 0 or k <= 0 or n <= 0:
            raise ValueError(f"编码器报出的分区含非正数：{tuple(shape)}")
        if n != seg * k:
            raise ValueError(
                f"编码器分区不自洽：num_neurons={n} ≠ segment_tokens={seg} × token_dims={k}"
            )
        self.segment_encoder = encoder_fn
        self.pattern_len = int(n)
        self.set_token_dims(k)
        self._meta_seg_tokens = seg

    def token_lens(self, token_ids: Sequence[int]) -> Tensor:
        if self.vocab_index is not None:
            return self.vocab_index.token_gates(token_ids) * 5.0
        _fn = getattr(self, "token_len_fn", None)
        if _fn is None:
            return torch.full((len(token_ids),), 8.0, dtype=torch.float32)
        return torch.tensor([float(x) for x in _fn([int(t) for t in token_ids])],
                            dtype=torch.float32)

    def ensure_kv_index(self, cfg: Optional[KVPrototypeConfig] = None) -> KVPrototypeIndex:
        if self.kv_index is None:
            self.kv_index = KVPrototypeIndex(cfg)
        elif cfg is not None:
            self.kv_index.cfg = cfg
        return self.kv_index

    def token_valid_mask(self, token_ids: Sequence[int]) -> np.ndarray:
        n = len(token_ids)
        vm = np.zeros((n,), dtype=np.bool_)
        if n == 0:
            return vm
        vlen_opt = self.valid_len(token_ids)
        vlen = n if vlen_opt is None else min(n, max(0, int(vlen_opt)))
        if vlen > 0:
            vm[:vlen] = True
        bad_ids = set(int(x) for x in (getattr(self, "special_token_ids", None) or ()))
        if bad_ids:
            for j, tid in enumerate(token_ids[:vlen]):
                if int(tid) in bad_ids:
                    vm[j] = False
        fn = getattr(self, "token_mask_fn", None)
        if callable(fn):
            custom = fn(token_ids)
            if custom is not None:
                vm &= np.asarray(custom, dtype=np.bool_).reshape(n)
        return vm

    def slot_subspans(self, slot: int, *, max_subspans: int = 8) -> List[Tuple[int, int]]:
        sl = int(slot)
        ver = int(self._slot_ver.get(sl, 0))
        cached = self._slot_subspans.get(sl)
        if cached is not None and cached[0] == ver:
            return cached[1]
        ids = self.segment_token_ids(sl) or []
        if not ids:
            return []
        vm = self.token_valid_mask(ids)
        subs = partition_slot_subspans(
            ids,
            valid_mask=vm,
            decode_piece=getattr(self, "decode_piece_fn", None),
            pad_token_id=self.pad_token_id,
            max_subspans=max_subspans,
        )
        self._slot_subspans[sl] = (ver, subs)
        return subs

    def span_submask(self, slot: int, start: int, end: int) -> int:
        subs = self.slot_subspans(int(slot))
        return span_overlap_submask(subs, int(start), int(end))

    def slot_semantic_tokens(self, slot: int) -> set:
        sl = int(slot)
        if self._lex_index is not None:
            if sl >= int(self._meta_cap) or not bool(self._meta_ready[sl]):
                self._populate_meta_slots([sl])
            return set(self._lex_index.slot_tokens.get(sl, ()))
        ids = self.segment_token_ids(sl) or []
        if not ids:
            return set()
        vlen_opt = self.valid_len(ids)
        vlen = len(ids) if vlen_opt is None else min(len(ids), max(0, int(vlen_opt)))
        bad_ids = set(int(x) for x in (getattr(self, "special_token_ids", None) or ()))
        lens = self.token_lens(ids[:vlen]).tolist()
        return {int(ids[j]) for j in range(vlen) if int(ids[j]) not in bad_ids and float(lens[j]) > 0.0}

    def _recall_pool_aux(self, pool: Sequence[int], scope: Optional[Sequence[int]]
                         ) -> Tuple[List[Any], List[Any], set]:
        _key = (int(self._state_version), tuple(int(s) for s in pool))
        _hit = self._c_pool_aux.get(_key)
        if _hit is not None:
            return _hit
        if self.segment_store is None:
            token_ids = [self.segment_token_ids(int(s)) for s in pool]
            _cand_valid = [self.valid_len(ids) for ids in token_ids]
            _cand_ids = [ids or [] for ids in token_ids]
        else:
            _cand_valid = [self.valid_len(self.segment_token_ids(int(s))) for s in pool]
            _cand_ids = [self.segment_token_ids(int(s)) or [] for s in pool]
        _bad_ids = set(int(x) for x in (getattr(self, "special_token_ids", None) or ()))
        out = (_cand_valid, _cand_ids, _bad_ids)
        if len(self._c_pool_aux) >= 8:
            self._c_pool_aux.clear()
        self._c_pool_aux[_key] = out
        return out

    def _ensure_meta_capacity(self, min_cap: int, seg_tokens: int) -> None:
        if self._meta_cap > 0 and self._meta_seg_tokens != seg_tokens:
            self._meta_cap = 0
        if self._meta_cap >= min_cap:
            return
        new_cap = max(256, self._meta_cap * 2 if self._meta_cap > 0 else 256)
        while new_cap < min_cap:
            new_cap *= 2
        new_ids = np.zeros((new_cap, seg_tokens), dtype=np.int32)
        new_valid = np.zeros((new_cap, seg_tokens), dtype=np.bool_)
        new_ready = np.zeros((new_cap,), dtype=np.bool_)
        if self._meta_cap > 0:
            c = self._meta_cap
            new_ids[:c] = self._meta_ids
            new_valid[:c] = self._meta_valid
            new_ready[:c] = self._meta_ready
        self._meta_ids = new_ids
        self._meta_valid = new_valid
        self._meta_ready = new_ready
        self._meta_seg_tokens = seg_tokens
        self._meta_cap = new_cap

    def _populate_meta_slots(self, indices: Sequence[int]) -> None:
        if not indices:
            return
        seg_tokens = max(1, int(self._meta_seg_tokens))
        ordered = sorted({int(s) for s in indices if int(s) >= 0})
        if not ordered:
            return
        self._ensure_meta_capacity(ordered[-1] + 1, seg_tokens)
        bad_ids = set(int(x) for x in (getattr(self, "special_token_ids", None) or ()))
        for sl in ordered:
            ids = self.segment_token_ids(sl) or []
            if not ids:
                self._meta_ready[sl] = False
                if self._lex_index is not None:
                    self._lex_index.remove_slot(sl)
                continue
            vlen_opt = self.valid_len(ids)
            n_ids = len(ids)
            vlen = n_ids if vlen_opt is None else min(n_ids, max(0, int(vlen_opt)))
            vm = np.zeros((n_ids,), dtype=np.bool_)
            if vlen > 0:
                vm[:vlen] = True
            if bad_ids:
                for j, tid in enumerate(ids):
                    if int(tid) in bad_ids:
                        vm[j] = False
            if callable(getattr(self, "token_mask_fn", None)):
                custom = self.token_mask_fn(ids)
                if custom is not None:
                    vm &= np.asarray(custom, dtype=np.bool_).reshape(n_ids)
            if n_ids == seg_tokens:
                self._meta_ids[sl] = np.asarray(ids, dtype=np.int32)
                self._meta_valid[sl] = vm
            else:
                self._meta_ids[sl].fill(0)
                self._meta_valid[sl].fill(False)
                c_n = min(n_ids, seg_tokens)
                self._meta_ids[sl, :c_n] = np.asarray(ids[:c_n], dtype=np.int32)
                self._meta_valid[sl, :c_n] = vm[:c_n]
            if self._lex_index is not None:
                self._lex_index.update_slot(sl, (ids[j] for j in range(n_ids) if vm[j]))
            self._meta_ready[sl] = True

    def _ensure_indexed(self, pool: Sequence[int]) -> None:
        if not pool:
            return
        pool_arr = np.asarray(pool, dtype=np.int64)
        max_p = int(pool_arr.max())
        if max_p >= int(self._meta_cap) or not bool(self._meta_ready[pool_arr].all()):
            missing = [
                int(s) for s in pool_arr.tolist()
                if int(s) >= int(self._meta_cap) or not bool(self._meta_ready[int(s)])
            ]
            self._populate_meta_slots(missing)

    def _recall_by_ids(
        self,
        query_ids: Sequence[int],
        pool: Sequence[int],
        *,
        k: int,
        freq_q: Optional[Tensor] = None,
        query_valid: Optional[int] = None,
        slot_upper_bound: Optional[int] = None,
        min_sim: Optional[float] = None,
    ) -> Optional[Tuple[List[Tuple[int, float, int]], List[int], Tensor, Tensor]]:
        if self.vocab_index is None or self._lex_index is None or not pool or not query_ids:
            return None
        nq_raw = len(query_ids)
        nq_v = nq_raw if query_valid is None else max(0, min(int(query_valid), nq_raw))
        if nq_v <= 0:
            return None
        q_ids = [int(x) for x in query_ids[:nq_v]]
        self._ensure_indexed(pool)

        if freq_q is not None:
            gq_full = len_gate(freq_q)
            if gq_full is None or int(gq_full.numel()) < nq_v:
                raise ValueError(f"freq_q 长度小于有效查询长度 {nq_v}")
            gq = gq_full.reshape(-1)[:nq_v].to(dtype=torch.float32, device="cpu").clone()
        else:
            gq = self.vocab_index.token_gates(q_ids).clone()
        bad_ids = set(int(x) for x in (getattr(self, "special_token_ids", None) or ()))
        if bad_ids:
            for j, tid in enumerate(q_ids):
                if tid in bad_ids:
                    gq[j] = 0.0
        if not bool((gq > 0.0).any()):
            return ([], [], torch.zeros(0, dtype=torch.float32), torch.zeros(0, dtype=torch.long))

        all_segs = self.stored_segments()
        allowed: Optional[Set[int]] = None
        if len(pool) < len(all_segs):
            allowed = {int(s) for s in pool}

        cand_slots, sorted_v_t, m_compact = self._lex_index.query_candidates_and_table(
            q_ids,
            gq,
            allowed_slots=allowed,
            slot_upper_bound=slot_upper_bound,
            fallback_pool=pool,
            min_sim=min_sim,
        )
        if not cand_slots or sorted_v_t is None or m_compact is None:
            return ([], [], torch.zeros(0, dtype=torch.float32), torch.zeros(0, dtype=torch.long))

        u_match = int(sorted_v_t.numel())
        seg_tokens = max(1, int(self._meta_seg_tokens))
        n_cand = len(cand_slots)
        q_ids_t = torch.tensor(q_ids, dtype=torch.long)
        q_conn = self.vocab_index.connector_mask(q_ids).clone()
        if bad_ids:
            for j, tid in enumerate(q_ids):
                if tid in bad_ids:
                    q_conn[j] = False
        has_q_conn = bool(q_conn.any())
        all_sc: List[Tensor] = []
        all_ln: List[Tensor] = []
        all_i0: List[Tensor] = []
        all_j0: List[Tensor] = []
        batch_step = 4096

        for c0 in range(0, n_cand, batch_step):
            sub_slots = cand_slots[c0 : c0 + batch_step]
            sub_arr = np.asarray(sub_slots, dtype=np.int64)
            if int(sub_arr[-1]) < int(self._meta_cap) and bool(self._meta_ready[sub_arr].all()):
                bsz = int(sub_arr.size)
                m_max = seg_tokens
                c_ids = torch.from_numpy(self._meta_ids[sub_arr]).to(torch.long)
                c_valid = torch.from_numpy(self._meta_valid[sub_arr])
            else:
                bsz = len(sub_slots)
                raw_ids_batch = [self.segment_token_ids(s) or [] for s in sub_slots]
                m_max = max(1, max((len(x) for x in raw_ids_batch), default=seg_tokens))
                c_ids = torch.zeros((bsz, m_max), dtype=torch.long)
                c_valid = torch.zeros((bsz, m_max), dtype=torch.bool)
                for b, (sl, r_ids) in enumerate(zip(sub_slots, raw_ids_batch)):
                    ln_r = len(r_ids)
                    if ln_r == 0:
                        continue
                    c_ids[b, :ln_r] = torch.tensor(r_ids, dtype=torch.long)
                    vlen_opt = self.valid_len(r_ids)
                    vl = ln_r if vlen_opt is None else min(ln_r, max(0, int(vlen_opt)))
                    if vl > 0:
                        c_valid[b, :vl] = True
                    if bad_ids:
                        for j, tid in enumerate(r_ids[:vl]):
                            if int(tid) in bad_ids:
                                c_valid[b, j] = False

            pos = torch.searchsorted(sorted_v_t, c_ids).clamp_(max=u_match - 1)
            col = torch.where(
                sorted_v_t[pos] == c_ids,
                pos,
                torch.full_like(pos, u_match),
            )
            sim = m_compact[:, col.reshape(-1)].reshape(nq_v, bsz, m_max).permute(1, 0, 2).contiguous()
            sim.masked_fill_(~c_valid[:, None, :], 0.0)
            b_mask: Optional[Tensor] = None
            if has_q_conn:
                b_mask = (
                    q_conn[None, :, None]
                    & (c_ids[:, None, :] == q_ids_t[None, :, None])
                    & c_valid[:, None, :]
                )
            sc_b, ln_b, i0_b, j0_b = kadane_diagonals(sim, bridge_mask=b_mask, return_index=True)
            all_sc.append(sc_b)
            all_ln.append(ln_b)
            all_i0.append(i0_b)
            all_j0.append(j0_b)

        scores_cat = torch.cat(all_sc, dim=0)
        lens_cat = torch.cat(all_ln, dim=0)
        i0_cat = torch.cat(all_i0, dim=0)
        j0_cat = torch.cat(all_j0, dim=0)
        keep_k = min(max(0, int(k)), int(scores_cat.numel()))
        if keep_k > 0:
            cand_map: Dict[int, Tuple[int, float, int]] = {
                int(t[0]): t for t in topk_newest_ties(scores_cat, cand_slots, lens_cat, keep_k)
            }
            if keep_k >= 16 and nq_v > 1:
                per_pos_k = min(32, keep_k)
                pos_mask_all = scores_cat > 0.0
                for q_pos in range(nq_v):
                    m_p = pos_mask_all & (i0_cat == q_pos)
                    if not bool(m_p.any()):
                        continue
                    p_idx = torch.nonzero(m_p, as_tuple=False).flatten()
                    p_slots = [cand_slots[i] for i in p_idx.tolist()]
                    for t in topk_newest_ties(scores_cat[p_idx], p_slots, lens_cat[p_idx], min(per_pos_k, len(p_slots))):
                        cand_map.setdefault(int(t[0]), t)
            tops = merge_topk_newest_ties(list(cand_map.values()), len(cand_map))
        else:
            tops = []
        top_set = {int(t[0]) for t in tops}
        if top_set:
            i0_list = i0_cat.tolist()
            j0_list = j0_cat.tolist()
            ln_list = lens_cat.tolist()
            self._last_query_spans = {
                int(sl): (int(i0_list[idx]), int(i0_list[idx] + ln_list[idx]))
                for idx, sl in enumerate(cand_slots)
                if int(sl) in top_set and int(ln_list[idx]) > 0 and int(i0_list[idx]) >= 0
            }
            self._last_cand_spans = {
                int(sl): (int(j0_list[idx]), int(j0_list[idx] + ln_list[idx]))
                for idx, sl in enumerate(cand_slots)
                if int(sl) in top_set and int(ln_list[idx]) > 0 and int(j0_list[idx]) >= 0
            }
            self._last_query_weights = gq.tolist()
        else:
            self._last_query_spans = {}
            self._last_cand_spans = {}
            self._last_query_weights = None
        return (tops, cand_slots, scores_cat, lens_cat)

    def _recall_pool_ranked(
        self,
        query_tokens: Tensor,
        pool: Sequence[int],
        *,
        matcher: SeqMatcher,
        k: int,
        freq_q: Optional[Tensor] = None,
        query_valid: Optional[int] = None,
        scope: Optional[Sequence[int]] = None,
        query_ids: Optional[Sequence[int]] = None,
        slot_upper_bound: Optional[int] = None,
    ) -> Optional[Tuple[List[Tuple[int, float, int]], List[int], Tensor, Tensor]]:
        if query_ids is not None and self.vocab_index is not None:
            _msim = float(matcher.theta) if float(matcher.theta) > 0.4001 else None
            return self._recall_by_ids(
                query_ids,
                pool,
                k=k,
                freq_q=freq_q,
                query_valid=query_valid,
                slot_upper_bound=slot_upper_bound,
                min_sim=_msim,
            )

        _cand_valid, _cand_ids, _bad_ids = self._recall_pool_aux(pool, scope)
        _tops: List[Tuple[int, float, int]] = []
        _slots: List[int] = []
        _scores: List[Tensor] = []
        _lens: List[Tensor] = []
        _step = max(1, int(_POOL_CHUNK))
        for _i in range(0, len(pool), _step):
            _chunk = pool[_i:_i + _step]
            _n_chunk = len(_chunk)
            _items = [self._pool_item(int(s)) for s in _chunk]
            _got = matcher._score_pool(
                query_tokens,
                _items,
                freq_q=freq_q,
                query_valid=query_valid,
                cand_valid=_cand_valid[_i:_i + _n_chunk],
                cand_ids=_cand_ids[_i:_i + _n_chunk],
                bad_ids=_bad_ids,
            )
            del _items
            self._c_pool_item.clear()
            matcher._cand_cache.clear()
            matcher._sp_cache.clear()
            if _got is None:
                return None
            _csl, _csc, _cln = _got
            _slots.extend(int(x) for x in _csl)
            _scores.append(_csc)
            _lens.append(_cln)
            _kk = min(max(0, int(k)), int(_csc.numel()))
            if _kk > 0:
                _tops.extend(topk_newest_ties(_csc, _csl, _cln, _kk))
        _keep = min(max(0, int(k)), len(_tops))
        if len(pool) <= _step:
            return (_tops[:_keep], _slots, torch.cat(_scores), torch.cat(_lens))
        return (merge_topk_newest_ties(_tops, _keep), _slots, torch.cat(_scores), torch.cat(_lens))

    @property
    def _segment_token_ids(self) -> Dict[int, List[int]]:
        return {int(s): (self.segment_token_ids(s) or []) for s in self.stored_slots()}

    def segment_token_ids(self, slot: int) -> Optional[List[int]]:
        s = int(slot)
        pend = self._file_ids.get(s)
        if pend is not None:
            return pend.copy()
        if self.file is not None:
            got = self.file.segment_ids(s)
            if got is None:
                return None
            return got.tolist()
        p = self.payloads.get(s)
        if p is None and self.segment_store is not None:
            got = self.segment_store.read(s)
            if got is not None:
                self.payloads[s] = array("i", (int(x) for x in got))
                self._slot_ver[s] = int(self._slot_ver.get(s, 0)) + 1
                self._touch_cache(s)
                p = self.payloads[s]
        if p is None:
            return None
        if isinstance(p, array) and p.typecode == "i":
            return p.tolist()
        if isinstance(p, torch.Tensor):
            return [int(x) for x in p.reshape(-1).tolist()]
        return [int(x) for x in p]

    def segment_pattern(self, slot: int) -> Optional[Tensor]:
        toks = self.segment_tokens(slot)
        return None if toks is None else toks.reshape(-1)

    @staticmethod
    def ids_key(ids: Sequence[int]) -> int:
        raw = array("i", (int(x) for x in ids)).tobytes()
        return int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), "little")

    def find_by_ids(self, ids: Sequence[int]) -> Optional[int]:
        seq = [int(x) for x in ids]
        if not seq:
            return None
        key = self.ids_key(seq)
        slot: Optional[int] = None
        if self.file is not None:
            slot = self.file.lookup(key)
        else:
            slot = self._pattern_index.get(key)
            if slot is not None and slot not in self.payloads:
                del self._pattern_index[key]
                return None
        if slot is None:
            return None
        existing = self.segment_token_ids(int(slot))
        if existing is None or existing != seq:
            return None
        return int(slot)

    def index_ids(self, ids: Sequence[int], slot: int) -> None:
        seq = [int(x) for x in ids]
        if not seq:
            return
        key = self.ids_key(seq)
        if self.file is not None:
            self.file.add_key(key, int(slot))
            return
        self._pattern_index[key] = int(slot)

    @staticmethod
    def pattern_key(pat) -> int:
        t = torch.as_tensor(pat).detach().to("cpu", torch.float32).contiguous()
        return int.from_bytes(hashlib.md5(t.numpy().tobytes()).digest()[:8], "little")

    def find_by_pattern(self, pat) -> Optional[int]:
        if pat is None or int(torch.as_tensor(pat).numel()) == 0:
            return None
        key = self.pattern_key(pat)
        if self.file is not None:
            return self.file.lookup(key)
        slot = self._pattern_index.get(key)
        if slot is None:
            return None
        if slot not in self.payloads:
            del self._pattern_index[key]
            return None
        return int(slot)

    def index_pattern(self, pat, slot: int) -> None:
        if pat is None or int(torch.as_tensor(pat).numel()) == 0:
            return
        if self.file is not None:
            self.file.add_key(self.pattern_key(pat), int(slot))
            return
        self._pattern_index[self.pattern_key(pat)] = int(slot)

    def pattern_index_size(self) -> int:
        return len(self._pattern_index)

    def stored_slots(self) -> List[int]:
        _ver, _cached = self._c_slots
        if int(_ver) == int(self._state_version):
            return _cached
        if self.file is not None:
            out = sorted({int(s) for s in self.file.slots()} | {int(s) for s in self._file_ids})
        elif self.segment_store is not None:
            out = [int(s) for s in self.segment_store.slots]
        else:
            out = sorted(int(s) for s in self.payloads)
        self._c_slots = (int(self._state_version), out)
        return out

    def has_slot(self, slot: int) -> bool:
        s = int(slot)
        if s in self._file_ids:
            return True
        if self.file is not None:
            return bool(self.file.has(s))
        if s in self.payloads:
            return True
        return self.segment_store is not None and bool(self.segment_store.has(s))

    @property
    def num_segments(self) -> int:
        return len(self.stored_slots())

    def _touch_cache(self, slot: int) -> None:
        s = int(slot)
        self._cache_order[s] = None
        self._cache_order.move_to_end(s)
        cap = int(self.max_cached_segments)
        while cap > 0 and len(self._cache_order) > cap:
            old, _ = self._cache_order.popitem(last=False)
            self.payloads.pop(old, None)

    def valid_len(self, token_ids: Optional[Sequence[int]]) -> Optional[int]:
        if token_ids is None or self.pad_token_id is None:
            return None
        ids = [int(x) for x in token_ids]
        pid = int(self.pad_token_id)
        n = len(ids)
        while n > 0 and ids[n - 1] == pid:
            n -= 1
        return int(n)

    def _pool_item(self, slot: int) -> Tuple[int, Tensor, Tensor]:
        _ver, _hit = self._c_pool_item.get(int(slot), (-1, None))[:2]
        if _hit is not None and int(_ver) == int(self._state_version):
            return _hit
        ids = self.segment_token_ids(slot) or []
        item = (int(slot), self.segment_tokens(slot), self.token_lens(ids))
        self._c_pool_item[int(slot)] = (int(self._state_version), item)
        return item

    def observe_tokens(self, token_ids: Sequence[int]) -> None:
        for t in token_ids:
            k = int(t)
            self.token_counts[k] = self.token_counts.get(k, 0) + 1
        self.token_total += len(token_ids)

        self._bump()

    def stored_segments(self) -> List[int]:
        _ver, _cached = self._c_segments
        if int(_ver) == int(self._state_version):
            return _cached
        out = [s for s in self.stored_slots() if self.segment_token_ids(s)]
        self._c_segments = (int(self._state_version), out)
        return out

    @torch.no_grad()
    def recall_subspan_kwta(
        self,
        *,
        seed_slots: Sequence[int],
        seed_masks: Optional[Dict[int, int]] = None,
        seed_scores: Optional[Dict[int, float]] = None,
        hop_caps: Sequence[int] = (6, 4, 2),
        slot_upper_bound: Optional[int] = None,
        allowed_slots: Optional[Set[int]] = None,
        exclude_fired: Optional[Set[int]] = None,
    ) -> Tuple[List[int], Dict[int, float], Dict[int, int], List[List[Any]]]:
        ub = None if slot_upper_bound is None else int(slot_upper_bound)
        active_masks: Dict[int, int] = {}
        scores: Dict[int, float] = {}
        fired: Set[int] = set(int(s) for s in (exclude_fired or ()))
        frontier: List[int] = []
        traversed: List[List[Any]] = []

        for s_raw in seed_slots:
            s = int(s_raw)
            if s < 0 or (ub is not None and s >= ub):
                continue
            if allowed_slots is not None and s not in allowed_slots:
                continue
            if not self.has_slot(s):
                continue
            m = int((seed_masks or {}).get(s, 0xFF)) & 0xFF
            if m == 0:
                m = 0xFF
            active_masks[s] = active_masks.get(s, 0) | m
            sc = float((seed_scores or {}).get(s, 1.0))
            if s not in scores or sc > scores[s]:
                scores[s] = sc
            if s not in fired:
                fired.add(s)
                frontier.append(s)

        lat = self.node.lateral
        if not frontier or lat is None or lat.num_edges == 0 or not hop_caps:
            return sorted(scores), scores, active_masks, traversed

        lat.ensure_slots(self.num_slots)
        indptr_t, dest_t, vals_t, sm_t, dm_t = lat._csr_masked()
        indptr = indptr_t.detach().cpu().tolist()
        dest_l = dest_t.detach().cpu().tolist()
        vals_l = vals_t.detach().cpu().tolist()
        sm_l = sm_t.detach().cpu().tolist()
        dm_l = dm_t.detach().cpu().tolist()
        max_csr_slot = len(indptr) - 1

        for cap_raw in hop_caps:
            cap = int(cap_raw)
            if cap <= 0 or not frontier:
                break
            cand_cur: Dict[int, float] = {}
            cand_mask: Dict[int, int] = {}
            cand_parent: Dict[int, Tuple[int, float]] = {}

            for u in frontier:
                if u < 0 or u >= max_csr_slot:
                    continue
                u_mask = active_masks.get(u, 0xFF)
                lo, hi = indptr[u], indptr[u + 1]
                for e_idx in range(lo, hi):
                    w = float(vals_l[e_idx])
                    if w <= 0.0:
                        continue
                    if (u_mask & int(sm_l[e_idx])) == 0:
                        continue
                    v = int(dest_l[e_idx])
                    if ub is not None and v >= ub:
                        continue
                    if allowed_slots is not None and v not in allowed_slots:
                        continue
                    if not self.has_slot(v):
                        continue
                    dm_v = int(dm_l[e_idx]) & 0xFF
                    if v in fired:
                        if v in active_masks:
                            active_masks[v] |= dm_v
                        continue
                    cand_cur[v] = cand_cur.get(v, 0.0) + w
                    cand_mask[v] = cand_mask.get(v, 0) | (dm_v if dm_v != 0 else 0xFF)
                    prev_p = cand_parent.get(v)
                    if prev_p is None or w > prev_p[1]:
                        cand_parent[v] = (u, w)

            if not cand_cur:
                break
            winners = sorted(cand_cur.items(), key=lambda kv: (-kv[1], -kv[0]))[:cap]
            next_frontier: List[int] = []
            for v, cur_v in winners:
                fired.add(v)
                active_masks[v] = cand_mask[v]
                scores[v] = float(cur_v)
                p_src, _ = cand_parent[v]
                traversed.append([int(p_src), int(v), float(cur_v), "carrier"])
                next_frontier.append(v)
            frontier = next_frontier

        return sorted(scores), scores, active_masks, traversed

    @torch.no_grad()
    def ref_recall(
        self,
        query_tokens: Optional[Tensor] = None,
        *,
        matcher: SeqMatcher,
        query_ids: Optional[Sequence[int]] = None,
        query_freq: Optional[Tensor] = None,
        scope: Optional[Sequence[int]] = None,
        steps: int = 1,
        gate_keep: float = 1.0,
        query_valid: Optional[int] = None,
        ref_anchor_k: int = 1,
        anchor_dedup_jaccard: float = 0.20,
        anchor_min_gap: int = 0,
        force_anchor: Optional[Tuple[int, float, int]] = None,
        query_slot_hint: Optional[int] = None,
        slot_upper_bound: Optional[int] = None,
        subspan_kwta: bool = False,
        kwta_schedule: Sequence[int] = (6, 4, 2),
    ) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "recalled": [],
            "anchors": [],
            "carriers": [],
            "used_carriers": [],
            "scores": {},
            "n_no_edge": 0,
            "n_miss": 0,
        }

        _traversed: list = []
        all_segs = self.stored_segments()
        if scope is not None and len(scope) < len(all_segs):
            allow = {int(s) for s in scope}
            pool = [s for s in all_segs if s in allow]
        else:
            pool = all_segs
        if not pool:
            out["n_miss"] = 1
            return out

        matcher.score_device = None
        _q_tok = query_tokens if query_tokens is not None else torch.zeros((0, 1), dtype=torch.float32)

        _scan: Optional[Tuple[
            List[Tuple[int, float, int]], List[int], Tensor, Tensor]] = None

        if query_slot_hint is not None:
            _h = int(query_slot_hint)
            _hl = self.valid_len(self.segment_token_ids(_h)) if (
                self.segment_token_ids(_h) is not None) else 0
            _anchors = [(_h, 1.0, int(_hl or 0))]
        elif force_anchor is not None:
            _anchors = [(int(force_anchor[0]), float(force_anchor[1]), int(force_anchor[2]))]
        else:
            want_k = int(ref_anchor_k) if int(ref_anchor_k) > 1 else 1
            use_dedup = want_k > 1 and (float(anchor_dedup_jaccard) > 0.0 or int(anchor_min_gap) > 0)
            scan_k = max(want_k * 64, 256) if use_dedup else want_k
            self._last_query_spans = {}
            self._last_cand_spans = {}
            self._last_query_weights = None
            _scan = self._recall_pool_ranked(
                _q_tok,
                pool,
                matcher=matcher,
                k=scan_k,
                freq_q=query_freq,
                query_valid=query_valid,
                scope=scope,
                query_ids=query_ids,
                slot_upper_bound=slot_upper_bound,
            )
            _pos_anchors = [] if _scan is None else [
                a for a in _scan[0] if float(a[1]) > 0.0
            ]
            if use_dedup and len(_pos_anchors) > 1:
                _anchors = dedup_anchors(
                    _pos_anchors,
                    self.slot_semantic_tokens,
                    want_k,
                    jaccard_threshold=float(anchor_dedup_jaccard),
                    min_slot_gap=int(anchor_min_gap),
                    query_spans=self._last_query_spans or None,
                    query_weights=self._last_query_weights,
                )
            else:
                _anchors = _pos_anchors[:want_k]
        if not _anchors:
            out["n_miss"] = 1
            return out
        ref_slot, ref_score = int(_anchors[0][0]), float(_anchors[0][1])
        out["anchors"] = [(int(a[0]), float(a[1])) for a in _anchors]
        out["n_anchors_k"] = len(_anchors)

        if bool(subspan_kwta):
            seed_slots = [int(a[0]) for a in _anchors]
            seed_scores = {int(a[0]): float(a[1]) for a in _anchors}
            seed_masks: Dict[int, int] = {}
            for s in seed_slots:
                csp = self._last_cand_spans.get(s)
                if csp is not None:
                    seed_masks[s] = self.span_submask(s, csp[0], csp[1])
                else:
                    seed_masks[s] = 0xFF
            eff_caps = list(kwta_schedule[: max(0, int(steps))]) if int(steps) > 0 else []
            allow_set = None if scope is None or len(pool) == len(all_segs) else {int(s) for s in pool}
            rec_slots, kw_scores, act_masks, kw_edges = self.recall_subspan_kwta(
                seed_slots=seed_slots,
                seed_masks=seed_masks,
                seed_scores=seed_scores,
                hop_caps=eff_caps,
                slot_upper_bound=slot_upper_bound,
                allowed_slots=allow_set,
            )
            seed_set = set(seed_slots)
            carrier_list = [s for s in rec_slots if s not in seed_set]
            out["recalled"] = rec_slots
            out["carriers"] = carrier_list
            out["used_carriers"] = list(rec_slots)
            out["scores"] = kw_scores
            out["active_masks"] = act_masks
            if query_slot_hint is not None:
                out["used_pattern_hint"] = True
            if int(steps) > 0 and not carrier_list:
                out["n_no_edge"] = 1
            out["audit"] = {
                "anchors": list(out["anchors"]),
                "used_carriers": list(out["used_carriers"]),
                "traversed_edges": kw_edges,
                "anchor_slot": int(ref_slot),
                "anchor_score": float(ref_score),
                "n_anchor": len(seed_set),
                "anchor_slots": sorted(seed_set),
                "n_a1_new": len(carrier_list),
                "n_carriers_total": len(carrier_list),
                "n_a1_gated_out": 0,
                "gate": 0.0,
                "n_recalled": len(rec_slots),
            }
            return out

        _cw: Dict[int, float] = {}

        _lf_theta = getattr(self.lateral_cfg, "recall_fire_theta", None)

        _slot_gain = None
        _kz = float(getattr(self.lateral_cfg, "pfc_z_coef", 0.0))
        if int(steps) > 0:
            if _kz > 0.0 and len(_anchors) > 0:
                if _scan is None:
                    _scan = self._recall_pool_ranked(
                        _q_tok,
                        pool,
                        matcher=matcher,
                        k=1,
                        freq_q=query_freq,
                        query_valid=query_valid,
                        scope=scope,
                        query_ids=query_ids,
                        slot_upper_bound=slot_upper_bound,
                    )
                if _scan is not None:
                    _sl, _sc, _ln = _scan[1], _scan[2], _scan[3]
                    _sl = [int(x) for x in _sl]
                    _sc = torch.as_tensor(_sc, dtype=torch.float32)
                    _ln = torch.as_tensor(_ln, dtype=torch.float32)
                    _keep = (_ln > 0)
                    _vals = torch.where(_keep, _sc, torch.zeros_like(_sc))
                    if bool(_keep.any()):
                        _mu = float(_vals[_keep].mean())
                        _sd = float(_vals[_keep].std(unbiased=False))
                        if _sd > 0.0:
                            _z = (_vals - _mu) / _sd
                            _g = torch.exp(_kz * _z).clamp(0.2, 5.0)
                            _slot_gain = torch.ones(
                                int(self.num_slots), dtype=_g.dtype, device=_g.device)
                            for _b, _s_ix in enumerate(_sl):
                                if 0 <= _s_ix < int(self.num_slots):
                                    _slot_gain[_s_ix] = _g[_b]
            _res_lat = self.recall_lateral(
                seed_slots=[int(_a[0]) for _a in _anchors],
                slot_gain=_slot_gain,
                steps=int(steps),
                fire_theta=(None if _lf_theta is None else float(_lf_theta)),
                slot_upper_bound=slot_upper_bound,
            )
            _lat_scores = list(getattr(_res_lat, "scores", None) or [])
            for _i2, _sl in enumerate(getattr(_res_lat, "order", None) or []):
                _k2 = int(_sl)
                _w = float(_lat_scores[_i2]) if _i2 < len(_lat_scores) else 1.0
                if _k2 not in _cw or _w > _cw[_k2]:
                    _cw[_k2] = _w
        carriers = sorted(_cw.items(), key=lambda kv: (-kv[1], kv[0]))

        for _c_slot, _c_w in carriers:
            _traversed.append([int(ref_slot), int(_c_slot), float(_c_w), "carrier"])

        if query_slot_hint is not None:
            _h = int(query_slot_hint)
            out["used_pattern_hint"] = True
            _set = {int(ref_slot)} | {int(_s) for _s, _w in carriers}
            _set.add(int(_h))
            out["recalled"] = sorted(_set)
            _uc = {int(_s) for _s, _w in carriers}
            _uc.add(int(_h))
            out["used_carriers"] = sorted(_uc)
            out["scores"] = {int(_s): float(_w) for _s, _w in carriers}
            out["scores"][int(ref_slot)] = float(ref_score)
            out["scores"][int(_h)] = 1.0

            out["audit"] = {
                "anchors": list(out["anchors"]),
                "used_carriers": list(out["used_carriers"]),
                "traversed_edges": list(_traversed),
                "n_recalled": len(_set),
                "n_carriers_total": len(carriers),
                "n_anchor": 1,
                "n_a1_new": len(carriers),
            }
            return out

        if not carriers:
            if int(steps) > 0:
                out["n_no_edge"] = 1
                out["recalled"] = [int(ref_slot)]
                out["used_carriers"] = [int(ref_slot)]
                out["scores"] = {int(ref_slot): float(ref_score)}
            else:
                anc_slots = sorted({int(a[0]) for a in _anchors})
                out["recalled"] = anc_slots
                out["used_carriers"] = anc_slots
                out["scores"] = {int(a[0]): float(a[1]) for a in _anchors}
            return out

        scored: Dict[int, float] = {}

        for ref1_slot, _w in carriers:
            if not self.segment_token_ids(ref1_slot):
                continue
            out["carriers"].append(int(ref1_slot))

        scored[int(ref_slot)] = max(
            scored.get(int(ref_slot), float("-inf")), float(ref_score)
        )

        gate = float("-inf")
        if carriers:
            _ws = torch.tensor([float(w) for _s, w in carriers], dtype=torch.float32)

            _keep = min(max(float(gate_keep), 0.0), 1.0)
            if _keep < 1.0:
                gate = float(torch.quantile(_ws, 1.0 - _keep))
            for _c_slot, _c_w in carriers:
                if float(_c_w) >= gate:
                    scored[int(_c_slot)] = max(
                        scored.get(int(_c_slot), float("-inf")), float(_c_w)
                    )

        _rec = {int(k) for k in scored.keys()}
        _rec |= {int(_c) for _c, _w in carriers}
        _rec.add(int(ref_slot))
        out["recalled"] = sorted(_rec)
        out["n_FIRED_added"] = len(_rec) - len(scored)
        out["used_carriers"] = sorted({int(c) for c in out["carriers"]})

        out["scores"] = {int(k): float(v) for k, v in scored.items()}

        a1_counts: Dict[int, float] = {}
        for _c_slot, _c_w in carriers:
            a1_counts[int(_c_slot)] = max(a1_counts.get(int(_c_slot), float("-inf")),
                                          float(_c_w))
        a1_kept = {k for k, v in a1_counts.items() if v >= gate}
        a1_gated_out = set(a1_counts) - a1_kept
        anchor_slots = {int(ref_slot)}
        anchor_new = anchor_slots - a1_kept
        out["audit"] = {

            "anchors": list(out["anchors"]),

            "used_carriers": list(out["used_carriers"]),

            "traversed_edges": list(_traversed),

            "anchor_slot": int(ref_slot),
            "anchor_score": float(ref_score),
            "n_anchor": len(anchor_new),
            "anchor_slots": sorted(anchor_new),

            "n_a1_new": len(a1_kept),

            "n_carriers_total": len(a1_counts),

            "n_a1_gated_out": len(a1_gated_out),

            "gate": float(gate),
            "n_recalled": len(out["recalled"]),
        }
        return out

    @torch.no_grad()
    def remember_slot_patterns(
        self,
        patterns: Sequence[Any],
        indices: Sequence[int],
    ) -> int:
        idx = [int(i) for i in indices]
        if not idx:
            return 0
        if patterns and len(idx) != len(patterns):
            raise ValueError(f"patterns 与 indices 长度不一致：{len(patterns)} vs {len(idx)}")
        if max(idx) >= self.num_slots:
            self.ensure_slots(max(idx) + 1)
        self._populate_meta_slots(idx)
        self.node.reset()
        self._bump()
        return len(idx)

    @torch.no_grad()
    def recall_lateral(
        self,
        *,
        seed_slots: Sequence[int],
        steps: int = 3,
        fire_ratio: float = 1.0,
        fire_theta: Optional[float] = None,
        max_fired: int = 16384,
        slot_upper_bound: Optional[int] = None,
        slot_gain: Optional[Tensor] = None,
    ) -> RecallResult:
        if int(steps) <= 0:
            raise ValueError("steps 必须是正整数")
        if self.node.lateral is None or self.node.lateral.num_edges == 0:
            return RecallResult(order=[], scores=[])
        if not seed_slots:
            raise ValueError("recall_lateral 需要 seed_slots")

        self.node.lateral.ensure_slots(self.num_slots)

        self.node.mem = torch.zeros_like(self.node.mem)
        num = self.node.output_size
        dev = self.node.mem.device
        dtype = self.node.mem.dtype

        idx = torch.tensor([int(i) for i in seed_slots], dtype=torch.long, device=dev)
        idx = idx[(idx >= 0) & (idx < num)]
        if idx.numel() == 0:
            raise ValueError("seed_slots 全部越界")
        gain = None if slot_gain is None else slot_gain.to(dev, dtype=dtype).clamp(0.2, 5.0)
        written = self.written_mask()

        if slot_upper_bound is not None:
            _ub = int(slot_upper_bound)
            _ar = torch.arange(int(written.numel()), device=written.device)

            _ubmask = (_ar < _ub)
            written = written & _ubmask
        else:
            _ubmask = None
        _thr_t: Optional[Tensor] = None
        _au = getattr(self, "attn_u", None)
        if _au is not None and int(_au.numel()) > 0:
            _u = torch.zeros(num, dtype=torch.float32, device=dev)
            _m = min(num, int(_au.numel()))
            _u[:_m] = _au[:_m].to(dev)
            _sel = _u[written] if bool(written.any()) else _u
            _pos = _sel[_sel > 0]
            _ref = float(_pos.median()) if int(_pos.numel()) else 0.0
            if _ref > 0.0:
                _u = torch.where(_u > 0, _u, torch.full_like(_u, _ref))
                _thr_t = (_ref / _u).clamp(0.1, 10.0)

        _mb = float(self.lateral_cfg.mem_beta)
        lat = self.node.lateral
        mem = torch.zeros(num, dtype=dtype, device=dev)
        peak = torch.zeros_like(mem)
        seen = torch.zeros_like(mem)
        out = torch.zeros_like(mem)
        s_prev = torch.zeros_like(mem)
        s_prev[idx] = 1.0
        touched = torch.unique(idx)
        frontier = touched
        n_seen = 0

        for t in range(int(steps)):
            if gain is None:
                di, dv = lat.spread(frontier, s_prev)
            else:
                _ai, _av = lat.spread(frontier, s_prev, positive_only=True, gain=gain)
                _bi, _bv = lat.spread(frontier, s_prev, negative_only=True)
                di, dv = _sparse_add(_ai, _av, _bi, _bv)

            if t > 0 and (int(di.numel()) == 0 or float(dv.abs().sum()) == 0.0):
                break

            if int(di.numel()):
                mem.index_copy_(0, touched, mem[touched] * _mb)
                mem.index_add_(0, di, dv)
                touched = torch.unique(torch.cat([touched, di]))

            peak.index_copy_(
                0, touched, torch.maximum(peak[touched], mem[touched].abs())
            )
            if _thr_t is not None:
                _tv = _thr_t[touched] * float(fire_theta)
            else:
                _thr = self._threshold(mem, written, fire_ratio=float(fire_ratio),
                                       fire_theta=None)
                _tv = torch.full((int(touched.numel()),), float(_thr),
                                 dtype=dtype, device=dev)
            if gain is not None:
                _tv = _tv / gain[touched]

            spk = (mem[touched] > _tv).to(dtype) * _tv
            if int(t) == 0:
                spk = torch.where(s_prev[touched] > 0, torch.ones_like(spk), spk)
            spk = spk * (1.0 - seen[touched])

            if _ubmask is not None:
                spk = spk * _ubmask[touched].to(spk.dtype)
            seen.index_copy_(
                0, touched, torch.clamp(seen[touched] + (spk > 0).to(dtype), 0.0, 1.0)
            )
            out.index_copy_(0, touched, torch.clamp(out[touched] + spk, 0.0, 1.0))
            mem.index_copy_(0, touched, mem[touched] * (1.0 - spk))

            _nz = spk > 0
            frontier = touched[_nz]
            s_prev.index_copy_(0, touched, spk)
            if int(frontier.numel()) == 0:
                break
            n_seen += int(frontier.numel())
            if n_seen >= int(max_fired):
                break

        self.node.mem = mem
        fired = out.nonzero().flatten()
        return RecallResult(
            order=fired.tolist(),
            scores=peak[fired].tolist(),
            spikes=out,
            membrane=peak,
        )

    def _threshold(self, mem: Tensor, written: Tensor, *, fire_ratio: float,
                   fire_theta: Optional[float] = None) -> float:
        if fire_theta is not None:
            return float(fire_theta)
        if not 0.0 < float(fire_ratio) <= 1.0:
            raise ValueError(f"fire_ratio 必须在 (0, 1]，收到 {fire_ratio}")
        scope = mem[written] if bool(written.any()) else mem
        scope = scope.detach().float()
        nz = scope[scope != 0.0]
        x = (nz if nz.numel() else scope).abs()
        if x.numel() == 0:
            raise ValueError("阈值统计作用域为空：没有任何已写入的槽")
        q = 1.0 - float(fire_ratio)
        if x.numel() == 1:
            return float(x.min())
        # Quantile at zero sorts the full input and interpolates non-finite values.
        if q == 0.0 and x.numel() <= 2 ** 24:
            minimum = float(x.min())
            if math.isfinite(minimum):
                return minimum
        return float(torch.quantile(x, q))

    def __repr__(self) -> str:
        return (
            f"SynapticaMemory(input={self.input_size}, slots={self.num_slots}, "
            f"written={self.num_segments}, "
            f"lateral={self.node.lateral.num_edges if self.node.lateral else 0})"
        )
