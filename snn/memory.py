from __future__ import annotations

from array import array
from collections import defaultdict
from dataclasses import dataclass, field
import hashlib
import os
import struct
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
from torch import Tensor

from ..ann.receptor import ReceptorArchive
from .dynamics import MicroGrid
from .memfile import MemoryFile
from .store import SegmentStore, as_token_ids

__all__ = ["RecallResult", "SynapticaMemory"]


def _hash_token_ids_64(ids: Sequence[int]) -> int:
    packed = struct.pack(f"<{len(ids)}i", *(int(x) for x in ids))
    digest = hashlib.blake2b(packed, digest_size=8).digest()
    val = int.from_bytes(digest, "little", signed=False)
    return val if val != 0 else 1


@dataclass
class RecallResult:
    order: List[int] = field(default_factory=list)
    scores: List[float] = field(default_factory=list)
    fired_micros: List[int] = field(default_factory=list)
    edges: List[Tuple[int, int, float]] = field(default_factory=list)


class SynapticaMemory:
    def __init__(
        self,
        *,
        path: Optional[str] = None,
        segment_tokens: int = 64,
        micro_tokens: int = 16,
        reservoir_size: int = 32,
        seed: int = 0,
        store: Optional[SegmentStore] = None,
    ) -> None:
        self.segment_tokens = int(segment_tokens)
        self.micro_tokens = int(micro_tokens)
        self.grid = MicroGrid(
            segment_tokens=self.segment_tokens,
            micro_tokens=self.micro_tokens,
        )
        self.archive = ReceptorArchive(reservoir_size=int(reservoir_size), seed=int(seed))
        self.adj: Dict[int, Dict[int, float]] = {}

        self.segment_store = store
        self.file: Optional[MemoryFile] = None
        self._file_path: str = ""
        self._file_ids: Dict[int, List[int]] = {}
        self._file_dirty: Set[int] = set()
        self.payloads: Dict[int, array] = {}

        self._dedup_ram: Dict[int, int] = {}
        self.n_pattern_hits: int = 0
        self._slot_cursor: int = 0

        self.pad_token_id: Optional[int] = None
        self.special_token_ids: Set[int] = set()
        self.token_mask_fn: Optional[Callable[[Sequence[int]], Sequence[bool]]] = None

        self._blob_span: Optional[Tuple[int, int, int]] = None
        self._blob_saved_ver: Tuple[Any, ...] = ()

        if path is not None:
            self._open_file(str(path))

    @property
    def num_micros(self) -> int:
        return self.grid.num_micros

    @property
    def num_prototypes(self) -> int:
        return self.archive.num_prototypes

    @property
    def num_segments(self) -> int:
        return len(self.stored_slots())

    @property
    def num_slots(self) -> int:
        slots = self.stored_slots()
        return (max(slots) + 1) if slots else 0

    @property
    def num_edges(self) -> int:
        cnt = 0
        for u, nbrs in self.adj.items():
            for v in nbrs:
                if u < v:
                    cnt += 1
        return cnt

    @property
    def mean_degree(self) -> float:
        m = self.grid.num_micros
        if m <= 0:
            return 0.0
        total_deg = sum(len(nbrs) for nbrs in self.adj.values())
        return float(total_deg) / float(m)

    def _current_blob_ver(self) -> Tuple[Any, ...]:
        return (
            self.grid.num_micros,
            self.archive.num_prototypes,
            self.archive.reservoir_version,
            self.archive.ref_cache_key,
            tuple(sorted(self.archive.ref_queries.keys())),
        )

    def _open_file(self, path: str) -> None:
        mf = MemoryFile.open(path) if os.path.exists(path) else MemoryFile.create(path)
        self.file = mf
        self._file_path = str(path)
        self._file_ids.clear()
        self._file_dirty.clear()
        self.payloads.clear()
        self._dedup_ram.clear()
        self.adj.clear()

        meta = dict(mf.meta or {})
        if meta:
            seg_t = int(meta.get("segment_tokens", self.segment_tokens))
            mic_t = int(meta.get("micro_tokens", self.micro_tokens))
            self.segment_tokens = seg_t
            self.micro_tokens = mic_t

            blob_meta = meta.get("receptor_blob")
            if isinstance(blob_meta, (list, tuple)) and len(blob_meta) == 3 and int(blob_meta[1]) > 0:
                b_off, b_n, b_crc = int(blob_meta[0]), int(blob_meta[1]), int(blob_meta[2])
                raw = mf.read_blob(b_off, b_n, b_crc)
                self.grid, self.archive = ReceptorArchive.from_bytes(raw)
                self._blob_span = (b_off, b_n, b_crc)
                self._blob_saved_ver = self._current_blob_ver()
            else:
                self.grid = MicroGrid(segment_tokens=seg_t, micro_tokens=mic_t)
                self.archive.clear()
                self._blob_span = None
                self._blob_saved_ver = ()

            (pos_s, pos_d, pos_v), _ = mf.edges()
            adj_loaded: Dict[int, Dict[int, float]] = defaultdict(dict)
            for u_raw, v_raw, w_raw in zip(pos_s.tolist(), pos_d.tolist(), pos_v.tolist()):
                u = int(u_raw)
                v = int(v_raw)
                w = float(w_raw)
                if u != v and w > 0.0:
                    if w > adj_loaded[u].get(v, 0.0):
                        adj_loaded[u][v] = w
                    if w > adj_loaded[v].get(u, 0.0):
                        adj_loaded[v][u] = w
            self.adj = dict(adj_loaded)
            self.archive.consolidated_micros = self.grid.num_micros
            self.archive.consolidated_protos = self.archive.num_prototypes

        slots = mf.slots()
        self._slot_cursor = (max(slots) + 1) if slots else 0

    def stored_slots(self) -> List[int]:
        out: Set[int] = set()
        if self.file is not None:
            out.update(int(s) for s in self.file.slots())
            out.update(int(s) for s in self._file_ids)
        else:
            out.update(int(s) for s in self.payloads)
        if self.segment_store is not None:
            out.update(int(s) for s in self.segment_store.slots)
        return sorted(out)

    def has_slot(self, slot: int) -> bool:
        s = int(slot)
        if self.file is not None:
            return (s in self._file_ids) or self.file.has(s)
        if s in self.payloads:
            return True
        if self.segment_store is not None:
            return self.segment_store.has(s)
        return False

    def segment_token_ids(self, slot: int) -> Optional[List[int]]:
        s = int(slot)
        if self.file is not None:
            if s in self._file_ids:
                return list(self._file_ids[s])
            arr = self.file.segment_ids(s)
            return None if arr is None else [int(x) for x in arr.tolist()]
        if s in self.payloads:
            return list(self.payloads[s])
        if self.segment_store is not None:
            return self.segment_store.read(s)
        return None

    def payload(self, slot: int) -> List[int]:
        return self.segment_token_ids(slot) or []

    def find_by_ids(self, ids: Sequence[int]) -> Optional[int]:
        if not ids:
            return None
        h = _hash_token_ids_64(ids)
        hit: Optional[int] = None
        if self.file is not None:
            hit = self.file.lookup(h)
        if hit is None:
            hit = self._dedup_ram.get(h)
        if hit is None:
            return None
        existing = self.segment_token_ids(hit)
        if existing is not None and len(existing) == len(ids) and existing == [int(x) for x in ids]:
            return int(hit)
        return None

    def _next_free_slot(self) -> int:
        i = int(self._slot_cursor)
        while self.has_slot(i):
            i += 1
        self._slot_cursor = i + 1
        return i

    def store_with_status(
        self,
        payload: Sequence[int],
        index: Optional[int] = None,
    ) -> Tuple[int, bool]:
        ids = as_token_ids(payload)
        if index is None:
            hit = self.find_by_ids(ids)
            if hit is not None:
                self.n_pattern_hits += 1
                return int(hit), False
            slot = self._next_free_slot()
        else:
            slot = int(index)
            if slot < 0:
                raise ValueError(f"Slot index must be >= 0, got {slot}")
            if slot >= self._slot_cursor:
                self._slot_cursor = slot + 1

        is_new = not self.has_slot(slot)
        if self.file is not None:
            self._file_ids[slot] = list(ids)
            self._file_dirty.add(slot)
            self.file.add_key(_hash_token_ids_64(ids), slot)
        else:
            self.payloads[slot] = array("i", ids)
            self._dedup_ram[_hash_token_ids_64(ids)] = slot

        if self.segment_store is not None:
            self.segment_store.append(slot, ids)
        return slot, is_new

    def store(self, payload: Sequence[int], index: Optional[int] = None) -> int:
        slot, _ = self.store_with_status(payload, index=index)
        return slot

    def token_valid_mask(self, token_ids: Sequence[int]) -> List[bool]:
        n = len(token_ids)
        if n == 0:
            return []
        pid = self.pad_token_id
        spec = self.special_token_ids
        base = [
            (pid is None or int(tid) != int(pid)) and (int(tid) not in spec)
            for tid in token_ids
        ]
        if self.token_mask_fn is not None:
            ext = self.token_mask_fn(token_ids)
            if len(ext) == n:
                return [b and bool(e) for b, e in zip(base, ext)]
        return base

    def set_synapses(self, adj: Dict[int, Dict[int, float]]) -> None:
        self.adj = {
            int(u): {int(v): float(w) for v, w in nbrs.items() if int(u) != int(v) and float(w) > 0.0}
            for u, nbrs in adj.items()
            if nbrs
        }

    def _pack_edges(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        srcs: List[int] = []
        dsts: List[int] = []
        vals: List[float] = []
        for u in sorted(self.adj):
            nbrs = self.adj[u]
            for v in sorted(nbrs):
                if u < v:
                    w = float(nbrs[v])
                    if w > 0.0:
                        srcs.append(u)
                        dsts.append(v)
                        vals.append(w)
        if not srcs:
            return (
                np.empty(0, dtype=np.uint64),
                np.empty(0, dtype=np.uint64),
                np.empty(0, dtype=np.float32),
            )
        return (
            np.asarray(srcs, dtype=np.uint64),
            np.asarray(dsts, dtype=np.uint64),
            np.asarray(vals, dtype=np.float32),
        )

    def save(self, path: Optional[str] = None, **meta: Any) -> int:
        if self.file is None:
            if path is None:
                raise RuntimeError("No path configured: pass path to SynapticaMemory or save(path=...)")
            existing_payloads = dict(self.payloads)
            self._open_file(str(path))
            for sid, arr in sorted(existing_payloads.items()):
                ids = list(arr)
                self._file_ids[sid] = ids
                self._file_dirty.add(sid)
                self.file.add_key(_hash_token_ids_64(ids), sid)
        elif path is not None and os.path.abspath(str(path)) != os.path.abspath(self.file.path):
            return int(self.compact(path=str(path), **meta)["seq"])

        assert self.file is not None
        for sid in sorted(self._file_dirty):
            ids = self._file_ids.get(sid)
            if ids:
                self.file.append_segment(sid, ids, None)
        self._file_dirty.clear()
        self._file_ids.clear()

        epos = self._pack_edges()
        eneg = (
            np.empty(0, dtype=np.uint64),
            np.empty(0, dtype=np.uint64),
            np.empty(0, dtype=np.float32),
        )
        mem_vec = np.zeros(max(1, self.num_slots), dtype=np.float32)

        out_meta: Dict[str, Any] = {
            "format": "synaptica_snn_v2",
            "segment_tokens": self.segment_tokens,
            "micro_tokens": self.micro_tokens,
            "num_micros": self.grid.num_micros,
            "num_prototypes": self.archive.num_prototypes,
        }
        for k, v in meta.items():
            if v is not None:
                out_meta[str(k)] = v

        if self.grid.num_micros > 0 or self.archive.num_prototypes > 0:
            cur_ver = self._current_blob_ver()
            if self._blob_span is not None and self._blob_saved_ver == cur_ver:
                span = self._blob_span
            else:
                span = self.file.append_blob(self.archive.to_bytes(self.grid))
                self._blob_span = span
                self._blob_saved_ver = cur_ver
            out_meta["receptor_blob"] = [int(span[0]), int(span[1]), int(span[2])]

        self.file.save(out_meta, epos, eneg, mem_vec)
        return int(self.file.seq)

    def compact(self, path: Optional[str] = None, **meta: Any) -> Dict[str, int]:
        target = (
            str(path)
            if path is not None
            else (str(self.file.path) if self.file is not None else self._file_path)
        )
        if not target:
            raise RuntimeError("No path configured: pass path to SynapticaMemory or compact(path=...)")

        in_place = self.file is not None and os.path.abspath(target) == os.path.abspath(self.file.path)
        if in_place and self._file_dirty:
            self.save(**meta)

        before_bytes = os.path.getsize(target) if os.path.isfile(target) else 0
        slots = self.stored_slots()
        slot_data = [(sid, self.segment_token_ids(sid) or []) for sid in slots]

        tmp_path = target + ".compact.tmp"
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

        new_span: Optional[Tuple[int, int, int]] = None
        fresh = MemoryFile.create(tmp_path)
        try:
            for sid, ids in slot_data:
                if not ids:
                    continue
                fresh.append_segment(sid, ids, None)
                fresh.add_key(_hash_token_ids_64(ids), sid)

            epos = self._pack_edges()
            eneg = (
                np.empty(0, dtype=np.uint64),
                np.empty(0, dtype=np.uint64),
                np.empty(0, dtype=np.float32),
            )
            mem_vec = np.zeros(max(1, (max(slots) + 1) if slots else 1), dtype=np.float32)

            out_meta: Dict[str, Any] = {
                "format": "synaptica_snn_v2",
                "segment_tokens": self.segment_tokens,
                "micro_tokens": self.micro_tokens,
                "num_micros": self.grid.num_micros,
                "num_prototypes": self.archive.num_prototypes,
            }
            for k, v in meta.items():
                if v is not None:
                    out_meta[str(k)] = v

            if self.grid.num_micros > 0 or self.archive.num_prototypes > 0:
                new_span = fresh.append_blob(self.archive.to_bytes(self.grid))
                out_meta["receptor_blob"] = [int(new_span[0]), int(new_span[1]), int(new_span[2])]

            fresh.save(out_meta, epos, eneg, mem_vec)
            seq = int(fresh.seq)
        finally:
            fresh.close()

        if self.file is not None and in_place:
            self.file.close()
            self.file = None
        os.replace(tmp_path, target)
        self._file_path = target
        self.file = MemoryFile.open(target)
        self.payloads.clear()
        self._file_dirty.clear()
        self._file_ids.clear()
        self._blob_span = new_span
        self._blob_saved_ver = self._current_blob_ver() if new_span is not None else ()

        after_bytes = os.path.getsize(target) if os.path.isfile(target) else 0
        return {
            "before_bytes": int(before_bytes),
            "after_bytes": int(after_bytes),
            "saved_bytes": max(0, int(before_bytes) - int(after_bytes)),
            "seq": seq,
        }

    def state_dict(self) -> Dict[str, Any]:
        epos = self._pack_edges()
        return {
            "segment_tokens": self.segment_tokens,
            "micro_tokens": self.micro_tokens,
            "payloads": {int(s): tuple(self.segment_token_ids(s) or ()) for s in self.stored_slots()},
            "archive_bytes": self.archive.to_bytes(self.grid),
            "edges": (
                torch.from_numpy(epos[0].astype(np.int64)),
                torch.from_numpy(epos[1].astype(np.int64)),
                torch.from_numpy(epos[2].copy()),
            ),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> "SynapticaMemory":
        self.segment_tokens = int(state["segment_tokens"])
        self.micro_tokens = int(state["micro_tokens"])
        self.payloads = {
            int(k): array("i", (int(x) for x in v))
            for k, v in state.get("payloads", {}).items()
        }
        self._dedup_ram = {
            _hash_token_ids_64(v): int(k) for k, v in self.payloads.items() if len(v) > 0
        }
        self._slot_cursor = (max(self.payloads) + 1) if self.payloads else 0

        raw_arc = state.get("archive_bytes")
        if raw_arc:
            self.grid, self.archive = ReceptorArchive.from_bytes(bytes(raw_arc))
        else:
            self.grid = MicroGrid(segment_tokens=self.segment_tokens, micro_tokens=self.micro_tokens)
            self.archive.clear()

        adj_loaded: Dict[int, Dict[int, float]] = defaultdict(dict)
        e_tup = state.get("edges")
        if e_tup is not None and len(e_tup) == 3:
            es, ed, ev = e_tup
            for u, v, w in zip(es.tolist(), ed.tolist(), ev.tolist()):
                ui, vi, wf = int(u), int(v), float(w)
                if ui != vi and wf > 0.0:
                    adj_loaded[ui][vi] = wf
                    adj_loaded[vi][ui] = wf
        self.adj = dict(adj_loaded)
        self.archive.consolidated_micros = self.grid.num_micros
        self.archive.consolidated_protos = self.archive.num_prototypes
        self._blob_span = None
        self._blob_saved_ver = ()
        return self

    def ram_bytes(self) -> int:
        total = self.grid.ram_bytes() + self.archive.ram_bytes()
        for arr in self.payloads.values():
            total += len(arr) * 4
        for lst in self._file_ids.values():
            total += len(lst) * 8
        for nbrs in self.adj.values():
            total += len(nbrs) * 24 + 64
        return int(total)

    def close(self) -> None:
        if self.file is not None:
            try:
                self.file.close()
            finally:
                self.file = None
        if self.segment_store is not None:
            self.segment_store.close()

    def __enter__(self) -> "SynapticaMemory":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
