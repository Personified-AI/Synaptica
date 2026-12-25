from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Set, Tuple, Union

import numpy as np
import torch

from .ann.llm.capture import (
    capture_query_receptors,
    capture_query_receptors_batch,
    capture_write_receptors,
    frame_query_ids,
)
from .ann.receptor import SynapticaSNN, strided_positions
from .segmenter import BlockSegmenter
from .snn.dynamics import SNNConfig
from .snn.memory import RecallResult, SynapticaMemory
from .types import Span

__all__ = [
    "Synaptica",
    "SynapticaConfig",
    "BlockResult",
    "AskResult",
    "RunResult",
]


def _normalize_layers(val: Union[int, Sequence[int]]) -> Tuple[int, ...]:
    if isinstance(val, int):
        layers = (int(val),)
    else:
        layers = tuple(int(x) for x in val)
    if not layers:
        raise ValueError("Layer tuple cannot be empty")
    for l in layers:
        if l < 0:
            raise ValueError(f"Layer index must be >= 0, got {l}")
    return tuple(dict.fromkeys(layers))


@dataclass
class SynapticaConfig:
    synapse_layers: Tuple[int, ...] = (19,)
    sensory_layers: Optional[Tuple[int, ...]] = None
    snn: SNNConfig = field(default_factory=SNNConfig)
    block_tokens: int = 16384
    segment_tokens: int = 64
    micro_tokens: int = 16
    protos_per_micro: int = 4
    reservoir_size: int = 32
    tail_continuity_slots: int = 2
    consolidate_growth_ratio: float = 1.25
    pre_rope: bool = True
    handoff_frame: bool = True
    enable_thinking: bool = False
    recall_neighbor_radius: int = 0
    gen_max_new_tokens: int = 512
    device: str = "cpu"

    def __post_init__(self) -> None:
        self.synapse_layers = _normalize_layers(self.synapse_layers)
        if self.sensory_layers is not None:
            self.sensory_layers = _normalize_layers(self.sensory_layers)
        if not isinstance(self.snn, SNNConfig):
            self.snn = SNNConfig(**dict(self.snn))
        if int(self.block_tokens) <= 0:
            raise ValueError("block_tokens must be positive")
        if int(self.segment_tokens) <= 0:
            raise ValueError("segment_tokens must be positive")
        if int(self.micro_tokens) <= 0 or (int(self.segment_tokens) % int(self.micro_tokens)) != 0:
            raise ValueError("segment_tokens must be a positive multiple of micro_tokens")
        if int(self.protos_per_micro) <= 0:
            raise ValueError("protos_per_micro must be positive")
        if int(self.reservoir_size) < 4:
            raise ValueError("reservoir_size must be >= 4")
        if int(self.tail_continuity_slots) < 0:
            raise ValueError("tail_continuity_slots must be >= 0")
        if float(self.consolidate_growth_ratio) < 1.0:
            raise ValueError("consolidate_growth_ratio must be >= 1.0")
        if int(self.recall_neighbor_radius) < 0:
            raise ValueError("recall_neighbor_radius must be >= 0")
        if int(self.gen_max_new_tokens) <= 0:
            raise ValueError("gen_max_new_tokens must be positive")


@dataclass
class BlockResult:
    index: int = 0
    n_tokens: int = 0
    spans: List[Span] = field(default_factory=list)
    slots: List[int] = field(default_factory=list)
    new_micros: int = 0
    new_prototypes: int = 0
    prefix_tokens: int = 0
    forward_count: int = 0
    edges_new: int = 0
    edges_after: int = 0


@dataclass
class AskResult:
    question_span: Optional[Span] = None
    recalled: List[int] = field(default_factory=list)
    fired_micros: List[int] = field(default_factory=list)
    prefix_tokens: int = 0
    context: str = ""
    prompt_tokens: int = 0
    generated: str = ""
    gen_tokens: int = 0


@dataclass
class RunResult:
    blocks: List[BlockResult] = field(default_factory=list)
    ask: Optional[AskResult] = None
    argv_mode: str = "write"
    leftover: List[int] = field(default_factory=list)
    n_pad_tail: int = 0

    @property
    def n_blocks(self) -> int:
        return len(self.blocks)

    @property
    def forward_count(self) -> int:
        return sum(int(b.forward_count) for b in self.blocks)

    def __len__(self) -> int:
        return len(self.blocks)

    def __iter__(self):
        return iter(self.blocks)

    def __getitem__(self, i: int) -> BlockResult:
        return self.blocks[i]


class Synaptica:
    forward_hook: Optional[Callable[[], None]] = None

    def __init__(
        self,
        *,
        memory: SynapticaMemory,
        backend: Any,
        cfg: Optional[SynapticaConfig] = None,
        seed: int = 0,
    ) -> None:
        if backend is None:
            raise ValueError("backend cannot be None")
        if memory is None:
            raise ValueError("memory cannot be None")

        self.cfg = cfg or SynapticaConfig()
        self.memory = memory
        self.backend = backend
        self.seed = int(seed)
        self.forward_count = 0

        if self.memory.num_segments == 0 and self.memory.num_micros == 0:
            self.memory.segment_tokens = int(self.cfg.segment_tokens)
            self.memory.micro_tokens = int(self.cfg.micro_tokens)
            self.memory.grid.__init__(
                segment_tokens=int(self.cfg.segment_tokens),
                micro_tokens=int(self.cfg.micro_tokens),
            )
            self.memory.archive.reservoir_size = int(self.cfg.reservoir_size)
            self.memory.archive.seed = int(self.seed)
        elif (
            self.memory.segment_tokens != int(self.cfg.segment_tokens)
            or self.memory.micro_tokens != int(self.cfg.micro_tokens)
        ):
            raise ValueError(
                f"Memory grid ({self.memory.segment_tokens}, {self.memory.micro_tokens}) "
                f"does not match config ({self.cfg.segment_tokens}, {self.cfg.micro_tokens})"
            )

        self.memory.pad_token_id = getattr(self.backend, "pad_token_id", None)
        tok = getattr(self.backend, "tokenizer", None)
        self.memory.special_token_ids = {
            int(x) for x in (getattr(tok, "all_special_ids", None) or ())
        }

        self.segmenter = BlockSegmenter(int(self.cfg.segment_tokens))
        self.engine = SynapticaSNN(
            self.cfg.snn,
            self.cfg.synapse_layers,
            self.cfg.sensory_layers,
        )
        self._base_adj: Dict[int, Dict[int, float]] = {
            u: dict(nb) for u, nb in self.memory.adj.items()
        }

    @property
    def _device(self) -> torch.device:
        return torch.device(self.cfg.device)

    def _note_forward(self, count: int = 1) -> None:
        self.forward_count += int(count)
        if type(self).forward_hook is not None:
            for _ in range(int(count)):
                type(self).forward_hook()

    def _split_blocks(self, ids: Sequence[int]) -> Tuple[List[List[int]], List[int]]:
        w = max(1, int(self.cfg.block_tokens))
        s = max(1, int(self.cfg.segment_tokens))
        n = len(ids)
        size = w if w < s else (w - w % s)
        full_end = n - n % size
        out = [list(ids[pos : pos + size]) for pos in range(0, full_end, size)]
        rest = list(ids[full_end:])
        if rest and s < size:
            m = (len(rest) // s) * s
            if m > 0:
                out.append(rest[:m])
                rest = rest[m:]
        return out, rest

    def _ingest_block(self, index: int, blk: Sequence[int]) -> BlockResult:
        blk_list = [int(x) for x in blk]
        spans = self.segmenter.spans_for_length(len(blk_list))
        res = BlockResult(index=int(index), n_tokens=len(blk_list), spans=list(spans))

        tail_k = int(self.cfg.tail_continuity_slots)
        prefix_ids: List[int] = []
        if tail_k > 0:
            prior = self.memory.stored_slots()
            for sl in prior[-tail_k:]:
                pay = self.memory.segment_token_ids(sl)
                if pay:
                    prefix_ids.extend(int(x) for x in pay)
        res.prefix_tokens = len(prefix_ids)
        p_off = len(prefix_ids)

        proto_positions: List[int] = []
        proto_micros: List[int] = []
        new_micro_cnt = 0

        for a, b in spans:
            seg_ids = blk_list[a:b]
            slot, is_new = self.memory.store_with_status(seg_ids)
            res.slots.append(int(slot))
            if not is_new and slot in self.memory.grid.slot_micros:
                continue

            seg_vm = self.memory.token_valid_mask(seg_ids)
            created = self.memory.grid.register_slot(slot, seg_vm)
            for mu, _bin_i, t0, t1 in created:
                valid_pos = [p for p in range(t0, t1) if seg_vm[p]]
                if not valid_pos:
                    continue
                new_micro_cnt += 1
                self.memory.archive.observe_reservoir_span([seg_ids[p] for p in valid_pos])
                for p in strided_positions(valid_pos, int(self.cfg.protos_per_micro)):
                    proto_positions.append(p_off + a + p)
                    proto_micros.append(mu)

        res.new_micros = new_micro_cnt
        res.new_prototypes = len(proto_micros)
        if proto_positions:
            captured = capture_write_receptors(
                self.backend,
                prefix_ids + blk_list,
                active_layers=self.engine.active_layers,
                synapse_layers=self.engine.synapse_layers,
                proto_positions=proto_positions,
                pre_rope=bool(self.cfg.pre_rope),
            )
            self._note_forward(1)
            res.forward_count = 1
            self.memory.archive.append_prototypes(proto_micros, captured)

        return res

    def consolidate(self) -> Dict[str, Any]:
        arc = self.memory.archive
        grid = self.memory.grid
        if grid.num_micros <= 1 or arc.num_prototypes == 0:
            self.memory.set_synapses({})
            self._base_adj = {}
            arc.online_ctx = None
            arc.consolidated_micros = grid.num_micros
            arc.consolidated_protos = arc.num_prototypes
            return {
                "synapse_layers": list(self.engine.synapse_layers),
                "sensory_layers": list(self.engine.sensory_layers),
                "micros": grid.num_micros,
                "edges": 0,
                "mean_deg": 0.0,
            }

        pm_cpu = torch.tensor(arc.proto_micro, dtype=torch.long)
        layer_packs = {rec.layer: arc.layer_pack(rec.layer) for rec in self.engine.synapse_receptors}
        adj, stats, online_ctx = self.engine.consolidate(
            grid,
            pm_cpu,
            layer_packs,
            self._device,
            keep_online_state=True,
        )
        self.memory.set_synapses(adj)
        self._base_adj = {u: dict(nb) for u, nb in self.memory.adj.items()}
        arc.online_ctx = online_ctx
        arc.consolidated_micros = grid.num_micros
        arc.consolidated_protos = arc.num_prototypes
        return stats

    def _sync_synapses(self) -> None:
        arc = self.memory.archive
        cur_m = self.memory.num_micros
        cur_p = self.memory.num_prototypes
        if cur_m <= 1 or cur_p == 0:
            self.memory.set_synapses({})
            self._base_adj = {}
            arc.consolidated_micros = cur_m
            arc.consolidated_protos = cur_p
            return

        ost = arc.online_ctx
        if ost is None:
            if arc.consolidated_micros == cur_m and arc.consolidated_protos == cur_p:
                return
            self.consolidate()
            return

        base_m = int(ost["num_m"])
        base_p = int(arc.consolidated_protos)
        if cur_m == base_m and cur_p == base_p:
            return

        growth_limit = int(round(float(base_m) * float(self.cfg.consolidate_growth_ratio)))
        if base_m < 64 or cur_m >= growth_limit or (cur_m - base_m) >= 512:
            self.consolidate()
            return

        pm_loc = torch.tensor(arc.proto_micro[base_p:cur_p], dtype=torch.long) - base_m
        delta_layers: Dict[int, Dict[str, Any]] = {}
        for rec in self.engine.synapse_receptors:
            l_bufs = arc.layers[rec.layer]
            entry: Dict[str, Any] = {
                "pk": l_bufs["pk"].unpack_slice(base_p, cur_p),
                "qfwd": l_bufs["qfwd"].unpack_slice(base_p, cur_p),
            }
            if "qrev" in l_bufs and l_bufs["qrev"].count >= cur_p:
                entry["qrev"] = l_bufs["qrev"].unpack_slice(base_p, cur_p)
            delta_layers[rec.layer] = entry

        delta_entry = {
            "n_new_micros": cur_m - base_m,
            "proto_loc_micro": pm_loc,
            "layers": delta_layers,
        }
        adj_ext, _ = self.engine.extend_online(
            self._base_adj,
            ost,
            delta_entry,
            self._device,
        )
        self.memory.set_synapses(adj_ext)

    def _ensure_reference_queries(self, *, system: Optional[str] = None) -> Dict[int, List[Dict[str, Any]]]:
        arc = self.memory.archive
        key = json.dumps(
            {
                "ver": arc.reservoir_version,
                "layers": list(self.engine.sensory_layers),
                "pre_rope": bool(self.cfg.pre_rope),
                "handoff": bool(self.cfg.handoff_frame),
                "thinking": bool(self.cfg.enable_thinking),
                "system": system or "",
            },
            sort_keys=True,
        )
        if arc.ref_cache_key == key and all(
            (rec.layer in arc.ref_queries and len(arc.ref_queries[rec.layer]) > 0)
            for rec in self.engine.sensory_receptors
        ):
            return arc.ref_queries

        spans = list(arc.reservoir_spans)
        if not spans:
            for sl in self.memory.stored_slots()[: self.cfg.reservoir_size]:
                ids = self._clean_slot_tokens(sl)
                if ids:
                    spans.append(ids[: self.cfg.micro_tokens])
        if not spans:
            return {rec.layer: [] for rec in self.engine.sensory_receptors}

        batch_items: List[Dict[str, Any]] = []
        for sp in spans:
            f_ids, u_span, ho_span = frame_query_ids(
                self.backend,
                sp,
                system=system,
                handoff_frame=bool(self.cfg.handoff_frame),
                enable_thinking=bool(self.cfg.enable_thinking),
            )
            sm = self.memory.token_valid_mask(sp)
            if not any(sm):
                sm = [True] * len(sp)
            batch_items.append(
                {
                    "framed_ids": f_ids,
                    "user_span": u_span,
                    "handoff_span": ho_span,
                    "sem_mask": sm,
                }
            )

        captured = capture_query_receptors_batch(
            self.backend,
            batch_items,
            sensory_layers=self.engine.sensory_layers,
            pre_rope=bool(self.cfg.pre_rope),
        )
        self._note_forward(1)
        arc.ref_queries = captured
        arc.ref_cache_key = key
        return arc.ref_queries

    def recall(
        self,
        query_ids: Sequence[int],
        *,
        system: Optional[str] = None,
        slot_upper_bound: Optional[int] = None,
    ) -> RecallResult:
        pid = self.memory.pad_token_id
        q_clean = [int(x) for x in query_ids if pid is None or int(x) != int(pid)]
        num_m = self.memory.num_micros
        if num_m <= 1 or self.memory.num_prototypes == 0 or not q_clean:
            return RecallResult()

        refs_by_layer = self._ensure_reference_queries(system=system)
        if any(len(refs_by_layer.get(rec.layer, ())) == 0 for rec in self.engine.sensory_receptors):
            return RecallResult()

        f_ids, u_span, ho_span = frame_query_ids(
            self.backend,
            q_clean,
            system=system,
            handoff_frame=bool(self.cfg.handoff_frame),
            enable_thinking=bool(self.cfg.enable_thinking),
        )
        sm = self.memory.token_valid_mask(q_clean)
        if not any(sm):
            sm = [True] * len(q_clean)

        eval_single = capture_query_receptors(
            self.backend,
            f_ids,
            sensory_layers=self.engine.sensory_layers,
            user_span=u_span,
            handoff_span=ho_span,
            sem_mask=sm,
            pre_rope=bool(self.cfg.pre_rope),
        )
        self._note_forward(1)
        evals_by_layer = {li: [item] for li, item in eval_single.items()}

        pm_cpu = torch.tensor(self.memory.archive.proto_micro, dtype=torch.long)
        drives = self.engine.transduce_queries(
            num_m,
            num_m,
            pm_cpu,
            self.memory.archive,
            refs_by_layer,
            evals_by_layer,
            self._device,
        )
        allowed_mask: Optional[np.ndarray] = None
        if slot_upper_bound is not None:
            owners = np.asarray(self.memory.grid.micro_owner_slot, dtype=np.int64)
            allowed_mask = owners < int(slot_upper_bound)

        trace = self.engine.recall_trace(
            drives[0],
            self.memory.adj,
            self.memory.grid.micro_owner_slot,
            allowed_mask=allowed_mask,
        )

        order = list(trace.recalled_slots)
        scores = list(trace.slot_drives)
        edges = list(trace.slot_edges)

        rad = int(self.cfg.recall_neighbor_radius)
        if rad > 0 and order:
            seen = set(order)
            for sl, sc in list(zip(order, scores)):
                for delta in range(-rad, rad + 1):
                    if delta == 0:
                        continue
                    nb = sl + delta
                    if nb < 0 or nb in seen:
                        continue
                    if slot_upper_bound is not None and nb >= int(slot_upper_bound):
                        continue
                    if self.memory.has_slot(nb):
                        seen.add(nb)
                        order.append(nb)
                        scores.append(sc)
                        edges.append((sl, nb, 0.0))

        return RecallResult(
            order=order,
            scores=scores,
            fired_micros=trace.fired_micros,
            edges=edges,
        )

    def _clean_slot_tokens(self, slot: int) -> List[int]:
        raw = self.memory.segment_token_ids(slot)
        if not raw:
            return []
        ids = [int(x) for x in raw]
        pid = self.memory.pad_token_id
        if pid is not None:
            while ids and ids[-1] == int(pid):
                ids.pop()
        return ids

    def _assemble_prefix(
        self,
        recalled: Sequence[int],
        edges: Sequence[Tuple[int, int, float]] = (),
        fired_micros: Sequence[int] = (),
    ) -> Dict[str, Any]:
        _ = edges
        slots_sorted = sorted(set(int(s) for s in recalled))
        if not slots_sorted:
            return {"ids": [], "spans": [], "used": []}

        seg_tok = int(self.cfg.segment_tokens)
        mic_tok = int(self.cfg.micro_tokens)
        bins_per_slot = seg_tok // mic_tok
        grid = self.memory.grid

        slot_tokens: Dict[int, List[int]] = {}
        def _get_clean(s: int) -> List[int]:
            toks = slot_tokens.get(s)
            if toks is None:
                toks = self._clean_slot_tokens(s) if self.memory.has_slot(s) else []
                slot_tokens[s] = toks
            return toks

        used: List[int] = []
        active_bins: Set[Tuple[int, int]] = set()
        for s in slots_sorted:
            sub = _get_clean(s)
            if not sub:
                continue
            used.append(s)
            n_b = max(1, (len(sub) + mic_tok - 1) // mic_tok)
            for b in range(min(bins_per_slot, n_b)):
                active_bins.add((s, b))

        if not used:
            return {"ids": [], "spans": [], "used": []}

        used_set = set(used)
        n_m = grid.num_micros
        for mu_raw in fired_micros:
            mu = int(mu_raw)
            if mu < 0 or mu >= n_m:
                continue
            s = int(grid.micro_owner_slot[mu])
            if s not in used_set:
                continue
            b = int(grid.micro_bin[mu])
            if b == 0 and s > 0 and (s - 1) not in used_set:
                prev_sub = _get_clean(s - 1)
                if len(prev_sub) >= seg_tok:
                    active_bins.add((s - 1, bins_per_slot - 1))
            if b == bins_per_slot - 1 and (s + 1) not in used_set:
                cur_sub = _get_clean(s)
                next_sub = _get_clean(s + 1)
                if len(cur_sub) >= seg_tok and next_sub:
                    active_bins.add((s + 1, 0))

        ordered_bins = sorted(active_bins)
        sep_ids: Optional[List[int]] = None
        prefix_ids: List[int] = []
        prefix_spans: List[Span] = []
        run_start = 0
        prev_sb: Optional[Tuple[int, int]] = None

        for s, b in ordered_bins:
            sub = _get_clean(s)
            t0 = b * mic_tok
            t1 = len(sub) if b == bins_per_slot - 1 else min(len(sub), (b + 1) * mic_tok)
            if t0 >= t1:
                continue
            piece = sub[t0:t1]
            is_contiguous = False
            if prev_sb is not None:
                ps, pb = prev_sb
                if s == ps and b == pb + 1:
                    is_contiguous = True
                elif s == ps + 1 and pb == bins_per_slot - 1 and b == 0 and len(_get_clean(ps)) >= seg_tok:
                    is_contiguous = True

            if prev_sb is not None and not is_contiguous:
                prefix_spans.append((run_start, len(prefix_ids)))
                if sep_ids is None:
                    sep_ids = [int(x) for x in self.backend.tokenize("\n")]
                prefix_ids.extend(sep_ids)
                run_start = len(prefix_ids)

            prefix_ids.extend(piece)
            prev_sb = (s, b)

        if prev_sb is not None:
            prefix_spans.append((run_start, len(prefix_ids)))

        return {"ids": prefix_ids, "spans": prefix_spans, "used": used}

    def _decode_ids(self, ids: Sequence[int]) -> str:
        dec = getattr(self.backend, "decode", None)
        if callable(dec):
            return str(dec([int(x) for x in ids]))
        tok = getattr(self.backend, "tokenizer", None)
        if tok is not None and callable(getattr(tok, "decode", None)):
            return str(tok.decode([int(x) for x in ids], skip_special_tokens=False))
        return ""

    def write(self, ids: Sequence[int]) -> RunResult:
        return self.run(ids, mode="write")

    def ask(
        self,
        ids: Sequence[int],
        *,
        question: Optional[Sequence[int]] = None,
        question_span: Optional[Span] = None,
        system: Optional[str] = None,
        persist_turn: bool = False,
    ) -> AskResult:
        res = self.run(
            ids,
            mode="qa",
            question=question,
            question_span=question_span,
            system=system,
            persist_turn=persist_turn,
        )
        if res.ask is None:
            raise RuntimeError("QA mode did not produce an AskResult")
        return res.ask

    def run(
        self,
        ids: Sequence[int],
        *,
        mode: Literal["write", "qa"] = "write",
        question: Optional[Sequence[int]] = None,
        question_span: Optional[Span] = None,
        system: Optional[str] = None,
        persist_turn: bool = False,
    ) -> RunResult:
        mode_s = str(mode)
        if mode_s not in ("write", "qa"):
            raise ValueError(f"mode must be 'write' or 'qa', got {mode!r}")
        seq = [int(x) for x in ids]
        if not seq:
            raise ValueError("Input token sequence cannot be empty")

        if mode_s == "write":
            blocks, leftover = self._split_blocks(seq)
            n_pad_tail = 0
            if leftover:
                pad_id = int(getattr(self.backend, "pad_token_id", 0) or 0)
                step = int(self.cfg.segment_tokens)
                n_pad_tail = -len(leftover) % step
                tail = list(leftover) + [pad_id] * n_pad_tail
                blocks = list(blocks) + [tail[i : i + step] for i in range(0, len(tail), step)]
                leftover = []

            edges_before = self.memory.num_edges
            out_blocks: List[BlockResult] = []
            for k, blk in enumerate(blocks):
                out_blocks.append(self._ingest_block(k, blk))

            self._sync_synapses()
            edges_after = self.memory.num_edges
            if out_blocks:
                for b_res in out_blocks[:-1]:
                    b_res.edges_after = edges_before
                out_blocks[-1].edges_new = max(0, edges_after - edges_before)
                out_blocks[-1].edges_after = edges_after

            return RunResult(
                blocks=out_blocks,
                ask=None,
                argv_mode="write",
                leftover=leftover,
                n_pad_tail=n_pad_tail,
            )

        pid = self.memory.pad_token_id
        clean_ids = [x for x in seq if pid is None or x != int(pid)]
        context_ids: List[int] = []
        query_ids: List[int] = []

        if question is not None:
            clean_q = [int(x) for x in question if pid is None or int(x) != int(pid)]
            if clean_q == clean_ids:
                query_ids = clean_q
            else:
                context_ids = clean_ids
                query_ids = clean_q
        elif isinstance(question_span, tuple) and len(question_span) == 2:
            a, b = max(0, int(question_span[0])), min(len(clean_ids), int(question_span[1]))
            context_ids = clean_ids
            query_ids = clean_ids[a:b] if b > a else clean_ids
        else:
            query_ids = clean_ids

        rec = self.recall(query_ids, system=system)
        pre = self._assemble_prefix(rec.order, edges=rec.edges, fired_micros=rec.fired_micros)

        if not callable(getattr(self.backend, "chat_frame_ids", None)):
            raise RuntimeError(f"{type(self.backend).__name__} must implement chat_frame_ids")
        frame_pre, frame_suf, gap = self.backend.chat_frame_ids(
            system=system,
            enable_thinking=bool(self.cfg.enable_thinking),
        )

        sections: List[List[int]] = []
        if pre["ids"]:
            sections.append([int(x) for x in pre["ids"]])
        if context_ids:
            sections.append(context_ids)
        if query_ids and not (context_ids and question is None):
            sections.append(query_ids)

        prompt_ids: List[int] = [int(x) for x in frame_pre]
        for s_idx, sec in enumerate(sections):
            if s_idx > 0 and gap:
                prompt_ids.extend(int(x) for x in gap)
            prompt_ids.extend(sec)
        prompt_ids.extend(int(x) for x in frame_suf)

        texts, gen_batches = self.backend.generate_ids(
            list(prompt_ids),
            max_new_tokens=int(self.cfg.gen_max_new_tokens),
            do_sample=False,
            prompts_are_ids=True,
        )
        gen_ids = (
            list(gen_batches[0])
            if gen_batches and isinstance(gen_batches[0], (list, tuple))
            else list(gen_batches)
        )
        gen_text = texts[0] if isinstance(texts, list) and texts else (texts or "")

        write_blocks: List[BlockResult] = []
        if persist_turn:
            turn_tokens = list(context_ids) + (list(query_ids) if question is not None or not context_ids else []) + list(gen_ids)
            if turn_tokens:
                w_res = self.write(turn_tokens)
                write_blocks = w_res.blocks

        ask_res = AskResult(
            question_span=question_span,
            recalled=[int(s) for s in pre["used"]],
            fired_micros=list(rec.fired_micros),
            prefix_tokens=len(pre["ids"]),
            context=self._decode_ids(prompt_ids),
            prompt_tokens=len(prompt_ids),
            generated=str(gen_text),
            gen_tokens=len(gen_ids),
        )
        return RunResult(blocks=write_blocks, ask=ask_res, argv_mode="qa")

    def reset(self) -> None:
        self.forward_count = 0

    def stats(self, result: Optional[RunResult] = None) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "slots_used": self.memory.num_segments,
            "num_micros": self.memory.num_micros,
            "num_prototypes": self.memory.num_prototypes,
            "edges": self.memory.num_edges,
            "mean_degree": round(self.memory.mean_degree, 3),
            "synapse_layers": list(self.engine.synapse_layers),
            "sensory_layers": list(self.engine.sensory_layers),
        }
        if result is not None:
            out.update(
                {
                    "blocks": result.n_blocks,
                    "mode": result.argv_mode,
                    "forward_count": result.forward_count,
                }
            )
        return out

    def state_dict(self) -> Dict[str, Any]:
        return {"memory": self.memory.state_dict()}

    def load_state_dict(self, state: Dict[str, Any]) -> "Synaptica":
        self.memory.load_state_dict(state["memory"])
        self._base_adj = {u: dict(nb) for u, nb in self.memory.adj.items()}
        return self

    def save(self, path: Optional[str] = None) -> int:
        return self.memory.save(
            path=path,
            synapse_layers=list(self.engine.synapse_layers),
            sensory_layers=list(self.engine.sensory_layers),
        )

    def compact(self, path: Optional[str] = None) -> Dict[str, int]:
        return self.memory.compact(
            path=path,
            synapse_layers=list(self.engine.synapse_layers),
            sensory_layers=list(self.engine.sensory_layers),
        )

    def ram_bytes(self) -> int:
        return self.memory.ram_bytes()

    def close(self) -> None:
        self.memory.close()

    def __repr__(self) -> str:
        return (
            f"Synaptica(synapse_layers={self.engine.synapse_layers}, "
            f"sensory_layers={self.engine.sensory_layers}, "
            f"slots={self.memory.num_segments}, "
            f"micros={self.memory.num_micros}, "
            f"edges={self.memory.num_edges})"
        )
