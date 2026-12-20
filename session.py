from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from inspect import Parameter, signature
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Set, Tuple

import torch

from .ann.attention_graph import AttentionGraph, AttentionGraphConfig
from .ann.encoder import SynapticaEncoder
from .ann.gen_attn_reward import GenAttnReward, GenAttnRewardConfig
from .ann.kv_index import KVLayerCollector, KVPrototypeConfig
from .ann.llm.capture import capture_hidden_only, capture_query_q
from .ann.seq_match import SeqMatcher, token_effective_len
from .snn.memory import SynapticaMemory, WriteStats
from .types import Span

__all__ = [
    "Synaptica",
    "SynapticaConfig",
    "BlockResult",
    "AskResult",
    "RunResult",
]

_TREE_STAGE_RANK = {"carrier": 1, "q1": 0, "neighbor": -1}

@dataclass
class SynapticaConfig:

    block_tokens: int = 16384

    segment_tokens: int = 64

    layer: int = 19

    attn_block: int = 256

    num_neurons: int = 8192

    code_dim: int = 4096

    pulse_seed: int = 20240315

    seq_theta: float = 0.4

    seq_steps: int = 6

    graph_pos_debias: float = 1.0

    graph_out_degree: int = 3

    graph_max_in_degree: int = 4

    graph_causal: bool = True

    graph_sym_debias: bool = False

    graph_mutual_boost: float = 0.0

    unbiased: bool = False

    skip_qa_forward: bool = True

    graph_gate_keep: float = 0.5

    ref_anchor_k: int = 5

    recall_per_carrier_k: int = 1

    recall_neighbor_radius: int = 0

    gen_max_new_tokens: int = 512

    device: str = "cpu"

    vocab_cache_dir: Optional[str] = None

    subspan_routing: bool = True

    renyi_alpha: float = 3.0

    sub_out_degree: int = 3

    sub_max_in_degree: int = 6

    write_bridge_slots: int = 8

    pinned_slots: Tuple[int, ...] = ()

    kwta_schedule: Tuple[int, ...] = (6, 4, 2)

    enable_kv_index: bool = False

    kv_pre_rope: bool = True

    kv_anchor_k: int = 6

    kv_min_slot_gap: int = 16

    kv_kwta_schedule: Tuple[int, ...] = (3, 2)

    kv_max_protos_per_subspan: int = 4

    kv_reservoir_size: int = 32

    kv_temperature: float = 0.08

    def __post_init__(self) -> None:
        if bool(self.unbiased):
            self.graph_pos_debias = 0.0
            self.graph_causal = False
        if int(self.block_tokens) <= 0:
            raise ValueError("block_tokens 必须是正整数")
        if int(self.segment_tokens) <= 0:
            raise ValueError("segment_tokens 必须是正整数")
        if int(self.layer) < 0:
            raise ValueError(f"layer 必须 >= 0，收到 {self.layer}")
        if int(self.graph_out_degree) < 0:
            raise ValueError(f"graph_out_degree 必须 >= 0，收到 {self.graph_out_degree}")
        if not 0.0 < float(self.graph_gate_keep) <= 1.0:
            raise ValueError(f"graph_gate_keep 必须在 (0, 1]，收到 {self.graph_gate_keep}")
        if not 0.0 <= float(self.graph_pos_debias) <= 1.0:
            raise ValueError(f"graph_pos_debias 必须在 [0, 1]，收到 {self.graph_pos_debias}")
        if float(self.graph_mutual_boost) < 0.0:
            raise ValueError(f"graph_mutual_boost 不能为负，收到 {self.graph_mutual_boost}")
        if int(self.recall_neighbor_radius) < 0:
            raise ValueError(f"recall_neighbor_radius 不能为负，收到 {self.recall_neighbor_radius}")
        if float(self.renyi_alpha) <= 0.0:
            raise ValueError(f"renyi_alpha 必须为正，收到 {self.renyi_alpha}")
        if int(self.write_bridge_slots) < 0:
            raise ValueError(f"write_bridge_slots 不能为负，收到 {self.write_bridge_slots}")
        self.pinned_slots = tuple(int(x) for x in (self.pinned_slots or ()))
        self.kwta_schedule = tuple(int(x) for x in (self.kwta_schedule or ()))
        self.kv_kwta_schedule = tuple(int(x) for x in (self.kv_kwta_schedule or ()))

@dataclass
class BlockResult:

    index: int = 0
    n_tokens: int = 0
    spans: List[Span] = field(default_factory=list)
    slots: List[int] = field(default_factory=list)
    n_recall_queries: int = 0

    recalled: List[int] = field(default_factory=list)
    prefix_tokens: int = 0
    prefix_dropped: int = 0
    forward_count: int = 0
    write_stats: List[WriteStats] = field(default_factory=list)
    edges_new: int = 0
    edges_cross: int = 0
    edges_after: int = 0
    n_neg_init: int = 0

@dataclass
class AskResult:

    block: Optional[BlockResult] = None
    question_span: Optional[Span] = None
    recalled: List[int] = field(default_factory=list)

    question_slots: List[int] = field(default_factory=list)
    context: str = ""
    prompt_tokens: int = 0
    generated: str = ""
    gen_tokens: int = 0
    attention_cut: float = 0.0
    n_rewarded: int = 0
    n_penalized: int = 0
    n_created: int = 0
    n_created_intra: int = 0
    n_neg_new: int = 0
    n_dropped: int = 0

@dataclass
class RunResult:

    blocks: List["BlockResult"] = field(default_factory=list)
    ask: Optional["AskResult"] = None
    argv_mode: str = "write"

    leftover: List[int] = field(default_factory=list)

    n_pad_tail: int = 0

    @property
    def n_blocks(self) -> int:
        return len(self.blocks)

    @property
    def forward_count(self) -> int:
        return sum(int(b.forward_count) for b in self.blocks)

    @property
    def edges_cross(self) -> int:
        return sum(int(b.edges_cross) for b in self.blocks)

    @property
    def neg_edges_init(self) -> int:
        return sum(int(b.n_neg_init) for b in self.blocks)

    def __len__(self) -> int:
        return len(self.blocks)

    def __iter__(self):
        return iter(self.blocks)

    def __getitem__(self, i):
        return self.blocks[i]

class Synaptica:

    forward_hook: Optional[Callable[[], None]] = None
    forward_hook_count: int = 0

    def __init__(
        self,
        *,
        memory: SynapticaMemory,
        backend: Any,
        cfg: Optional[SynapticaConfig] = None,
        seed: int = 0,
        encoder: Optional[SynapticaEncoder] = None,
    ) -> None:
        self.cfg = cfg or SynapticaConfig()
        self.memory = memory
        self.backend = backend
        self._install_token_len_fn()
        self.seed = int(seed)
        self.layer = int(self.cfg.layer)
        self.forward_count = 0
        self.seq_matcher = SeqMatcher(
            theta=float(self.cfg.seq_theta))
        if backend is None:

            raise ValueError("backend 不能为空")
        if not callable(getattr(backend, "embeddings_ids", None)):

            raise ValueError(
                f"backend={type(backend).__name__} 缺少 embeddings_ids(token_ids) 方法"
            )
        self.gen_attn_reward = GenAttnReward(
            self.backend,
            GenAttnRewardConfig(
                layer=int(self.cfg.layer),
                cut_q=float(self.memory.lateral_cfg.attn_q),
                row_block=int(self.cfg.attn_block),
            ),
        )

        self.encoder = encoder if encoder is not None else SynapticaEncoder(
            hidden_size=int(self.cfg.code_dim),
            num_neurons=int(self.cfg.num_neurons),
            segment_tokens=int(self.cfg.segment_tokens),
            seed=int(self.cfg.pulse_seed),
        )

        memory.pad_token_id = getattr(self.backend, "pad_token_id", None)
        _tok = getattr(self.backend, "tokenizer", None)
        memory.special_token_ids = set(
            int(x) for x in (getattr(_tok, "all_special_ids", None) or [])
        )
        v_idx = self.encoder.bind_backend(
            self.backend,
            cache_dir=self.cfg.vocab_cache_dir,
            special_token_ids=memory.special_token_ids,
        )
        memory.bind_vocab_index(v_idx, segment_tokens=int(self.encoder.segment_tokens))
        memory.bind_encoder(None, self.encoder.segment_shape())
        memory.check_encoder(self.encoder.config_fingerprint())
        _input_size = int(getattr(self.encoder, "num_neurons", self.cfg.num_neurons))
        if int(getattr(memory, "input_size", _input_size)) != _input_size:
            raise ValueError(
                f"memory.input_size={getattr(memory, 'input_size', None)} 与编码器输出"
                f" {_input_size} 不一致"
            )

        self.absolute_threshold = True
        self._encoded_span_map: OrderedDict[Tuple[int, int], List[int]] = OrderedDict()
        if bool(self.cfg.enable_kv_index):
            self.memory.ensure_kv_index(self._kv_cfg())

    def _kv_cfg(self) -> KVPrototypeConfig:
        return KVPrototypeConfig(
            max_protos_per_subspan=int(self.cfg.kv_max_protos_per_subspan),
            reservoir_size=int(self.cfg.kv_reservoir_size),
            temperature=float(self.cfg.kv_temperature),
            pre_rope=bool(self.cfg.kv_pre_rope),
            seed=int(self.cfg.pulse_seed),
        )

    @property
    def _device(self) -> torch.device:
        return torch.device(self.cfg.device)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "memory": self.memory.state_dict(),

            "encoder": self.encoder.state_dict(),
        }

    def save(self, path: str) -> int:
        return int(self.memory.save(str(path), encoder=self.encoder.config_fingerprint()))

    def compact(self, path: Optional[str] = None) -> Dict[str, int]:
        return self.memory.compact(path=path, encoder=self.encoder.config_fingerprint())

    def close(self) -> None:
        self.memory.close()

    def ram_bytes(self) -> int:
        return int(self.memory.ram_bytes())

    def load_state_dict(self, state: Dict[str, Any]) -> "Synaptica":
        enc_state = state["encoder"]
        self.encoder.load_state_dict(enc_state)
        self.memory.load_state_dict(state["memory"])
        v_idx = self.encoder.bind_backend(
            self.backend,
            cache_dir=self.cfg.vocab_cache_dir,
            special_token_ids=self.memory.special_token_ids,
        )
        self.memory.bind_vocab_index(v_idx, segment_tokens=int(self.encoder.segment_tokens))
        self.memory.bind_encoder(None, self.encoder.segment_shape())
        self.memory.check_encoder(self.encoder.config_fingerprint())
        if bool(self.cfg.enable_kv_index):
            self.memory.ensure_kv_index(self._kv_cfg())
        return self

    def _install_token_len_fn(self) -> None:
        if self.memory is None:
            return
        tk = getattr(self.backend, "tokenizer", None)
        dec = getattr(self.backend, "decode", None)
        if tk is None and not callable(dec):
            return
        _piece_cache: Dict[int, str] = {}
        _len_cache: Dict[int, int] = {}

        def _piece(tid: int) -> str:
            t = int(tid)
            s = _piece_cache.get(t)
            if s is None:
                if tk is not None:
                    try:
                        s = str(tk.decode([t], skip_special_tokens=False))
                    except TypeError:
                        s = str(tk.decode([t]))
                else:
                    s = str(dec([t]))
                _piece_cache[t] = s
            return s

        if tk is not None:
            def _fn(ids):
                out = []
                for i in ids:
                    t = int(i)
                    v = _len_cache.get(t)
                    if v is None:
                        v = token_effective_len(_piece(t))
                        _len_cache[t] = v
                    out.append(v)
                return out

            self.memory.token_len_fn = _fn
        self.memory.decode_piece_fn = _piece

    def _decode_ids(self, ids: Sequence[int]) -> str:
        fn = getattr(self.backend, "decode", None)
        if callable(fn):
            return str(fn(list(ids)))
        tok = getattr(self.backend, "tokenizer", None)
        if tok is not None and hasattr(tok, "decode"):
            return str(tok.decode([int(x) for x in ids], skip_special_tokens=True))
        raise RuntimeError("backend 缺少 decode(ids)，也没有带 decode 的 tokenizer")

    @torch.no_grad()
    def _segment_spans(
        self, n_tokens: int, token_embeddings: Optional[torch.Tensor] = None
    ) -> List[Span]:
        if n_tokens <= 0:
            raise ValueError("空块无法分段")
        from .segmenter import BlockSegmenter

        seg = BlockSegmenter(int(self.cfg.segment_tokens))
        n_rows = n_tokens if token_embeddings is None else token_embeddings.shape[0]
        spans = seg.spans_for_length(int(n_rows))
        if not spans:
            raise RuntimeError("分段器对非空块返回了空列表")

        if spans[0][0] != 0 or spans[-1][1] != n_tokens:
            raise RuntimeError(f"分段未覆盖 [0,{n_tokens})：{spans[:2]}…{spans[-2:]}")
        for (a0, b0), (a1, _b1) in zip(spans, spans[1:]):
            if a1 != b0:
                raise RuntimeError(f"分段不连续：段 {a0},{b0} 之后是 {a1}")
        return spans

    @torch.no_grad()
    def _encode_block(self, ids: Sequence[int], spans: Sequence[Span]) -> torch.Tensor:
        cap = int(self.encoder.segment_tokens)
        n_neu = int(self.encoder.num_neurons)
        ids_list = [int(x) for x in ids]
        for i, (a, b) in enumerate(spans):
            if int(b) - int(a) > cap:
                raise ValueError(f"第 {i} 段有 {int(b) - int(a)} 个 token，超过 segment_tokens={cap}")
        pats = torch.zeros((len(spans), n_neu), dtype=torch.float32)
        if spans:
            ptr = int(pats.untyped_storage().data_ptr())
            for i, (a, b) in enumerate(spans):
                key = (ptr, i * n_neu)
                self._encoded_span_map[key] = ids_list[int(a) : int(b)]
                self._encoded_span_map.move_to_end(key)
            while len(self._encoded_span_map) > 64:
                self._encoded_span_map.popitem(last=False)
        self._last_pattern_len = n_neu if spans else 0
        return pats

    def _select_write_bridge_slots(
        self,
        blk_ids: Sequence[int],
        prior_slots: Sequence[int],
    ) -> Tuple[List[int], List[int]]:
        if not prior_slots:
            return [], []
        prior_list = sorted(int(s) for s in prior_slots)
        prior_set = set(prior_list)
        pinned = [int(s) for s in self.cfg.pinned_slots if int(s) in prior_set]
        pinned_set = set(pinned)

        cap_total = max(0, int(self.cfg.write_bridge_slots))
        if cap_total <= 0:
            return sorted(pinned_set), []

        rem_pool = [s for s in prior_list if s not in pinned_set]
        n_tail = min(2, cap_total, len(rem_pool))
        tail_slots = rem_pool[-n_tail:] if n_tail > 0 else []
        hist_pool = rem_pool[:-n_tail] if n_tail > 0 else rem_pool
        n_sem_budget = cap_total - len(tail_slots)
        if n_sem_budget <= 0 or not hist_pool:
            return sorted(pinned_set), tail_slots

        lex = getattr(self.memory, "_lex_index", None)
        vi = getattr(self.memory, "vocab_index", None)
        if lex is None or vi is None:
            step = max(1, len(hist_pool) // n_sem_budget)
            fallback = [hist_pool[i] for i in range(0, len(hist_pool), step)][:n_sem_budget]
            return sorted(pinned_set | set(fallback)), tail_slots

        self.memory._ensure_indexed(hist_pool)
        vm_blk = self.memory.token_valid_mask(blk_ids)
        uniq_q = {int(blk_ids[i]) for i in range(len(blk_ids)) if bool(vm_blk[i])}
        hist_set = set(hist_pool)
        overlap_scores: Dict[int, float] = {}
        v_size = int(vi.vocab_size)
        gates = vi.gates
        for tid in uniq_q:
            if not (0 <= tid < v_size):
                continue
            g_val = float(gates[tid].item())
            if g_val < 0.15:
                continue
            postings = lex.postings.get(tid)
            if not postings:
                continue
            w_tok = g_val * g_val
            for sl in postings:
                sl_i = int(sl)
                if sl_i in hist_set:
                    overlap_scores[sl_i] = overlap_scores.get(sl_i, 0.0) + w_tok

        if not overlap_scores:
            return sorted(pinned_set), tail_slots

        n_h = len(hist_pool)
        c1 = n_h // 3
        c2 = (2 * n_h) // 3
        horizons = [hist_pool[c2:], hist_pool[c1:c2], hist_pool[:c1]]
        base_q = n_sem_budget // 3
        rem_q = n_sem_budget % 3
        quotas = [base_q + (1 if i < rem_q else 0) for i in range(3)]

        picked_sem: List[int] = list(pinned)
        for h_slots, q_h in zip(horizons, quotas):
            if q_h <= 0 or not h_slots:
                continue
            cands = [(s, overlap_scores.get(s, 0.0)) for s in h_slots if overlap_scores.get(s, 0.0) > 0.0]
            cands.sort(key=lambda kv: (-kv[1], -kv[0]))
            got = 0
            for sl, _sc in cands:
                if any(abs(sl - ps) <= 1 for ps in picked_sem) or any(abs(sl - ts) <= 1 for ts in tail_slots):
                    continue
                picked_sem.append(sl)
                got += 1
                if got >= q_h:
                    break

        if len(picked_sem) - len(pinned) < n_sem_budget:
            need_more = n_sem_budget - (len(picked_sem) - len(pinned))
            all_cands = sorted(overlap_scores.items(), key=lambda kv: (-kv[1], -kv[0]))
            for sl, _sc in all_cands:
                if need_more <= 0:
                    break
                if sl in picked_sem or any(abs(sl - ps) <= 1 for ps in picked_sem) or any(abs(sl - ts) <= 1 for ts in tail_slots):
                    continue
                picked_sem.append(sl)
                need_more -= 1

        return sorted(set(picked_sem)), tail_slots

    def _ref_recall_block(
        self,
        spots: Sequence[Dict[str, Any]],
        prior_slots: Sequence[int],
        slot_upper_bound: Optional[int] = None,
        *,
        kv_query_ids: Optional[Sequence[int]] = None,
    ) -> Tuple[List[int], int, List[Dict[str, Any]]]:
        if not prior_slots:
            return [], 0, []
        eff_steps = int(self.cfg.seq_steps)
        if eff_steps > 0 and int(self.memory.num_laterals_edges) == 0:
            eff_steps = 0
        matcher = self.seq_matcher
        scored: Dict[int, float] = {}
        details: List[Dict[str, Any]] = []
        n_q = 0

        _prior_set = {int(x) for x in prior_slots}
        use_sub_kwta = bool(self.cfg.subspan_routing)
        eff_anchor_k = int(self.cfg.ref_anchor_k)
        if bool(self.cfg.enable_kv_index) and self.memory.kv_index is not None and self.memory.kv_index.num_prototypes > 0:
            eff_anchor_k = min(eff_anchor_k, 4)

        for sp in spots:
            _q_ids = sp.get("token_ids")
            if _q_ids is None:
                _tok_v = sp.get("tokens")
                if isinstance(_tok_v, torch.Tensor) and _tok_v.numel() > 0:
                    _q_ids = self._encoded_span_map.get(
                        (int(_tok_v.untyped_storage().data_ptr()), int(_tok_v.storage_offset()))
                    )
            _q_freq = sp.get("freq")
            if _q_freq is None and _q_ids is not None:
                _q_freq = self.memory.token_lens(_q_ids)
                if callable(getattr(self.memory, "token_mask_fn", None)):
                    _vm = self.memory.token_valid_mask(_q_ids)
                    _q_freq = _q_freq.masked_fill(~torch.from_numpy(_vm), 0.0)
            if _q_freq is not None:
                _nv_sp = sp.get("n_valid")
                _qf_chk = _q_freq if _nv_sp is None else _q_freq[: max(0, int(_nv_sp))]
                if not bool((_qf_chk > 0).any()):
                    continue

            n_q += 1
            _hint: Optional[int] = None
            if _q_ids is not None:
                _s = self.memory.find_by_ids(_q_ids)
                if _s is not None and int(_s) in _prior_set:
                    _hint = int(_s)

            res = self.memory.ref_recall(
                sp.get("tokens"),
                matcher=matcher,
                query_ids=_q_ids,
                query_freq=_q_freq,
                scope=prior_slots,
                steps=eff_steps,
                query_slot_hint=_hint,
                slot_upper_bound=slot_upper_bound,
                gate_keep=float(self.cfg.graph_gate_keep),
                query_valid=sp.get("n_valid"),
                ref_anchor_k=eff_anchor_k,
                subspan_kwta=use_sub_kwta,
                kwta_schedule=self.cfg.kwta_schedule,
            )
            details.append(res)
            for slot, sc in (res.get("scores") or {}).items():
                scored[int(slot)] = max(scored.get(int(slot), float("-inf")), float(sc))
            for slot in res.get("recalled") or []:
                scored.setdefault(int(slot), 0.0)

        kv_idx = self.memory.kv_index
        if (
            bool(self.cfg.enable_kv_index)
            and kv_idx is not None
            and kv_idx.num_prototypes > 0
            and kv_query_ids
        ):
            q_seq = [int(x) for x in kv_query_ids[-256:]]
            q_vm = self.memory.token_valid_mask(q_seq).tolist()
            if any(q_vm):
                q_tensor = capture_query_q(
                    self.backend,
                    torch.tensor([q_seq], dtype=torch.long),
                    int(self.layer),
                    pre_rope=bool(self.cfg.kv_pre_rope),
                    token_valid_mask=q_vm,
                    row_block=int(self.cfg.attn_block),
                )
                if q_tensor is not None and q_tensor.numel() > 0:
                    kv_out = kv_idx.score_query(
                        q_tensor,
                        allowed_slots=_prior_set,
                        slot_upper_bound=slot_upper_bound,
                        top_k=int(self.cfg.kv_anchor_k),
                        min_slot_gap=int(self.cfg.kv_min_slot_gap),
                        device=self._device,
                    )
                    kv_ancs = kv_out.get("anchors") or []
                    if kv_ancs:
                        kv_seeds = [int(a[0]) for a in kv_ancs]
                        kv_masks = {int(a[0]): int(a[1]) for a in kv_ancs}
                        kv_scores = {int(a[0]): float(a[2]) for a in kv_ancs}
                        kv_caps = list(self.cfg.kv_kwta_schedule) if eff_steps > 0 else []
                        kv_rec, kv_all_sc, _, kv_edges = self.memory.recall_subspan_kwta(
                            seed_slots=kv_seeds,
                            seed_masks=kv_masks,
                            seed_scores=kv_scores,
                            hop_caps=kv_caps,
                            slot_upper_bound=slot_upper_bound,
                            allowed_slots=_prior_set,
                            exclude_fired=set(scored.keys()) - set(kv_seeds),
                        )
                        for sl in kv_rec:
                            sc_v = float(kv_all_sc.get(sl, 0.0))
                            scored[int(sl)] = max(scored.get(int(sl), float("-inf")), sc_v)
                        details.append({
                            "anchors": [(int(a[0]), float(a[2])) for a in kv_ancs],
                            "used_carriers": list(kv_rec),
                            "recalled": list(kv_rec),
                            "scores": kv_all_sc,
                            "audit": {"traversed_edges": kv_edges, "source": "kv_index"},
                        })

        nb_rad = int(getattr(self.cfg, "recall_neighbor_radius", 0))
        if nb_rad > 0 and scored:
            base_slots = sorted(scored)
            nb_edges: List[List[Any]] = []
            ub = int(slot_upper_bound) if slot_upper_bound is not None else None
            for s in base_slots:
                for off in range(-nb_rad, nb_rad + 1):
                    if off == 0:
                        continue
                    nb = int(s) + off
                    if nb in scored or nb not in _prior_set:
                        continue
                    if ub is not None and nb >= ub:
                        continue
                    scored[nb] = 0.0
                    nb_edges.append([int(s), int(nb), 0.0, "neighbor"])
            if nb_edges:
                if not details:
                    details.append({"audit": {"traversed_edges": nb_edges}})
                else:
                    audit = details[-1].setdefault("audit", {})
                    audit.setdefault("traversed_edges", []).extend(nb_edges)
        return sorted(scored), n_q, details

    @torch.no_grad()
    def _tree_parents(self, edges, S):
        rank = _TREE_STAGE_RANK
        par = {}
        for e in edges or ():
            try:
                src, dest, w = int(e[0]), int(e[1]), float(e[2])
                stage = str(e[3]) if len(e) > 3 else "carrier"
            except (TypeError, ValueError, IndexError):
                continue
            if src not in S or dest not in S or src == dest:
                continue
            r = rank.get(stage, 0)
            cur = par.get(dest)
            if (cur is None or r > cur[0] or (r == cur[0] and w > cur[1])
                    or (r == cur[0] and w == cur[1] and src < cur[2])):
                par[dest] = (r, w, src, stage)
        return {k: (v[2], v[3]) for k, v in par.items()}

    def _tree_order(self, recalled, edges):
        S = {int(x) for x in recalled}
        parent = self._tree_parents(edges, S)
        slots = sorted(S)

        done = set()
        for start in slots:
            path, position = [], {}
            x = start
            while x in parent and x not in done:
                if x in position:
                    cyc = path[position[x]:]
                    cut = next((c for c in cyc if parent[c][1] == "q1"), None)
                    if cut is None:
                        cut = max(cyc)
                    del parent[cut]
                    break
                position[x] = len(path)
                path.append(x)
                x = parent[x][0]
            done.update(path)

        children: Dict[int, List[int]] = {}
        roots: List[int] = []
        for slot in slots:
            if slot in parent:
                children.setdefault(parent[slot][0], []).append(slot)
            else:
                roots.append(slot)
        order: List[int] = []
        depth_of: Dict[int, int] = {}
        stack = [(root, 0) for root in reversed(roots)]
        while stack:
            node, depth = stack.pop()
            order.append(node)
            depth_of[node] = depth
            stack.extend((child, depth + 1) for child in reversed(children.get(node, ())))
        return order, depth_of

    def _tree_merge_adjacent(self, order, depth_of, parent):

        runs = []
        for x in sorted(int(v) for v in depth_of):
            if runs and x == runs[-1][-1] + 1:
                runs[-1].append(x)
            else:
                runs.append([x])

        groups = []
        for run in runs:

            cur = [run[0]]
            for x in run[1:]:
                px = parent.get(x)
                prev = cur[-1]
                pprev = parent.get(prev)
                same_parent = (px is not None and pprev is not None
                               and px == pprev)
                parent_child = ((px is not None and px == prev)
                                or (pprev is not None and pprev == x))
                neighbor_link = ((px is not None and px == (prev, "neighbor"))
                                 or (pprev is not None and pprev == (x, "neighbor")))
                if same_parent or parent_child or neighbor_link:
                    cur.append(x)
                else:
                    groups.append(cur)
                    cur = [x]
            groups.append(cur)

        pos = {int(x): i for i, x in enumerate(order)}
        groups.sort(key=lambda g: min(pos.get(int(x), 10 ** 9) for x in g))
        order2, depth2 = [], {}
        for g in groups:
            d = min(int(depth_of.get(int(x), 0)) for x in g)
            for x in g:
                order2.append(int(x))
                depth2[int(x)] = d
        return order2, depth2, groups

    def _assemble_prefix(
        self, recalled: Sequence[int], edges: Optional[Sequence[Sequence[float]]] = None
    ) -> Dict[str, Any]:
        recalled, _depth_of = self._tree_order(recalled, edges)

        _par = self._tree_parents(edges, set(int(x) for x in recalled))
        recalled, _depth_of, _groups = self._tree_merge_adjacent(
            recalled, _depth_of, _par)
        _indent_cache: Dict[int, List[int]] = {}
        prefix_ids: List[int] = []
        prefix_spans: List[Span] = []
        used: List[int] = []
        dropped = 0
        for slot in recalled:

            payload = self.memory.segment_token_ids(slot)
            if payload is None:

                continue
            if not isinstance(payload, list):

                raise RuntimeError(
                    f"槽 {int(slot)} 的内容类型为 {type(payload).__name__}，应为 list[int]"
                )
            if not payload:

                raise RuntimeError(f"槽 {int(slot)} 的 payload 为空")
            sub = [int(x) for x in payload]
            _d = int(_depth_of.get(int(slot), 0))
            _ind = _indent_cache.get(_d)
            if _ind is None:

                _ind = [int(x) for x in self.backend.tokenize("\n" + "  " * _d)]
                _indent_cache[_d] = _ind

            a = len(prefix_ids)
            prefix_ids.extend(_ind)
            prefix_ids.extend(sub)
            prefix_spans.append((a, len(prefix_ids)))
            used.append(int(slot))
        return {
            "ids": prefix_ids,
            "spans": prefix_spans,
            "used": used,
            "dropped": dropped,
        }

    @torch.no_grad()
    def _forward(
        self,
        ids: Sequence[int],
        spans: Sequence[Span],
        *,
        capture_attention: bool,
        slot_index: Optional[Sequence[int]] = None,
        n_prefix_slots: int = 0,
        n_sem_prefix_slots: int = 0,
        collect_kv_new_slots: bool = False,
    ) -> Tuple[torch.Tensor, Optional[AttentionGraph]]:
        self.forward_count += 1
        if type(self).forward_hook is not None:
            type(self).forward_hook()
        ids_list = [int(x) for x in ids]
        ids_t = torch.tensor(ids_list, dtype=torch.long)

        if not capture_attention:
            h = capture_hidden_only(self.backend, ids_t, int(self.layer))
            return h, None

        capture = self.backend.truncated_hidden_attn
        try:
            sig_params = signature(capture).parameters
            supports_legacy_capture = "chunked" in sig_params
            accepts_var_kw = any(p.kind == Parameter.VAR_KEYWORD for p in sig_params.values())
            accepts_subspan_kw = ("sub_spans" in sig_params) or accepts_var_kw
        except (TypeError, ValueError):
            supports_legacy_capture = False
            accepts_subspan_kw = False

        use_sub = bool(self.cfg.subspan_routing) and accepts_subspan_kw
        _k = int(self.cfg.graph_out_degree)
        cfg = AttentionGraphConfig(
            max_in_degree=int(self.cfg.graph_max_in_degree),
            pos_debias=float(self.cfg.graph_pos_debias),
            out_degree=_k,
            causal=bool(self.cfg.graph_causal),
            sym_debias=bool(self.cfg.graph_sym_debias),
            mutual_boost=float(self.cfg.graph_mutual_boost),
            subspan_routing=use_sub,
            renyi_alpha=float(self.cfg.renyi_alpha),
            sub_out_degree=int(self.cfg.sub_out_degree),
            sub_max_in_degree=int(self.cfg.sub_max_in_degree),
            n_prefix_slots=int(n_prefix_slots),
            n_sem_prefix_slots=int(n_sem_prefix_slots),
        )

        sub_spans: Optional[List[Span]] = None
        sub_owners: Optional[List[int]] = None
        sub_bits: Optional[List[int]] = None
        sub_gslots: Optional[List[int]] = None
        keep_new_sub: Optional[List[bool]] = None
        tok_vm: Optional[List[bool]] = None
        kv_collector: Optional[KVLayerCollector] = None

        if use_sub or (collect_kv_new_slots and bool(self.cfg.enable_kv_index)):
            sub_spans = []
            sub_owners = []
            sub_bits = []
            sub_gslots = []
            keep_new_sub = []
            tok_vm = [False] * len(ids_list)
            for loc_i, (a, b) in enumerate(spans):
                a_i, b_i = int(a), int(b)
                seg_slice = ids_list[a_i:b_i]
                seg_vm = self.memory.token_valid_mask(seg_slice)
                for j, v_b in enumerate(seg_vm.tolist()):
                    tok_vm[a_i + j] = bool(v_b)
                g_sl = int(slot_index[loc_i]) if slot_index is not None and loc_i < len(slot_index) else loc_i
                if slot_index is not None and loc_i < len(slot_index) and self.memory.has_slot(g_sl) and len(seg_slice) == len(self.memory.segment_token_ids(g_sl) or ()):
                    loc_subs = self.memory.slot_subspans(g_sl)
                else:
                    from .segmenter import partition_slot_subspans
                    loc_subs = partition_slot_subspans(
                        seg_slice,
                        valid_mask=seg_vm,
                        decode_piece=getattr(self.memory, "decode_piece_fn", None),
                        pad_token_id=self.memory.pad_token_id,
                    )
                if not loc_subs:
                    loc_subs = [(0, b_i - a_i)]
                for bit_idx, (sa, sb) in enumerate(loc_subs):
                    sub_spans.append((a_i + int(sa), a_i + int(sb)))
                    sub_owners.append(loc_i)
                    sub_bits.append(bit_idx)
                    sub_gslots.append(g_sl)
                    keep_new_sub.append(loc_i >= int(n_prefix_slots))

            if collect_kv_new_slots and bool(self.cfg.enable_kv_index) and accepts_subspan_kw:
                kv_collector = KVLayerCollector(
                    pre_rope=bool(self.cfg.kv_pre_rope),
                    mode="subspans",
                    sub_spans=sub_spans,
                    sub_global_slots=sub_gslots,
                    sub_bits=sub_bits,
                    keep_sub_mask=keep_new_sub,
                    token_valid_mask=tok_vm,
                    max_protos_per_subspan=int(self.cfg.kv_max_protos_per_subspan),
                )

        capture_options: Dict[str, Any] = {"row_block": int(self.cfg.attn_block)}
        if use_sub:
            capture_options.update({
                "sub_spans": sub_spans,
                "sub_owners": sub_owners,
                "sub_bits": sub_bits,
                "token_valid_mask": tok_vm,
                "kv_collector": kv_collector,
            })
        elif kv_collector is not None and accepts_subspan_kw:
            capture_options["kv_collector"] = kv_collector

        if (
            supports_legacy_capture
            and not bool(self.cfg.subspan_routing)
            and kv_collector is None
            and bool(self.cfg.graph_causal)
            and not bool(self.cfg.graph_sym_debias)
            and float(self.cfg.graph_mutual_boost) == 0.0
        ):
            try:
                from src.ann.attention_graph import AttentionGraphConfig as LegacyGraphConfig
            except ModuleNotFoundError as exc:
                if exc.name not in {"src", "src.ann", "src.ann.attention_graph"}:
                    raise
                capture_options = {"chunked": True, **capture_options}
            else:
                _mm = max(1, len(spans))
                cfg = LegacyGraphConfig(
                    direction="causal",
                    drop_self_edges=True,
                    attn_layer=int(self.layer),
                    head_reduce="mean",
                    aggregate="tokensum",
                    symmetrize=True,
                    max_in_degree=cfg.max_in_degree,
                    pos_debias=cfg.pos_debias,
                    threshold_mode="topk" if _k > 0 else "rel",
                    out_degree=_k,
                    quantile=(0.0 if (_k <= 0 or _mm <= 1) else
                              min(1.0, max(0.0, 1.0 - min(_k, _mm - 1) / float(_mm)))),
                    chunked=True,
                    chunk_block=capture_options["row_block"],
                )
                capture_options = {"chunked": True}
        out = capture(
            ids_t,
            int(self.layer),
            attention_mask=None,
            spans=list(spans),
            attn_cfg=cfg,
            **capture_options,
        )
        if not isinstance(out, (tuple, list)) or len(out) < 2:
            raise RuntimeError(f"truncated_hidden_attn 应返回 (隐状态, 段级图)，收到 {type(out).__name__}")
        h, graph = out[0], out[1]
        if kv_collector is not None and kv_collector.extracted_subspans:
            kv_idx = self.memory.ensure_kv_index(self._kv_cfg())
            kv_idx.ingest_extracted(kv_collector.extracted_subspans)
        return h, graph

    @torch.no_grad()
    def _init_edges(
        self,
        graph: AttentionGraph,
        spans: Sequence[Span],
        slot_index: Sequence[int],
        prefix_len: int,
    ) -> Tuple[int, int, int]:
        slot_index = [int(s) for s in slot_index]
        if len(slot_index) != len(spans):
            raise ValueError(f"slot_index 长度 {len(slot_index)} 与段数 {len(spans)} 不一致")

        n_new, n_cross = self.memory.attention_marge_laterals(
            graph, slot_index=slot_index, prefix_len=int(prefix_len)
        )
        try:
            _u: dict = {}

            _rp0 = (getattr(graph, "meta", None) or {}).get("raw_pairs") or {}
            for (_a0, _t0), _w0 in _rp0.items():
                _g = int(slot_index[int(_t0)])
                _wf = float(_w0)
                if _wf > _u.get(_g, 0.0):
                    _u[_g] = _wf

            if _u:
                self.memory.note_attention_u(_u)
        except Exception:
            pass

        n_neg = 0
        if float(self.memory.lateral_cfg.neg_gain) > 0.0:
            _rows: Dict[int, List[Tuple[int, float]]] = {}

            _rp = (getattr(graph, "meta", None) or {}).get("raw_pairs") or {}
            for (_a, _t), _w in _rp.items():
                _rows.setdefault(int(_a), []).append((int(_t), float(_w)))

            _gg = float(self.memory.lateral_cfg.neg_gain)
            _gd: List[int] = []
            _gs: List[int] = []
            _gv: List[float] = []

            for _a, _lst in _rows.items():
                if len(_lst) < 2:
                    continue
                _lst.sort(key=lambda t: -t[1])
                _w1 = float(_lst[0][1])
                if _w1 <= 0.0:
                    continue
                _ga = int(slot_index[int(_a)])
                for _t, _w in _lst[1:]:
                    _dif = (_w1 - float(_w)) / _w1
                    if _dif <= 0.0:
                        continue
                    _gt = int(slot_index[int(_t)])
                    _gd.extend([_gt, _ga])
                    _gs.extend([_ga, _gt])
                    _gv.extend([-_gg * _dif, -_gg * _dif])
            if _gd:
                _lat = self.memory.node.lateral
                _lat._neg_merge_add(
                    torch.as_tensor(_gd, dtype=torch.long, device=_lat.device),
                    torch.as_tensor(_gs, dtype=torch.long, device=_lat.device),
                    torch.as_tensor(_gv, dtype=torch.float32, device=_lat.device),
                )
            n_neg = len(_gd)
        return n_new, n_cross, n_neg

    @torch.no_grad()
    def _decode_learn(
        self,
        ask: AskResult,
        *,
        prompt_ids: Sequence[int],
        gen_ids: Sequence[int],
        prefix_spans: Sequence[Span],
        prefix_slots: Sequence[int],
        carriers: Sequence[int],
        block_slots: Sequence[int] = (),
    ) -> None:
        if not gen_ids:
            return
        slots = [int(x) for x in prefix_slots]
        if len(slots) != len(prefix_spans):
            raise RuntimeError(f"前缀段数 {len(prefix_spans)} 与槽号数 {len(slots)} 不一致")

        carriers = sorted(
            {int(c) for c in carriers}
        )

        block_spans = list(getattr(ask, "block_spans", None) or [])
        b_slots = [int(s) for s in block_slots]
        if len(b_slots) != len(block_spans):
            raise RuntimeError(f"块内段数 {len(block_spans)} 与槽号数 {len(b_slots)} 不一致")
        items: List[Tuple[int, Span]] = [
            (int(slots[i]), (int(sp[0]), int(sp[1])) if sp is not None else None)
            for i, sp in enumerate(prefix_spans)
        ] + [
            (int(b_slots[i]), (int(sp[0]), int(sp[1])) if sp is not None else None)
            for i, sp in enumerate(block_spans)
        ]

        query_slots = list(ask.question_slots or [])
        sc = self.gen_attn_reward(
            prompt_ids=list(prompt_ids),
            gen_ids=list(gen_ids),
            items=items,
            exclude=query_slots,
        )
        ask.attention_cut = float(sc.cut)
        ask.n_rewarded = int(sc.n_attended)
        ask.n_penalized = int(len(sc.u) - sc.n_attended)

        u_slot: Dict[int, float] = {int(k): float(v) for k, v in sc.u.items()}

        attended = [s for s, v in u_slot.items() if v >= float(sc.cut)]
        unattended = [s for s, v in u_slot.items() if v < float(sc.cut)]
        ask.n_rewarded = len(attended)
        ask.n_penalized = len(unattended)
        if not u_slot:
            return

        if attended:
            attended_set = set(attended)
            att_local = [s for s in b_slots if s in attended_set]
            d_b, s_b = [], []
            for q_slot in b_slots:
                for ref_slot in att_local:
                    if int(ref_slot) == int(q_slot):
                        continue
                    if int(ref_slot) < int(q_slot):
                        d_b.append(int(q_slot))
                        s_b.append(int(ref_slot))
            if d_b:
                n_blk = int(
                    self.memory.add_laterals(
                        d_b, s_b, [float(self.memory.lateral_cfg.alpha)] * len(d_b)
                    )
                )
                ask.n_created_intra = int(n_blk)

        if attended and carriers:
            q_slots = [int(s) for s in (ask.question_slots or [])]
            if q_slots:
                ex = set(
                    zip(
                        self.memory.laterals_index[1].tolist(),
                        self.memory.laterals_index[0].tolist(),
                    )
                )
                d_new: List[int] = []
                s_new: List[int] = []
                v_new: List[float] = []

                def _add(dd: int, ss: int) -> None:
                    if dd == ss or (dd, ss) in ex:
                        return
                    ex.add((dd, ss))
                    d_new.append(int(dd))
                    s_new.append(int(ss))
                    v_new.append(float(self.memory.lateral_cfg.alpha))

                for a1 in carriers:
                    for q in q_slots:
                        _add(q, a1)

                for q in q_slots:
                    for q1 in attended:
                        _add(q1, q)
                if d_new:
                    ask.n_created = int(self.memory.add_laterals(d_new, s_new, v_new))

        if float(self.memory.lateral_cfg.neg_gain) > 0.0 and u_slot:
            ask.n_neg_new = int(
                self.memory.add_negative_laterals(
                    u_slot, exclude=list(ask.question_slots or []),

                    max_per_dest=int(self.cfg.graph_out_degree),
                )
            )

        edges = self.memory.walked_laterals()
        mod = {int(s): float(v) - float(sc.cut) for s, v in u_slot.items()}
        st = self.memory.modulate_laterals(edges, mod)
        ask.n_dropped = int(st.get("n_dropped", 0))

    @torch.no_grad()
    def _store_gen_segments(self, ask: AskResult, gen_ids: Sequence[int]) -> None:
        ids = [int(x) for x in gen_ids]
        if not ids:
            return
        seg = int(self.encoder.segment_tokens)
        n_full = len(ids) // seg
        if n_full <= 0:
            return
        covered = ids[: n_full * seg]
        spans = self._segment_spans(len(covered))
        new_slots = [
            int(self.memory.store(tuple(int(x) for x in covered[a:b]), None))
            for a, b in spans
        ]

        anchor: Optional[int] = None
        if ask.question_slots:
            anchor = int(ask.question_slots[-1])
        else:
            blk_slots = [
                int(s) for s in (getattr(ask.block, "slots", None) or [])
            ]
            if blk_slots:
                anchor = int(blk_slots[-1])
        d_chain: List[int] = []
        s_chain: List[int] = []
        prev = anchor
        for slot in new_slots:
            if prev is not None and int(prev) != int(slot):
                d_chain.append(int(slot))
                s_chain.append(int(prev))
            prev = int(slot)
        if d_chain:
            self.memory.add_laterals(
                d_chain,
                s_chain,
                [float(self.memory.lateral_cfg.alpha)] * len(d_chain),
            )

    def run(
        self,
        ids: Sequence[int],
        *,
        mode: Literal["write", "qa"] = None,
        question: Optional[Sequence[int]] = None,
        question_span: Optional[Span] = None,
        system: Optional[str] = None,
    ) -> RunResult:
        return self._run_inner(
            ids, mode=mode, question=question, question_span=question_span,
            system=system,
        )

    def _run_inner(
        self,
        ids: Sequence[int],
        *,
        mode: Literal["write", "qa"] = None,
        question: Optional[Sequence[int]] = None,
        question_span: Optional[Span] = None,
        system: Optional[str] = None,
    ) -> RunResult:
        mode = str(mode)
        if mode not in ("write", "qa"):
            raise ValueError(f"mode 必须是 'write' | 'qa'，收到 {mode!r}")
        ids = [int(x) for x in ids]
        if not ids:
            raise ValueError("输入为空")

        blocks, leftover = self._split_blocks(ids)

        n_pad_tail = 0
        if leftover:
            pad_id = self.backend.pad_token_id
            step = int(self.cfg.segment_tokens)
            n_pad_tail = -len(leftover) % step
            tail = list(leftover) + [int(pad_id)] * n_pad_tail
            blocks = list(blocks) + [
                tail[i:i + step] for i in range(0, len(tail), step)
            ]
            leftover = []

        out: List[BlockResult] = []
        ask_res: Optional[AskResult] = None

        _stored = [int(x) for x in self.memory.stored_slots()]
        _slot_floor = (max(_stored) + 1) if _stored else 0
        q_clean = [int(x) for x in question] if question is not None else None
        for k, blk in enumerate(blocks):

            is_qa_block = (mode == "qa") and (k == len(blocks) - 1)
            r, _pfx = self._run_block(
                k,
                blk,
                is_qa_block=is_qa_block,
                recall_slot_floor=int(_slot_floor),
                question=q_clean if is_qa_block else None,
            )
            out.append(r)
            if is_qa_block:
                ask_res = self._run_ask(
                    k,
                    blk,
                    r,
                    question=(
                        [int(x) for x in question] if question is not None else None
                    ),
                    question_span=question_span,
                    system=system,
                    prefix_slots=_pfx["slots"],
                    prefix_edges=_pfx["edges"],
                    carriers=_pfx["carriers"],
                )
        return RunResult(blocks=out, ask=ask_res, argv_mode=mode, leftover=leftover,
                         n_pad_tail=int(n_pad_tail))

    def write(self, ids: Sequence[int]) -> RunResult:
        return self.run(ids, mode="write")

    def ask(self, ids: Sequence[int], **kw: Any) -> AskResult:
        res = self.run(ids, mode="qa", **kw)
        if res.ask is None:
            raise RuntimeError("问答未产出结果")
        return res.ask

    def _split_blocks(
        self, ids: Sequence[int]
    ) -> Tuple[List[List[int]], List[int]]:
        W = max(1, int(self.cfg.block_tokens))
        S = max(1, int(self.cfg.segment_tokens))
        n = len(ids)

        size = W if W < S else W - W % S
        full_end = n - n % size
        out = [list(ids[pos:pos + size]) for pos in range(0, full_end, size)]
        rest = list(ids[full_end:])

        if rest and S < size:
            m = (len(rest) // S) * S
            if m > 0:
                out.append(rest[:m])
                rest = rest[m:]
        return out, rest

    def _run_block(
        self,
        index: int,
        blk: Sequence[int],
        *,
        is_qa_block: bool = False,
        recall_slot_floor: int = 0,
        question: Optional[Sequence[int]] = None,
    ) -> Tuple[BlockResult, Dict[str, Any]]:
        r = BlockResult(index=int(index), n_tokens=len(blk))
        blk = list(blk)

        spans = self._segment_spans(len(blk))
        r.spans = list(spans)

        prior_slots = self.memory.stored_slots()

        _floor_eff = int(recall_slot_floor)
        if is_qa_block and int(_floor_eff) > 0:
            prior_slots = [int(s) for s in prior_slots if int(s) < int(_floor_eff)]

        recalled: List[int] = []
        n_q = 0
        details: List[Dict[str, Any]] = []
        _edges_w: List[Any] = []
        _carriers: List[int] = []
        n_sem_pre = 0

        if is_qa_block:
            _pid = getattr(self.backend, "pad_token_id", None)
            _pid = int(_pid) if _pid is not None else None

            spots = []
            for i in range(len(spans)):
                _a, _b = int(spans[i][0]), int(spans[i][1])
                _seg_ids = blk[_a:_b]
                _nv: Optional[int] = (
                    int(sum(1 for _v in _seg_ids if int(_v) != int(_pid)))
                    if _pid is not None else None)
                spots.append({
                    "tokens": None,
                    "n_valid": _nv,
                    "token_ids": _seg_ids,
                })

            if question:
                kv_q_ids = [int(x) for x in question if _pid is None or int(x) != _pid]
            else:
                kv_q_ids = [int(x) for x in blk if _pid is None or int(x) != _pid]

            recalled, n_q, details = self._ref_recall_block(
                spots,
                prior_slots,
                slot_upper_bound=(int(_floor_eff) if int(_floor_eff) > 0 else None),
                kv_query_ids=kv_q_ids,
            )
            r.recalled = list(recalled)
            r.n_recall_queries = int(n_q)

            _edges_w = [e for d in details
                        for e in (((d or {}).get("audit") or {}).get("traversed_edges") or [])]
            pre = self._assemble_prefix(recalled, edges=_edges_w)
            r.prefix_tokens = len(pre["ids"])
            r.prefix_dropped = int(pre["dropped"])
            _carriers = sorted(
                {int(c) for res in details for c in (res.get("used_carriers") or [])}
            )
            prefix_ids_raw = list(pre["ids"])
            prefix_spans = list(pre["spans"])
            prefix_slots = [int(s) for s in pre["used"]]
        else:
            sem_br, tail_br = self._select_write_bridge_slots(blk, prior_slots)
            prefix_ids_raw = []
            prefix_spans = []
            prefix_slots = []
            for s in sem_br:
                pay = self.memory.segment_token_ids(s)
                if not pay:
                    continue
                a0 = len(prefix_ids_raw)
                prefix_ids_raw.extend(int(x) for x in pay)
                prefix_spans.append((a0, len(prefix_ids_raw)))
                prefix_slots.append(int(s))
            n_sem_pre = len(prefix_slots)
            for s in tail_br:
                pay = self.memory.segment_token_ids(s)
                if not pay:
                    continue
                a0 = len(prefix_ids_raw)
                prefix_ids_raw.extend(int(x) for x in pay)
                prefix_spans.append((a0, len(prefix_ids_raw)))
                prefix_slots.append(int(s))
            r.recalled = list(prefix_slots)
            r.n_recall_queries = 0
            r.prefix_tokens = len(prefix_ids_raw)
            r.prefix_dropped = 0

        p = len(prefix_ids_raw)
        ids2 = prefix_ids_raw + blk
        _pre_spans = [(int(a), int(b)) for (a, b) in prefix_spans]
        _blk_spans = [(int(a) + p, int(b) + p) for (a, b) in spans]
        spans_eff = _pre_spans + _blk_spans

        self.memory.ensure_slots(int(self.memory.num_slots) + len(spans))
        new_slots: List[int] = [
            int(self.memory.store(tuple(int(x) for x in blk[a:b]), None))
            for a, b in spans
        ]
        r.write_stats = [
            WriteStats(
                index=int(s),
                reward=1.0,
                repeats=1,
                eligibility_norm=0.0,
                delta_abs_mean=0.0,
            )
            for s in new_slots
        ]
        r.slots = [int(s.index) for s in r.write_stats]
        slot_index = list(prefix_slots) + list(r.slots)

        graph: Optional[AttentionGraph] = None
        if not (is_qa_block and bool(self.cfg.skip_qa_forward)):
            _h, graph = self._forward(
                ids2,
                spans_eff,
                capture_attention=bool(not is_qa_block),
                slot_index=slot_index,
                n_prefix_slots=len(prefix_spans),
                n_sem_prefix_slots=n_sem_pre,
                collect_kv_new_slots=bool(not is_qa_block),
            )
            r.forward_count = 1

        n_new = n_cross = n_neg = 0
        if not is_qa_block and graph is not None:
            n_new, n_cross, n_neg = self._init_edges(
                graph, spans_eff, slot_index, prefix_len=len(prefix_spans)
            )

        r.edges_new = int(n_new)
        r.edges_cross = int(n_cross)
        r.n_neg_init = int(n_neg)
        r.edges_after = int(self.memory.num_laterals_edges)
        return r, {
            "slots": prefix_slots,
            "edges": _edges_w,
            "carriers": _carriers,
        }

    def _run_ask(
        self,
        index: int,
        blk: Sequence[int],
        r: BlockResult,
        *,
        question: Optional[Sequence[int]],
        question_span: Optional[Span],
        system: Optional[str],
        prefix_slots: Sequence[int],
        prefix_edges: Sequence[Sequence[float]],
        carriers: Sequence[int],
    ) -> AskResult:
        ask = AskResult(block=r, question_span=question_span, recalled=list(r.recalled))

        pre = self._assemble_prefix(prefix_slots, edges=prefix_edges)

        prefix_slots = [int(s) for s in pre["used"]]

        if r.slots:
            ask.question_slots = [int(r.slots[-1])]

        if not callable(getattr(self.backend, "chat_frame_ids", None)):

            raise RuntimeError(
                f"backend={type(self.backend).__name__} 缺少 chat_frame_ids 或 "
                f"generate_ids(prompts_are_ids=True)"
            )
        frame_pre, frame_suf, gap = self.backend.chat_frame_ids(system=system)
        prompt_ids: List[int] = list(frame_pre)

        prefix_spans: List[Span] = []
        for a0, b0 in pre["spans"]:
            a = len(prompt_ids)
            prompt_ids.extend(int(x) for x in pre["ids"][a0:b0])
            prefix_spans.append((a, len(prompt_ids)))
        if pre["ids"] and blk:
            prompt_ids.extend(gap)
        block_start = len(prompt_ids)
        prompt_ids.extend(int(x) for x in blk)

        block_spans: List[Span] = []
        _seg_len = int(self.encoder.segment_tokens)
        _acc = block_start
        for _i in range(len(r.spans)):
            _a = _acc
            _b = min(_acc + _seg_len, block_start + len(blk))
            if _a >= _b:
                break
            block_spans.append((_a, _b))
            _acc = _b
        q_ids: List[int] = []
        if question is not None:
            q_ids = [int(x) for x in question]
        if q_ids:
            prompt_ids.extend(gap)
            prompt_ids.extend(q_ids)
        prompt_ids.extend(frame_suf)

        ask.block_spans = list(block_spans)
        ask.context = self._decode_ids(prompt_ids)
        ask.prompt_tokens = len(prompt_ids)
        text, gen_ids = self.backend.generate_ids(
            list(prompt_ids),
            max_new_tokens=int(self.cfg.gen_max_new_tokens),
            do_sample=False,
            prompts_are_ids=True,
        )

        gen_ids = (
            list(gen_ids[0])
            if gen_ids and isinstance(gen_ids[0], (list, tuple))
            else list(gen_ids)
        )
        text = text[0] if isinstance(text, list) and text else (text or "")
        ask.generated = text
        ask.gen_tokens = len(gen_ids)

        self._store_gen_segments(ask, gen_ids)

        if gen_ids and self.gen_attn_reward is not None:

            self._decode_learn(
                ask,
                prompt_ids=prompt_ids,
                gen_ids=gen_ids,
                prefix_spans=prefix_spans,
                prefix_slots=prefix_slots,
                carriers=carriers,
                block_slots=list(r.slots),
            )
        return ask

    def reset(self) -> None:
        self.memory.node.reset()
        self.forward_count = 0

    def stats(self, result: Optional[RunResult] = None) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "slots_used": self.memory.num_segments,
            "num_slots": int(self.memory.num_slots),
            "edges": int(self.memory.num_laterals_edges),
            "mean_degree": float(self.memory.mean_laterals_slots),
            "absolute_threshold": bool(self.absolute_threshold),
            "kv_prototypes": (
                0 if self.memory.kv_index is None else int(self.memory.kv_index.num_prototypes)
            ),
        }
        if result is not None:
            out.update(
                {
                    "blocks": result.n_blocks,
                    "mode": result.argv_mode,
                    "forward_count": result.forward_count,
                    "edges_cross": result.edges_cross,
                }
            )
        return out

    def __repr__(self) -> str:
        return (
            f"Synaptica(block_tokens={self.cfg.block_tokens}, "
            f"layer={self.layer}, slots={self.memory.num_segments}, "
            f"edges={self.memory.num_laterals_edges})"
        )
