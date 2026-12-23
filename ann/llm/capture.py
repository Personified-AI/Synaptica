from __future__ import annotations

from contextlib import contextmanager
import itertools
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch
from torch import Tensor

from ..fast_attn import expand_kv_sdpa
from ..receptor import invert_rotary_pos_emb

__all__ = [
    "capture_query_receptors",
    "capture_query_receptors_batch",
    "capture_write_receptors",
    "frame_query_ids",
]

_CAPTURE_PREFIX = "synaptica_receptor_capture"
_capture_counter = itertools.count()
_MISSING = object()


def _module_layer_idx(module: Any) -> int:
    direct = getattr(module, "layer_idx", None)
    if direct is not None:
        return int(direct)
    inner = getattr(module, "self_attn", None)
    if inner is not None:
        nested = getattr(inner, "layer_idx", None)
        if nested is not None:
            return int(nested)
    return -1


def _backend_configs(backend: Any) -> List[Any]:
    cfgs: List[Any] = []
    for owner in (getattr(backend, "model", None), getattr(backend, "text_model", None)):
        c = getattr(owner, "config", None) if owner is not None else None
        if c is not None and all(c is not x for x in cfgs):
            cfgs.append(c)
        if c is not None:
            try:
                tc = c.get_text_config()
                if tc is not None and all(tc is not x for x in cfgs):
                    cfgs.append(tc)
            except Exception:
                pass
    return cfgs


def frame_query_ids(
    backend: Any,
    query_ids: Sequence[int],
    *,
    system: Optional[str] = None,
    handoff_frame: bool = True,
    enable_thinking: bool = False,
) -> Tuple[List[int], Tuple[int, int], Optional[Tuple[int, int]]]:
    q_clean = [int(x) for x in query_ids]
    if not handoff_frame or not callable(getattr(backend, "chat_frame_ids", None)):
        return q_clean, (0, len(q_clean)), None

    pre, suf, _gap = backend.chat_frame_ids(system=system, enable_thinking=enable_thinking)
    pre_l = [int(x) for x in pre]
    suf_l = [int(x) for x in suf]
    framed = pre_l + q_clean + suf_l
    u0 = len(pre_l)
    u1 = u0 + len(q_clean)
    handoff_span = (u1, len(framed)) if len(suf_l) > 0 else None
    return framed, (u0, u1), handoff_span


class _MultiLayerReceptorCollector:
    def __init__(
        self,
        *,
        target_layers: Sequence[int],
        pre_rope: bool,
        mode: str,
        proto_positions: Optional[Sequence[int]] = None,
        synapse_layers: Optional[Set[int]] = None,
        batch_spans: Optional[Sequence[Tuple[int, Tuple[int, int], Optional[Tuple[int, int]]]]] = None,
    ) -> None:
        self.target_layers = {int(l) for l in target_layers}
        self.pre_rope = bool(pre_rope)
        self.mode = str(mode)
        self.proto_positions = [int(p) for p in (proto_positions or ())]
        self.synapse_layers = {int(l) for l in (synapse_layers or ())}
        self.batch_spans = list(batch_spans or ())

        self.rotary_cos_sin: Optional[Tuple[Tensor, Tensor]] = None
        self.seen_layers: Set[int] = set()
        self.write_out: Dict[int, Dict[str, Optional[Tensor]]] = {}
        self.query_out: Dict[int, List[Dict[str, Optional[Tensor]]]] = {}

    def set_rotary(self, out: Any) -> None:
        if isinstance(out, (tuple, list)) and len(out) >= 2:
            c, s = out[0], out[1]
            if isinstance(c, Tensor) and isinstance(s, Tensor):
                self.rotary_cos_sin = (c.detach(), s.detach())

    @torch.no_grad()
    def observe(
        self,
        layer_idx: int,
        module: Any,
        query: Tensor,
        key: Tensor,
        *,
        position_embeddings: Optional[Any] = None,
        query_rev: Optional[Tensor] = None,
    ) -> None:
        if layer_idx not in self.target_layers or layer_idx in self.seen_layers:
            return
        if query.dim() != 4 or key.dim() != 4:
            return

        q_cur = query.detach()
        k_cur = key.detach()
        qr_cur = query_rev.detach() if isinstance(query_rev, Tensor) else None
        if qr_cur is None:
            mod_qr = getattr(module, "_last_query_rev", None)
            if isinstance(mod_qr, Tensor):
                qr_cur = mod_qr.detach()

        cos_sin = None
        if isinstance(position_embeddings, (tuple, list)) and len(position_embeddings) >= 2:
            c0, s0 = position_embeddings[0], position_embeddings[1]
            if isinstance(c0, Tensor) and isinstance(s0, Tensor):
                cos_sin = (c0.detach(), s0.detach())
        if cos_sin is None:
            cos_sin = self.rotary_cos_sin

        if self.pre_rope and cos_sin is not None:
            cos, sin = cos_sin
            if int(cos.shape[-2]) >= int(q_cur.shape[2]):
                q_cur, k_cur = invert_rotary_pos_emb(q_cur, k_cur, cos, sin)
                if qr_cur is not None and qr_cur.dim() == 4 and int(qr_cur.shape[2]) == int(q_cur.shape[2]):
                    qr_cur, _ = invert_rotary_pos_emb(qr_cur, k_cur, cos, sin)

        h_q = int(q_cur.shape[1])
        h_kv = int(k_cur.shape[1])
        t_len = int(q_cur.shape[2])
        d_dim = int(q_cur.shape[3])
        if h_kv <= 0 or h_q < h_kv or (h_q % h_kv) != 0:
            raise ValueError(f"Layer {layer_idx}: incompatible head counts h_q={h_q}, h_kv={h_kv}")

        has_qr = (
            qr_cur is not None
            and qr_cur.dim() == 4
            and int(qr_cur.shape[2]) == t_len
            and int(qr_cur.shape[3]) == d_dim
            and int(qr_cur.shape[1]) >= h_kv
            and (int(qr_cur.shape[1]) % h_kv) == 0
        )

        self.seen_layers.add(layer_idx)
        if self.mode == "write":
            pos_t = torch.tensor(self.proto_positions, dtype=torch.long, device=k_cur.device)
            pk = k_cur[0].index_select(1, pos_t).permute(1, 0, 2).contiguous().to("cpu", dtype=torch.float32)
            qf = (
                q_cur[0].index_select(1, pos_t).permute(1, 0, 2).contiguous().to("cpu", dtype=torch.float32)
                if layer_idx in self.synapse_layers
                else None
            )
            qr = (
                qr_cur[0].index_select(1, pos_t).permute(1, 0, 2).contiguous().to("cpu", dtype=torch.float32)
                if (has_qr and qr_cur is not None)
                else None
            )
            self.write_out[layer_idx] = {"pk": pk, "qfwd": qf, "qrev": qr}
            return

        items: List[Dict[str, Optional[Tensor]]] = []
        for b_idx, (_seq_len, (u0, u1), ho_span) in enumerate(self.batch_spans):
            u0_c = max(0, min(int(u0), t_len))
            u1_c = max(u0_c, min(int(u1), t_len))
            q_u = q_cur[b_idx, :, u0_c:u1_c, :].permute(1, 0, 2).contiguous().to("cpu", dtype=torch.float16)
            k_u = k_cur[b_idx, :, u0_c:u1_c, :].permute(1, 0, 2).contiguous().to("cpu", dtype=torch.float16)
            q_ho: Optional[Tensor] = None
            if ho_span is not None:
                h0 = max(0, min(int(ho_span[0]), t_len))
                h1 = max(h0, min(int(ho_span[1]), t_len))
                if h1 > h0:
                    q_ho = q_cur[b_idx, :, h0:h1, :].permute(1, 0, 2).contiguous().to("cpu", dtype=torch.float16)
            items.append({"q_fwd_user": q_u, "k_user": k_u, "q_fwd_handoff": q_ho})
        self.query_out[layer_idx] = items


@contextmanager
def _hook_prefill_receptors(backend: Any, collector: _MultiLayerReceptorCollector):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    rotary_handle = None
    if collector.pre_rope:
        tm = getattr(backend, "text_model", None)
        rotary = getattr(tm, "rotary_emb", None) if tm is not None else None
        if rotary is not None and callable(getattr(rotary, "register_forward_hook", None)):
            rotary_handle = rotary.register_forward_hook(
                lambda _mod, _inp, out: collector.set_rotary(out)
            )

    name = f"{_CAPTURE_PREFIX}_{next(_capture_counter)}"

    def _attn_forward(module, query, key, value, attention_mask, scaling, dropout: float = 0.0, **kwargs):
        idx = _module_layer_idx(module)
        if idx in collector.target_layers:
            collector.observe(
                idx,
                module,
                query,
                key,
                position_embeddings=kwargs.get("position_embeddings"),
                query_rev=kwargs.get("query_rev"),
            )
        return expand_kv_sdpa(
            module,
            query,
            key,
            value,
            attention_mask,
            scaling,
            dropout=dropout,
            **kwargs,
        )

    cfgs = _backend_configs(backend)
    saved = [(c, getattr(c, "_attn_implementation", _MISSING)) for c in cfgs]
    ALL_ATTENTION_FUNCTIONS.register(name, _attn_forward)
    for c, _ in saved:
        c._attn_implementation = name
    try:
        yield
    finally:
        for c, prev in saved:
            if prev is _MISSING:
                try:
                    delattr(c, "_attn_implementation")
                except AttributeError:
                    pass
            else:
                c._attn_implementation = prev
        table = getattr(ALL_ATTENTION_FUNCTIONS, "_global_mapping", ALL_ATTENTION_FUNCTIONS)
        try:
            del table[name]
        except KeyError:
            pass
        if rotary_handle is not None:
            rotary_handle.remove()


def capture_write_receptors(
    backend: Any,
    input_ids: Sequence[int],
    *,
    active_layers: Sequence[int],
    synapse_layers: Sequence[int],
    proto_positions: Sequence[int],
    pre_rope: bool = True,
) -> Dict[int, Dict[str, Optional[Tensor]]]:
    layers = sorted({int(l) for l in active_layers})
    syn_set = {int(l) for l in synapse_layers}
    pos_list = [int(p) for p in proto_positions]
    if not layers or not pos_list:
        return {}

    custom_fn = getattr(backend, "capture_prefill_receptors", None)
    if callable(custom_fn):
        raw = custom_fn(input_ids, layers, pre_rope=bool(pre_rope))
        pos_t = torch.tensor(pos_list, dtype=torch.long)
        out: Dict[int, Dict[str, Optional[Tensor]]] = {}
        for li in layers:
            d = raw[li]
            k_full = d["k"].detach().cpu().float()
            q_full = d["q_fwd"].detach().cpu().float()
            qr_raw = d.get("q_rev")
            qr_full = qr_raw.detach().cpu().float() if isinstance(qr_raw, Tensor) else None
            if q_full.dim() == 4:
                q_full = q_full.reshape(int(q_full.size(0)), -1, int(q_full.size(-1)))
            if qr_full is not None and qr_full.dim() == 4:
                qr_full = qr_full.reshape(int(qr_full.size(0)), -1, int(qr_full.size(-1)))
            out[li] = {
                "pk": k_full.index_select(0, pos_t).contiguous(),
                "qfwd": q_full.index_select(0, pos_t).contiguous() if li in syn_set else None,
                "qrev": qr_full.index_select(0, pos_t).contiguous() if qr_full is not None else None,
            }
        return out

    collector = _MultiLayerReceptorCollector(
        target_layers=layers,
        pre_rope=bool(pre_rope),
        mode="write",
        proto_positions=pos_list,
        synapse_layers=syn_set,
    )
    ids_t = torch.tensor([int(x) for x in input_ids], dtype=torch.long)
    with _hook_prefill_receptors(backend, collector):
        backend.truncated_hidden(ids_t, max(layers), attention_mask=None, full_attn_mask=False)

    missing = [li for li in layers if li not in collector.write_out]
    if missing:
        raise ValueError(
            f"Layers {missing} did not emit standard Q/K attention projections; select full-attention layers."
        )
    return collector.write_out


def capture_query_receptors_batch(
    backend: Any,
    queries: Sequence[Dict[str, Any]],
    *,
    sensory_layers: Sequence[int],
    pre_rope: bool = True,
    batch_size: int = 16,
) -> Dict[int, List[Dict[str, Any]]]:
    layers = sorted({int(l) for l in sensory_layers})
    if not layers or not queries:
        return {li: [] for li in layers}

    custom_fn = getattr(backend, "capture_prefill_receptors", None)
    if callable(custom_fn):
        out_custom: Dict[int, List[Dict[str, Any]]] = {li: [] for li in layers}
        for q in queries:
            f_ids = [int(x) for x in q["framed_ids"]]
            u0, u1 = int(q["user_span"][0]), int(q["user_span"][1])
            ho = q.get("handoff_span")
            sm = [bool(b) for b in q["sem_mask"]]
            raw = custom_fn(f_ids, layers, pre_rope=bool(pre_rope))
            for li in layers:
                d = raw[li]
                qf = d["q_fwd"].detach().cpu().to(torch.float16)
                kf = d["k"].detach().cpu().to(torch.float16)
                if qf.dim() == 4:
                    qf = qf.reshape(int(qf.size(0)), -1, int(qf.size(-1)))
                q_ho = None
                if ho is not None and int(ho[1]) > int(ho[0]):
                    q_ho = qf[int(ho[0]) : int(ho[1])].contiguous()
                out_custom[li].append(
                    {
                        "q_fwd_user": qf[u0:u1].contiguous(),
                        "k_user": kf[u0:u1].contiguous(),
                        "q_fwd_handoff": q_ho,
                        "sem_mask": sm,
                    }
                )
        return out_custom

    pad_id = int(getattr(backend, "pad_token_id", 0) or 0)
    results: Dict[int, List[Dict[str, Any]]] = {li: [] for li in layers}
    bs = max(1, int(batch_size))

    for start in range(0, len(queries), bs):
        chunk = queries[start : start + bs]
        c_len = len(chunk)
        max_t = max(len(q["framed_ids"]) for q in chunk)
        ids_mat = torch.full((c_len, max_t), pad_id, dtype=torch.long)
        attn_mat = torch.zeros((c_len, max_t), dtype=torch.long)
        spans_meta: List[Tuple[int, Tuple[int, int], Optional[Tuple[int, int]]]] = []

        for row_i, q in enumerate(chunk):
            seq = [int(x) for x in q["framed_ids"]]
            s_len = len(seq)
            ids_mat[row_i, :s_len] = torch.tensor(seq, dtype=torch.long)
            attn_mat[row_i, :s_len] = 1
            spans_meta.append((s_len, q["user_span"], q.get("handoff_span")))

        collector = _MultiLayerReceptorCollector(
            target_layers=layers,
            pre_rope=bool(pre_rope),
            mode="query",
            batch_spans=spans_meta,
        )
        use_mask = attn_mat if c_len > 1 else None
        with _hook_prefill_receptors(backend, collector):
            backend.truncated_hidden(
                ids_mat if c_len > 1 else ids_mat[0],
                max(layers),
                attention_mask=use_mask,
                full_attn_mask=(c_len > 1),
            )

        missing = [li for li in layers if li not in collector.query_out]
        if missing:
            raise ValueError(
                f"Layers {missing} did not emit standard Q/K attention projections; select full-attention layers."
            )
        for li in layers:
            for row_i, item in enumerate(collector.query_out[li]):
                results[li].append(
                    {
                        "q_fwd_user": item["q_fwd_user"],
                        "k_user": item["k_user"],
                        "q_fwd_handoff": item["q_fwd_handoff"],
                        "sem_mask": [bool(b) for b in chunk[row_i]["sem_mask"]],
                    }
                )
    return results


def capture_query_receptors(
    backend: Any,
    framed_ids: Sequence[int],
    *,
    sensory_layers: Sequence[int],
    user_span: Tuple[int, int],
    handoff_span: Optional[Tuple[int, int]],
    sem_mask: Sequence[bool],
    pre_rope: bool = True,
) -> Dict[int, Dict[str, Any]]:
    batch_res = capture_query_receptors_batch(
        backend,
        [
            {
                "framed_ids": framed_ids,
                "user_span": user_span,
                "handoff_span": handoff_span,
                "sem_mask": sem_mask,
            }
        ],
        sensory_layers=sensory_layers,
        pre_rope=pre_rope,
        batch_size=1,
    )
    return {li: items[0] for li, items in batch_res.items()}
