from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
from torch import Tensor

from ..attention_graph import validate_span_intervals


def _backend_configs(backend: Any):
    cfgs = []
    for _owner in (getattr(backend, "model", None),
                   getattr(backend, "text_model", None)):
        _c = getattr(_owner, "config", None) if _owner is not None else None
        if _c is not None and all(_c is not x for x in cfgs):
            cfgs.append(_c)
    if not cfgs:
        cfgs = [backend.text_model.config]
    return cfgs


@contextmanager
def _maybe_hook_rotary(backend: Any, kv_collector: Optional[Any]):
    handle = None
    if kv_collector is not None and bool(getattr(kv_collector, "pre_rope", False)):
        tm = getattr(backend, "text_model", None)
        rotary = getattr(tm, "rotary_emb", None) if tm is not None else None
        if rotary is not None and callable(getattr(rotary, "register_forward_hook", None)):
            handle = rotary.register_forward_hook(
                lambda _mod, _inp, out: kv_collector.set_rotary(out)
            )
    try:
        yield
    finally:
        if handle is not None:
            handle.remove()


def capture_chunked(
    backend,
    input_ids,
    layer: int,
    spans,
    attn_cfg,
    row_block: int,
    attention_mask,
    *,
    sub_spans: Optional[Sequence[Tuple[int, int]]] = None,
    sub_owners: Optional[Sequence[int]] = None,
    sub_bits: Optional[Sequence[int]] = None,
    token_valid_mask: Optional[Sequence[bool]] = None,
    kv_collector: Optional[Any] = None,
):
    from ..attention_graph import SegmentAggregator
    from ..chunked_attn import chunked_attention_multi as _chunked_attention_multi

    n_rows = int(input_ids.shape[-1])
    aggregator = SegmentAggregator(
        spans,
        attn_cfg,
        num_rows=n_rows,
        defer_host=True,
        sub_spans=sub_spans,
        sub_owners=sub_owners,
        sub_bits=sub_bits,
        token_valid_mask=token_valid_mask,
        kv_collector=kv_collector,
    )

    cfgs = _backend_configs(backend)
    with _maybe_hook_rotary(backend, kv_collector):
        with _chunked_attention_multi(cfgs, int(layer), aggregator,
                                      block=int(row_block)):
            hidden = backend.truncated_hidden(input_ids, int(layer),
                                              attention_mask=attention_mask,
                                              full_attn_mask=False)

    if int(getattr(aggregator, "_rows_seen", 0)) <= 0:
        raise RuntimeError(f"段级聚合器未收到任何行（layer={int(layer)}, T={n_rows}）")
    return hidden, aggregator.finalize()


class _QueryKVOnlyAggregator:

    def __init__(self, kv_collector: Any, num_rows: int) -> None:
        self.kv_collector = kv_collector
        self.first_attention_row = int(num_rows)

    def add_rows(self, rows: Tensor, offset: int = 0) -> None:
        _ = (rows, offset)


def capture_query_q(
    backend: Any,
    input_ids: Tensor,
    layer: int,
    *,
    pre_rope: bool = True,
    token_valid_mask: Optional[Sequence[bool]] = None,
    row_block: int = 512,
) -> Optional[Tensor]:
    hook_fn = getattr(backend, "capture_query_q", None)
    if callable(hook_fn):
        return hook_fn(
            input_ids,
            int(layer),
            pre_rope=bool(pre_rope),
            token_valid_mask=token_valid_mask,
            row_block=int(row_block),
        )
    if getattr(backend, "text_model", None) is None:
        return None

    from ..chunked_attn import chunked_attention_multi as _chunked_attention_multi
    from ..kv_index import KVLayerCollector

    ids_t = torch.as_tensor(input_ids, dtype=torch.long)
    n_rows = int(ids_t.shape[-1])
    if n_rows <= 0:
        return None
    collector = KVLayerCollector(
        pre_rope=bool(pre_rope),
        mode="query",
        token_valid_mask=token_valid_mask,
    )
    agg = _QueryKVOnlyAggregator(collector, n_rows)
    cfgs = _backend_configs(backend)
    with _maybe_hook_rotary(backend, collector):
        with _chunked_attention_multi(cfgs, int(layer), agg, block=int(row_block)):
            backend.truncated_hidden(ids_t, int(layer), attention_mask=None, full_attn_mask=False)
    return collector.query_q


_SELF_CAUSAL_ATTN_IMPLS = frozenset({"sdpa"})


def _needs_full_attn_mask(backend) -> bool:
    cfg = getattr(getattr(backend, "text_model", None), "config", None)
    impl = getattr(cfg, "_attn_implementation", None)
    return str(impl) not in _SELF_CAUSAL_ATTN_IMPLS


def capture_hidden_only(backend, input_ids, layer: int, *, attention_mask=None):
    return backend.truncated_hidden(
        input_ids, int(layer), attention_mask=attention_mask,
        full_attn_mask=_needs_full_attn_mask(backend),
    )


class _DecodeMassAggregator:

    def __init__(self, spans: Sequence[Tuple[int, int]], num_rows: int,
                 gen_start: int) -> None:
        self.spans = validate_span_intervals(spans, int(num_rows))
        self.M = len(self.spans)
        self.num_rows = int(num_rows)
        self.gen_start = int(gen_start)
        self.first_attention_row = self.gen_start
        self.best = torch.full((self.M,), float("-inf"), dtype=torch.float32)
        self.rows_seen = 0
        self._last_span_start = max(c for c, _d in self.spans)
        span_ids = torch.full((max(d for _c, d in self.spans),), self.M,
                              dtype=torch.long, device="cpu")
        for j, (c, d) in enumerate(self.spans):
            span_ids[c:d] = j
        self._span_ids = {span_ids.device: span_ids}

    def add_rows(self, rows: torch.Tensor, offset: int = 0) -> None:
        n = int(rows.shape[0])
        lo_local = max(0, self.gen_start - int(offset))
        if lo_local >= n:
            return
        span_ids = self._span_ids.get(rows.device)
        if span_ids is None:
            span_ids = self._span_ids[torch.device("cpu")].to(rows.device)
            self._span_ids[rows.device] = span_ids
        best_by_token = rows[lo_local:, :span_ids.numel()].detach().amax(dim=0).float()
        self.best = self.best.to(rows.device)
        if best_by_token.numel() <= self._last_span_start:
            for j, (c, d) in enumerate(self.spans):
                v = best_by_token[c:d].max()
                if v > self.best[j]:
                    self.best[j] = v
        else:
            # Uncovered columns share the extra bucket, which is discarded.
            block_best = best_by_token.new_full((self.M + 1,), float("-inf"))
            block_best.scatter_reduce_(0, span_ids[:best_by_token.numel()],
                                       best_by_token, reduce="amax")
            block_best = block_best[:self.M]
            # A NaN in this block's maximum leaves that span's best unchanged.
            self.best = torch.where(block_best > self.best, block_best, self.best)
        self.rows_seen += n - lo_local

    def result(self, slots: Sequence[int]) -> Dict[int, float]:
        out: Dict[int, float] = {}
        values = self.best.tolist()
        for j, slot in enumerate(slots):
            v = values[j]
            if v != float("-inf"):
                out[int(slot)] = v
        return out
