
from __future__ import annotations

import itertools
from contextlib import contextmanager
from typing import Any, Callable, Optional

import torch

_PREFIX = "synaptica_chunked"
_counter = itertools.count()
_MISSING = object()

def _repeat_kv(x: torch.Tensor, n: int) -> torch.Tensor:
    if n == 1:
        return x
    b, h, t, d = x.shape
    return x[:, :, None].expand(b, h, n, t, d).reshape(b, h * n, t, d)

def _head_reduce(x: torch.Tensor) -> torch.Tensor:
    return x.mean(0)


def _chunked_aggregate(module, query, key, value, attention_mask, scaling, dropout,
                       aggregator, block: int):
    kv_collector = getattr(aggregator, "kv_collector", None)
    if kv_collector is not None and callable(getattr(kv_collector, "observe", None)):
        kv_collector.observe(module, query, key)

    batch, heads, n_rows, head_dim = query.shape
    groups = max(1, int(query.shape[1]) // int(key.shape[1]))
    out = torch.empty_like(query.transpose(1, 2), memory_format=torch.contiguous_format)
    block = max(1, int(block))
    # Dense matmul propagates NaNs from zero times a non-finite value, even
    # at causally masked positions. Keep that path for such inputs.
    is_causal = bool(getattr(getattr(aggregator, "cfg", None), "causal", True))
    prefix_only = (is_causal and attention_mask is None and block < n_rows
                   and key.shape[2] == value.shape[2] == n_rows
                   and bool(torch.isfinite(value).all()))
    kv_heads = key.shape[1]
    grouped = (prefix_only and groups > 1 and heads == kv_heads * groups
               and value.shape[1] == kv_heads and query.shape[0] == key.shape[0] == value.shape[0])
    if not grouped:
        key = _repeat_kv(key, groups)
        value = _repeat_kv(value, groups)
    if prefix_only:
        block_size = min(block, n_rows)
        future = torch.ones((block_size, block_size), dtype=torch.bool,
                            device=query.device).triu_(1)
    elif is_causal:
        rows = torch.arange(n_rows, device=query.device)
    add_prefix = getattr(aggregator, "add_causal_rows", None)
    want_heads = bool(getattr(aggregator, "accepts_head_rows", False))
    add_head_prefix = getattr(aggregator, "add_causal_head_rows", None) if want_heads else None
    add_head_full = getattr(aggregator, "add_head_rows", None) if want_heads else None
    first_row = getattr(aggregator, "first_attention_row", 0)
    for start in range(0, n_rows, block):
        end = min(start + block, n_rows)
        q = query[:, :, start:end]
        if prefix_only:
            size = end - start
            if grouped:
                q = q.reshape(batch, kv_heads, groups * size, head_dim)
            scores = torch.matmul(q, key[:, :, :end].transpose(-1, -2))
            if grouped:
                scores = scores.view(batch, heads, size, end)
            scores.mul_(scaling)
            scores[..., start:end].masked_fill_(future[:size, :size], float("-inf"))
            v = value[:, :, :end]
        else:
            scores = torch.matmul(q, key.transpose(-1, -2)) * scaling
            if is_causal:
                future_rows = rows.view(1, -1) > rows[start:end].view(-1, 1)
                scores.masked_fill_(future_rows, float("-inf"))
            if attention_mask is not None:
                scores = scores + attention_mask[:, :, start:end, :]
            v = value

        probs = torch.softmax(scores, dim=-1)
        del scores

        offset = max(start, first_row)
        if offset < end:
            head_slice = probs[0, :, offset - start:]
            if want_heads and (callable(add_head_prefix) or callable(add_head_full)):
                if prefix_only and callable(add_head_prefix):
                    add_head_prefix(head_slice, offset)
                elif callable(add_head_full):
                    if prefix_only and end < n_rows:
                        tail = (head_slice[:, :, :1] * 0).expand(-1, -1, n_rows - end)
                        head_slice = torch.cat((head_slice, tail), dim=2)
                    add_head_full(head_slice, offset)
            else:
                reduced = _head_reduce(head_slice)
                if prefix_only and callable(add_prefix):
                    add_prefix(reduced, offset)
                else:
                    if prefix_only and end < n_rows:
                        # Masked probabilities are zero, or NaN when a whole
                        # softmax row is NaN.
                        tail = (reduced[:, :1] * 0).expand(-1, n_rows - end)
                        reduced = torch.cat((reduced, tail), dim=1)
                    aggregator.add_rows(reduced, offset)
                del reduced
            del head_slice
        if grouped:
            probs = probs.view(batch, kv_heads, groups * size, end)
        projected = torch.matmul(probs, v)
        if grouped:
            projected = projected.view(batch, heads, size, value.shape[-1])
        out[:, start:end] = projected.transpose(1, 2)
        del probs
    return out, None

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

def _make_forward(aggregator: Any, layer_idx: int, block: int,
                  layers: Any = None, aggregators: Any = None) -> Callable:
    from .fast_attn import expand_kv_sdpa

    _tgt = {int(x) for x in layers} if layers else {int(layer_idx)}
    _aggs = {int(k): v for k, v in (aggregators or {}).items()}
    def _forward(module, query, key, value, attention_mask, scaling,
                 dropout: float = 0.0, **kwargs):
        index = _module_layer_idx(module)
        if index not in _tgt:
            return expand_kv_sdpa(module, query, key, value, attention_mask, scaling,
                                  dropout=dropout, **kwargs)
        _agg = _aggs.get(index, aggregator)
        return _chunked_aggregate(module, query, key, value, attention_mask, scaling,
                                  dropout, _agg, block)
    return _forward

@contextmanager
def chunked_attention(config: Any, layer_idx: int, aggregator: Any, *,
                      block: int = 512, layers: Any = None,
                      aggregators: Any = None):
    def _model_level_config() -> Any:
        for attr in ("model", "text_model"):
            inner = getattr(config, attr, None)
            inner_cfg = getattr(inner, "config", None) if inner is not None else None
            if inner_cfg is not None:
                return inner_cfg
        try:
            tc = config.get_text_config()
            if tc is not config:
                return tc
        except Exception:
            pass
        return None

    with chunked_attention_multi((config, _model_level_config()), layer_idx, aggregator,
                                 block=block, layers=layers, aggregators=aggregators):
        yield

@contextmanager
def chunked_attention_multi(configs, layer_idx: int, aggregator: Any, *,
                            block: int = 512,
                            layers: Any = None, aggregators: Any = None):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    cs = [c for i, c in enumerate(configs) if c is not None
          and all(c is not p for p in configs[:i])]
    if not cs:
        raise ValueError("chunked_attention_multi 需要至少一份 config")
    name = f"{_PREFIX}_{next(_counter)}"
    old_values = [getattr(c, "_attn_implementation", _MISSING) for c in cs]
    ALL_ATTENTION_FUNCTIONS.register(
        name, _make_forward(aggregator, layer_idx, block, layers, aggregators))
    changed = 0
    try:
        for c in cs:
            c._attn_implementation = name
            changed += 1
        yield
    finally:
        try:
            for c, old in zip(cs[:changed], old_values):
                if old is _MISSING:
                    del c._attn_implementation
                else:
                    c._attn_implementation = old
        finally:
            # Transformers registers globally while MutableMapping.pop
            # only removes local overrides.
            registered = getattr(ALL_ATTENTION_FUNCTIONS, "_global_mapping",
                                 ALL_ATTENTION_FUNCTIONS)
            registered.pop(name, None)
