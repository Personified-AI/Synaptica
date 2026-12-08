from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, NamedTuple, Optional, Tuple, Union

import torch
from torch import Tensor

from .vocab_index import VocabIndex, VocabIndexConfig, _extract_static_embedding_weight

__all__ = ["SynapticaEncoder", "SegmentShape", "mean_pool"]

_STATE_FORMAT = "synaptica-encoder/2"
_LEGACY_STATE_FORMAT = "synaptica-encoder/1"


class SegmentShape(NamedTuple):
    segment_tokens: int
    token_dims: int
    num_neurons: int


def mean_pool(hidden: Tensor, mask: Optional[Tensor] = None) -> Tensor:
    h = torch.as_tensor(hidden).float()
    squeeze = h.dim() == 2
    if squeeze:
        h = h.unsqueeze(0)
        if mask is not None:
            mask = torch.as_tensor(mask).float().reshape(1, -1)
    if mask is None:
        out = h.mean(dim=1)
    else:
        w = torch.as_tensor(mask).float()
        if w.dim() == 3:
            w = w.squeeze(-1)
        out = (h * w.unsqueeze(-1)).sum(1) / w.sum(1, keepdim=True).clamp_min(1.0)
    return out[0] if squeeze else out


class SynapticaEncoder:
    CONFIG_FIELDS: Tuple[str, ...] = ("hidden_size", "num_neurons", "segment_tokens", "seed")

    def __init__(
        self,
        hidden_size: int,
        num_neurons: int,
        *,
        segment_tokens: int = 64,
        seed: int = 20240315,
        device: Optional[torch.device] = None,
        vocab_cfg: Optional[VocabIndexConfig] = None,
    ) -> None:
        if int(hidden_size) <= 0 or int(num_neurons) <= 0:
            raise ValueError("hidden_size 与 num_neurons 必须是正整数")
        if int(segment_tokens) <= 0:
            raise ValueError("segment_tokens 必须是正整数")
        if int(num_neurons) % int(segment_tokens) != 0:
            raise ValueError(
                f"num_neurons={num_neurons} 不能被 segment_tokens={segment_tokens} 整除"
            )
        self.hidden_size = int(hidden_size)
        self.num_neurons = int(num_neurons)
        self.segment_tokens = int(segment_tokens)
        self.tokens_per_pattern = int(segment_tokens)
        self.seed = int(seed)
        self.device = torch.device(device or "cpu")
        self.vocab_cfg = vocab_cfg or VocabIndexConfig(seed=int(seed))
        self.vocab_index: Optional[VocabIndex] = None

    @property
    def code_dim(self) -> int:
        return int(self.hidden_size)

    @property
    def token_dims(self) -> int:
        return self.num_neurons // self.segment_tokens

    def config_dict(self) -> Dict[str, Any]:
        return {
            "hidden_size": int(self.hidden_size),
            "num_neurons": int(self.num_neurons),
            "segment_tokens": int(self.segment_tokens),
            "seed": int(self.seed),
        }

    @classmethod
    def _normalize_config(cls, config: Mapping[str, Any]) -> Dict[str, Any]:
        if not isinstance(config, Mapping):
            raise TypeError(f"编码器配置应为 dict，收到 {type(config).__name__}")
        missing = [f for f in cls.CONFIG_FIELDS if f not in config]
        if missing:
            raise ValueError(f"编码器配置缺少字段 {missing}，需要 {list(cls.CONFIG_FIELDS)}")
        return {
            "hidden_size": int(config["hidden_size"]),
            "num_neurons": int(config["num_neurons"]),
            "segment_tokens": int(config["segment_tokens"]),
            "seed": int(config["seed"]),
        }

    @classmethod
    def config_fingerprint_from(cls, config: Mapping[str, Any]) -> str:
        canonical = json.dumps(
            cls._normalize_config(config),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def config_fingerprint(self) -> str:
        if self.vocab_index is not None and not self.vocab_index.is_dynamic:
            return self.vocab_index.fingerprint
        return self.config_fingerprint_from(self.config_dict())

    def segment_shape(self) -> SegmentShape:
        return SegmentShape(
            segment_tokens=int(self.segment_tokens),
            token_dims=int(self.token_dims),
            num_neurons=int(self.num_neurons),
        )

    def bind_backend(
        self,
        backend: Any,
        *,
        cache_dir: Optional[Union[str, Path]] = None,
        special_token_ids: Optional[Iterable[int]] = None,
    ) -> VocabIndex:
        emb_w = _extract_static_embedding_weight(backend)
        if (
            emb_w is None
            and self.vocab_index is not None
            and self.vocab_index.is_dynamic
            and self.vocab_index._dynamic_backend is backend
        ):
            return self.vocab_index
        if emb_w is not None and self.vocab_index is not None and not self.vocab_index.is_dynamic:
            fp = VocabIndex.compute_fingerprint(
                emb_w,
                self.vocab_cfg,
                tokenizer=getattr(backend, "tokenizer", None),
            )
            if self.vocab_index.fingerprint == fp:
                return self.vocab_index

        idx = VocabIndex.from_backend(
            backend,
            cfg=self.vocab_cfg,
            cache_dir=cache_dir,
            special_token_ids=special_token_ids,
        )
        self.vocab_index = idx
        if idx.hidden_size > 0 and not idx.is_dynamic:
            self.hidden_size = int(idx.hidden_size)
        return idx

    def ram_bytes(self) -> int:
        return 0 if self.vocab_index is None else int(self.vocab_index.ram_bytes())

    def to(self, device: Union[str, torch.device]) -> "SynapticaEncoder":
        self.device = torch.device(device)
        return self

    def state_dict(self) -> Dict[str, Any]:
        return {
            "format": _STATE_FORMAT,
            "config": self.config_dict(),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> "SynapticaEncoder":
        if not isinstance(state, Mapping) or "format" not in state or "config" not in state:
            raise ValueError("编码器存档缺少 'format' 或 'config' 字段")
        fmt = state["format"]
        if fmt not in (_STATE_FORMAT, _LEGACY_STATE_FORMAT):
            raise ValueError(f"不支持的编码器存档格式：{fmt!r}")
        saved = self._normalize_config(state["config"])
        if int(saved["segment_tokens"]) != int(self.segment_tokens):
            raise ValueError(
                f"存档 segment_tokens={saved['segment_tokens']} 与当前 {self.segment_tokens} 不一致"
            )
        return self

    def __repr__(self) -> str:
        return (
            f"SynapticaEncoder(hidden_size={self.hidden_size}, "
            f"num_neurons={self.num_neurons}, "
            f"segment_tokens={self.segment_tokens})"
        )
