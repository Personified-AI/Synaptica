from __future__ import annotations

from array import array
from collections import OrderedDict, defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import unicodedata
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F

__all__ = [
    "FORMAT_VERSION",
    "LexiconPostingIndex",
    "VocabIndex",
    "VocabIndexConfig",
    "clean_alnum",
    "morph_units",
]

_CONNECTOR_CHARS = frozenset({"-", "_", "/", ":", "'", "\u2019", "="})
FORMAT_VERSION = "synaptica-vocab-index/5"
_PROCESS_CACHE: "OrderedDict[str, VocabIndex]" = OrderedDict()
_PROCESS_CACHE_MAX = 4


def clean_alnum(piece: str) -> str:
    if not piece or "\ufffd" in piece:
        return ""
    return "".join(ch for ch in piece if unicodedata.category(ch)[0] in ("L", "N"))


def morph_units(piece: str) -> float:
    if not piece or "\ufffd" in piece:
        return 0.0
    total = 0.0
    for ch in piece:
        cat = unicodedata.category(ch)[0]
        if cat not in ("L", "N"):
            continue
        if ord(ch) < 0x0250:
            total += 0.50 if cat == "N" else 0.35
        else:
            total += 1.0
    return total


@dataclass(frozen=True)
class VocabIndexConfig:
    n_isotropy_pcs: int = 8
    hub_ref_size: int = 0
    hub_top_k: int = 384
    hub_skip_k: int = 48
    semantic_theta: float = 0.185
    semantic_top_k: int = 20
    affix_weight: float = 0.85
    seed_gate_min: float = 0.18
    max_postings_per_seed: int = 16384
    fallback_tail_slots: int = 2048
    seed: int = 20240315

    def to_canonical_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))


def _decode_single_piece(tokenizer: Any, token_id: int) -> str:
    tid = int(token_id)
    try:
        return str(tokenizer.decode([tid], skip_special_tokens=False))
    except TypeError:
        return str(tokenizer.decode([tid]))


def _decode_vocab_pieces(tokenizer: Any, vocab_size: int) -> List[str]:
    v = int(vocab_size)
    if v <= 0 or tokenizer is None:
        return [""] * max(0, v)

    v_tok = v
    if hasattr(tokenizer, "__len__"):
        try:
            n_tk = int(len(tokenizer))
            if 0 < n_tk < v_tok:
                v_tok = n_tk
        except Exception:
            pass

    batch_fn = getattr(tokenizer, "batch_decode", None)
    if callable(batch_fn):
        try:
            decoded = batch_fn(
                [[i] for i in range(v_tok)],
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
        except TypeError:
            decoded = batch_fn([[i] for i in range(v_tok)], skip_special_tokens=False)
        out = [str(s) for s in decoded]
        if len(out) < v:
            out.extend([""] * (v - len(out)))
        return out[:v]

    if callable(getattr(tokenizer, "decode", None)):
        out = [_decode_single_piece(tokenizer, i) for i in range(v_tok)]
        if len(out) < v:
            out.extend([""] * (v - len(out)))
        return out[:v]

    return [""] * v


def _extract_static_embedding_weight(backend: Any) -> Optional[Tensor]:
    if backend is None:
        return None
    for attr in ("embedding_weight", "get_embedding_weight"):
        fn = getattr(backend, attr, None)
        if callable(fn):
            w = fn()
            if isinstance(w, Tensor) and w.dim() == 2 and int(w.numel()) > 0:
                return w.detach()
    for attr in ("emb", "_w", "embed_weight"):
        w = getattr(backend, attr, None)
        if isinstance(w, Tensor) and w.dim() == 2 and int(w.numel()) > 0:
            return w.detach()
    for m_attr in ("model", "text_model"):
        mdl = getattr(backend, m_attr, None)
        if mdl is None:
            continue
        getter = getattr(mdl, "get_input_embeddings", None)
        if callable(getter):
            try:
                emb_mod = getter()
                w = getattr(emb_mod, "weight", None)
                if isinstance(w, Tensor) and w.dim() == 2 and int(w.numel()) > 0:
                    return w.detach()
            except Exception:
                pass
        base = getattr(mdl, "base", None)
        base_mdl = getattr(base, "model", None) if base is not None else None
        emb_tok = getattr(base_mdl, "embed_tokens", None) if base_mdl is not None else None
        w = getattr(emb_tok, "weight", None)
        if isinstance(w, Tensor) and w.dim() == 2 and int(w.numel()) > 0:
            return w.detach()
    return None


class VocabIndex:
    def __init__(
        self,
        *,
        cfg: VocabIndexConfig,
        fingerprint: str,
        e_iso_f16: Tensor,
        gates: Tensor,
        alnum: List[str],
        connectors: Optional[Tensor] = None,
        is_dynamic: bool = False,
        dynamic_backend: Any = None,
    ) -> None:
        self.cfg = cfg
        self.fingerprint = str(fingerprint)
        self.e_iso_f16 = e_iso_f16
        self.gates = gates
        self.alnum = alnum
        v_n = int(gates.numel())
        if connectors is not None and int(connectors.numel()) == v_n:
            self.connectors = connectors.to(torch.bool)
        else:
            self.connectors = torch.zeros((v_n,), dtype=torch.bool)
        self.is_dynamic = bool(is_dynamic)
        self._dynamic_backend = dynamic_backend

        self.str_to_tids: Dict[str, List[int]] = defaultdict(list)
        self.lower_to_tids: Dict[str, List[int]] = defaultdict(list)
        g_np = self.gates.numpy() if v_n > 0 else np.empty(0, dtype=np.float32)
        for tid, s in enumerate(self.alnum):
            if s and tid < len(g_np) and float(g_np[tid]) > 0.0:
                self.str_to_tids[s].append(tid)
                if len(s) >= 2:
                    self.lower_to_tids[s.lower()].append(tid)

    @property
    def vocab_size(self) -> int:
        return int(self.gates.numel())

    @property
    def hidden_size(self) -> int:
        return int(self.e_iso_f16.shape[1]) if self.e_iso_f16.dim() == 2 else 0

    def ram_bytes(self) -> int:
        return int(
            self.e_iso_f16.numel() * self.e_iso_f16.element_size()
            + self.gates.numel() * self.gates.element_size()
        )

    def effective_semantic_theta(self) -> float:
        h = max(1, self.hidden_size)
        return max(float(self.cfg.semantic_theta), 4.5 / (h ** 0.5))

    @staticmethod
    def compute_fingerprint(
        emb_weight: Tensor,
        cfg: Optional[VocabIndexConfig] = None,
        *,
        tokenizer: Any = None,
    ) -> str:
        c = cfg or VocabIndexConfig()
        v, h = int(emb_weight.shape[0]), int(emb_weight.shape[1])
        step = max(1, v // 64)
        sample_idx = torch.arange(0, v, step, device=emb_weight.device)[:64]
        cols = min(h, 64)
        sub = emb_weight.index_select(0, sample_idx)[:, :cols].detach().to("cpu", torch.float32)
        quant = torch.round(sub * 1000.0).to(torch.int32).contiguous().numpy().tobytes()
        hsh = hashlib.sha256()
        hsh.update(FORMAT_VERSION.encode("utf-8"))
        hsh.update(f"|{v}x{h}|".encode("utf-8"))
        hsh.update(c.to_canonical_json().encode("utf-8"))
        if tokenizer is not None and hasattr(tokenizer, "__len__"):
            try:
                hsh.update(f"|tk={int(len(tokenizer))}".encode("utf-8"))
            except Exception:
                pass
        hsh.update(quant)
        return hsh.hexdigest()

    @classmethod
    def build(
        cls,
        emb_weight: Tensor,
        *,
        tokenizer: Any = None,
        cfg: Optional[VocabIndexConfig] = None,
        special_token_ids: Optional[Iterable[int]] = None,
    ) -> "VocabIndex":
        c = cfg or VocabIndexConfig()
        if emb_weight.dim() != 2 or int(emb_weight.numel()) == 0:
            raise ValueError(f"emb_weight 必须是二维非空张量，收到 {tuple(emb_weight.shape)}")
        E = emb_weight.detach().to("cpu", torch.float32)
        v, h = int(E.shape[0]), int(E.shape[1])
        fp = cls.compute_fingerprint(E, c, tokenizer=tokenizer)

        bad_ids: Set[int] = set(int(x) for x in (special_token_ids or ()))
        if tokenizer is not None:
            for x in getattr(tokenizer, "all_special_ids", None) or ():
                bad_ids.add(int(x))
            pid = getattr(tokenizer, "pad_token_id", None)
            if pid is not None:
                bad_ids.add(int(pid))

        if tokenizer is not None:
            pieces = _decode_vocab_pieces(tokenizer, v)
            alnum = [clean_alnum(p) for p in pieces]
            m_units = np.array([morph_units(p) for p in pieces], dtype=np.float32)
            conn_np = np.array(
                [
                    bool(p)
                    and ("\ufffd" not in p)
                    and ("\n" not in p)
                    and ("\r" not in p)
                    and (m == 0.0)
                    and (len(p.strip()) == 1 and p.strip() in _CONNECTOR_CHARS)
                    for p, m in zip(pieces, m_units)
                ],
                dtype=np.bool_,
            )
        else:
            pieces = [""] * v
            alnum = [""] * v
            m_units = np.full((v,), 2.0, dtype=np.float32)
            conn_np = np.zeros((v,), dtype=np.bool_)

        for bid in bad_ids:
            if 0 <= bid < v:
                alnum[bid] = ""
                m_units[bid] = 0.0
                conn_np[bid] = False

        mu_e = E.mean(dim=0, keepdim=True)
        gen = torch.Generator(device="cpu").manual_seed(int(c.seed))
        sample_n = min(v, 16384)
        perm = torch.randperm(v, generator=gen)[:sample_n]

        n_pc = min(int(c.n_isotropy_pcs), max(0, h // 4), max(0, sample_n // 4))
        basis: Optional[Tensor] = None
        if n_pc >= 1:
            ec_sub = E.index_select(0, perm) - mu_e
            gram = ec_sub.t() @ ec_sub
            _, evecs = torch.linalg.eigh(gram)
            basis = evecs[:, h - n_pc :].flip(1).contiguous()

        e_iso_f16 = torch.empty((v, h), dtype=torch.float16)
        chunk = 16384
        for c0 in range(0, v, chunk):
            c1 = min(v, c0 + chunk)
            blk = E[c0:c1] - mu_e
            if basis is not None:
                blk = blk - (blk @ basis) @ basis.t()
            blk = F.normalize(blk, p=2, dim=1, eps=1e-6)
            e_iso_f16[c0:c1] = blk.to(torch.float16)

        valid_mask_np = m_units > 0.0
        valid_tids = torch.from_numpy(np.nonzero(valid_mask_np)[0]).to(torch.long)
        gates = torch.zeros((v,), dtype=torch.float32)

        if int(valid_tids.numel()) > 0:
            n_val = int(valid_tids.numel())
            use_full_ref = int(c.hub_ref_size) <= 0 or int(c.hub_ref_size) >= n_val
            if use_full_ref:
                ref_n = n_val
                ref_sel = valid_tids
            else:
                ref_n = int(c.hub_ref_size)
                valid_mask_t = torch.from_numpy(valid_mask_np)
                perm_ref = torch.randperm(v, generator=gen)
                ref_sel = perm_ref[valid_mask_t[perm_ref]][:ref_n]

            top_k = min(int(c.hub_top_k), max(2, ref_n // 6) if ref_n >= 12 else ref_n)
            if int(c.hub_top_k) > 0 and top_k < int(c.hub_top_k):
                scaled_skip = int(round(float(c.hub_skip_k) * float(top_k) / float(c.hub_top_k)))
            else:
                scaled_skip = int(c.hub_skip_k)
            min_skip = 1 if (use_full_ref and top_k > 1) else 0
            skip_k = min(max(min_skip, scaled_skip), max(0, top_k - 1))
            hub_vals = torch.zeros((n_val,), dtype=torch.float32)

            comp_dev = emb_weight.device if emb_weight.is_cuda else torch.device("cpu")
            if comp_dev.type == "cuda":
                row_step = 4096
                ref_mat = e_iso_f16.index_select(0, ref_sel).to(device=comp_dev, dtype=torch.float16)
                for i0 in range(0, n_val, row_step):
                    i1 = min(n_val, i0 + row_step)
                    sub_m = e_iso_f16.index_select(0, valid_tids[i0:i1]).to(device=comp_dev, dtype=torch.float16)
                    sims = sub_m @ ref_mat.t()
                    if top_k > 1:
                        tk = sims.topk(top_k, dim=1).values[:, skip_k:].float()
                        hub_vals[i0:i1] = tk.mean(dim=1).to("cpu")
                    else:
                        hub_vals[i0:i1] = sims.float().mean(dim=1).to("cpu")
                del ref_mat
            elif ref_n >= 16384:
                row_step = 2048
                ref_mat = e_iso_f16.index_select(0, ref_sel).to(torch.bfloat16)
                for i0 in range(0, n_val, row_step):
                    i1 = min(n_val, i0 + row_step)
                    sims = e_iso_f16.index_select(0, valid_tids[i0:i1]).to(torch.bfloat16) @ ref_mat.t()
                    if top_k > 1:
                        tk = sims.topk(top_k, dim=1).values[:, skip_k:].float()
                        hub_vals[i0:i1] = tk.mean(dim=1)
                    else:
                        hub_vals[i0:i1] = sims.float().mean(dim=1)
            else:
                ref_mat = e_iso_f16.index_select(0, ref_sel).float()
                for i0 in range(0, n_val, chunk):
                    i1 = min(n_val, i0 + chunk)
                    sims = e_iso_f16.index_select(0, valid_tids[i0:i1]).float() @ ref_mat.t()
                    if top_k > 1:
                        tk = sims.topk(top_k, dim=1).values[:, skip_k:]
                        hub_vals[i0:i1] = tk.mean(dim=1)
                    else:
                        hub_vals[i0:i1] = sims.mean(dim=1)

            mu_h = float(hub_vals.median().item())
            mad_h = float((hub_vals - mu_h).abs().median().item())
            if mad_h > 1e-6 and n_val >= 16:
                z = (hub_vals - mu_h) / (1.5 * mad_h)
                spec = 0.12 + 0.88 * torch.sigmoid(-z * 1.8)
            else:
                spec = torch.ones_like(hub_vals)

            m_cap = torch.from_numpy(np.minimum(1.0, 0.45 * m_units[valid_mask_np]))
            gates[valid_tids] = (m_cap * spec).clamp(0.0, 1.0)

            lower_space_gate: Dict[str, float] = {}
            for tid in valid_tids.tolist():
                s = alnum[tid]
                if s and s.isdigit():
                    gates[tid] = min(1.0, 0.25 * float(len(s)))
                    continue
                p = pieces[tid]
                if p.startswith(" ") and len(p) >= 3 and p[1:].islower() and p[1:].isalpha():
                    w_low = p[1:]
                    gv = float(gates[tid])
                    prev_g = lower_space_gate.get(w_low)
                    if prev_g is None or gv < prev_g:
                        lower_space_gate[w_low] = gv

            if lower_space_gate:
                for tid in valid_tids.tolist():
                    p = pieces[tid]
                    if p.startswith(" "):
                        continue
                    s = alnum[tid]
                    if len(s) >= 2 and s.isalpha() and s[0].isupper() and s[1:].islower():
                        lg = lower_space_gate.get(s.lower())
                        if lg is not None and lg < 0.22:
                            gates[tid] = min(float(gates[tid]), lg * 1.15)

        return cls(
            cfg=c,
            fingerprint=fp,
            e_iso_f16=e_iso_f16,
            gates=gates,
            alnum=alnum,
            connectors=torch.from_numpy(conn_np),
        )

    @classmethod
    def build_dynamic(cls, backend: Any, *, cfg: Optional[VocabIndexConfig] = None) -> "VocabIndex":
        c = cfg or VocabIndexConfig()
        h = int(getattr(backend, "hidden_size", 0) or getattr(backend, "_hidden", 0) or 0)
        fp = f"dynamic-{id(backend)}"
        return cls(
            cfg=c,
            fingerprint=fp,
            e_iso_f16=torch.zeros((0, max(1, h)), dtype=torch.float16),
            gates=torch.zeros((0,), dtype=torch.float32),
            alnum=[],
            is_dynamic=True,
            dynamic_backend=backend,
        )

    def ensure_tokens(self, token_ids: Sequence[int]) -> None:
        if not self.is_dynamic or self._dynamic_backend is None or not token_ids:
            return
        max_tid = max(int(t) for t in token_ids)
        cur_v = int(self.gates.numel())
        if max_tid < cur_v:
            return
        new_v = max_tid + 1
        be = self._dynamic_backend
        tok = getattr(be, "tokenizer", None)
        bad_ids: Set[int] = set()
        if tok is not None:
            for x in getattr(tok, "all_special_ids", None) or ():
                bad_ids.add(int(x))
        pid = getattr(be, "pad_token_id", None)
        if pid is not None:
            bad_ids.add(int(pid))

        add_ids = list(range(cur_v, new_v))
        embs = torch.as_tensor(be.embeddings_ids(add_ids), dtype=torch.float32).detach().to("cpu")
        if embs.dim() != 2:
            raise ValueError(f"embeddings_ids 应返回 (T, H)，收到 {tuple(embs.shape)}")
        h = int(embs.shape[1])
        embs_norm = F.normalize(embs, p=2, dim=1, eps=1e-6).to(torch.float16)

        if cur_v == 0:
            self.e_iso_f16 = embs_norm
        else:
            if int(self.e_iso_f16.shape[1]) != h:
                self.e_iso_f16 = torch.zeros((cur_v, h), dtype=torch.float16)
            self.e_iso_f16 = torch.cat([self.e_iso_f16, embs_norm], dim=0)

        new_gates = torch.zeros((len(add_ids),), dtype=torch.float32)
        new_conns = torch.zeros((len(add_ids),), dtype=torch.bool)
        for idx, tid in enumerate(add_ids):
            if tid in bad_ids:
                self.alnum.append("")
                continue
            if tok is not None and callable(getattr(tok, "decode", None)):
                p = _decode_single_piece(tok, tid)
                s = clean_alnum(p)
                m = morph_units(p)
                if (
                    p
                    and ("\ufffd" not in p)
                    and ("\n" not in p)
                    and ("\r" not in p)
                    and m == 0.0
                    and len(p.strip()) == 1
                    and p.strip() in _CONNECTOR_CHARS
                ):
                    new_conns[idx] = True
            else:
                s = ""
                m = 2.0
            self.alnum.append(s)
            if m > 0.0:
                g_val = min(1.0, 0.25 * float(len(s))) if (s and s.isdigit()) else float(min(1.0, 0.45 * m))
                new_gates[idx] = g_val
                if s:
                    self.str_to_tids[s].append(tid)
                    if len(s) >= 2:
                        self.lower_to_tids[s.lower()].append(tid)
        self.gates = torch.cat([self.gates, new_gates], dim=0)
        self.connectors = torch.cat([self.connectors, new_conns], dim=0)

    def connector_mask(self, token_ids: Sequence[int]) -> Tensor:
        if not token_ids:
            return torch.zeros((0,), dtype=torch.bool)
        self.ensure_tokens(token_ids)
        v = int(self.connectors.numel())
        idx = torch.as_tensor([int(t) for t in token_ids], dtype=torch.long)
        valid = (idx >= 0) & (idx < v)
        safe = idx.clamp(0, max(0, v - 1))
        out = self.connectors.index_select(0, safe) if v > 0 else torch.zeros_like(idx, dtype=torch.bool)
        return valid & out

    def token_gates(self, token_ids: Sequence[int]) -> Tensor:
        if not token_ids:
            return torch.zeros((0,), dtype=torch.float32)
        self.ensure_tokens(token_ids)
        v = int(self.gates.numel())
        idx = torch.as_tensor([int(t) for t in token_ids], dtype=torch.long)
        valid = (idx >= 0) & (idx < v)
        safe = idx.clamp(0, max(0, v - 1))
        out = self.gates.index_select(0, safe) if v > 0 else torch.zeros_like(idx, dtype=torch.float32)
        return torch.where(valid, out, torch.zeros_like(out))

    def save(self, path: Union[str, Path]) -> Path:
        if self.is_dynamic:
            raise RuntimeError("动态回调编码索引不支持持久化落盘")
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
        payload = {
            "format": FORMAT_VERSION,
            "fingerprint": self.fingerprint,
            "config": asdict(self.cfg),
            "e_iso_f16": self.e_iso_f16,
            "gates": self.gates,
            "alnum": self.alnum,
            "connectors": self.connectors,
        }
        torch.save(payload, str(tmp))
        os.replace(str(tmp), str(dst))
        return dst

    @classmethod
    def load(
        cls,
        path: Union[str, Path],
        *,
        expected_fingerprint: Optional[str] = None,
    ) -> "VocabIndex":
        p = Path(path)
        try:
            state = torch.load(str(p), map_location="cpu", weights_only=False, mmap=True)
        except TypeError:
            state = torch.load(str(p), map_location="cpu")
        if not isinstance(state, Mapping) or state.get("format") != FORMAT_VERSION:
            raise ValueError(f"词表索引格式不兼容：{p}")
        fp = str(state.get("fingerprint") or "")
        if expected_fingerprint is not None and fp != expected_fingerprint:
            raise ValueError(f"词表索引指纹不匹配：缓存 {fp} vs 当前模型 {expected_fingerprint}")
        cfg = VocabIndexConfig(**dict(state["config"]))
        conn_raw = state.get("connectors")
        conn_t = torch.as_tensor(conn_raw, dtype=torch.bool) if conn_raw is not None else None
        return cls(
            cfg=cfg,
            fingerprint=fp,
            e_iso_f16=torch.as_tensor(state["e_iso_f16"], dtype=torch.float16),
            gates=torch.as_tensor(state["gates"], dtype=torch.float32),
            alnum=[str(x) for x in state["alnum"]],
            connectors=conn_t,
        )

    @classmethod
    def from_backend(
        cls,
        backend: Any,
        *,
        cfg: Optional[VocabIndexConfig] = None,
        cache_dir: Optional[Union[str, Path]] = None,
        special_token_ids: Optional[Iterable[int]] = None,
    ) -> "VocabIndex":
        c = cfg or VocabIndexConfig()
        emb_w = _extract_static_embedding_weight(backend)
        if emb_w is None:
            return cls.build_dynamic(backend, cfg=c)

        tok = getattr(backend, "tokenizer", None)
        fp = cls.compute_fingerprint(emb_w, c, tokenizer=tok)
        cached = _PROCESS_CACHE.get(fp)
        if cached is not None:
            _PROCESS_CACHE.move_to_end(fp)
            return cached

        cache_file: Optional[Path] = None
        if cache_dir is not None:
            cache_file = Path(cache_dir) / f"vocab_index_{fp[:24]}.pt"
            if cache_file.is_file():
                try:
                    loaded = cls.load(cache_file, expected_fingerprint=fp)
                    _register_process_cache(fp, loaded)
                    return loaded
                except Exception:
                    pass

        built = cls.build(emb_w, tokenizer=tok, cfg=c, special_token_ids=special_token_ids)
        if cache_file is not None:
            try:
                built.save(cache_file)
            except Exception:
                pass
        _register_process_cache(fp, built)
        return built


def _register_process_cache(fp: str, idx: VocabIndex) -> None:
    _PROCESS_CACHE[fp] = idx
    _PROCESS_CACHE.move_to_end(fp)
    while len(_PROCESS_CACHE) > _PROCESS_CACHE_MAX:
        _PROCESS_CACHE.popitem(last=False)


class LexiconPostingIndex:
    """Incremental inverted index & active-lexicon neighbor expander for bilateral diagonal Kadane."""

    def __init__(self, vocab: VocabIndex) -> None:
        self.vocab = vocab
        self.postings: Dict[int, array] = {}
        self.slot_tokens: Dict[int, Tuple[int, ...]] = {}
        self._active_set: Set[int] = set()
        self._prefix_map: Dict[str, List[int]] = defaultdict(list)
        self._suffix_map: Dict[str, List[int]] = defaultdict(list)
        self._lexicon_ver: int = 0
        self._active_tids_cache: Tuple[int, Optional[Tensor], Optional[Tensor]] = (-1, None, None)
        self._q_nb_cache: Dict[int, Tuple[int, List[Tuple[int, float]]]] = {}

    def clear(self) -> None:
        self.postings.clear()
        self.slot_tokens.clear()
        self._active_set.clear()
        self._prefix_map.clear()
        self._suffix_map.clear()
        self._lexicon_ver += 1
        self._active_tids_cache = (-1, None, None)
        self._q_nb_cache.clear()

    def remove_slot(self, slot: int) -> None:
        sl = int(slot)
        old = self.slot_tokens.pop(sl, None)
        if not old:
            return
        for tid in old:
            arr = self.postings.get(tid)
            if arr is None:
                continue
            # Fast tail pop or binary removal from sorted array('I')
            if arr and arr[-1] == sl:
                arr.pop()
            else:
                import bisect

                pos = bisect.bisect_left(arr, sl)
                if pos < len(arr) and arr[pos] == sl:
                    arr.pop(pos)

    def update_slot(self, slot: int, valid_token_ids: Iterable[int]) -> None:
        sl = int(slot)
        if sl < 0:
            return
        ids_seq = list(dict.fromkeys(int(t) for t in valid_token_ids))
        if ids_seq:
            self.vocab.ensure_tokens(ids_seq)
        v_size = self.vocab.vocab_size
        gates = self.vocab.gates
        kept: List[int] = []
        for tid in ids_seq:
            if 0 <= tid < v_size and float(gates[tid]) > 0.0:
                kept.append(tid)

        prev = self.slot_tokens.get(sl)
        kept_tup = tuple(kept)
        if prev == kept_tup:
            return
        if prev is not None:
            self.remove_slot(sl)
        if not kept_tup:
            return

        self.slot_tokens[sl] = kept_tup
        import bisect

        for tid in kept_tup:
            arr = self.postings.get(tid)
            if arr is None:
                arr = array("I", [sl])
                self.postings[tid] = arr
            elif not arr or sl > arr[-1]:
                arr.append(sl)
            else:
                pos = bisect.bisect_left(arr, sl)
                if pos >= len(arr) or arr[pos] != sl:
                    arr.insert(pos, sl)

            if tid not in self._active_set:
                self._active_set.add(tid)
                self._register_affixes(tid)
                self._lexicon_ver += 1

    def _register_affixes(self, tid: int) -> None:
        if tid >= len(self.vocab.alnum):
            return
        s = self.vocab.alnum[tid]
        if len(s) < 2:
            return
        is_ascii = all(ord(c) < 0x0250 for c in s)
        min_sub = 3 if is_ascii else 1
        for k in range(min_sub, len(s)):
            self._prefix_map[s[:k]].append(tid)
            self._suffix_map[s[len(s) - k :]].append(tid)

    def _active_embeddings(self) -> Tuple[Optional[Tensor], Optional[Tensor]]:
        ver, tids_t, emb_t = self._active_tids_cache
        if ver == self._lexicon_ver and tids_t is not None and emb_t is not None:
            return tids_t, emb_t
        if not self._active_set:
            return None, None
        ordered = sorted(self._active_set)
        tids_t = torch.tensor(ordered, dtype=torch.long)
        emb_t = self.vocab.e_iso_f16.index_select(0, tids_t).float()
        self._active_tids_cache = (self._lexicon_ver, tids_t, emb_t)
        if len(self._q_nb_cache) > 4096:
            self._q_nb_cache.clear()
        return tids_t, emb_t

    def neighbors_for_query_tokens(self, query_tids: Sequence[int]) -> Dict[int, List[Tuple[int, float]]]:
        if not query_tids or not self._active_set:
            return {}
        self.vocab.ensure_tokens(query_tids)
        v_size = self.vocab.vocab_size
        gates = self.vocab.gates
        cfg = self.vocab.cfg
        theta = self.vocab.effective_semantic_theta()
        affix_w = float(cfg.affix_weight)

        unique_q = sorted({int(t) for t in query_tids if 0 <= int(t) < v_size and float(gates[int(t)]) > 0.0})
        if not unique_q:
            return {}

        out: Dict[int, List[Tuple[int, float]]] = {}
        missing_q: List[int] = []
        for qtid in unique_q:
            hit = self._q_nb_cache.get(qtid)
            if hit is not None and hit[0] == self._lexicon_ver:
                out[qtid] = hit[1]
            else:
                missing_q.append(qtid)

        if missing_q:
            act_tids, act_emb = self._active_embeddings()
            if act_tids is not None and act_emb is not None and int(act_tids.numel()) > 0:
                q_emb = self.vocab.e_iso_f16.index_select(0, torch.tensor(missing_q, dtype=torch.long)).float()
                sims_mat = q_emb @ act_emb.t()
                top_k = min(int(cfg.semantic_top_k), int(act_tids.numel()))
                vals_m, idxs_m = sims_mat.topk(top_k, dim=1)
                act_list = act_tids.tolist()

                for row_i, qtid in enumerate(missing_q):
                    qs = self.vocab.alnum[qtid] if qtid < len(self.vocab.alnum) else ""
                    is_num = bool(qs and qs.isdigit())
                    nbs: Dict[int, float] = {}
                    if qtid in self._active_set:
                        nbs[qtid] = 1.0
                    if is_num:
                        for vtid in self.vocab.str_to_tids.get(qs, ()):
                            if vtid in self._active_set and 1.0 > nbs.get(vtid, 0.0):
                                nbs[vtid] = 1.0
                    else:
                        for vl, ix in zip(vals_m[row_i].tolist(), idxs_m[row_i].tolist()):
                            if vl < theta:
                                break
                            vtid = act_list[ix]
                            vs = self.vocab.alnum[vtid] if vtid < len(self.vocab.alnum) else ""
                            if vs and vs.isdigit():
                                continue
                            vl_c = min(1.0, float(vl))
                            if vl_c > nbs.get(vtid, 0.0):
                                nbs[vtid] = vl_c

                        if qs:
                            for vtid in self.vocab.str_to_tids.get(qs, ()):
                                if vtid in self._active_set and 0.98 > nbs.get(vtid, 0.0):
                                    nbs[vtid] = 0.98
                            if len(qs) >= 3 and qs.isalpha():
                                for vtid in self.vocab.lower_to_tids.get(qs.lower(), ()):
                                    if vtid in self._active_set and 0.92 > nbs.get(vtid, 0.0):
                                        nbs[vtid] = 0.92
                            is_ascii = all(ord(c) < 0x0250 for c in qs)
                            min_sub = 3 if is_ascii else 1
                            if len(qs) >= 2:
                                for k in range(min_sub, len(qs)):
                                    for sub_s in (qs[:k], qs[len(qs) - k :]):
                                        for vtid in self.vocab.str_to_tids.get(sub_s, ()):
                                            if vtid in self._active_set and affix_w > nbs.get(vtid, 0.0):
                                                nbs[vtid] = affix_w
                            if len(qs) >= min_sub:
                                for vtid in self._prefix_map.get(qs, ()):
                                    if affix_w > nbs.get(vtid, 0.0):
                                        nbs[vtid] = affix_w
                                for vtid in self._suffix_map.get(qs, ()):
                                    if affix_w > nbs.get(vtid, 0.0):
                                        nbs[vtid] = affix_w

                    ranked = sorted(nbs.items(), key=lambda x: -x[1])[:32]
                    self._q_nb_cache[qtid] = (self._lexicon_ver, ranked)
                    out[qtid] = ranked

        return out

    def query_candidates_and_table(
        self,
        query_ids: Sequence[int],
        query_gates: Tensor,
        *,
        skip_lexical_mask: Optional[np.ndarray] = None,
        allowed_slots: Optional[Set[int]] = None,
        slot_upper_bound: Optional[int] = None,
        fallback_pool: Optional[Sequence[int]] = None,
        min_sim: Optional[float] = None,
    ) -> Tuple[List[int], Optional[Tensor], Optional[Tensor]]:
        nq = len(query_ids)
        if nq == 0:
            return [], None, None

        nb_map = self.neighbors_for_query_tokens(query_ids)
        gates_v = self.vocab.gates
        v_size = int(gates_v.numel())
        cfg = self.vocab.cfg
        seed_min = float(cfg.seed_gate_min)
        theta = self.vocab.effective_semantic_theta()
        eff_min_sim = theta if min_sim is None else max(theta, float(min_sim))
        max_per_seed = int(cfg.max_postings_per_seed)
        tail_cap = int(cfg.fallback_tail_slots)

        gq_list = query_gates.detach().to("cpu", torch.float32).reshape(-1).tolist()
        max_gq = 0.0
        for i in range(nq):
            if skip_lexical_mask is not None and i < len(skip_lexical_mask) and bool(skip_lexical_mask[i]):
                continue
            gqi = float(gq_list[i]) if i < len(gq_list) else 0.0
            if gqi > max_gq:
                max_gq = gqi
        eff_seed_min = min(seed_min, 0.70 * max_gq) if max_gq > 0.0 else seed_min

        row_entries: List[List[Tuple[int, float]]] = [[] for _ in range(nq)]
        pos_exact_tids: List[List[int]] = [[] for _ in range(nq)]
        matched_vocab: Set[int] = set()
        cand_set: Set[int] = set()

        import bisect

        def _posting_slice_np(vtid: int) -> Optional[np.ndarray]:
            arr = self.postings.get(vtid)
            if not arr:
                return None
            end = len(arr)
            if slot_upper_bound is not None and arr[-1] >= int(slot_upper_bound):
                end = bisect.bisect_left(arr, int(slot_upper_bound))
            if end <= 0:
                return None
            return np.frombuffer(arr, dtype=np.uint32, count=end)

        def _collect_posting(vtid: int, limit: int) -> None:
            arr = self.postings.get(vtid)
            if not arr:
                return
            end = len(arr)
            if slot_upper_bound is not None and arr[-1] >= int(slot_upper_bound):
                end = bisect.bisect_left(arr, int(slot_upper_bound))
            if end <= 0:
                return
            start = max(0, end - limit) if limit > 0 else 0
            if allowed_slots is not None:
                for s in arr[start:end]:
                    if s in allowed_slots:
                        cand_set.add(int(s))
            else:
                cand_set.update(arr[start:end])

        for i in range(nq):
            gqi = float(gq_list[i]) if i < len(gq_list) else 0.0
            if gqi <= 0.0:
                continue
            if skip_lexical_mask is not None and i < len(skip_lexical_mask) and bool(skip_lexical_mask[i]):
                continue
            qtid = int(query_ids[i])
            nbs = nb_map.get(qtid, ())
            is_seed = gqi >= eff_seed_min
            for vtid, sim_v in nbs:
                if float(sim_v) < eff_min_sim:
                    continue
                if not (0 <= vtid < v_size):
                    continue
                gvi = float(gates_v[vtid])
                if gvi <= 0.0:
                    continue
                w_iv = float(sim_v) * min(gqi, gvi)
                if w_iv <= 0.0:
                    continue
                row_entries[i].append((vtid, w_iv))
                matched_vocab.add(vtid)
                if float(sim_v) >= 0.90:
                    pos_exact_tids[i].append(vtid)
                if is_seed and gvi >= eff_seed_min and sim_v >= eff_min_sim:
                    _collect_posting(vtid, max_per_seed)

        r0 = 0
        while r0 < nq:
            if not pos_exact_tids[r0] or float(gq_list[r0]) >= eff_seed_min:
                r0 += 1
                continue
            r1 = r0 + 1
            while r1 < nq and pos_exact_tids[r1] and float(gq_list[r1]) < eff_seed_min:
                r1 += 1
            if r1 - r0 >= 2 and sum(float(gq_list[j]) for j in range(r0, r1)) >= eff_seed_min:
                pos_arrays: List[np.ndarray] = []
                possible = True
                for j in range(r0, r1):
                    sub_arrs = [a for vt in pos_exact_tids[j] if (a := _posting_slice_np(vt)) is not None]
                    if not sub_arrs:
                        possible = False
                        break
                    pos_arrays.append(sub_arrs[0] if len(sub_arrs) == 1 else np.unique(np.concatenate(sub_arrs)))
                if possible and len(pos_arrays) >= 2:
                    pos_arrays.sort(key=lambda a: int(a.size))
                    acc = pos_arrays[0]
                    for nxt in pos_arrays[1:]:
                        if acc.size == 0:
                            break
                        acc = np.intersect1d(acc, nxt, assume_unique=True)
                    if acc.size > 0:
                        tail = acc[-max_per_seed:] if max_per_seed > 0 else acc
                        if allowed_slots is not None:
                            for s in tail.tolist():
                                if int(s) in allowed_slots:
                                    cand_set.add(int(s))
                        else:
                            cand_set.update(int(s) for s in tail.tolist())
            r0 = r1

        if not cand_set:
            # Fallback 1: any matched vocab token's tail postings
            for vtid in matched_vocab:
                _collect_posting(vtid, tail_cap)
            # Fallback 2: pure-deictic query with no lexical tokens -> tail of fallback_pool
            if not cand_set and fallback_pool and skip_lexical_mask is not None and bool(np.any(skip_lexical_mask)):
                sub_pool = [
                    int(s) for s in fallback_pool
                    if (slot_upper_bound is None or int(s) < int(slot_upper_bound))
                    and (allowed_slots is None or int(s) in allowed_slots)
                ]
                cand_set.update(sub_pool[-tail_cap:])

        if not cand_set:
            return [], None, None

        cand_slots = sorted(cand_set)
        if not matched_vocab:
            return cand_slots, None, None

        sorted_v = sorted(matched_vocab)
        v_to_col = {vtid: idx for idx, vtid in enumerate(sorted_v)}
        u_match = len(sorted_v)
        m_compact = torch.zeros((nq, u_match + 1), dtype=torch.float32)
        for i, entries in enumerate(row_entries):
            for vtid, w_iv in entries:
                col = v_to_col[vtid]
                if w_iv > float(m_compact[i, col]):
                    m_compact[i, col] = w_iv
        sorted_v_t = torch.tensor(sorted_v, dtype=torch.long)
        return cand_slots, sorted_v_t, m_compact
