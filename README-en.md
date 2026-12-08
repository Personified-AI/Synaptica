# Synaptica

Providing an associative long-term memory and context expansion system for LLMs, comprising a spiking neural network

![License](https://img.shields.io/badge/license-Apache_2.0-blue?style=flat)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=flat&logo=pytorch&logoColor=white)
[![Email](https://img.shields.io/badge/Email-D14836?style=flat-square&logo=gmail&logoColor=white)](mailto:qwxl@chumenta.cn)
[![arXiv](https://img.shields.io/badge/arXiv-PENDING-B31B1B?style=flat-square&logo=arxiv&logoColor=white)]()

[中文](README.md) | English

> [!TIP]
> This repository contains only a basic implementation of Synaptica.
> It should not be regarded as a general-purpose framework that is ready to use out of the box.
> In a production environment, you will likely (almost certainly) need to make engineering modifications and optimisations to it, such as adding auxiliary matching weights or mechanisms like diffusion recall.
> This will ensure it is ultimately tailored to your needs and performs even better!

## Quick Start

Requires PyTorch 2.x, `transformers>=4.56` (5.x for Qwen3.5), and a Hugging Face causal language model that returns the hidden states of an intermediate layer. Add `package/` to `PYTHONPATH` and import from `session`, `snn.memory` and `ann.llm.backend`; with the repository root on the path, import from `package.session` instead.

```bash
pip install -r requirements.txt
```

```python
from session import Synaptica, SynapticaConfig
from snn.memory import SynapticaMemory
from ann.llm.backend import QwenBackend

cfg = SynapticaConfig(
    device="cuda:0",
    layer=19,
    block_tokens=16384,
    segment_tokens=64,
    attn_block=256,
)
backend = QwenBackend("/path/to/Qwen3.5-9B", device="cuda:0")
memory = SynapticaMemory(input_size=cfg.num_neurons, num_slots=1)
bot = Synaptica(memory=memory, backend=backend, cfg=cfg, seed=0)

with open("long_document.txt", encoding="utf-8") as f:
    bot.write(backend.tokenize(f.read()))

qids = backend.tokenize("What did the third experiment conclude?")
res = bot.ask(qids, question=qids)
print(res.generated)
print(res.recalled[:10], res.context[:200])
# the model's answer and the recalled segment ids plus the prompt the model actually saw.
```

- `layer`: decoder layer index to read attention from, zero-based; `19` is the output of layer 20. Set it to the layer count of the model in use.
- `block_tokens`: maximum token count of one forward pass.
- `segment_tokens`: smallest unit of memory; edge building and recall operate on segments.
- `attn_block`: row block size for segment-level attention aggregation.

## How It Works

![Synaptica workflow](assets/workflow-en.png)

1. **Segment attention graph**: one forward pass per write block; attention of layer `layer` is aggregated per segment with `tokensum`. After the positional prior is removed, each row keeps `top-3` targets and each target at most `4` incoming edges, and edges are mirrored. For each attender, the target with the largest weight in its row receives negative edges to the remaining targets of that row, weighted by the relative drop within the row, with edge weights bounded by `2.0` in absolute value.
2. **Isotropic vocabulary index**: static token embeddings are centered and stripped of their top-8 principal components (All-but-the-Top) into half-precision isotropic unit vectors, paired with per-token gates calibrated from morphological length and median background neighbor density, and cached on disk under a SHA-256 model-and-tokenizer fingerprint; segment writes maintain an incremental inverted posting index and active-lexicon prefix/suffix tries.
3. **Sequence-aligned anchor retrieval**: query tokens expand through isotropic nearest neighbors and morphological prefix/suffix matches to prune candidates via the inverted posting index; bilateral token gates and cosine similarities form a local alignment matrix scored along diagonals by maximum positive contiguous run sum (diagonal Kadane), and query-span diversity with token deduplication selects seed anchors.
4. **Spiking recall**: seed anchor scores initialize membrane potentials and propagate along lateral edges for `6` steps with `mem_t = 0.5·mem_{t-1} + L·s_{t-1}`. The firing threshold is `0.7×clamp(ref/u)`, where `u` is the attention mass of the slot and `ref` the median of positive masses over written slots; the spike amplitude equals the threshold and firing enters a hard refractory period. Fired segments are ranked by cumulative spike score and expanded with the configured neighbor radius.
5. **Generation reward**: during question answering the decode attention mass is cut at its `25%` quantile; recalled segments at or above the cut count as rewarded and the rest as penalized: new lateral edges are created between rewarded segments of the current block, from question slots to carriers, and from question slots to rewarded segments; existing edges are modulated by `mass − cut`.

## Benchmarks

InfiniteBench (`Qwen3.5-9B`):
![InfiniteBench accuracy of the retrieval and full-context arms](assets/Infinitebench_en.png)

L-Eval (`Qwen3.5-9B`, 7 closed-ended tasks, 1,047 items):
![L-Eval exact match of the retrieval and full-context arms](assets/LEval_en.png)

`32K → 10M` Context Scaling & RULER (Internal 33B Full-NoPE Model + CPU Synaptica):
![32K to 10M RULER accuracy and O(1) hardware scaling](assets/NoPE_10M_en.png)

`32K → 10M` Paired BABILong Comparison, LongMemEval & Cross-Backbone HotpotQA:
![32K to 10M paired BABILong comparison, LongMemEval and 5-backbone HotpotQA](assets/Compare_10M_en.png)

## API

### `Synaptica(memory, backend, cfg=None, seed=0, encoder=None)`

All arguments are keyword arguments.

- `memory`: `SynapticaMemory`, the memory itself.
- `backend`: language-model backend implementing at least `embeddings_ids`, `truncated_hidden_attn`, `generate_ids`, `chat_frame_ids`, `decode_attention_mass`, `pad_token_id`, and `decode` (or a `tokenizer` with `decode`).
- `cfg`: `SynapticaConfig`; the defaults are the recommended configuration.
- `seed`: `int`, session seed.
- `encoder`: optional shared read-only `SynapticaEncoder` across sessions (shares a single `VocabIndex` across concurrent sessions in multi-tenant servers).

| Method                                                              | Description                                                                                                                                     |
| ------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| `write(ids)`                                                        | Shortcut for `run(ids, mode="write")`                                                                                                           |
| `ask(ids, **kw)`                                                    | Shortcut for `run(ids, mode="qa", **kw)`, returns `AskResult`                                                                                   |
| `run(ids, *, mode, question=None, question_span=None, system=None)` | `mode` is `"write"` or `"qa"`; `question` is placed after the recalled prefix and the current block; `system` goes to the backend chat template |
| `reset()`                                                           | Clears memory, lateral edges and caches                                                                                                         |
| `stats(result=None)`                                                | Returns a statistics dict                                                                                                                       |
| `state_dict()` / `load_state_dict(state)`                           | Memory and encoder archive; loading verifies the encoder config fingerprint                                                                     |
| `save(path)`                                                        | Write the memory into a single file (see `path` on `SynapticaMemory`)                                                                           |
| `compact(path=None)`                                                | Atomically rewrite append-only `.syn8` into a compact single-commit file, returning before/after bytes                                          |
| `ram_bytes()` / `close()`                                           | Estimate per-session CPU RAM footprint (excluding shared encoder) and close `.syn8` mmap/FD handles                                             |

### `SynapticaConfig`

| Field                    | Default    | Description                                                                      |
| ------------------------ | ---------- | -------------------------------------------------------------------------------- |
| `block_tokens`           | `16384`    | Length of one write block (tokens)                                               |
| `segment_tokens`         | `64`       | Length of one segment (tokens)                                                   |
| `layer`                  | `19`       | Decoder layer to read attention from (zero-based)                                |
| `attn_block`             | `256`      | Row block size for chunked attention                                             |
| `num_neurons`            | `8192`     | Nominal encoder width                                                            |
| `code_dim`               | `4096`     | Nominal embedding dimension                                                      |
| `pulse_seed`             | `20240315` | Deterministic sampling seed for vocabulary isotropy and hubness calibration      |
| `vocab_cache_dir`        | `None`     | Disk cache directory for `VocabIndex` (defaults to `.vocab_cache/` next to `.syn8`) |
| `seq_theta`              | `0.4`      | Cosine threshold of anchor scoring                                               |
| `seq_steps`              | `6`        | Pulse steps during recall                                                        |
| `graph_pos_debias`       | `1.0`      | Positional debias coefficient, `0` disables it                                   |
| `graph_out_degree`       | `3`        | Outgoing edges kept per attender                                                 |
| `graph_max_in_degree`    | `4`        | In-degree limit per target                                                       |
| `graph_causal`           | `True`     | Causal lower-triangular + mirrored graph mode (`False` for bidirectional models) |
| `graph_sym_debias`       | `False`    | Symmetric relative-distance `\|i-j\|` positional debias                          |
| `graph_mutual_boost`     | `0.0`      | Mutual-attention geometric mean boost in non-causal mode                         |
| `unbiased`               | `False`    | Unbiased mode preset (sets `graph_pos_debias=0` and `graph_causal=False`)        |
| `skip_qa_forward`        | `True`     | Skip unused block hidden forward during QA / `ask`                               |
| `graph_gate_keep`        | `0.5`      | Quantile of the anchor cursor gate                                               |
| `ref_anchor_k`           | `5`        | Anchor segments kept per recall round                                            |
| `recall_per_carrier_k`   | `1`        | Candidate segments expanded per carrier                                          |
| `recall_neighbor_radius` | `0`        | Neighbor diffusion radius (`1` also recalls `s±1` to avoid chunk-boundary cuts)  |
| `gen_max_new_tokens`     | `512`      | Generation limit                                                                 |
| `device`                 | `"cpu"`    | Compute device                                                                   |

### `SynapticaMemory(input_size, num_slots, *, ...)`

`input_size` must equal the encoder's `num_neurons`; `num_slots` is the initial slot capacity and grows on demand as content is written. Remaining keywords: `device=None`, `lateral_cfg=None`, `store=None`, `max_cached_segments=0`, `path=None`. `lateral_cfg` controls lateral edges and recall; `store` can be a `SegmentStore` for on-disk segments.

`path` points at a single-file memory: a missing file is created, an existing one loads `mem`, lateral edges, the dedup index and metadata, while segment token IDs stay in the file via `mmap` and populate the in-session vectorized table and incremental inverted posting index. Writes stay in session memory until `save(path=None)` commits them; each commit writes a CRC-checked commit slot (two slots used alternately), so a truncated file falls back to the previous commit. `VocabIndex` is cached independently on disk under a SHA-256 model-and-tokenizer fingerprint and invalidates automatically across model swaps.

### `LateralConfig`

| Field                       | Default | Description                             |
| --------------------------- | ------- | --------------------------------------- |
| `alpha`                     | `1.0`   | Scale of new edge weights               |
| `max_weight`                | `2.0`   | Edge weight bound (same for both signs) |
| `max_out_degree`            | `3`     | Outgoing edges kept per source node     |
| `max_new_edges_per_segment` | `1`     | New-edge budget per segment             |
| `lr`                        | `10.0`  | Weight learning rate                    |
| `decay`                     | `0.01`  | Weight decay                            |
| `neg_gain`                  | `1.0`   | Negative edge gain                      |
| `attn_q`                    | `0.25`  | Quantile cut of decode attention mass   |
| `recall_fire_theta`         | `0.7`   | Recall threshold ratio                  |
| `mem_beta`                  | `0.5`   | Membrane potential retention            |
| `pfc_z_coef`                | `0.40`  | z coefficient of the recall gain        |

### Backend

`QwenBackend(model_path, *, device=None, dtype=torch.bfloat16, lazy=False, attn_implementation=None, device_map=None, max_memory=None, expand_kv_in_generate=None, load_in_8bit=False)`
This backend is designed for the Qwen 3.5 architecture and implements the above contract. When integrating other models, simply implement methods with the same names. Requirements:

1. `truncated_hidden_attn` must return the segment-level attention map for that layer on the raw input sequence.
2. `generate_ids` must support `prompts_are_ids=True`.

We warmly welcome the open-source community to provide backends for other model architectures!

## Layout

```
./
├── session.py          # Synaptica, SynapticaConfig, result types
├── types.py            # Span and other shared types
├── segmenter.py        # Block segmentation
├── ann/
│   ├── attention_graph.py   # Segment attention graph and aggregation
│   ├── encoder.py           # Encoder and vocabulary index binding
│   ├── vocab_index.py       # Isotropic vocabulary index and inverted posting pruning
│   ├── seq_match.py         # Bilateral diagonal alignment and anchor deduplication
│   ├── gen_attn_reward.py   # Decode attention reward
│   ├── chunked_attn.py      # Chunked attention
│   ├── fast_attn.py         # GQA-expanded attention
│   └── llm/
│       ├── backend.py       # Language-model backend
│       └── capture.py       # Attention capture
└── snn/
    ├── memory.py        # Memory and recall
    ├── memfile.py       # Single-file .syn8 storage and mmap
    ├── node.py          # Synapse matrices and lateral edges
    └── store.py         # Segment store
```

## License

Apache License 2.0.
