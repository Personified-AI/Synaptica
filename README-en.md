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

$$
\frac{\mathrm{d}V_i}{\mathrm{d}t} = \frac{E_{\mathrm{soma}} b_i}{(E_{\mathrm{soma}} - \theta_0) + b_i} + \frac{E_{\mathrm{exc}} g_{\mathrm{den},i}(t)}{g_L + g_{\mathrm{den},i}(t)} - V_i, \qquad g_{\mathrm{den},i}(t) = \sum_{j \in \mathcal{S}(t)} g_{\mathrm{syn}}(j, i)
$$

$$
g_L = \theta_0 + \ln 2, \qquad E_{\mathrm{exc}} = \frac{1}{2}(3\theta_0 + \ln 2), \qquad E_{\mathrm{soma}} = 2E_{\mathrm{exc}}, \qquad \theta(N_{\mathrm{slot}}) = \theta_0 + \kappa N_{\mathrm{slot}}
$$

$$
\mathrm{NLS}(x) = -\ln\frac{\pi_{\mathrm{tail}}}{2} + \frac{\ln K_{\mathrm{ref}}}{3}\left(\frac{[x - q_0]_+}{q_1 - q_0}\right)^\gamma
$$

## Quick Start

Requires PyTorch 2.x, `transformers>=4.56` (5.x for Qwen3.5), and a Hugging Face language model. Add the **parent directory** of this package (e.g. cloned as `Synaptica/` or `package/` inside the repository root) to `PYTHONPATH` and import by package name:

```bash
pip install -r requirements.txt
```

```python
from package import SNNConfig, Synaptica, SynapticaConfig, SynapticaMemory
from package.ann.llm import QwenBackend

cfg = SynapticaConfig(
    device="cuda:0",
    synapse_layers=(15, 27),
    sensory_layers=(3, 15, 27),
    snn=SNNConfig(k_ref=36.0, theta_0=1.66, kappa=0.025, alpha=1.60),
    block_tokens=16384,
    segment_tokens=64,
)
backend = QwenBackend("/path/to/Qwen3.5-9B", device="cuda:0")
memory = SynapticaMemory(path="memory.syn8")
bot = Synaptica(memory=memory, backend=backend, cfg=cfg, seed=0)

with open("long_document.txt", encoding="utf-8") as f:
    bot.write(backend.tokenize(f.read()))

qids = backend.tokenize("What did the third experiment conclude?")
res = bot.ask(qids)
print(res.generated)
print(res.recalled[:10], res.context[:200])
bot.save()
```

- `synapse_layers`: zero-based prefill decoder layer indices used to consolidate the micro-neuron synaptic conductance graph; set to full-attention layers of the host model.
- `sensory_layers`: zero-based prefill decoder layer indices used for query sensory transduction; defaults to `synapse_layers` when `None`.
- `block_tokens`: maximum token length of a single prefill write pass.
- `segment_tokens`: token granularity of memory storage slots, subdivided internally into `micro_tokens` (default `16`) micro-neurons.

## How It Works

![Synaptica workflow](assets/workflow-en.png)

1. **Micro-neuron grid & prefill receptor archive**: incoming token streams are segmented into `segment_tokens` (default `64`) storage slots with 64-bit content deduplication and subdivided into `micro_tokens` (default `16`) micro-neurons. Each write block prepends `tail_continuity_slots` trailing context slots and runs a single prefill pass truncated at `max(active_layers)` to extract per-layer `K`, `Q_fwd`, and optional reverse `Q_rev` prototypes (unrotated via exact orthogonal inverse RoPE and quantized around the initial mean $\mu_0$ as `int8` residuals $\mu_0 + \frac{r_{\text{i8}}}{127}\alpha_{\text{f16}}$), while maintaining an Algorithm-R reservoir of `reservoir_size` (default `32`) semantic reference spans.
2. **Extreme-value tail calibration & multi-layer synaptic consolidation**: parameterized over arbitrary attention geometries `(H_kv, G_fwd, G_rev, D)`, each receptor computes trimmed-reference excess ratios in both raw and doubly-centered spherical spaces, pools heads via Rényi-α, and fits an anchor-continuous Weibull negative log-survival (NLS) over the sub-linear tail window $M_{\text{tail}} = \min(M, \max(32, \mathrm{round}(K_{\text{ref}}\sqrt{2M})))$:

$$
\mathrm{NLS}(x) = -\ln\frac{\pi_{\text{tail}}}{2} + \frac{\ln K_{\text{ref}}}{3}\left(\frac{[x - q_0]_+}{q_1 - q_0}\right)^\gamma
$$

Dual geometries and multiple receptor layers are folded through an empirical tail rank-copula positive-cone $\bar{\chi}^2$ survival operator; micro-neuron pairs exceeding $\theta_0$ form symmetric synaptic conductances $g_{\text{syn}}$. Incremental writes wire new micro-neurons online via `extend_online` from cached consolidation statistics and trigger full re-consolidation once growth reaches `consolidate_growth_ratio`.

3. **Pure-prefill query transduction**: the user query and reference reservoir spans are framed uniformly through `chat_frame_ids`; a single truncated prefill pass captures the user semantic span `(Q_fwd_user, K_user)` and turn-handoff suffix `Q_fwd_handoff`, calibrating each directional and geometric stream independently into Weibull NLS units before folding across streams and `sensory_layers` via positive-cone $\bar{\chi}^2$ survival into per-neuron sensory drives $b_i$.
4. **Rall two-compartment conductance spiking & chronological overlapping assembly**: micro-neuron membrane potentials evolve under two-compartment conductance dynamics with analytically derived leak $g_L = \theta_0 + \ln 2$, dendritic reversal potential $E_{\text{exc}} = \frac{1}{2}(3\theta_0 + \ln 2)$, somatic reversal potential $E_{\text{soma}} = 2E_{\text{exc}}$, and steady-state drive $D_i = \frac{E_{\text{soma}} b_i}{(E_{\text{soma}} - \theta_0) + b_i} + \frac{E_{\text{exc}} g_{\text{den}, i}}{g_L + g_{\text{den}, i}}$. Under macro-column (slot) homeostatic threshold $\theta(N_{\text{slot}}) = \theta_0 + \kappa N_{\text{slot}}$, exact threshold-crossing intervals $\Delta t = \ln\frac{D_i - V_i}{D_i - \theta(N_{\text{slot}})}$ advance multi-hop spike cascades across synaptic conductances; recalled slots are assembled strictly in ascending chronological order, seamlessly extending fired slot-boundary micro-neurons by one adjacent micro-neuron span across contiguous neighbors.

## Benchmarks

Due to changes at the architectural level, we will need some time to rerun all these benchmarks.

## API

### `Synaptica(*, memory, backend, cfg=None, seed=0)`

All arguments are keyword arguments.

- `memory`: `SynapticaMemory`, holding token segments, micro-neuron graph, and receptor archive.
- `backend`: language-model backend implementing `truncated_hidden` (or `capture_prefill_receptors`), `generate_ids(prompts_are_ids=True)`, `chat_frame_ids`, `tokenize`, `decode`, and `pad_token_id`.
- `cfg`: `SynapticaConfig`, session and layer configuration.
- `seed`: `int`, deterministic seed for the Algorithm-R reference reservoir.

| Method                                                                                          | Description                                                                                                         |
| ----------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| `write(ids)`                                                                                    | Captures truncated prefill receptors across blocks and updates the micro-neuron synaptic graph; returns `RunResult` |
| `consolidate()`                                                                                 | Runs full chunked synaptic consolidation across all micro-neurons and refreshes online extension caches             |
| `recall(query_ids, *, system=None, slot_upper_bound=None)`                                      | Runs prefill query transduction and continuous-time conductance spike integration; returns `RecallResult`           |
| `ask(ids, *, question=None, question_span=None, system=None, persist_turn=False)`               | Recalls associated memory slots, assembles the prompt, and generates the answer; returns `AskResult`                |
| `run(ids, *, mode="write", question=None, question_span=None, system=None, persist_turn=False)` | Unified entry point for `mode="write"` or `mode="qa"`                                                               |
| `stats(result=None)`                                                                            | Returns slot, micro-neuron, prototype, edge, and mean-degree statistics                                             |
| `state_dict()` / `load_state_dict(state)`                                                       | In-memory serialization and restoration                                                                             |
| `save(path=None)`                                                                               | Commits dirty segments, micro-neuron edges, and receptor archive to a single `.syn8` file                           |
| `compact(path=None)`                                                                            | Atomically rewrites an append-only `.syn8` file into a single-commit archive and reports byte savings               |
| `ram_bytes()` / `close()`                                                                       | Estimates resident CPU RAM usage and closes `.syn8` `mmap` / file handles                                           |

### `SNNConfig`

| Field     | Default | Description                                                                                                                          |
| --------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| `k_ref`   | `36.0`  | Reference candidate cardinality governing sub-linear tail window size and Weibull quantile ratio $\rho = K_{\text{ref}}^{-1/3}$      |
| `theta_0` | `1.66`  | Base firing threshold (in nats); analytically defines $g_L = \theta_0 + \ln 2$, $E_{\text{exc}} = \frac{1}{2}(3\theta_0 + \ln 2)$, and $E_{\text{soma}} = 2E_{\text{exc}}$ |
| `kappa`   | `0.025` | Macro-column (slot) homeostatic threshold slope $\theta(N_{\text{slot}}) = \theta_0 + \kappa N_{\text{slot}}$                                                                       |
| `alpha`   | `1.60`  | Rényi envelope order across query tokens and attention heads                                                                                                                        |

### `SynapticaConfig`

| Field                      | Default       | Description                                                                                 |
| -------------------------- | ------------- | ------------------------------------------------------------------------------------------- |
| `synapse_layers`           | `(19,)`       | Decoder layer indices for synaptic consolidation (single integer or tuple, e.g. `(27, 47)`) |
| `sensory_layers`           | `None`        | Decoder layer indices for query transduction (`None` reuses `synapse_layers`)               |
| `snn`                      | `SNNConfig()` | Four-parameter spiking dynamics and extreme-value calibration configuration                 |
| `block_tokens`             | `16384`       | Maximum token count per write prefill pass                                                  |
| `segment_tokens`           | `64`          | Token length of each storage slot (must be a multiple of `micro_tokens`)                    |
| `micro_tokens`             | `16`          | Token span of each micro-neuron                                                             |
| `protos_per_micro`         | `4`           | Maximum uniformly strided attention prototypes extracted per micro-neuron                   |
| `reservoir_size`           | `32`          | Algorithm-R reference query reservoir capacity                                              |
| `tail_continuity_slots`    | `2`           | Trailing context slots prepended across write block boundaries                              |
| `consolidate_growth_ratio` | `1.25`        | Micro-neuron growth ratio triggering automatic full re-consolidation                        |
| `pre_rope`                 | `True`        | Applies exact orthogonal inverse RoPE when capturing `Q` and `K`                            |
| `handoff_frame`            | `True`        | Appends the backend chat-template turn-handoff suffix to capture `Q_fwd_handoff`            |
| `enable_thinking`          | `False`       | Thinking-template flag forwarded to `backend.chat_frame_ids`                                |
| `recall_neighbor_radius`   | `0`           | Neighbor slot expansion radius around recalled slots                                        |
| `gen_max_new_tokens`       | `512`         | Maximum generated tokens during `ask()`                                                     |
| `device`                   | `"cpu"`       | Compute device for synaptic consolidation and query transduction (e.g. `"cuda:0"`)          |

### `SynapticaMemory(*, path=None, segment_tokens=64, micro_tokens=16, reservoir_size=32, seed=0, store=None)`

Manages `segment_tokens` token slots, the `MicroGrid`, multi-layer quantized `ReceptorArchive`, and symmetric micro-neuron synaptic conductances.

Passing `path` enables single-file `.syn8` persistence: creates the file if absent or loads micro-neuron edges, receptor archive, 64-bit deduplication table, and segment table if present while keeping raw token segments on disk for `mmap` reads. Each `save()` alternates between dual CRC32 commit slots so interrupted or truncated writes roll back cleanly to the previous valid commit.

### Backend

`QwenBackend(model_path, *, device=None, dtype=torch.bfloat16, lazy=False, attn_implementation=None, device_map=None, max_memory=None, expand_kv_in_generate=None, load_in_8bit=False, trust_remote_code=False)`

Supports Qwen3.5 and standard Hugging Face causal MHA/GQA models. Custom or bidirectional-prefill models integrate by implementing generation helpers plus either prefill interface:

1. Standard Hugging Face models: expose `text_model` and `truncated_hidden(input_ids, layer, attention_mask=..., full_attn_mask=...)`; the capture layer attaches an `ALL_ATTENTION_FUNCTIONS` wrapper and `rotary_emb` inverse-RoPE hook to extract multi-layer `(Q_fwd, K)` in a single truncated prefill pass (bidirectional attention modules may pass `query_rev` via keyword argument or `_last_query_rev`).
2. Custom backends: implement `capture_prefill_receptors(input_ids, layers, *, pre_rope=True)` returning `{layer: {"q_fwd": Tensor[T, H_q, D], "k": Tensor[T, H_kv, D], "q_rev": Optional[Tensor[T, H_rev, D]]}}`, alongside `generate_ids(..., prompts_are_ids=True)`, `chat_frame_ids`, `tokenize`, `decode`, and `pad_token_id`.

We welcome community contributions of backends for additional model architectures!

## Layout

```
./
├── __init__.py         # Top-level exports
├── session.py          # Synaptica, SynapticaConfig, and session orchestration
├── types.py            # Shared types (Span, SYSTEM_PROMPT)
├── segmenter.py        # Fixed-length block segmentation
├── ann/
│   ├── receptor.py     # Multi-geometry receptors, Weibull-copula positive-cone χ̄² folding, int8 archive
│   ├── fast_attn.py    # GQA-expanded SDPA acceleration
│   └── llm/
│       ├── backend.py  # Hugging Face language-model backend
│       └── capture.py  # Single-pass truncated multi-layer prefill receptor capture & inverse RoPE
└── snn/
    ├── dynamics.py     # SNNConfig, MicroGrid, and continuous-time ConductanceSNN solver
    ├── memory.py       # SynapticaMemory core and persistence management
    ├── memfile.py      # Single-file .syn8 dual-slot CRC32 storage and mmap
    └── store.py        # Standalone segment token store
```

## License

Apache License 2.0.
