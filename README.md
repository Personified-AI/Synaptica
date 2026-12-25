# Synaptica

为 LLM 提供一个由脉冲神经网络构成的联想性长期记忆与上下文扩展系统

![License](https://img.shields.io/badge/license-Apache_2.0-blue?style=flat)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=flat&logo=pytorch&logoColor=white)
[![Email](https://img.shields.io/badge/Email-D14836?style=flat-square&logo=gmail&logoColor=white)](mailto:qwxl@chumenta.cn)
[![arXiv](https://img.shields.io/badge/arXiv-PENDING-B31B1B?style=flat-square&logo=arxiv&logoColor=white)]()

中文 | [English](README-en.md)

> [!TIP]
> 本仓库中只包含基本 Synaptica 实现。
> 不能将其视为开箱即用的通用框架。
> 在生产中，你可能（几乎一定）需要对其进行工程上的修改和优化，添加辅助匹配权重或扩散召回等机制。
> 使其最终适配你的需要，并让它工作的更好！

$$
\frac{\mathrm{d}V_i}{\mathrm{d}t} = \frac{E_{\mathrm{soma}} b_i}{(E_{\mathrm{soma}} - \theta_0) + b_i} + \frac{E_{\mathrm{exc}} g_{\mathrm{den},i}(t)}{g_L + g_{\mathrm{den},i}(t)} - V_i, \qquad g_{\mathrm{den},i}(t) = \sum_{j \in \mathcal{S}(t)} g_{\mathrm{syn}}(j, i)
$$

$$
g_L = \theta_0 + \ln 2, \qquad E_{\mathrm{exc}} = \frac{1}{2}(3\theta_0 + \ln 2), \qquad E_{\mathrm{soma}} = 2E_{\mathrm{exc}}, \qquad \theta(N_{\mathrm{slot}}) = \theta_0 + \kappa N_{\mathrm{slot}}
$$

$$
\mathrm{NLS}(x) = -\ln\frac{\pi_{\mathrm{tail}}}{2} + \frac{\ln K_{\mathrm{ref}}}{3}\left(\frac{[x - q_0]_+}{q_1 - q_0}\right)^\gamma
$$

## 快速上手

依赖 PyTorch 2.x、`transformers>=4.56`（Qwen3.5 需要 5.x），以及一个 Hugging Face 语言模型。将本目录（如克隆为 `Synaptica/` 或在仓库内作为 `package/`）的**父目录**加入 `PYTHONPATH` 后按包名导入：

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

- `synapse_layers`：用于构建微神经元突触电导图的预填充 decoder 层号元组（0 起算），更换模型时按该模型的全注意力层号设置。
- `sensory_layers`：用于查询感觉转导的预填充 decoder 层号元组，`None` 时复用 `synapse_layers`。
- `block_tokens`：单次写入预填充前向的最大 token 数。
- `segment_tokens`：存储槽位的 token 粒度，槽内按 `micro_tokens`（默认 `16`）划分为微神经元。

## 工作原理

![Synaptica 工作流程](assets/workflow-zh.png)

1. **微神经元网格与预填充受体归档**：输入词元流切分为 `segment_tokens`（默认 `64`）存储槽并做 64-bit 内容去重，槽内按 `micro_tokens`（默认 `16`）划分为微神经元。每个写块附带 `tail_continuity_slots` 个尾部连续上下文槽，在单次截断至 `max(active_layers)` 的预填充前向中抽取各层 `K`、`Q_fwd` 及可选反向 `Q_rev` 原型（经 `pre-RoPE` 正交逆旋转还原，按首块均值 $\mu_0$ 做 `int8` 残差量化 $\mu_0 + \frac{r_{\text{i8}}}{127}\alpha_{\text{f16}}$），同时以 Algorithm-R 水塘采样维护 `reservoir_size`（默认 `32`）条参考语义片段。
2. **极值尾标定与多层突触巩固**：受体算子对注意力几何 `(H_kv, G_fwd, G_rev, D)` 参数化，并行计算原尺度与双中心化球面注意力的截尾参考比，经 Rényi-α 逐头汇聚后在亚线性尾窗 $M_{\text{tail}} = \min(M, \max(32, \mathrm{round}(K_{\text{ref}}\sqrt{2M})))$ 内拟合锚点连续 Weibull 负对数生存度（NLS）：

$$
\mathrm{NLS}(x) = -\ln\frac{\pi_{\text{tail}}}{2} + \frac{\ln K_{\text{ref}}}{3}\left(\frac{[x - q_0]_+}{q_1 - q_0}\right)^\gamma
$$

双几何与多层响应基于经验尾秩 Copula 相关矩阵在正象限锥上执行 $\bar{\chi}^2$ 联合生存折叠，超出 $\theta_0$ 的微神经元对固化为对称突触电导 $g_{\text{syn}}$。流式小步追加时基于巩固统计量执行 `extend_online` 增量入图，规模达到 `consolidate_growth_ratio` 时自动执行全量巩固。

3. **纯预填充查询转导**：查询词元与参考水塘统一套用后端 `chat_frame_ids` 聊天帧，单次截断预填充同时捕获用户语义跨度 `(Q_fwd_user, K_user)` 与轮次交接后缀 `Q_fwd_handoff`，在各 `sensory_layers` 对每个方向与几何流分别执行 Weibull NLS 极值标定，并经正象限 $\bar{\chi}^2$ 折叠跨通道与跨层响应，输出每个微神经元的感觉驱动 $b_i$。
4. **Rall 双室电导脉冲动力学与顺时序重叠前缀组装**：微神经元膜电位由解析守恒参数驱动（漏电导 $g_L = \theta_0 + \ln 2$，树突反转电位 $E_{\text{exc}} = \frac{1}{2}(3\theta_0 + \ln 2)$，胞体反转电位 $E_{\text{soma}} = 2E_{\text{exc}}$，稳态驱动 $D_i = \frac{E_{\text{soma}} b_i}{(E_{\text{soma}} - \theta_0) + b_i} + \frac{E_{\text{exc}} g_{\text{den}, i}}{g_L + g_{\text{den}, i}}$），在宏柱（槽）级稳态自适应阈值 $\theta(N_{\text{slot}}) = \theta_0 + \kappa N_{\text{slot}}$ 下按精确穿阈时间 $\Delta t = \ln\frac{D_i - V_i}{D_i - \theta(N_{\text{slot}})}$ 连续演化并沿突触电导触发多跳级联；召回槽严格按全局时间轴升序拼接，对发放的槽边界微元自动向相邻槽无缝延伸 `1` 个微元跨度以保证连续覆盖。

## 评测

由于发生了架构级的变更，我们需要一些时间来重新运行这些所有评测。

## API

### `Synaptica(*, memory, backend, cfg=None, seed=0)`

全部参数为关键字参数。

- `memory`：`SynapticaMemory`，记忆存储、微神经元图与受体归档实例。
- `backend`：语言模型后端，实现 `truncated_hidden`（或 `capture_prefill_receptors`）、`generate_ids(prompts_are_ids=True)`、`chat_frame_ids`、`tokenize`、`decode` 与 `pad_token_id`。
- `cfg`：`SynapticaConfig`，会话与模型层配置。
- `seed`：`int`，参考水塘采样种子。

| 方法                                                                                            | 说明                                                                 |
| ----------------------------------------------------------------------------------------------- | -------------------------------------------------------------------- |
| `write(ids)`                                                                                    | 分块执行截断预填充受体采集并更新微神经元突触电导图，返回 `RunResult` |
| `consolidate()`                                                                                 | 对当前全部微神经元执行分块全量突触巩固并刷新增量统计缓存             |
| `recall(query_ids, *, system=None, slot_upper_bound=None)`                                      | 执行纯预填充查询转导与连续时间电导脉冲求解，返回 `RecallResult`      |
| `ask(ids, *, question=None, question_span=None, system=None, persist_turn=False)`               | 召回关联记忆槽组装提示词并调用后端生成，返回 `AskResult`             |
| `run(ids, *, mode="write", question=None, question_span=None, system=None, persist_turn=False)` | 统一入口，`mode` 取 `"write"` 或 `"qa"`                              |
| `stats(result=None)`                                                                            | 返回槽位数、微神经元数、原型数、突触边数与平均度统计字典             |
| `state_dict()` / `load_state_dict(state)`                                                       | 内存态完整序列化与恢复                                               |
| `save(path=None)`                                                                               | 将新增段、微神经元突触边与受体归档提交至单文件 `.syn8`               |
| `compact(path=None)`                                                                            | 将追加写 `.syn8` 原子重写为紧凑单提交文件，返回压缩前后字节数        |
| `ram_bytes()` / `close()`                                                                       | 估算常驻 CPU 内存字节数与释放 `.syn8` `mmap` / 文件句柄              |

### `SNNConfig`

| 字段      | 默认值  | 说明                                                                                                               |
| --------- | ------- | ------------------------------------------------------------------------------------------------------------------ |
| `k_ref`   | `36.0`  | 参考候选基数，控制亚线性尾窗尺度与 Weibull 尾锚点比 $\rho = K_{\text{ref}}^{-1/3}$                                 |
| `theta_0` | `1.66`  | 基础发放阈值（单位：nats），解析导出 $g_L = \theta_0 + \ln 2$、$E_{\text{exc}} = \frac{1}{2}(3\theta_0 + \ln 2)$ 与 $E_{\text{soma}} = 2E_{\text{exc}}$ |
| `kappa`   | `0.025` | 宏柱（槽）级群体发放稳态自适应斜率 $\theta(N_{\text{slot}}) = \theta_0 + \kappa N_{\text{slot}}$                                                                |
| `alpha`   | `1.60`  | 跨查询词元与注意力头的 Rényi 包络阶数                                                                                                                           |

### `SynapticaConfig`

| 字段                       | 默认值        | 说明                                                                 |
| -------------------------- | ------------- | -------------------------------------------------------------------- |
| `synapse_layers`           | `(19,)`       | 突触巩固使用的 decoder 层号（支持单层整数或层号元组，如 `(27, 47)`） |
| `sensory_layers`           | `None`        | 查询转导使用的 decoder 层号（`None` 时复用 `synapse_layers`）        |
| `snn`                      | `SNNConfig()` | 四参数脉冲动力学与极值统计配置                                       |
| `block_tokens`             | `16384`       | 单次写入前向的最大 token 数                                          |
| `segment_tokens`           | `64`          | 每个存储槽的 token 长度（须为 `micro_tokens` 的整数倍）              |
| `micro_tokens`             | `16`          | 每个微神经元覆盖的 token 跨度                                        |
| `protos_per_micro`         | `4`           | 每个微神经元均匀抽取的注意力原型向量上限                             |
| `reservoir_size`           | `32`          | Algorithm-R 参考查询水塘容量                                         |
| `tail_continuity_slots`    | `2`           | 跨写块前置的尾部连续上下文槽数                                       |
| `consolidate_growth_ratio` | `1.25`        | 触发自动全量重巩固的微神经元规模增长比                               |
| `pre_rope`                 | `True`        | 截获 `Q/K` 时对旋转位置编码施加正交逆变换                            |
| `handoff_frame`            | `True`        | 查询转导时拼接后端聊天帧后缀提取轮次交接探针 `Q_fwd_handoff`         |
| `enable_thinking`          | `False`       | 构造聊天帧时传给后端 `chat_frame_ids` 的思维链开关                   |
| `recall_neighbor_radius`   | `0`           | 召回槽邻接展开半径                                                   |
| `gen_max_new_tokens`       | `512`         | `ask()` 生成阶段的最大新增 token 数                                  |
| `device`                   | `"cpu"`       | 突触巩固与查询转导张量计算设备（如 `"cuda:0"`）                      |

### `SynapticaMemory(*, path=None, segment_tokens=64, micro_tokens=16, reservoir_size=32, seed=0, store=None)`

管理 `segment_tokens` 词元段、微神经元网格 `MicroGrid`、多层量化受体归档 `ReceptorArchive` 与对称微神经元电导邻接表。

传入 `path` 时启用单文件 `.syn8` 存储：文件不存在则创建，存在则载入微神经元电导边、受体归档、64-bit 去重表与段索引，原始词元段保留在磁盘由 `mmap` 按需读取。每次 `save()` 以双提交槽交替写入带 CRC32 校验的 commit 记录，异常中断或尾部截断时自动回退至最近一次完整提交。

### 后端

`QwenBackend(model_path, *, device=None, dtype=torch.bfloat16, lazy=False, attn_implementation=None, device_map=None, max_memory=None, expand_kv_in_generate=None, load_in_8bit=False, trust_remote_code=False)`

适配 Qwen3.5 及标准 Hugging Face 因果 MHA/GQA 模型。接入自定义模型或双向预填充模型时，实现以下任一预填充接口及基础生成方法即可：

1. 标准 Hugging Face 模型：暴露 `text_model` 与 `truncated_hidden(input_ids, layer, attention_mask=..., full_attn_mask=...)`，捕获层自动挂载 `ALL_ATTENTION_FUNCTIONS` 与 `rotary_emb` 逆旋转钩子单遍提取多层 `(Q_fwd, K)`（双向注意力模块可通过 `query_rev` 关键字参数或 `_last_query_rev` 属性传入反向查询）。
2. 自定义后端：直接实现 `capture_prefill_receptors(input_ids, layers, *, pre_rope=True)`，返回 `{layer: {"q_fwd": Tensor[T, H_q, D], "k": Tensor[T, H_kv, D], "q_rev": Optional[Tensor[T, H_rev, D]]}}`，同时提供 `generate_ids(..., prompts_are_ids=True)`、`chat_frame_ids`、`tokenize`、`decode` 与 `pad_token_id`。

我们非常欢迎开源社区为我们提供其他模型架构的后端！

## 目录

```
./
├── __init__.py         # 顶层导出
├── session.py          # Synaptica、SynapticaConfig 与会话编排
├── types.py            # Span 等共享类型
├── segmenter.py        # 写块定长切段
├── ann/
│   ├── receptor.py     # 多几何受体、Weibull-Copula 正象限 χ̄² 折叠与 int8 原型归档
│   ├── fast_attn.py    # GQA 展开 SDPA 加速
│   └── llm/
│       ├── backend.py  # Hugging Face 语言模型后端
│       └── capture.py  # 单遍截断多层预填充受体捕获与正交逆 RoPE
└── snn/
    ├── dynamics.py     # SNNConfig、MicroGrid 与连续时间电导求解器 ConductanceSNN
    ├── memory.py       # SynapticaMemory 记忆本体与持久化调度
    ├── memfile.py      # 单文件 .syn8 双槽 CRC32 存储与 mmap
    └── store.py        # 独立词元段落盘存储
```

## 许可证

Apache License 2.0。
