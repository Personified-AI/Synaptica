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

## 快速上手

依赖 PyTorch 2.x、`transformers>=4.56`（Qwen3.5 需要 5.x），以及一个能返回中间层隐状态的 Hugging Face 因果语言模型。把 `package/` 加入 `PYTHONPATH` 后按 `session`、`snn.memory`、`ann.llm.backend` 导入；若以仓库根为路径，则按 `package.session` 导入。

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
# 模型对问题的生成结果，以及命中的段编号与模型实际看到的提示词。
```

- `layer`：提取注意力的 decoder 层号，从 0 起算，`19` 表示第 20 层的输出；更换模型时按该模型的层数设置。
- `block_tokens`：单次前向的最大 token 数。
- `segment_tokens`：记忆的最小单位；建边与召回均以段为粒度。
- `attn_block`：段级注意力聚合时的行块大小。

## 工作原理

![Synaptica 工作流程](assets/workflow-zh.png)

1. **段级注意力图**：每个写块执行一次前向，取第 `layer` 层注意力，按段以 `tokensum` 聚合；扣除位置偏置后，每行保留 `top-3` 个目标、每个目标至多 `4` 条入边，并做镜像补边。随后对每个 attender 取其行内权重最大的目标，向该行其余目标建立负边，权重按行内相对落差计算，边权绝对值上限 `2.0`。
2. **词表各向同性索引**：从后端静态词嵌入提取词向量，经中心化与前 8 主成分剥离（All-but-the-Top）得到各向同性半精度单位向量，结合子词有效形态长度与背景近邻中位数密度自标定每个词元的门控权重，并按模型权重与分词器 SHA-256 指纹持久化缓存；记忆写入同步维护增量词元倒排表与前缀/后缀字典树。
3. **序列对齐锚点检索**：查询词元在各向同性空间展开近邻并与词形扩展取并集，经倒排表剪枝筛出候选段；查询段与候选段的双侧词元门控与余弦相似度构成局部对齐矩阵，沿对角线执行双侧连续子段最大正和（对角 Kadane）打分，经查询跨度覆盖与词元去重选出种子锚点。
4. **脉冲扩散召回**：以种子锚点得分注入初始膜电位，沿侧向边传播 `6` 步，膜电位按 `mem_t = 0.5·mem_{t-1} + L·s_{t-1}` 更新；发放阈值取 `0.7×clamp(ref/u)`，其中 `u` 为该槽位的注意力质量、`ref` 为已写槽位正质量的中位数；发放幅度等于阈值，发放后进入硬不应期。发放的段按累计脉冲得分排序并按邻接半径展开。
5. **生成奖励**：问答阶段按解码注意力质量取 `25%` 分位为切点，质量不低于切点的召回段记为奖励，其余记为惩罚：被奖励的本块段之间、问题槽到载体、问题槽到被奖励段之间新建侧向边；已有边按「质量 − 切点」调制。

## 评测

InfiniteBench（`Qwen3.5-9B`）：
![InfiniteBench 召回臂与完整上下文臂的准确率](assets/Infinitebench_zh.png)

L-Eval（`Qwen3.5-9B`，7 项闭卷长文任务，1,047 题）：
![L-Eval 召回臂与完整上下文臂的精确匹配率](assets/LEval_zh.png)

`32K → 10M` 上下文扩展与 RULER（33B 全 NoPE 内部模型 + CPU Synaptica）：
![32K 至 10M 上下文 RULER 准确率与 O(1) 硬件缩放](assets/NoPE_10M_zh.png)

`32K → 10M` BABILong 双模型同题对比、LongMemEval 与跨主干 HotpotQA 泛化：
![32K 至 10M BABILong 双模型对比、LongMemEval 与 5 主干 HotpotQA 对比](assets/Compare_10M_zh.png)

## API

### `Synaptica(memory, backend, cfg=None, seed=0, encoder=None)`

全部参数为关键字参数。

- `memory`：`SynapticaMemory`，记忆本体。
- `backend`：语言模型后端，至少实现 `embeddings_ids`、`truncated_hidden_attn`、`generate_ids`、`chat_frame_ids`、`decode_attention_mass`、`pad_token_id`、`decode`（或带 `decode` 的 `tokenizer`）。
- `cfg`：`SynapticaConfig`，默认值即推荐配置。
- `seed`：`int`，会话种子。
- `encoder`：可选的全局只读共享 `SynapticaEncoder`（多会话并发服务时共享同一词表各向同性索引）。

| 方法                                                                | 说明                                                                                            |
| ------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| `write(ids)`                                                        | 等价于 `run(ids, mode="write")`                                                                 |
| `ask(ids, **kw)`                                                    | 等价于 `run(ids, mode="qa", **kw)`，返回 `AskResult`                                            |
| `run(ids, *, mode, question=None, question_span=None, system=None)` | `mode` 为 `"write"` 或 `"qa"`；`question` 接在召回前缀与当前块之后；`system` 传给后端的聊天模板 |
| `reset()`                                                           | 清空记忆、侧向边与缓存                                                                          |
| `stats(result=None)`                                                | 返回统计字典                                                                                    |
| `state_dict()` / `load_state_dict(state)`                           | 记忆与编码器存档；装载时校验编码器配置指纹                                                      |
| `save(path)`                                                        | 把记忆写入单文件（见 `SynapticaMemory` 的 `path` 参数）                                         |
| `compact(path=None)`                                                | 将追加写的 `.syn8` 原子压缩为紧凑单提交文件，返回前后字节数                                     |
| `ram_bytes()` / `close()`                                           | 估算单会话常驻 CPU 内存占用（不含共享编码器）与释放 `.syn8` mmap/文件句柄                       |

### `SynapticaConfig`

| 字段                     | 默认值     | 说明                                                                      |
| ------------------------ | ---------- | ------------------------------------------------------------------------- |
| `block_tokens`           | `16384`    | 每个写块的长度（token）                                                   |
| `segment_tokens`         | `64`       | 每段长度（token）                                                         |
| `layer`                  | `19`       | 取注意力的 decoder 层号（0 起算）                                         |
| `attn_block`             | `256`      | 分块注意力的行块大小                                                      |
| `num_neurons`            | `8192`     | 编码器标称宽度                                                            |
| `code_dim`               | `4096`     | 词嵌入输入维标称值                                                        |
| `pulse_seed`             | `20240315` | 词表各向同性采样子空间与近邻参考集的随机种子                              |
| `vocab_cache_dir`        | `None`     | 词表索引磁盘缓存目录，默认位于 `.syn8` 同目录 `.vocab_cache/`             |
| `seq_theta`              | `0.4`      | 锚段打分的余弦阈值                                                        |
| `seq_steps`              | `6`        | 召回时的脉冲步数                                                          |
| `graph_pos_debias`       | `1.0`      | 位置偏置衰减系数，`0` 为关闭                                              |
| `graph_out_degree`       | `3`        | 每个 attender 保留的出边数                                                |
| `graph_max_in_degree`    | `4`        | 每个目标的入度上限                                                        |
| `graph_causal`           | `True`     | 是否按因果下三角与镜像规则构图（原生双向模型设 `False`）                  |
| `graph_sym_debias`       | `False`    | 是否按对称相对距离 `\|i-j\|` 计算位置纠偏                                 |
| `graph_mutual_boost`     | `0.0`      | 双向互注意几何均值增益系数                                                |
| `unbiased`               | `False`    | 无纠偏模式快捷开关（自动设 `graph_pos_debias=0` 且 `graph_causal=False`） |
| `skip_qa_forward`        | `True`     | 问答模式下跳过未使用的块编码前向                                          |
| `graph_gate_keep`        | `0.5`      | 锚段游标门限的分位                                                        |
| `ref_anchor_k`           | `5`        | 每轮召回保留的锚段数                                                      |
| `recall_per_carrier_k`   | `1`        | 每个载体展开的候选段数                                                    |
| `recall_neighbor_radius` | `0`        | 召回段邻接扩散半径（如 `1` 会同时带出 `s±1` 避免切块断句）                |
| `gen_max_new_tokens`     | `512`      | 生成上限                                                                  |
| `device`                 | `"cpu"`    | 计算设备                                                                  |

### `SynapticaMemory(input_size, num_slots, *, ...)`

`input_size` 必须等于编码器的 `num_neurons`；`num_slots` 为初始槽位容量，写入时按需扩容。其余关键字参数：`device=None`、`lateral_cfg=None`、`store=None`、`max_cached_segments=0`、`path=None`。`lateral_cfg` 决定侧向边与召回参数，`store` 可换成 `SegmentStore` 做磁盘落盘。

`path` 指向单文件记忆：文件不存在则新建，存在则载入 `mem`、侧向边、去重索引与元数据，段词元序列留在文件里由 `mmap` 按需读取并在会话内构建向量化索引与增量倒排表。写入落在会话内存中，调用 `save(path=None)` 提交；每次提交写一个带 CRC 的 commit 槽（双槽交替），被截断的文件回落到上一个 commit。词表各向同性索引按模型权重与分词器 SHA-256 指纹独立落盘缓存，切换模型时自动失效重建。

### `LateralConfig`

| 字段                        | 默认值 | 说明                     |
| --------------------------- | ------ | ------------------------ |
| `alpha`                     | `1.0`  | 新边权重缩放             |
| `max_weight`                | `2.0`  | 边权上限（正负同界）     |
| `max_out_degree`            | `3`    | 每个源节点保留的出边数   |
| `max_new_edges_per_segment` | `1`    | 每段新增边预算           |
| `lr`                        | `10.0` | 权重学习率               |
| `decay`                     | `0.01` | 权重衰减                 |
| `neg_gain`                  | `1.0`  | 负边增益                 |
| `attn_q`                    | `0.25` | 生成注意力质量的分位切点 |
| `recall_fire_theta`         | `0.7`  | 召回阈值比例             |
| `mem_beta`                  | `0.5`  | 膜电位保留系数           |
| `pfc_z_coef`                | `0.40` | 召回增益的 z 系数        |

### 后端

`QwenBackend(model_path, *, device=None, dtype=torch.bfloat16, lazy=False, attn_implementation=None, device_map=None, max_memory=None, expand_kv_in_generate=None, load_in_8bit=False)`
该后端为 Qwen3.5 架构设计，实现了上述契约。接入其他模型时实现同名方法即可，需求：

1. `truncated_hidden_attn` 必须返回该层在纯输入序列上的段级注意力图
2. `generate_ids` 必须支持 `prompts_are_ids=True`。

我们非常欢迎开源社区为我们提供其他模型架构的后端！

## 目录

```
./
├── session.py          # Synaptica、SynapticaConfig、结果类型
├── types.py            # Span 等共享类型
├── segmenter.py        # 分块切段
├── ann/
│   ├── attention_graph.py   # 段级注意力图与聚合
│   ├── encoder.py           # 编码器与词表索引绑定
│   ├── vocab_index.py       # 词表各向同性索引与倒排剪枝
│   ├── seq_match.py         # 双侧对角序列对齐与锚点去重
│   ├── gen_attn_reward.py   # 生成注意力奖励
│   ├── chunked_attn.py      # 分块注意力
│   ├── fast_attn.py         # GQA 展开注意力
│   └── llm/
│       ├── backend.py       # 语言模型后端
│       └── capture.py       # 注意力捕获
└── snn/
    ├── memory.py        # 记忆本体与召回
    ├── memfile.py       # 单文件 .syn8 存储与 mmap
    ├── node.py          # 突触矩阵与侧向边
    └── store.py         # 段落盘
```

## 许可证

Apache License 2.0。
