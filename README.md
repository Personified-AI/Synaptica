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

依赖 PyTorch 2.x、`transformers>=4.56`（Qwen3.5 需要 5.x），以及一个能返回中间层隐状态的 Hugging Face 因果语言模型。将本目录（如克隆为 `Synaptica/` 或在仓库内作为 `package/`）的**父目录**加入 `PYTHONPATH` 后按包名导入：

```bash
pip install -r requirements.txt
```

```python
from package.session import Synaptica, SynapticaConfig
from package.snn.memory import SynapticaMemory
from package.ann.llm.backend import QwenBackend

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

1. **槽内子区切分与注意力构图**：存储以 `segment_tokens`（默认 `64`）为槽位粒度，槽内按换行与句读边界自动切分为至多 `8` 个路由子区（`uint8` 位掩码）。每个写块前置因果三视野跨块桥接槽（`write_bridge_slots` 与 `pinned_slots`）后执行一次前向，对第 `layer` 层逐头注意力按子区做 Rényi-$\alpha$（默认 $\alpha = 3$）汇聚、因果列 IDF 加权、软底行峰值归一化与位置偏置扣除；保留显著子区边并将源/目标子区掩码打包进 `.syn8` 边表槽位字段的高 8 位。
2. **词表各向同性索引**：从后端静态词嵌入提取词向量，经中心化与前 8 主成分剥离（All-but-the-Top）得到各向同性半精度单位向量，结合子词有效形态长度与背景近邻中位数密度自标定每个词元的门控权重，并按模型权重与分词器 SHA-256 指纹持久化缓存；记忆写入同步维护增量词元倒排表与前缀/后缀字典树。
3. **序列对齐与子区锚点定位**：查询词元在各向同性空间展开近邻并与词形扩展取并集，经倒排表剪枝筛出候选段；查询段与候选段的双侧词元门控与余弦相似度构成局部对齐矩阵，沿对角线执行双侧连续子段最大正和（对角 Kadane）打分，定位命中区间对应的候选槽位与活跃子区掩码，经查询跨度覆盖与词元去重选出种子锚点。
4. **多跳竞争脉冲召回**：以种子锚点的活跃子区掩码门控出边（仅当源槽活跃子区与边的源掩码相交时导通），以单位接力脉冲沿侧向边按每跳 `k-WTA` 配额（`kwta_schedule`）逐跳竞争传播，并按配置的邻接半径展开。当 `subspan_routing=False` 时走整槽膜电位阈值脉冲传播路径。
5. **流式多头 `Q·K` 原型索引与互补召回**（`enable_kv_index=True`，面向全 NoPE / 混合 NoPE 模型深层跨上下文零字面重叠联想）：写入期在同一前向中按子区抽取 `K` 原型，以首块均值 $\mu_0$ 为锚保存 `int8` 残差方向、`fp16` 残差模长与精确滑动残差和，同时用 Algorithm-R 水塘采样维护 `32` 条多 token 历史查询 `Q`；查询期按滑动均值重中心化并用强度量均值配分函数 $\bar{Z}$ 惰性刷新背景分母 $B_{h,u}$，选出带 `kv_min_slot_gap` 事件间隔的互补锚点执行多跳 `k-WTA` 接力，与词面分支合并进召回前缀树。索引随 `.syn8` 单文件一并落盘与压缩。
6. **生成奖励**：问答阶段按解码注意力质量取 `25%` 分位为切点，质量不低于切点的召回段记为奖励，其余记为惩罚：被奖励的本块段之间、问题槽到载体、问题槽到被奖励段之间新建侧向边；已有边按「质量 − 切点」调制。

## 评测

由于发生了架构级的变更，我们需要一些时间来重新运行这些所有评测。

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
| `reset()`                                                           | 重置节点膜电位与前向计数                                                                        |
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
| `vocab_cache_dir`        | `None`        | 词表索引磁盘缓存目录，默认位于 `.syn8` 同目录 `.vocab_cache/`             |
| `subspan_routing`        | `True`        | 启用槽内 `uint8` 子区切分、逐头 Rényi-$\alpha$ 构图与多跳 `k-WTA` 接力    |
| `renyi_alpha`            | `3.0`         | 子区注意力聚合的 Rényi 阶数                                               |
| `sub_out_degree`         | `3`           | 每个子区保留的出边上限                                                    |
| `sub_max_in_degree`      | `6`           | 每个子区的入度上限                                                        |
| `write_bridge_slots`     | `8`           | 写块前置的因果三视野跨块桥接槽数量（`0` 为关闭）                          |
| `pinned_slots`           | `()`          | 写块桥接前缀中常驻保留的锚定槽位元组                                      |
| `kwta_schedule`          | `(6, 4, 2)`   | 主召回路径每跳保留的 `k-WTA` 竞争胜出槽数                                 |
| `enable_kv_index`        | `False`       | 启用流式多头 `Q·K` 原型索引与互补召回                                     |
| `kv_pre_rope`            | `True`        | 捕获 `Q/K` 时对旋转位置编码施加精确正交逆变换                             |
| `kv_anchor_k`            | `6`           | `Q·K` 互补分支选取的锚点槽数                                              |
| `kv_min_slot_gap`        | `16`          | `Q·K` 互补锚点间的最小槽位事件间隔                                        |
| `kv_kwta_schedule`       | `(3, 2)`      | `Q·K` 互补分支每跳保留的 `k-WTA` 胜出槽数                                 |
| `kv_max_protos_per_subspan` | `4`        | 每个子区抽取的 `K` 原型向量上限                                           |
| `kv_reservoir_size`      | `32`          | Algorithm-R 多 token 参考查询水塘容量                                     |
| `kv_temperature`         | `0.08`        | 多头原型匹配的 softmax 温度                                               |
| `seq_theta`              | `0.4`         | 锚段打分的余弦阈值                                                        |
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
| `max_out_degree`            | `6`    | 每个源节点保留的出边数   |
| `max_new_edges_per_segment` | `2`    | 每段跨前缀新增边预算     |
| `lr`                        | `10.0` | 权重学习率               |
| `decay`                     | `0.01` | 权重衰减                 |
| `neg_gain`                  | `0.0`  | 负边增益                 |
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
├── segmenter.py        # 分块切段与槽内子区切分
├── ann/
│   ├── attention_graph.py   # 段/子区注意力图与 Rényi 聚合
│   ├── kv_index.py          # 流式多头 Q·K 原型索引与惰性重标定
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
