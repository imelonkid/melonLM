# melonLM 落地计划

> 目标：从零训练一个小型语言模型，通过 Jupyter Notebook 手动实现核心逻辑，
> 全面学习模型训练全生命周期原理。最小化外部依赖，每一步都有明确的可验收标准和可视化工具。

## 依赖原则

只保留三类库，其余全部手写：

- `torch`：只用 tensor + autograd + MPS 后端，不使用 `torch.nn` 高层封装
  （Linear / Attention / LayerNorm 全部手写 forward）
- `matplotlib`：几乎所有可视化都靠它，不引入额外的 dashboard 工具
- `numpy`（可选）：用于早期练习纯矩阵运算，体会性能差异

明确不用：`transformers`、`datasets`、`tiktoken`（分词器自己写）、`wandb`（用 matplotlib 手动画 loss 曲线代替）。

## 项目目录结构

```
melonLM/
├── PLAN.md                  # 本落地计划
├── README.md                 # 项目说明
├── notebooks/
│   ├── 00_setup.ipynb            # 环境搭建与MPS验证
│   ├── 01_data_prep.ipynb        # 数据清洗与统计
│   ├── 02_tokenizer.ipynb        # 手写BPE分词器
│   ├── 03_attention.ipynb        # Self-Attention手写与可视化
│   ├── 03_transformer_block.ipynb # 完整Transformer Block
│   ├── 04_pretrain.ipynb         # 预训练
│   ├── 05_sft.ipynb              # 指令微调
│   ├── 06_inference.ipynb        # 推理与采样策略
│   └── 07_ablation.ipynb         # 消融实验与复盘
├── melon/                    # 可复用的手写模块（避免notebook重复代码）
│   ├── tokenizer.py               # BPE分词器实现
│   ├── model.py                   # 手写Transformer各模块
│   ├── train.py                   # 训练循环
│   └── viz_utils.py               # 可视化工具函数
├── data/
│   ├── raw/                   # 原始语料
│   └── processed/             # 清洗后的语料
└── checkpoints/               # 模型权重保存
```

## 总体节奏（建议 6-8 周，业余时间，可按实际情况灵活压缩/拉长）

| 阶段 | 预计耗时 | 核心产出 |
|---|---|---|
| 0. 环境搭建 | 0.5 天 | 能跑通 MPS 加速的 hello-world |
| 1. 数据准备 | 2-3 天 | 清洗后的语料 + 统计报告 |
| 2. 分词器 | 3-5 天 | 手写 BPE，encode/decode 零误差 |
| 3. 模型架构 | 1-1.5 周 | 手写 Transformer，逐模块验证 |
| 4. 预训练 | 3-5 天 | 能续写通顺句子的小模型 |
| 5. 微调 | 3-4 天 | 能简单问答的模型 |
| 6. 推理与采样 | 2-3 天 | 支持多种采样策略的推理脚本 |
| 7. 复盘与消融 | 3-5 天 | 至少 3 组对比实验 + 笔记总结 |

---

## 阶段 0：环境搭建（半天）

**任务**
- 建项目目录结构
- 装最小依赖：`torch`（含 MPS 支持）、`matplotlib`、`numpy`（可选）
- 验证 `torch.backends.mps.is_available()` 返回 True，跑一个矩阵乘法测速对比 CPU vs MPS

**验收**
- `00_setup.ipynb` 跑通，打印出 MPS 可用 + 简单 benchmark 结果

**状态**：✅ 已完成（MPS 可用，CPU/MPS benchmark 通过）

---

## 阶段 1：数据准备（2-3天）

**任务**
- 选定语料（建议先用中文，几十MB量级，比如维基百科子集或感兴趣的小说文本）
- 手写清洗脚本：去重、去空行、简单过滤（去HTML标签、去异常字符）

**验收**
- `01_data_prep.ipynb` 输出：清洗前后字符数对比、词频分布直方图
- 明确的语料统计报告（总字符数、去重率、平均句长）

**选定**：语料=中文维基百科子集（zhwiki latest 分片，流式提取），规模=几十MB（`TARGET_MB=40`）
**状态**：✅ 已完成（corpus.txt 生成，清洗/繁转简/去重/统计可视化通过）

---

## 阶段 2：分词器（3-5天，重点难点）

**任务**
- 手写 BPE 训练算法（统计pair频率→合并→循环，控制在词表大小几千到一万）
- 手写 encode/decode

**验收**（必须全部通过才算过关）
- `decode(encode(text)) == text`，对至少100条测试样本零误差
- 词表大小随合并轮次增长曲线
- 挑5个句子可视化"合并树"，直观展示subword如何形成
- 记录：词表大小 vs 平均token长度的权衡表格

**选定**：字节级 BPE（byte-level，无损可逆），在 2-3MB 子集上训练（`TRAIN_MB=2.5`, `VOCAB_SIZE=3000`）；实现封装在 `melon/tokenizer.py`（增量 pair 计数）
**状态**：✅ 已完成（本机运行验收通过，tokenizer.json 已保存）

---

## 阶段 3：模型架构（1-1.5周，核心阶段）

按模块顺序手写，每写完一个模块就单独验证，不要等全部写完再debug：

1. **Embedding + 位置编码**（1天）✅ `03_attention.ipynb`
   验收：位置编码热力图，能看出正弦波纹路
2. **Self-Attention**（2天）✅ `03_attention.ipynb`
   验收：注意力权重热力图；验证multi-head不同head学到不同模式
3. **LayerNorm + 残差**（0.5天）✅ `03_transformer_block.ipynb`
   验收：归一化前后激活值均值方差对比图
4. **FFN + 完整Block堆叠**（1天）✅ `03_transformer_block.ipynb`
   验收：逐层打印shape确保维度正确；随机输入跑一次forward无报错
5. **完整模型组装**（1-2天）✅ `03_transformer_block.ipynb`
   验收：随机初始化跑一次forward+backward，梯度能正常回传（无None/NaN）

**里程碑验收**：得到一个能跑通forward+backward、参数量可配置（10万-1亿）的完整Transformer实现，且每个子模块都有独立可视化验证记录。

**实现方式**：仅 torch tensor+autograd 手写，模块在 `melon/model.py`（已含 TokenEmbedding / sinusoidal_pe / softmax / MultiHeadSelfAttention）；配置 d_model=128, n_heads=4（可调）
**状态**：✅ 已完成（03_attention.ipynb 与 03_transformer_block.ipynb 均验收通过，GPT forward+backward 梯度畅通）

---

## 阶段 4：预训练（3-5天）

**任务**
- 手写训练循环：forward→loss→backward→optimizer.step()
- 实现学习率调度（warmup+cosine）、梯度裁剪
- 先用入门档（几十万参数）跑通全流程，再切到进阶档（1000万-1亿参数）正式训练

**验收**
- Loss曲线（明显下降趋势，无异常震荡/爆炸）
- 学习率调度曲线（形状符合预期）
- 梯度范数曲线（观察是否有梯度消失/爆炸）
- 每隔N步生成文本样本，整理成"进化过程"文档（从乱码到通顺句子）

**选定**：入门档 d=64/L=2（~50万参数），8MB 语料子集，3000 步；lm_head 采用 GPT-2 式 std=0.02 小初始化（保证开训 loss≈ln V 锚点）
**状态**：✅ 已完成（loss 8.0→验收线以下，调度/裁剪/进化史均达标，模型存 checkpoints/pretrain_entry.pt）

---

## 阶段 5：微调 SFT（3-4天）

**任务**
- 准备几千条指令-回复数据
- 实现loss mask（只对回复部分计算loss）
- 复用阶段4训练循环微调

**验收**
- 微调前后同一prompt生成结果对比
- Loss曲线（应比预训练收敛更快）

**选定**：指令数据用语料自监督模板构造（续写+抄写两类，4000条），packing 拼接 + token 级 loss mask，复用阶段 4 训练循环
**状态**：✅ 已完成（机制目标全部达成：loss mask/packing/微调收敛快/格式行为质变。负结果记录：抄写任务（归纳头）在 50 万参数下未涌现，两轮加大火力无分叉且出现背题式过拟合——已列为阶段 7 实验议题）

---

## 阶段 6：推理与采样（2-3天）

**任务**
- 手写 greedy、top-k、top-p、temperature 采样

**验收**
- 同一prompt，不同temperature下生成结果对比
- 可视化：每步生成时候选token概率分布柱状图

**选定**：采样策略封装 `melon/sample.py`（greedy/temperature/top-k/top-p，可记录每步分布）；用阶段 5 遗留的"复读机退化"当教学病例
**状态**：◐ 进行中

---

## 阶段 7：复盘与消融实验（3-5天）

**任务**（至少做3组对比）
- 学习率消融：换2-3个不同学习率，对比loss曲线收敛速度
- 词表大小消融：换2个不同BPE词表大小，对比训练速度和生成效果
- 模型规模消融：入门档 vs 进阶档，对比同样训练时长下的效果差异

**验收**
- `07_ablation.ipynb` + 一篇总结笔记，写清楚做了什么实验、观察到什么现象、为什么会这样

**选定**：4 组实验——A 学习率消融（4 档 lr）、B 词表消融（merges_prefix 截断 500 vs 3000，用 nats/char 跨词表可比）、C 规模消融（0.5M vs 8M 同步数）、D 压轴：归纳头涌现条件（8M 标准档重走预训练+SFT，验证抄写/续写准确率分叉）
**状态**：✅ 已完成。核心结论：A—lr 甜点是宽平台（3e-3~1e-2），稳定性主要靠 Adam 归一化而非裁剪；B—跨词表比较必须换算 nats/char，vocab 3000 全面胜出；C—第一轮混杂变量事故（lr 与规模同动）修正后确认最优 lr 与宽度成反比（d×4 → lr÷4）；D—归纳头涌现结案：0.5M 持平(−1.4pt) → 8M 修正版大幅分叉(+39.4pt)，规模+到位的预训练是关键变量，阶段 5 负结果归因成立。总结笔记已落 Obsidian（问题解决/2026-07-20 - melonLM 消融实验总结）

---

## 🎉 项目状态：八个阶段全部完成（2026-07-20）

---

## 注意事项

- 阶段3（模型架构）和阶段7（消融实验）最容易拖时间也最容易被跳过，但学习价值最高，建议预留充足时间
- Mac MPS 后端注意事项：部分新算子（如Flash Attention）可能不支持，需用替代实现；这也是很好的踩坑学习机会
- 推理阶段如需体验量化推理，可关注 Apple 官方 MLX 框架（专为 Apple Silicon 统一内存优化）
