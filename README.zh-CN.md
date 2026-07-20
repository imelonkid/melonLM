# melonLM 🍈

**从零训练一个语言模型——并且真正理解每一行代码。**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%E4%BB%85%E7%94%A8%20tensor%20%2B%20autograd-ee4c2c.svg)](https://pytorch.org/)
[![Apple Silicon](https://img.shields.io/badge/%E8%BF%90%E8%A1%8C%E4%BA%8E-MacBook%20(MPS)-black.svg)](https://developer.apple.com/metal/pytorch/)

[English](./README.md) | 简体中文

melonLM 是一套**动手实践型课程**，完整走通 LLM 训练的全生命周期——数据清洗、BPE 分词、Transformer 架构、预训练、指令微调（SFT）、采样策略、消融实验——方式是**把一切亲手写出来**。

PyTorch 只用 `tensor + autograd + MPS`。不用 `torch.nn` 的层、不用 `torch.optim`、不用 `transformers`、不用 `tiktoken`。每个公式在 notebook 里逐符号讲解，配可手算验证的小数字例子、可视化和断言式验收。

> ⚠️ **这是一个教学项目。** 目标是端到端*理解* LLM 训练，而不是产出可用的模型。最终的模型（昵称**瓜** 🍈，630 万参数）只会它被教过的两件事——原样复述和文本续写，无法真正对话。诚实的差距对比见下方[对照表](#离真正的聊天模型有多远)。

## 为什么是 melonLM？

多数"手搓 GPT"教程止步于架构，melonLM 走得更远：

- 🔬 **全部手写**——字节级 BPE（增量 pair 计数）、多头因果注意力、LayerNorm、AdamW（双动量+偏差修正）、warmup+cosine 调度、梯度裁剪、loss mask、greedy/temperature/top-k/top-p 采样
- 📐 **公式逐符号讲解**——正弦位置编码、缩放点积注意力、交叉熵（含 *loss ≈ ln V* 黄金锚点）、AdamW——每个都配可手算复核的数字例子
- ✅ **验收驱动**——每个阶段以可视化检查和 `assert` 收尾；断言曾抓出一个真实 bug（lm_head 初始化不当让初始 loss 恰好偏高 σ²/2）
- 🧪 **真实实验、负结果照记**——归纳头涌现研究从一次记录在案的失败（0.5M 模型：抄写≈续写，−1.4pt）走到决定性成功（8M 模型：**分叉 +39.4pt**），横跨项目三个阶段
- 🖥️ **笔记本可跑**——课程内所有训练在 Apple Silicon MacBook（MPS 后端）上分钟级完成

## Demo

完成课程后，和你亲手造的模型聊天：

```
$ python chat.py
melonLM 🍈 (6.3M 参数, mps) — 输入 exit 退出

你: 请原样重复：明天早上去公园跑步。
瓜: 明天早上去去殿头。          ← 你训出来的归纳头在抄写（然后跑偏）

你: 你好
瓜: 1998年全体奖。              ← 630 万参数的纯维基百科浓度
```

跑偏在数值上是诚实的：64% 的 teacher-forcing 抄写命中率意味着连对 10 个 token 的概率只有 0.64¹⁰ ≈ 1%。回路存在，规模是上限。

## 离真正的聊天模型有多远？

| 维度 | 瓜 (melonLM) | 可用的聊天模型 | 差距 |
|---|---|---|---|
| 参数量 | 6.3M | 0.5B~7B 起步 | ~100-1000× |
| 预训练数据 | 250 万 token（维基子集） | 数万亿 token：网页/书籍/代码/对话混合 | ~10⁶× |
| SFT 数据 | 8000 条合成模板（2 种任务） | 几十万~百万条真人/强模型写的多样指令，多轮对话 | 质与量双差 |
| 对齐 | 无 | RLHF/DPO：教它"什么是好回答"、拒绝有害请求 | 完整缺失的一个训练阶段 |
| 上下文 | 128 token | 4k~128k，RoPE 位置编码 | ~100× |

想要自己的可用聊天模型，正确路径是**微调开源模型**（如 Qwen + LoRA），而不是从零训练。melonLM 给你的是：调包之前，先知道包里每一行在干什么。

## 课程表

| 阶段 | Notebook | 亲手写什么 | 关键验收 |
|---|---|---|---|
| 0 | `00_setup.ipynb` | 环境与 MPS benchmark | MPS 加速验证 |
| 1 | `01_data_prep.ipynb` | 语料清洗管线 | 去重/统计/图表 |
| 2 | `02_tokenizer.ipynb` | 字节级 BPE 训练与编解码 | `decode(encode(x)) == x` 零误差 |
| 3a | `03_attention.ipynb` | Embedding、正弦 PE、多头因果注意力 | 注意力热力图、因果性检查 |
| 3b | `03_transformer_block.ipynb` | LayerNorm、残差、FFN/GELU、完整 GPT | 48.7 万参数梯度畅通无 NaN |
| 4 | `04_pretrain.ipynb` | 交叉熵、AdamW、lr 调度、裁剪、训练循环 | 初始 loss ≈ ln(V) 锚点；loss/lr/梯度范数曲线；文本进化史 |
| 5 | `05_sft.ipynb` | 指令数据、packing、loss mask | 格式行为质变（以首 token 分布度量） |
| 6 | `06_inference.ipynb` | greedy / temperature / top-k / top-p | T→0 ≡ argmax；top-p 最小覆盖集；逐步概率图 |
| 7 | `07_ablation.ipynb` | 4 组控制变量实验 | 见下方实验发现 |

## 消融实验精选发现

- **lr 甜点是宽平台而非尖峰**（0.5M 模型为 3e-3~1e-2）。稳定性主要来自 AdamW 的 √v 归一化——lr=0.1 都没炸，lr=1e-2 关掉梯度裁剪也稳
- **跨词表的 loss 不可直接比**，须换算 nats/char（`L_char = L_token × N_tok/N_char`）；vocab 3000 在压缩率和每字符损失上双赢
- **最优 lr 与宽度成反比**：d=64 → ~1e-2，d=256 → ~2e-3（宽 4 倍、lr 小 4 倍）——这是修复一次混杂变量事故时发现的，事故本身也作为反面教材记录在 notebook 里
- **归纳头随规模涌现**：抄写-续写准确率分叉从 −1.4pt（0.5M，持平）到 +12.6pt（8M，欠拟合）到 **+39.4pt**（8M，训练到位），且判据在实验前预注册

## 快速开始

**环境**：macOS (Apple Silicon) 或任何能跑 PyTorch 的机器，Python 3.10+。依赖仅三个：

```bash
pip install torch matplotlib numpy
```

**运行课程**：

```bash
git clone git@github.com:imelonkid/melonLM.git && cd melonLM
jupyter lab
# 依次运行 notebooks 00 → 07。
# 01_data_prep 会下载并清洗中文维基子集（约 27MB）。
# 每个 notebook 自成一体：理论 → 手算例子 → 代码 → 验收断言。
```

**和模型聊天**（完成 07 的实验 D 之后）：

```bash
python chat.py
# /t 0.2    低温模式——抄写任务表现最佳
```

## 项目结构

```
melonLM/
├── PLAN.md                        # 路线图与各阶段验收记录
├── chat.py                        # 训练好的模型的终端 REPL
├── notebooks/                     # 课程本体（00 → 07）
├── melon/                         # 可复用手写模块
│   ├── tokenizer.py               #   字节级 BPE
│   ├── model.py                   #   Transformer 组件 + GPT
│   ├── train.py                   #   损失/AdamW/调度/取批
│   └── sample.py                  #   采样策略
├── data/                          # 语料（不入库；见 notebook 01）
└── checkpoints/                   # 权重（不入库）+ tokenizer.json
```

## 设计原则

1. **只有三个依赖**——`torch`（tensor/autograd/MPS）、`matplotlib`、`numpy`。其余一切都是学习机会
2. **直觉先于实现**——每个概念先讲*为什么必须存在*、*没有它会坏在哪*
3. **小例子先行**——新概念先在 `seq_len=4, d_model=8` 上演示，再上真实规模
4. **锚点驱动开发**——找到理论必然的数字（初始 loss = ln V、warmup 顶点 = peak_lr……）用断言钉死
5. **负结果也是结果**——失败连同证据链记录在案，不删除

## 路线图

可能的延伸（这个平台让它们都变得可亲近）：

- [ ] KV cache 推理加速
- [ ] RoPE vs 正弦位置编码消融
- [ ] 全量语料上更大规模的正式训练
- [ ] melonLM 2.0：LoRA 微调开源模型，获得真正的聊天能力

## 参考文献

- Vaswani et al., [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) (2017)
- Radford et al., *Language Models are Unsupervised Multitask Learners* (GPT-2, 2019)
- Kingma & Ba, [*Adam*](https://arxiv.org/abs/1412.6980) (2014)；Loshchilov & Hutter, [*AdamW*](https://arxiv.org/abs/1711.05101) (2017)
- Holtzman et al., [*The Curious Case of Neural Text Degeneration*](https://arxiv.org/abs/1904.09751) (2020)
- Kaplan et al., [*Scaling Laws for Neural Language Models*](https://arxiv.org/abs/2001.08361) (2020)
- Olsson et al., [*In-context Learning and Induction Heads*](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) (Anthropic, 2022)

## License

[MIT](./LICENSE)
