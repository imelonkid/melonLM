# melonLM 🍈

**Train a language model from scratch — and actually understand every line.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-tensor%20%2B%20autograd%20only-ee4c2c.svg)](https://pytorch.org/)
[![Apple Silicon](https://img.shields.io/badge/Runs%20on-MacBook%20(MPS)-black.svg)](https://developer.apple.com/metal/pytorch/)

English | [简体中文](./README.zh-CN.md)

melonLM is a **hands-on curriculum** that walks through the *entire* lifecycle of training an LLM — data cleaning, BPE tokenization, Transformer architecture, pretraining, instruction fine-tuning (SFT), sampling strategies, and ablation studies — by **writing everything by hand**.

PyTorch is used only for `tensor + autograd + MPS`. No `torch.nn` layers, no `torch.optim`, no `transformers`, no `tiktoken`. Every formula is explained symbol by symbol in the notebooks, backed by tiny hand-computed examples, visualizations, and assertion-based acceptance tests.

> ⚠️ **This is a teaching project.** The goal is to *understand* LLM training end to end, not to produce a usable model. The final model (nicknamed **Gua** 🍈, 6.3M parameters) can only perform the tasks it was taught — verbatim repetition and text continuation. It cannot hold a conversation. See [the gap table](#how-far-is-this-from-a-real-chat-model) below for an honest comparison.

## Why melonLM?

Most "build a GPT" tutorials stop at the architecture. melonLM goes further:

- 🔬 **Everything handwritten** — byte-level BPE (incremental pair counting), multi-head causal attention, LayerNorm, AdamW (both moments + bias correction), warmup+cosine schedule, gradient clipping, loss masking, greedy/temperature/top-k/top-p sampling
- 📐 **Formulas taught symbol by symbol** — sinusoidal position encoding, scaled dot-product attention, cross-entropy (with the *loss ≈ ln V* golden anchor), AdamW — each with a small numeric example you can verify by hand
- ✅ **Acceptance-driven** — every stage ends with visual checks and `assert`s; one assertion caught a real bug (an lm_head init that inflated the initial loss by exactly σ²/2)
- 🧪 **Real experiments, negative results included** — the induction-head emergence study went from a documented failure (0.5M model: copy ≈ continue, −1.4pt) to a decisive success (8M model: **+39.4pt divergence**) across three stages of the project
- 🖥️ **Runs on a laptop** — every training run in the curriculum completes in minutes on an Apple Silicon MacBook (MPS backend)

## Demo

After completing the curriculum, chat with your own hand-built model:

```
$ python chat.py
melonLM 🍈 (6.3M params, mps) — type exit to quit

You: 请原样重复：明天早上去公园跑步。
Gua: 明天早上去去殿头。          ← the induction head you trained, copying (then drifting)

You: 你好
Gua: 1998年全体奖。              ← 6.3M params of pure Wikipedia energy
```

The drift is quantitatively honest: 64% teacher-forcing copy accuracy means a 10-token verbatim streak has probability 0.64¹⁰ ≈ 1%. The circuit exists; the scale is the limit.

## How far is this from a real chat model?

| Dimension | Gua (melonLM) | Usable chat models | Gap |
|---|---|---|---|
| Parameters | 6.3M | 0.5B–7B minimum | ~100–1000× |
| Pretraining data | 2.5M tokens (Wikipedia subset) | Trillions of tokens: web, books, code, dialogue | ~10⁶× |
| SFT data | 8,000 synthetic examples (2 task types) | 100k–1M+ diverse human/model-written instructions, multi-turn | quality *and* quantity |
| Alignment | None | RLHF/DPO: teaching "what makes an answer good", refusing harmful requests | an entire missing training stage |
| Context length | 128 tokens | 4k–128k, RoPE | ~100× |

If you want your own usable chat model, the right path is **fine-tuning an open-source model** (e.g. Qwen + LoRA) — not training from scratch. What melonLM gives you is the ability to know exactly what's inside the packages you'll be calling.

## Curriculum

| Stage | Notebook | What you hand-write | Key acceptance |
|---|---|---|---|
| 0 | `00_setup.ipynb` | Environment, MPS benchmark | MPS speedup verified |
| 1 | `01_data_prep.ipynb` | Corpus cleaning pipeline | Dedup / stats / charts |
| 2 | `02_tokenizer.ipynb` | Byte-level BPE, train + encode/decode | `decode(encode(x)) == x`, zero errors |
| 3a | `03_attention.ipynb` | Embedding, sinusoidal PE, multi-head causal attention | Attention heatmaps, causality check |
| 3b | `03_transformer_block.ipynb` | LayerNorm, residuals, FFN/GELU, full GPT | Gradients flow through 487k params, no NaN |
| 4 | `04_pretrain.ipynb` | Cross-entropy, AdamW, LR schedule, clipping, training loop | Initial loss ≈ ln(V) anchor; loss/LR/grad-norm curves; text evolution log |
| 5 | `05_sft.ipynb` | Instruction data, packing, loss masking | Format behavior flips (measured by first-token distribution) |
| 6 | `06_inference.ipynb` | Greedy / temperature / top-k / top-p | T→0 ≡ argmax; top-p minimal covering set; per-step probability charts |
| 7 | `07_ablation.ipynb` | 4 controlled experiments | See findings below |

## Selected findings from the ablation studies

- **LR sweet spot is a wide plateau, not a peak** (3e-3–1e-2 for the 0.5M model). Stability comes mainly from AdamW's √v normalization — training survived lr=0.1, and even lr=1e-2 *without* gradient clipping
- **Cross-vocabulary losses are incomparable** until converted to nats/char (`L_char = L_token × N_tok/N_char`); vocab 3000 beats vocab 500 on both compression and per-char loss
- **Optimal LR scales inversely with width**: d=64 → ~1e-2, d=256 → ~2e-3 (a 4× width increase, a ~4× LR decrease) — discovered by fixing a confounded-variable accident, which is documented in the notebook as a cautionary tale
- **Induction heads emerge with scale**: copy-vs-continue accuracy went from −1.4pt (0.5M, flat) to +12.6pt (8M, undertrained) to **+39.4pt** (8M, properly trained), with the success criterion pre-registered before running

## Quick start

**Requirements**: macOS (Apple Silicon) or any PyTorch-capable machine, Python 3.10+. Three dependencies:

```bash
pip install torch matplotlib numpy
```

**Run the curriculum**:

```bash
git clone git@github.com:imelonkid/melonLM.git && cd melonLM
jupyter lab
# Run notebooks 00 → 07 in order.
# 01_data_prep downloads and cleans a Chinese Wikipedia subset (~27MB).
# Each notebook is self-contained: theory → hand-computed example → code → acceptance asserts.
```

**Chat with your model** (after Experiment D in notebook 07):

```bash
python chat.py
# /t 0.2    low temperature — best for the copy task
```

## Project structure

```
melonLM/
├── PLAN.md                        # Roadmap with per-stage acceptance records
├── chat.py                        # Terminal REPL for the trained model
├── notebooks/                     # The curriculum (00 → 07)
├── melon/                         # Reusable hand-written modules
│   ├── tokenizer.py               #   byte-level BPE
│   ├── model.py                   #   Transformer components + GPT
│   ├── train.py                   #   losses, AdamW, schedule, batching
│   └── sample.py                  #   sampling strategies
├── data/                          # Corpus (not committed; see notebook 01)
└── checkpoints/                   # Weights (not committed) + tokenizer.json
```

## Design principles

1. **Three dependencies only** — `torch` (tensor/autograd/MPS), `matplotlib`, `numpy`. Everything else is a learning opportunity
2. **Intuition before implementation** — every concept starts with *why it must exist* and *what breaks without it*
3. **Tiny examples first** — new concepts are demonstrated at `seq_len=4, d_model=8` before real scale
4. **Anchor-driven development** — find the theoretically inevitable number (initial loss = ln V, warmup peak = peak_lr, …) and pin it with an assert
5. **Negative results are results** — failures are documented with evidence chains, not deleted

## Roadmap

Possible extensions (the platform makes them all approachable):

- [ ] KV cache for faster inference
- [ ] RoPE vs. sinusoidal position encoding ablation
- [ ] A serious training run at larger scale on the full corpus
- [ ] melonLM 2.0: LoRA fine-tuning of an open-source model for actual chat capability

## References

- Vaswani et al., [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) (2017)
- Radford et al., *Language Models are Unsupervised Multitask Learners* (GPT-2, 2019)
- Kingma & Ba, [*Adam*](https://arxiv.org/abs/1412.6980) (2014); Loshchilov & Hutter, [*AdamW*](https://arxiv.org/abs/1711.05101) (2017)
- Holtzman et al., [*The Curious Case of Neural Text Degeneration*](https://arxiv.org/abs/1904.09751) (2020)
- Kaplan et al., [*Scaling Laws for Neural Language Models*](https://arxiv.org/abs/2001.08361) (2020)
- Olsson et al., [*In-context Learning and Induction Heads*](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) (Anthropic, 2022)

## License

[MIT](./LICENSE)
