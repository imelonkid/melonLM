"""手写采样策略（阶段 6）：greedy / temperature / top-k / top-p。

约定与 model.py 相同：只用 torch tensor 运算，公式在 06_inference.ipynb 精讲。
处理顺序（业界惯例）：温度缩放 -> top-k 截断 -> top-p 截断 -> softmax -> 抽签。
"""
import torch
from .model import softmax


@torch.no_grad()
def sample_next(logits, temperature=1.0, top_k=None, top_p=None):
    """对单步 logits 采样出下一个 token。

    logits: (V,) 模型对下一个 token 的打分
    返回 (next_id: int, probs: (V,))，probs 是实际用于抽签的分布（供可视化）。

    temperature<=0 约定为 greedy（数学上 T->0 的极限就是 argmax）。
    """
    if temperature <= 0:
        idx = int(logits.argmax())
        p = torch.zeros_like(logits)
        p[idx] = 1.0
        return idx, p

    z = logits / temperature                              # 温度缩放：T<1 放大差距，T>1 抹平差距

    if top_k is not None and 0 < top_k < z.numel():
        kth = z.topk(top_k).values[-1]                    # 第 k 大的分数
        z = z.masked_fill(z < kth, float("-inf"))         # 排名 k 之后的全部封死

    if top_p is not None and 0 < top_p < 1.0:
        probs = softmax(z, dim=-1)
        sp, si = probs.sort(descending=True)              # 从大到小排
        cum = sp.cumsum(0)
        drop_sorted = cum > top_p                         # 累积超过 p 之后的丢弃……
        drop_sorted[1:] = drop_sorted[:-1].clone()        # ……但首个越线者保留（右移一位）
        drop_sorted[0] = False                            # 概率最大的永远保留
        drop = torch.zeros_like(drop_sorted).scatter(0, si, drop_sorted)   # 排序位 -> 原词表位
        z = z.masked_fill(drop, float("-inf"))

    probs = softmax(z, dim=-1)
    idx = int(torch.multinomial(probs, 1))
    return idx, probs


@torch.no_grad()
def generate(model, ids, max_new, block_size,
             temperature=1.0, top_k=None, top_p=None, record_probs=False):
    """自回归生成循环：预测 -> 采样 -> 拼接 -> 重复。

    ids: (T,) 1D long tensor（prompt 的 token id）
    返回 (ids_full, steps)；record_probs=True 时 steps=[(chosen_id, probs), ...] 供逐步可视化。
    """
    ids = ids.clone()
    steps = []
    for _ in range(max_new):
        logits = model(ids[-block_size:].unsqueeze(0))[0, -1]   # (V,) 只看最后一个位置
        nid, probs = sample_next(logits, temperature, top_k, top_p)
        if record_probs:
            steps.append((nid, probs.cpu()))
        ids = torch.cat([ids, torch.tensor([nid], device=ids.device)])
    return ids, steps
