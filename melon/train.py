"""手写训练组件（阶段 4）：交叉熵、AdamW、学习率调度、梯度裁剪、取批。

与 model.py 同一约定：只用 torch 的 tensor + autograd，
不用 torch.nn.functional.cross_entropy / torch.optim —— 所有数学自己写，公式在 04_pretrain.ipynb 精讲。
"""
import math
import torch


# ---------------- 交叉熵损失 ----------------
def cross_entropy(logits, targets):
    """手写交叉熵：L = -mean( log p_model(正确 token) )。

    logits:  (B, T, V)  模型对每个位置下一个 token 的打分
    targets: (B, T)     每个位置的正确答案（token id）
    返回标量 loss。

    数值稳定技巧与 softmax 相同：先减每行最大值再 exp（不改变 softmax 结果）。
    log p = logit - logsumexp(logits)，避免先 exp 再 log 的溢出。
    """
    B, T, V = logits.shape
    x = logits.reshape(B * T, V)                       # (N, V), N = B*T 个独立的分类题
    x = x - x.max(dim=-1, keepdim=True).values         # 数值稳定平移
    log_z = x.exp().sum(dim=-1).log()                  # (N,)  log(Σ exp) = 归一化常数
    idx = torch.arange(B * T, device=logits.device)
    log_p_correct = x[idx, targets.reshape(-1)] - log_z  # (N,) 正确 token 的 log 概率
    return -log_p_correct.mean()


# ---------------- AdamW 优化器 ----------------
class AdamW:
    """手写 AdamW（Loshchilov & Hutter 2017）。

    每个参数维护两份状态：
      m —— 梯度的指数移动平均（一阶矩，"惯性"）
      v —— 梯度平方的指数移动平均（二阶矩，"颠簸度"，决定每个参数自己的步长）
    更新：theta <- theta - lr * ( m_hat / (sqrt(v_hat) + eps) + weight_decay * theta )
    """
    def __init__(self, params, lr=3e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1):
        self.params = params
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.wd = weight_decay
        self.t = 0                                     # 步数计数，用于偏差修正
        self.m = [torch.zeros_like(p) for p in params]
        self.v = [torch.zeros_like(p) for p in params]

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self, lr=None):
        """执行一步更新。lr 可由外部调度器逐步传入（不传则用初始化值）。"""
        lr = self.lr if lr is None else lr
        self.t += 1
        for p, m, v in zip(self.params, self.m, self.v):
            if p.grad is None:
                continue
            g = p.grad
            m.mul_(self.b1).add_(g, alpha=1 - self.b1)          # m = b1*m + (1-b1)*g
            v.mul_(self.b2).addcmul_(g, g, value=1 - self.b2)   # v = b2*v + (1-b2)*g^2
            m_hat = m / (1 - self.b1 ** self.t)                 # 偏差修正：抵消零初始化的冷启动
            v_hat = v / (1 - self.b2 ** self.t)
            p -= lr * (m_hat / (v_hat.sqrt() + self.eps) + self.wd * p)


# ---------------- 学习率调度：线性 warmup + 余弦退火 ----------------
def lr_warmup_cosine(step, max_steps, peak_lr, warmup_steps, min_lr=0.0):
    """step 从 0 数起。前 warmup_steps 线性爬升到 peak_lr，之后余弦下降到 min_lr。"""
    if step < warmup_steps:
        return peak_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)   # 0 -> 1
    return min_lr + 0.5 * (peak_lr - min_lr) * (1 + math.cos(math.pi * progress))


# ---------------- 梯度裁剪（全局范数） ----------------
@torch.no_grad()
def clip_grad_norm(params, max_norm):
    """把所有参数的梯度拼成一个大向量看总范数，超过 max_norm 就整体等比例缩小。
    返回裁剪前的总范数（用于画梯度范数曲线）。"""
    total = math.sqrt(sum(p.grad.pow(2).sum().item() for p in params if p.grad is not None))
    if total > max_norm:
        scale = max_norm / (total + 1e-6)
        for p in params:
            if p.grad is not None:
                p.grad.mul_(scale)
    return total


# ---------------- 带 mask 的交叉熵（SFT 用） ----------------
def cross_entropy_masked(logits, targets, mask):
    """只对 mask=1 的位置计算交叉熵（SFT：只学回复，不学指令）。

    logits:  (B, T, V)
    targets: (B, T)
    mask:    (B, T)  1=计入损失（回复 token），0=忽略（指令/模板 token）

    L = sum( mask * (-log p_correct) ) / sum(mask)
    分母是 mask 的和而不是 B*T：保证「平均每个回复 token 的惊讶度」，
    不会因为一个 batch 里指令占比高而把 loss 稀释。
    """
    B, T, V = logits.shape
    x = logits.reshape(B * T, V)
    x = x - x.max(dim=-1, keepdim=True).values
    log_z = x.exp().sum(dim=-1).log()
    idx = torch.arange(B * T, device=logits.device)
    nll = -(x[idx, targets.reshape(-1)] - log_z)       # (N,) 每个位置的 -log p
    m = mask.reshape(-1).float()
    return (nll * m).sum() / m.sum().clamp(min=1.0)


@torch.no_grad()
def token_accuracy_masked(logits, targets, mask):
    """teacher-forcing 下 mask 位置的 argmax 命中率（确定性评估，比看生成样本更客观）。"""
    pred = logits.argmax(dim=-1)                       # (B, T)
    m = mask.bool()
    if m.sum() == 0:
        return 0.0
    return (pred[m] == targets[m]).float().mean().item()


# ---------------- checkpoint 存取 ----------------
@torch.no_grad()
def load_params(model, path):
    """把 torch.save 存的参数列表按顺序拷回模型（顺序 = model.parameters() 的顺序）。"""
    ckpt = torch.load(path, map_location='cpu')
    params = model.parameters()
    saved = ckpt['params']
    assert len(params) == len(saved), f'参数数量不匹配: 模型 {len(params)} vs checkpoint {len(saved)}'
    for p, s in zip(params, saved):
        assert p.shape == s.shape, f'形状不匹配: {tuple(p.shape)} vs {tuple(s.shape)}'
        p.copy_(s.to(p.device))
    return ckpt.get('cfg')


# ---------------- 随机取批 ----------------
def get_batch(ids, batch_size, block_size, device):
    """从一维 token 序列里随机切 batch_size 个长度 block_size 的窗口。

    ids: (N,) long tensor（整份语料编码后的 token 流）
    返回 x: (B, T) 输入，y: (B, T) 目标 —— y 就是 x 整体右移一位：
        x = ids[i   : i+T]
        y = ids[i+1 : i+T+1]
    每个位置 t 的训练目标：看过 x[:t+1]，预测 y[t]（也就是下一个 token）。
    """
    starts = torch.randint(0, len(ids) - block_size - 1, (batch_size,))
    x = torch.stack([ids[i: i + block_size] for i in starts])
    y = torch.stack([ids[i + 1: i + block_size + 1] for i in starts])
    return x.to(device), y.to(device)


def get_batch_masked(ids, mask, batch_size, block_size, device):
    """SFT 版取批：ids 和 mask 是等长的两条流（packing 拼接的结果），同步切窗口。

    注意 mask 要和 y 对齐（错开一位）：y[t] = ids[i+1+t]，所以 m[t] = mask[i+1+t]。
    """
    starts = torch.randint(0, len(ids) - block_size - 1, (batch_size,))
    x = torch.stack([ids[i: i + block_size] for i in starts])
    y = torch.stack([ids[i + 1: i + block_size + 1] for i in starts])
    m = torch.stack([mask[i + 1: i + block_size + 1] for i in starts])
    return x.to(device), y.to(device), m.to(device)
