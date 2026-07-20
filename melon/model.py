"""手写 Transformer 各模块（只用 torch 的 tensor + autograd，不用 torch.nn 高层封装）。

约定：
- 每个"模块"是一个普通 Python 类，参数就是若干 requires_grad=True 的 tensor。
- 每个类都有 parameters() 返回自己的参数列表，方便后面训练时喂给优化器。
- 所有 forward 用 __call__ 实现，手写矩阵运算，反向传播交给 autograd。

本文件随阶段推进逐步扩充：
- 阶段 3-1：TokenEmbedding、sinusoidal_pe、softmax、Linear、MultiHeadSelfAttention
- 阶段 3-2（当前）：LayerNorm、gelu、FeedForward、Block、GPT
"""
import math
import torch


# ---------------- 基础工具 ----------------
def linear_params(fan_in, fan_out, device="cpu"):
    """手写 Linear 的参数：W (fan_in, fan_out) 用 1/sqrt(fan_in) 缩放，b 置零。"""
    W = (torch.randn(fan_in, fan_out, device=device) / math.sqrt(fan_in)).requires_grad_(True)
    b = torch.zeros(fan_out, device=device, requires_grad=True)
    return W, b


def softmax(x, dim=-1):
    """数值稳定 softmax：先减去最大值再 exp，避免溢出。"""
    x = x - x.max(dim=dim, keepdim=True).values
    e = x.exp()
    return e / e.sum(dim=dim, keepdim=True)


def sinusoidal_pe(seq_len, d_model, device="cpu"):
    """正弦位置编码 (seq_len, d_model)。偶数维用 sin、奇数维用 cos，不同维度频率不同。"""
    pe = torch.zeros(seq_len, d_model, device=device)
    pos = torch.arange(seq_len, device=device).float().unsqueeze(1)                 # (T,1)
    div = torch.exp(torch.arange(0, d_model, 2, device=device).float()
                    * (-math.log(10000.0) / d_model))                              # (d_model/2,)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


# ---------------- Token 嵌入 ----------------
class TokenEmbedding:
    """把 token id 查成向量。权重是 (vocab_size, d_model) 的可训练矩阵，前向就是按行索引。"""
    def __init__(self, vocab_size, d_model, device="cpu"):
        self.weight = (torch.randn(vocab_size, d_model, device=device) * 0.02).requires_grad_(True)

    def parameters(self):
        return [self.weight]

    def __call__(self, idx):        # idx: (B, T) long tensor
        return self.weight[idx]     # -> (B, T, d_model)


# ---------------- 多头自注意力 ----------------
class MultiHeadSelfAttention:
    """因果（causal）多头自注意力，全部手写。

    forward 步骤：
      x --Wq/Wk/Wv--> q,k,v --拆多头--> 每头算注意力(带因果掩码) --合并--> 过 Wo
    """
    def __init__(self, d_model, n_heads, device="cpu"):
        assert d_model % n_heads == 0, "d_model 必须能被 n_heads 整除"
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.Wq, self.bq = linear_params(d_model, d_model, device)
        self.Wk, self.bk = linear_params(d_model, d_model, device)
        self.Wv, self.bv = linear_params(d_model, d_model, device)
        self.Wo, self.bo = linear_params(d_model, d_model, device)

    def parameters(self):
        return [self.Wq, self.bq, self.Wk, self.bk,
                self.Wv, self.bv, self.Wo, self.bo]

    def _split_heads(self, t):
        B, T, C = t.shape
        return t.reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)   # (B, nh, T, hd)

    def __call__(self, x, return_attn=False):
        B, T, C = x.shape
        q = self._split_heads(x @ self.Wq + self.bq)      # (B, nh, T, hd)
        k = self._split_heads(x @ self.Wk + self.bk)
        v = self._split_heads(x @ self.Wv + self.bv)

        # 缩放点积注意力分数：(B, nh, T, T)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # 因果掩码：位置 t 只能看到 <= t，未来位置(上三角)置 -inf，softmax 后变 0
        mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        att = att.masked_fill(mask, float("-inf"))
        att = softmax(att, dim=-1)

        out = att @ v                                     # (B, nh, T, hd)
        out = out.transpose(1, 2).reshape(B, T, C)        # 合并多头 -> (B, T, C)
        out = out @ self.Wo + self.bo
        if return_attn:
            return out, att                               # att: (B, nh, T, T) 供可视化
        return out


# ---------------- LayerNorm ----------------
class LayerNorm:
    """层归一化：对每个 token 向量（最后一维）独立做"减均值、除标准差"，
    再用可学习的 gamma / beta 恢复表达能力。

    y = gamma * (x - mean) / sqrt(var + eps) + beta
    """
    def __init__(self, d_model, device="cpu"):
        self.gamma = torch.ones(d_model, device=device, requires_grad=True)   # 缩放，初始 1 = 不缩放
        self.beta = torch.zeros(d_model, device=device, requires_grad=True)   # 平移，初始 0 = 不平移
        self.eps = 1e-5                                                       # 防止除以 0

    def parameters(self):
        return [self.gamma, self.beta]

    def __call__(self, x):                                # x: (B, T, d_model)
        mean = x.mean(dim=-1, keepdim=True)               # (B, T, 1) 每个 token 自己的均值
        var = x.var(dim=-1, keepdim=True, unbiased=False) # (B, T, 1) 有偏方差（除 n 而不是 n-1）
        x_hat = (x - mean) / torch.sqrt(var + self.eps)   # 标准化：均值 0、方差 1
        return self.gamma * x_hat + self.beta             # 可学习的还原自由度


# ---------------- FFN ----------------
def gelu(x):
    """GELU 激活（tanh 近似版，GPT-2 同款）：比 ReLU 平滑，负半轴不完全归零。"""
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))


class FeedForward:
    """逐位置前馈网络：先放大 4 倍（d_model -> 4*d_model），过 GELU，再压回来。

    每个 token 独立过同一个两层 MLP，token 之间零交流（交流是注意力的活）。
    """
    def __init__(self, d_model, device="cpu"):
        self.W1, self.b1 = linear_params(d_model, 4 * d_model, device)   # 升维
        self.W2, self.b2 = linear_params(4 * d_model, d_model, device)   # 降维

    def parameters(self):
        return [self.W1, self.b1, self.W2, self.b2]

    def __call__(self, x):                    # x: (B, T, d_model)
        h = gelu(x @ self.W1 + self.b1)       # (B, T, 4*d_model)
        return h @ self.W2 + self.b2          # (B, T, d_model)


# ---------------- Transformer Block ----------------
class Block:
    """一层 Transformer（Pre-LN 结构，GPT-2 同款）：

        x = x + attn(ln1(x))    # 交流：看上文
        x = x + ffn(ln2(x))     # 消化：各自加工

    残差 x + f(x) 让梯度有一条永远畅通的直达通道，深层堆叠不再梯度消失。
    """
    def __init__(self, d_model, n_heads, device="cpu"):
        self.ln1 = LayerNorm(d_model, device)
        self.attn = MultiHeadSelfAttention(d_model, n_heads, device)
        self.ln2 = LayerNorm(d_model, device)
        self.ffn = FeedForward(d_model, device)

    def parameters(self):
        return (self.ln1.parameters() + self.attn.parameters()
                + self.ln2.parameters() + self.ffn.parameters())

    def __call__(self, x):                    # x: (B, T, d_model)
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


# ---------------- 完整 GPT ----------------
class GPT:
    """完整的 decoder-only Transformer：

        idx --TokenEmbedding--> +位置编码 --N x Block--> LayerNorm --lm_head--> logits

    logits: (B, T, vocab_size)，第 t 个位置的向量 = "看完前 t 个 token 后，对下一个 token 的打分"。
    """
    def __init__(self, vocab_size, d_model, n_heads, n_layers, max_seq_len, device="cpu"):
        self.max_seq_len = max_seq_len
        self.tok_emb = TokenEmbedding(vocab_size, d_model, device)
        self.pe = sinusoidal_pe(max_seq_len, d_model, device)      # (max_T, d_model) 无参数，不训练
        self.blocks = [Block(d_model, n_heads, device) for _ in range(n_layers)]
        self.ln_f = LayerNorm(d_model, device)                     # 最后一层归一化（GPT-2 惯例）
        # lm_head 用小初始化（std=0.02，GPT-2 同款），而不是 1/sqrt(d)：
        # 保证开局 logits≈0 -> softmax≈均匀分布 -> 初始 loss≈ln(vocab)（黄金锚点）。
        # 若用 1/sqrt(d)，logits 方差≈1，初始 loss 会多出 ~sigma^2/2≈0.5 的"无谓自信"惩罚。
        self.W_out = (torch.randn(d_model, vocab_size, device=device) * 0.02).requires_grad_(True)
        self.b_out = torch.zeros(vocab_size, device=device, requires_grad=True)

    def parameters(self):
        ps = self.tok_emb.parameters()
        for blk in self.blocks:
            ps += blk.parameters()
        return ps + self.ln_f.parameters() + [self.W_out, self.b_out]

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def __call__(self, idx):                  # idx: (B, T) long tensor
        B, T = idx.shape
        assert T <= self.max_seq_len, f"序列长度 {T} 超过 max_seq_len {self.max_seq_len}"
        x = self.tok_emb(idx) + self.pe[:T]   # (B, T, d_model)，广播相加
        for blk in self.blocks:
            x = blk(x)                        # (B, T, d_model) 形状不变，内容逐层精炼
        x = self.ln_f(x)
        return x @ self.W_out + self.b_out    # logits: (B, T, vocab_size)
