"""字节级 BPE 分词器（手写，纯 Python）。

设计要点：
- byte-level：在 UTF-8 字节上做 BPE，任意文本无损还原（decode(encode(x))==x）。
- 预分词：用正则把文本切成 CJK串/字母串/数字串/空白/其他 的 chunk，BPE 只在 chunk 内合并，
  既符合 GPT-2 做法，也把合并范围限制在词/子句内，避免跨标点乱合并。
- 训练用增量 pair 计数（pair->出现该 pair 的 word 索引），每次合并只更新受影响的 word，够快。
"""
import re, json
from collections import Counter, defaultdict

# 预分词正则：五个分支的并集覆盖所有字符 -> 无损可逆
PAT = re.compile(r"[一-鿿]+|[a-zA-Z]+|\d+|\s+|[^\s一-鿿a-zA-Z\d]+")


def _merge_ids(ids, pair, new_id):
    """把 ids 中所有相邻的 pair 替换成 new_id。"""
    out, i = [], 0
    a, b = pair
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(self):
        self.merges = {}                                  # (a,b) -> new_id，按创建顺序
        self.vocab = {i: bytes([i]) for i in range(256)}  # id -> bytes

    # ---------- 训练 ----------
    def train(self, text, vocab_size, verbose=False):
        assert vocab_size >= 256
        num_merges = vocab_size - 256

        # 预分词 -> chunk 频次；每个 chunk 转成字节 id 列表
        freq = Counter(PAT.findall(text))
        words = [[list(chunk.encode("utf-8")), c] for chunk, c in freq.items()]

        # 初始 pair 计数 + 倒排索引（pair -> 含该 pair 的 word 下标集合）
        pair_counts = defaultdict(int)
        pair_words = defaultdict(set)
        for wi, (ids, c) in enumerate(words):
            for p in zip(ids, ids[1:]):
                pair_counts[p] += c
                pair_words[p].add(wi)

        self.merges = {}
        self.vocab = {i: bytes([i]) for i in range(256)}
        growth = []   # (vocab_size, 该次合并选中 pair 的频次)

        for m in range(num_merges):
            if not pair_counts:
                break
            pair = max(pair_counts, key=pair_counts.get)
            best = pair_counts[pair]
            if best <= 0:
                break
            new_id = 256 + m
            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
            growth.append((256 + m + 1, best))

            # 只更新受影响的 word
            for wi in list(pair_words[pair]):
                ids, c = words[wi]
                for p in zip(ids, ids[1:]):            # 撤销旧 pair 贡献
                    pair_counts[p] -= c
                    if pair_counts[p] <= 0:
                        pair_counts.pop(p, None)
                    pair_words[p].discard(wi)
                ids = _merge_ids(ids, pair, new_id)     # 合并
                words[wi][0] = ids
                for p in zip(ids, ids[1:]):            # 加入新 pair 贡献
                    pair_counts[p] += c
                    pair_words[p].add(wi)

            if verbose and (m + 1) % 500 == 0:
                print(f"  merge {m+1}/{num_merges}  vocab={256+m+1}  pair_freq={best}")

        return growth

    # ---------- 编码 / 解码 ----------
    def _encode_chunk(self, ids, merges=None):
        merges = self.merges if merges is None else merges
        while len(ids) >= 2:
            # 选择 merges 中出现最早（id 最小）的可合并 pair
            pair = min(((a, b) for a, b in zip(ids, ids[1:])),
                       key=lambda p: merges.get(p, float("inf")))
            if pair not in merges:
                break
            ids = _merge_ids(ids, pair, merges[pair])
        return ids

    def encode(self, text, merges=None):
        out = []
        for chunk in PAT.findall(text):
            out.extend(self._encode_chunk(list(chunk.encode("utf-8")), merges))
        return out

    def decode(self, ids):
        b = b"".join(self.vocab[i] for i in ids)
        return b.decode("utf-8", errors="replace")

    # ---------- 词表大小 vs 压缩率：截断到前 k 个 merge ----------
    def merges_prefix(self, k):
        """只保留前 k 个 merge，返回一个可传给 encode 的 merges 字典。"""
        return {p: nid for p, nid in self.merges.items() if nid < 256 + k}

    # ---------- 存 / 取 ----------
    def save(self, path):
        data = {"merges": [[list(p), nid] for p, nid in self.merges.items()]}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

    def load(self, path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        self.merges = {tuple(p): nid for p, nid in data["merges"]}
        self.vocab = {i: bytes([i]) for i in range(256)}
        for (a, b), nid in sorted(self.merges.items(), key=lambda kv: kv[1]):
            self.vocab[nid] = self.vocab[a] + self.vocab[b]
        return self
