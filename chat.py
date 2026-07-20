"""melonLM 聊天入口：终端 REPL。

用法：
    cd ~/Workspace/melonLM && python chat.py

说明：
- 加载实验 D 的 8M SFT 模型（checkpoints/sft_std.pt，需先在 07 notebook 里保存）
- 输入会被包进训练时的指令模板：`指令：{你的话}\n回复：`
- 生成到 \n\n（模型自己学会的结束符）或 80 token 截止
- 它只是个 630 万参数的学习成果，两个保留节目：
    请原样重复：今天天气很好
    续写下面的话。宋朝初期中国山水画承袭五代荆浩。
"""
import torch
from melon.tokenizer import BPETokenizer
from melon.model import GPT
from melon.train import load_params
from melon.sample import generate

DEVICE = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
CKPT = 'checkpoints/sft_std.pt'

tok = BPETokenizer().load('checkpoints/tokenizer.json')
vocab_size = 256 + len(tok.merges)
cfg = torch.load(CKPT, map_location='cpu')['cfg']
model = GPT(vocab_size, cfg['d_model'], cfg['n_heads'], cfg['n_layers'],
            cfg['block_size'], device=DEVICE)
load_params(model, CKPT)
n_params = model.n_params()

TEMP = 0.8   # 聊天默认；抄写等确定性任务建议 /t 0.2

print(f'melonLM 🍈 ({n_params/1e6:.1f}M 参数, {DEVICE}) — 输入 exit 退出')
print('提示：它最擅长「请原样重复：…」和「续写下面的话。…」（8~30 字中文效果最好）')
print('     输入 /t 0.2 可调温度——抄写用低温（听话），闲聊用 0.8（活泼）\n')

while True:
    try:
        user = input('你: ').strip()
    except (EOFError, KeyboardInterrupt):
        print()
        break
    if not user:
        continue
    if user.lower() in ('exit', 'quit', 'q'):
        break
    if user.startswith('/t'):
        try:
            TEMP = float(user.split()[1])
            print(f'（温度已调到 {TEMP}）\n')
        except (IndexError, ValueError):
            print(f'（当前温度 {TEMP}，用法: /t 0.2）\n')
        continue

    prompt = f'指令：{user}\n回复：'
    ids = torch.tensor(tok.encode(prompt), dtype=torch.long, device=DEVICE)
    out, _ = generate(model, ids, max_new=80, block_size=cfg['block_size'],
                      temperature=TEMP, top_p=0.9)
    reply = tok.decode(out.tolist())[len(prompt):]
    reply = reply.split('\n\n')[0].strip() or '（沉默……它选择直接结束回复）'
    print(f'瓜: {reply}\n')
