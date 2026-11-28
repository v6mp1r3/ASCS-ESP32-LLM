"""Train a small llama2.c-style model on pretokenized TinyStories (CPU).

python train.py <data_dir> <out_dir> [--bench] [--iters N]
Architecture matches the ESP32 runtime: RMSNorm, RoPE, grouped-query attention,
SwiGLU FFN, tied input/output embeddings, no biases.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CFG = dict(dim=128, n_layers=8, n_heads=4, n_kv_heads=2, hidden_dim=352, vocab_size=1024, seq_len=256)


class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * self.weight


def rope_tables(hs, seq):
    freqs = 1.0 / (10000.0 ** (torch.arange(0, hs, 2).float() / hs))
    ang = torch.outer(torch.arange(seq).float(), freqs)
    return ang.cos(), ang.sin()


def apply_rope(x, cos, sin):
    # x: (B, H, T, hs) with interleaved pairs (llama2.c convention)
    x0, x1 = x[..., 0::2], x[..., 1::2]
    c, s = cos[: x.shape[2]], sin[: x.shape[2]]
    return torch.stack((x0 * c - x1 * s, x0 * s + x1 * c), dim=-1).flatten(-2)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, self.nh, self.nkv = c["dim"], c["n_heads"], c["n_kv_heads"]
        self.hs = d // self.nh
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, self.nkv * self.hs, bias=False)
        self.wv = nn.Linear(d, self.nkv * self.hs, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.w1 = nn.Linear(d, c["hidden_dim"], bias=False)
        self.w2 = nn.Linear(c["hidden_dim"], d, bias=False)
        self.w3 = nn.Linear(d, c["hidden_dim"], bias=False)
        self.attention_norm = RMSNorm(d)
        self.ffn_norm = RMSNorm(d)

    def forward(self, x, cos, sin):
        B, T, D = x.shape
        h = self.attention_norm(x)
        q = self.wq(h).view(B, T, self.nh, self.hs).transpose(1, 2)
        k = self.wk(h).view(B, T, self.nkv, self.hs).transpose(1, 2)
        v = self.wv(h).view(B, T, self.nkv, self.hs).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        rep = self.nh // self.nkv
        k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.wo(a.transpose(1, 2).reshape(B, T, D))
        h = self.ffn_norm(x)
        return x + self.w2(F.silu(self.w1(h)) * self.w3(h))


class Model(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.tok_embeddings = nn.Embedding(c["vocab_size"], c["dim"])
        self.layers = nn.ModuleList(Block(c) for _ in range(c["n_layers"]))
        self.norm = RMSNorm(c["dim"])
        cos, sin = rope_tables(c["dim"] // c["n_heads"], c["seq_len"])
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init)
        for n, p in self.named_parameters():  # scaled init for residual projections
            if n.endswith("wo.weight") or n.endswith("w2.weight"):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * c["n_layers"]))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def forward(self, idx, targets=None):
        x = self.tok_embeddings(idx)
        for l in self.layers:
            x = l(x, self.cos, self.sin)
        logits = self.norm(x) @ self.tok_embeddings.weight.T  # tied classifier
        if targets is None:
            return logits
        return F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))


def batches(data, B, T, gen, dev="cpu"):
    ix = torch.randint(len(data) - T - 1, (B,), generator=gen)
    x = torch.stack([torch.from_numpy(data[i:i + T].astype(np.int64)) for i in ix.tolist()])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + T].astype(np.int64)) for i in ix.tolist()])
    return x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)


@torch.no_grad()
def evaluate(model, data, B, T, n=40, dev="cpu"):
    model.eval()
    gen = torch.Generator().manual_seed(1234)  # same val batches every time
    loss = sum(model(*batches(data, B, T, gen, dev)).item() for _ in range(n)) / n
    model.train()
    return loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir"); ap.add_argument("out_dir")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--iters", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--eval_every", type=int, default=250)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(42)
    os.makedirs(a.out_dir, exist_ok=True)

    V, T, B = CFG["vocab_size"], CFG["seq_len"], a.batch
    train = np.memmap(os.path.join(a.data_dir, "train%d.bin" % V), dtype=np.uint16, mode="r")
    valid = np.memmap(os.path.join(a.data_dir, "valid%d.bin" % V), dtype=np.uint16, mode="r")
    dev = a.device
    model = Model(CFG).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print("params: %d (%.2fM), tokens/step %d" % (n_params, n_params / 1e6, B * T), flush=True)

    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), fused=False)
    warmup, min_lr = 200, a.lr / 10
    scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))
    gen = torch.Generator().manual_seed(0)
    log = open(os.path.join(a.out_dir, "log.txt"), "a")
    t0 = time.time()
    iters = 10 if a.bench else a.iters
    for it in range(iters + 1):
        lr = a.lr * (it + 1) / warmup if it < warmup else \
            min_lr + 0.5 * (a.lr - min_lr) * (1 + math.cos(math.pi * (it - warmup) / max(1, iters - warmup)))
        for g in opt.param_groups:
            g["lr"] = lr
        if not a.bench and (it % a.eval_every == 0 or it == iters):
            vl = evaluate(model, valid, B, T, dev=dev)
            msg = "iter %d  val_loss %.4f  ppl %.3f  lr %.2e  elapsed %.1f min" % (it, vl, math.exp(vl), lr, (time.time() - t0) / 60)
            print(msg, flush=True); log.write(msg + "\n"); log.flush()
            torch.save({"cfg": CFG, "model": {k: v.cpu() for k, v in model.state_dict().items()}, "iter": it, "val_loss": vl}, os.path.join(a.out_dir, "ckpt.pt"))
        if it == iters:
            break
        x, y = batches(train, B, T, gen, dev)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(dev == "cuda")):
            loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if a.bench and it == 2:
            tb = time.time()
        if it % 200 == 0 and not a.bench:
            print("iter %d loss %.4f" % (it, loss.item()), flush=True)
    if a.bench:
        dt = (time.time() - tb) / (iters - 3)
        print("%.3f s/step = %.0f tokens/s" % (dt, B * T / dt))
    json.dump(CFG, open(os.path.join(a.out_dir, "config.json"), "w"))


if __name__ == "__main__":
    main()
