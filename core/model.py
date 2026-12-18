"""Tiny GPT with a KV-cached sampler.

Parameter names match the original single-file script (nn.MultiheadAttention weights), so
checkpoints/base1.pt loads unchanged. Attention is computed by hand from those weights so that
sampling can reuse a KV cache instead of re-running the whole prefix every token.
The tiny-passk-tasks checkpoints (tied embeddings, no head bias, separate qkv/proj Linear) load through
load_checkpoint(), which renames their keys; their qkv layout equals MHA's in_proj layout.
"""
import json
import os

import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, d, h, ff):
        super().__init__()
        self.h = h
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, h, batch_first=True)  # used only as a weight container
        self.mlp = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))

    def _qkv(self, a):
        B, T, D = a.shape
        q, k, v = F.linear(a, self.attn.in_proj_weight, self.attn.in_proj_bias).split(D, -1)
        sh = lambda t: t.view(B, T, self.h, D // self.h).transpose(1, 2)
        return sh(q), sh(k), sh(v)

    def _out(self, y):
        B, H, T, Dh = y.shape
        return self.attn.out_proj(y.transpose(1, 2).reshape(B, T, H * Dh))

    def forward(self, x):
        q, k, v = self._qkv(self.ln1(x))
        x = x + self._out(F.scaled_dot_product_attention(q, k, v, is_causal=True))
        return x + self.mlp(self.ln2(x))

    def step(self, x, cache, pos):
        """x: (B, T_new, D) new positions starting at `pos`; cache: dict with preallocated k/v."""
        q, k, v = self._qkv(self.ln1(x))
        T = x.shape[1]
        cache["k"][:, :, pos:pos + T] = k
        cache["v"][:, :, pos:pos + T] = v
        K, Vv = cache["k"][:, :, :pos + T], cache["v"][:, :, :pos + T]
        # prefill (pos 0, T > 1) is causal; a single decode token attends to the whole prefix
        assert pos == 0 or T == 1
        y = F.scaled_dot_product_attention(q, K, Vv, is_causal=(pos == 0 and T > 1))
        x = x + self._out(y)
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, vocab, max_len, d=128, h=4, L=3, ff=None, tied=False, head_bias=True, pos_len=None):
        super().__init__()
        ff = ff or 4 * d
        pos_len = pos_len or max_len + 2
        self.cfg = dict(vocab=vocab, max_len=max_len, d=d, h=h, L=L, ff=ff, tied=tied, head_bias=head_bias,
                        pos_len=pos_len)
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(pos_len, d)
        self.blocks = nn.ModuleList([Block(d, h, ff) for _ in range(L)])
        self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, vocab, bias=head_bias)
        if tied:
            self.head.weight = self.tok.weight

    @property
    def device(self):
        return self.head.weight.device

    def forward(self, idx, return_hidden=False):
        T = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x)
        h = self.ln(x)
        return (self.head(h), h) if return_hidden else self.head(h)

    @torch.no_grad()
    def sample(self, prompts, stop, eos, pad, max_new, temp=1.0, generator=None):
        """prompts: LongTensor (B, P), all the same length. stop: LongTensor (B,) of an extra
        per-row stop token (-1 for none); EOS always stops. Returns (B, max_new) generated tokens,
        PAD after the stop token (the stop token itself is kept)."""
        was = self.training
        self.eval()
        B, P = prompts.shape
        d, H = self.cfg["d"], self.cfg["h"]
        caches = [{"k": torch.empty(B, H, P + max_new, d // H, device=prompts.device),
                   "v": torch.empty(B, H, P + max_new, d // H, device=prompts.device)} for _ in self.blocks]

        def run(tokens, pos):
            x = self.tok(tokens) + self.pos(torch.arange(pos, pos + tokens.shape[1], device=tokens.device))
            for b, c in zip(self.blocks, caches):
                x = b.step(x, c, pos)
            return self.head(self.ln(x[:, -1]))

        logits = run(prompts, 0)
        out = torch.full((B, max_new), pad, dtype=torch.long, device=prompts.device)
        done = torch.zeros(B, dtype=torch.bool, device=prompts.device)
        for i in range(max_new):
            nxt = torch.multinomial(F.softmax(logits.float() / temp, -1), 1, generator=generator).squeeze(1)
            nxt = torch.where(done, torch.full_like(nxt, pad), nxt)
            out[:, i] = nxt
            done |= (nxt == stop) | (nxt == eos)
            # one host sync every 4 tokens instead of every token
            if i == max_new - 1 or (i % 4 == 3 and bool(done.all())):
                break
            logits = run(nxt[:, None], P + i)
        self.train(was)
        return out


def _from_tiny_passk(sd):
    """Rename tiny-passk-tasks keys (blocks.i.qkv / blocks.i.proj) to ours."""
    out = {}
    for k, v in sd.items():
        k = (k.replace(".qkv.weight", ".attn.in_proj_weight").replace(".qkv.bias", ".attn.in_proj_bias")
              .replace(".proj.weight", ".attn.out_proj.weight").replace(".proj.bias", ".attn.out_proj.bias"))
        out[k] = v
    return out


def load_checkpoint(path, device="cpu", default_cfg=None):
    """Returns (model_cfg, state_dict) for any of the checkpoint formats in this repo:
    - ours: {"model": state_dict, "model_cfg": {...}}
    - legacy graph base (checkpoints/base1.pt): {"model": state_dict} -> default_cfg
    - tiny-passk-tasks: a raw state dict; cfg from summary.json in the same folder."""
    ck = torch.load(path, map_location=device, weights_only=False)
    if "model" in ck:
        return ck.get("model_cfg") or default_cfg, ck["model"]
    summ = json.load(open(os.path.join(os.path.dirname(path), "summary.json")))
    c = summ["model_cfg"]
    cfg = dict(vocab=c["vocab"], max_len=c["max_len"], d=c["d"], h=c["h"], L=c["L"], ff=c["ff"],
               tied=True, head_bias=False, pos_len=c["max_len"])
    return cfg, _from_tiny_passk(ck)
