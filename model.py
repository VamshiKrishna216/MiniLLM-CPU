"""Character tokenizer and decoder-only Transformer."""
import string

import torch
from torch import nn
from torch.nn import functional as F


class Characters:
    # Fixed alphabet means held-out text cannot influence the tokenizer.
    alphabet = "\n" + string.ascii_letters + string.digits + string.punctuation + " "
    unknown = len(alphabet)

    def __init__(self):
        self.ids = {char: index for index, char in enumerate(self.alphabet)}

    def encode(self, text):
        return [self.ids.get(char, self.unknown) for char in text]

    def decode(self, ids):
        alphabet = self.alphabet + "\ufffd"
        return "".join(alphabet[index] for index in ids)


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.attention_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.project = nn.Linear(width, width)
        self.mlp_norm = nn.LayerNorm(width)
        hidden = 5 * width
        self.mlp = nn.Sequential(
            nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width)
        )

    def forward(self, x):
        batch, length, width = x.shape
        q, k, v = (
            self.qkv(self.attention_norm(x))
            .reshape(batch, length, 3, self.heads, width // self.heads)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        attention = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.project(attention.transpose(1, 2).reshape(batch, length, width))
        return x + self.mlp(self.mlp_norm(x))


class GPT(nn.Module):
    context = 128
    width = 128
    heads = 4
    layers = 4

    def __init__(self):
        super().__init__()
        self.tokens = nn.Embedding(Characters.unknown + 1, self.width)
        self.positions = nn.Embedding(self.context, self.width)
        self.blocks = nn.Sequential(*(Block(self.width, self.heads) for _ in range(self.layers)))
        self.norm = nn.LayerNorm(self.width)
        self.apply(self.initialize)

    @staticmethod
    def initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear):
                nn.init.zeros_(module.bias)

    def forward(self, ids, last_only=False):
        x = self.tokens(ids) + self.positions(torch.arange(ids.shape[1], device=ids.device))
        x = self.blocks(x)
        if last_only:
            x = x[:, -1:, :]
        return F.linear(self.norm(x), self.tokens.weight)

    @torch.inference_mode()
    def _sample(self, ids, temperature, rng, bias=None):
        logits = self(ids, last_only=True)[0, 0].double()
        if bias is not None:
            logits += bias
        logits[Characters.unknown] = -torch.inf
        if temperature == 0:
            return logits.argmax().reshape(1)
        scale = max(temperature, torch.finfo(logits.dtype).tiny)
        probabilities = ((logits - logits.max()) / scale).softmax(dim=-1)
        return torch.multinomial(probabilities, 1, generator=rng)

    def iter_generate(self, prompt, count, temperature, seed, guide=None):
        tokenizer = Characters()
        context = tokenizer.encode(prompt[-self.context:] or "\n")
        ids = torch.tensor([context])
        rng = torch.Generator().manual_seed(seed) if seed is not None else None
        suffix = (prompt or "\n")[-guide.order:] if guide is not None else ""
        self.eval()
        for _ in range(count):
            bias = guide(suffix) if guide is not None else None
            next_id = self._sample(ids, temperature, rng, bias)
            ids = torch.cat((ids[:, 1:] if ids.shape[1] == self.context else ids,
                             next_id.reshape(1, 1)), dim=1)
            char = tokenizer.alphabet[next_id.item()]
            if guide is not None:
                suffix = (suffix + char)[-guide.order:]
            yield char

    def generate(self, prompt, count, temperature, seed, guide=None):
        return prompt + "".join(self.iter_generate(prompt, count, temperature, seed, guide))
