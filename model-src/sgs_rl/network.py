"""Shared architecture definitions. Each instantiated network owns all its weights."""

import math
from dataclasses import dataclass

import torch
from sgs.config import COMPACT_ARCH, TYPED_ARCH
from torch import nn
from torch.nn import functional as F

from .features import EVENT, GLOBAL, MEM, RELATIONS, VALUE, Tokens, relation_codes
from .vocab import TYPES, Bags, Vocabulary


@dataclass(frozen=True)
class Architecture:
    width: int = 192
    layers: int = 6
    heads: int = 6
    critic_layers: int = 4
    compact: bool = False
    typed_mixers: bool = False

    def __post_init__(self):
        if (
            self.width not in (64, 128, 192, 256)
            or self.heads not in (4, 6, 8)
            or self.width % self.heads
            or not 2 <= self.layers <= 8
            or self.critic_layers not in (3, 4)
        ):
            raise ValueError("invalid transformer configuration")

    @classmethod
    def preset(cls, name):
        return {
            "typed": cls(**TYPED_ARCH),
            "compact": cls(**COMPACT_ARCH),
            "v1-base": cls(),
            "v1-fast": cls(128, 4, 4, 3),
            "smoke": cls(64, 2, 4, 3),
        }[name]


def zero_out(layer):
    nn.init.zeros_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


def lookup_rows(bank, index):
    """Preserve the ragged layout without multi-dimensional index_put in backward."""
    return bank.index_select(0, index.reshape(-1)).view(*index.shape, bank.shape[1])


class TokenEncoder(nn.Module):
    def __init__(self, vocab: Vocabulary, d, *, shared=False):
        super().__init__()
        self.shared = shared
        self.words = nn.Embedding(len(vocab), d, padding_idx=0)
        nn.init.normal_(self.words.weight, std=0.12)
        with torch.no_grad():
            self.words.weight[0].zero_()
        self.mixers = nn.ModuleDict(
            {
                kind: nn.Sequential(
                    nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), zero_out(nn.Linear(2 * d, d))
                )
                for kind in (("shared",) if shared else TYPES)
            }
        )

    def forward(self, bags: Bags):
        vectors = F.embedding_bag(
            bags.indices,
            self.words.weight,
            bags.offsets,
            mode="sum",
            per_sample_weights=bags.weights,
            padding_idx=0,
        )
        # Row zero is also the gather address for absent tokens.
        out = [vectors.new_zeros((1, vectors.shape[1]))]
        if self.shared:
            # Each bag already has a type embedding. Mix all rows in one GEMM.
            out.append(vectors + self.mixers["shared"](vectors))
            return torch.cat(out)
        parts = vectors.split([count for _, count in bags.groups])
        for (kind, _), x in zip(bags.groups, parts, strict=True):
            out.append(x + self.mixers[kind](x))
        return torch.cat(out)


class Block(nn.Module):
    """Pre-norm, per-head QK normalization, and a residual feedforward path."""

    def __init__(self, width, heads, *, relational=True, compact=False):
        super().__init__()
        self.heads = heads
        self.pre = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.q_norm = nn.LayerNorm(width // heads, elementwise_affine=False)
        self.k_norm = nn.LayerNorm(width // heads, elementwise_affine=False)
        self.q_gain = nn.Parameter(torch.ones(width // heads))
        self.k_gain = nn.Parameter(torch.ones(width // heads))
        self.out = nn.Linear(width, width, bias=False)
        hidden = (8 if relational and not compact else 4) * width
        self.ff = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width)
        )
        if relational:
            self.bias = nn.Parameter(torch.zeros(len(RELATIONS), heads))

    def forward(self, x, mask, codes=None, bits=None):
        b, n, d = x.shape
        q, k, v = self.qkv(self.pre(x)).view(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
        q = self.q_norm(q).to(v.dtype) * self.q_gain.to(v.dtype)
        k = self.k_norm(k).to(v.dtype) * self.k_gain.to(v.dtype)
        if bits is not None:
            # Identical sum of active relation weights in both paths. Backward
            # through a table lookup would sort millions of repeated indices.
            if codes is None:
                bias = bits @ self.bias
            else:
                bias = F.embedding(codes, bits @ self.bias)
            bias = bias.to(v.dtype).permute(0, 3, 1, 2)
            mask = bias.masked_fill(~mask, float("-inf"))
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.out(attended.transpose(1, 2).reshape(b, n, d))
        return x + self.ff(x)


class EventMemory(nn.Module):
    """Causal events followed by two learned readouts, rebuilt at every decision."""

    def __init__(self, cfg):
        super().__init__()
        d = cfg.width // 2
        self.down = nn.Linear(cfg.width, d)
        self.blocks = nn.ModuleList(Block(d, cfg.heads, relational=False) for _ in range(2))
        self.up = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, cfg.width))

    def forward(self, bank, history, readouts):
        # Native sequence is newest first. Left padding is invisible to
        # readouts. A padded query can see itself so no row is fully masked.
        indices = torch.cat([history.flip(1), readouts], dim=1)
        x = self.down(lookup_rows(bank, indices))
        t = torch.arange(indices.shape[1], device=x.device)
        causal = t[:, None] >= t[None, :]
        allowed = (causal & (indices[:, None, :] != 0)) | (t[:, None] == t[None, :])
        for block in self.blocks:
            x = block(x, allowed[:, None])
        return self.up(x[:, -2:])


class Backbone(nn.Module):
    def __init__(self, vocab, cfg, layers):
        super().__init__()
        self.compact = cfg.compact
        self.encoder = TokenEncoder(vocab, cfg.width, shared=cfg.compact and not cfg.typed_mixers)
        self.memory = EventMemory(cfg)
        self.blocks = nn.ModuleList(Block(cfg.width, cfg.heads, compact=cfg.compact) for _ in range(layers))
        self.norm = nn.LayerNorm(cfg.width)
        self.legacy_self_edges = False
        self.compiled_attend = None
        bits = (torch.arange(1 << len(RELATIONS))[:, None] >> torch.arange(len(RELATIONS))) & 1
        self.register_buffer("bits", bits.float(), persistent=False)

    def public(self, tokens: Tokens):
        bank = self.encoder(tokens.bags)
        memory = self.memory(bank, tokens.history, tokens.lookup[:, MEM:EVENT])
        x = lookup_rows(bank, tokens.lookup)
        return torch.cat((x[:, :MEM], x[:, MEM:EVENT] + memory, x[:, EVENT:]), dim=1)

    def attend(self, x, meta, valid):
        if self.compiled_attend is not None and self.training and torch.is_grad_enabled():
            return self.compiled_attend(x, meta, valid)
        return self._attend(x, meta, valid)

    def _attend(self, x, meta, valid):
        codes = relation_codes(meta, legacy_self_edges=self.legacy_self_edges)
        bits = self.bits
        if self.training and torch.is_grad_enabled():
            # Expand only once per backbone. This lookup has no trainable
            # inputs and the layer gradients reduce directly into 7 x heads.
            dtype = torch.bfloat16 if x.is_cuda and torch.is_autocast_enabled() else x.dtype
            bits = F.embedding(codes, bits.to(dtype))
            codes = None
            if self.compact:
                # Each layer still owns its bias. Project all heads together
                # to avoid repeating tiny 7 x heads gradient reductions.
                weights = torch.cat([block.bias for block in self.blocks], dim=1)
                scores = bits @ weights
                scores = scores.unflatten(-1, (len(self.blocks), -1)).permute(3, 0, 4, 1, 2)
                masks = scores.contiguous().masked_fill(~valid[None, :, None, None, :], float("-inf"))
                for block, mask in zip(self.blocks, masks.unbind(0), strict=True):
                    x = block(x, mask)
                return self.norm(x)
        for block in self.blocks:
            x = block(x, valid[:, None, None, :], codes, bits)
        return self.norm(x)

    def forward(self, tokens):
        return self.attend(self.public(tokens), tokens.meta, tokens.lookup != 0)


class ValueHead(nn.Module):
    """HL-Gauss categorical distribution on 51 intervals of [-1.05, 1.05]."""

    def __init__(self, width):
        super().__init__()
        self.linear = zero_out(nn.Linear(width, 51))
        edges = torch.linspace(-1.05, 1.05, 52)
        self.register_buffer("edges", edges, persistent=False)
        self.register_buffer("centers", (edges[1:] + edges[:-1]) * 0.5, persistent=False)

    def forward(self, x):
        return self.linear(x).float()

    def expectation(self, logits):
        return (logits.float().softmax(-1) * self.centers).sum(-1)

    def targets(self, returns):
        sigma = 0.75 * (2.1 / 51)
        z = (self.edges - returns.float().clamp(-1.05, 1.05)[:, None]) / (math.sqrt(2) * sigma)
        mass = z.erf().diff(dim=1)
        return mass / mass.sum(-1, keepdim=True).clamp_min(1e-8)


class Actor(nn.Module):
    """The only model class needed by inference. No targets or arena handles."""

    def __init__(self, vocab, cfg: Architecture):
        super().__init__()
        self.cfg = cfg
        self.body = Backbone(vocab, cfg, cfg.layers)
        self.public_value = ValueHead(cfg.width)
        self.query = nn.Linear(cfg.width, 3 * cfg.width, bias=False)
        self.key = nn.Linear(cfg.width, 3 * cfg.width, bias=False)
        # Small queries give a nearly uniform start while keeping both
        # projection gradients live on the very first policy update.
        with torch.no_grad():
            for stage in self.query.weight.chunk(3):
                nn.init.orthogonal_(stage, gain=0.1)

    def policy(self, x, tokens):
        b, m = tokens.legal.shape
        batch = torch.arange(b, device=x.device)
        q = self.query(x[:, GLOBAL]).view(b, 3, -1)[batch, tokens.phase]
        k = self.key(x[:, -m:]).view(b, m, 3, -1).transpose(1, 2)[batch, tokens.phase]
        logits = (q[:, None].float() * k.float()).sum(-1) / math.sqrt(self.cfg.width)
        return logits.masked_fill(~tokens.legal, -1e9)

    def forward(self, tokens: Tokens, *, with_value=False):
        x = self.body(tokens)
        logits = self.policy(x, tokens)
        if with_value:
            return logits, self.public_value(x[:, VALUE])
        return logits
