"""Training-only privileged projection, independent critic and auxiliary objectives."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .features import (
    GLOBAL,
    MEM,
    ORDER,
    OTHER,
    RANK_ID,
    SEAT,
    SERIES,
    SUIT_ID,
    VALUE,
    bucket,
    card_features,
    tensor,
)
from .network import Backbone, ValueHead, lookup_rows, zero_out
from .observation import FACES, GROUPS, MAX_BATCH, join_rows, native_groups
from .vocab import Bags, Builder

K, S, R = GROUPS
GROUP_COUNT = sum(GROUPS)
BINS = 6
# One hidden face contributes to exactly one kind, one suit and one rank.
GROUP_MAP = np.concatenate([np.eye(n, dtype=np.int32)[FACES[:, j] - 1] for j, n in enumerate(GROUPS)], axis=1)
TURNS = (0, 1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 50, 80, 120, 200, 400)
HP_CLASSES = 9  # <= -4, ..., >= 4


def read_private(arena, ids):
    if len(ids) > MAX_BATCH:
        return join_rows([read_private(arena, g) for g in native_groups(ids)])
    n, raw = arena.packed_privileged(ids, 8)
    return np.frombuffer(raw, dtype="<i4").reshape(len(ids), n, 16)


def belief_prior(engine, visible):
    e = visible.entities
    raw = engine.public_priors(e.shape[1], e.tobytes())
    prior = np.frombuffer(raw, dtype="<f4").reshape(len(e), len(FACES) + GROUP_COUNT, BINS)
    return prior[:, -GROUP_COUNT:].copy()


def belief_data(engine, arena, ids, visible, *, device_map=None):
    """Queue private label construction only after the policy has chosen its actions."""
    counts = np.frombuffer(arena.belief_labels(ids), dtype=np.uint8).reshape(len(ids), len(FACES))
    if device_map is None:
        labels = (counts @ GROUP_MAP).clip(max=BINS - 1).astype(np.int64)
    else:
        # The incidence matrix contains only 0/1. All sums are exact in FP32.
        with torch.autocast(device_map.device.type, enabled=False):
            faces = tensor(counts.copy(), device_map.device).float()
            labels = (faces @ device_map).clamp_max_(BINS - 1).long()
    return belief_prior(engine, visible), labels


@dataclass(slots=True)
class Private:
    bags: Bags
    lookup: torch.Tensor
    meta: torch.Tensor

    def map_tensors(self, fn):
        return Private(self.bags.map_tensors(fn), fn(self.lookup), fn(self.meta))


def encode_private(extra, vocab, device):
    zone = extra[:, :, 0]
    n = bucket(extra.shape[1], (8, 16, 24, 32, 48, 64))
    lookup = np.zeros((len(extra), n), np.int32)
    meta = np.zeros((*lookup.shape, 8), np.int32)
    bags = Builder(vocab)
    i, t = np.nonzero((zone >= 19) & (zone <= 21))
    x = extra[i, t]
    lookup[i, t] = bags.add(
        "CARD",
        len(i),
        cat={
            **card_features(x),
            "zone": x[:, 0],
            "seat": x[:, 1],
        },
        num=dict(range=x[:, 11], order=x[:, 8], depth=x[:, 12]),
    )
    meta[i, t, SEAT] = x[:, 1]
    meta[i, t, RANK_ID] = x[:, 4]
    meta[i, t, SUIT_ID] = x[:, 3]
    meta[i, t, SERIES] = np.where(x[:, 0] == 21, 8, 0)
    meta[i, t, ORDER] = x[:, 8]
    i, t = np.nonzero((zone == 22) | (zone == 23))
    x = extra[i, t]
    lookup[i, t] = bags.add(
        "MARK",
        len(i),
        cat=dict(seat=x[:, 1], mark=x[:, 0], kind=x[:, 2], suit=x[:, 3], rank=x[:, 4]),
        num=dict(top_count=x[:, 8], bottom_count=x[:, 9]),
    )
    meta[i, t, SEAT] = x[:, 1]
    return Private(bags.finish(device), tensor(lookup, device), tensor(meta, device))


class Critic(nn.Module):
    def __init__(self, vocab, cfg):
        super().__init__()
        self.body = Backbone(vocab, cfg, cfg.critic_layers)
        self.value = ValueHead(cfg.width)

    def forward(self, public, hidden: Private):
        # Re-embed both sets of raw features with the critic's own weights.
        x = self.body.public(public)
        z = lookup_rows(self.body.encoder(hidden.bags), hidden.lookup)
        h = self.body.attend(
            torch.cat((x, z), 1),
            torch.cat((public.meta, hidden.meta), 1),
            torch.cat((public.lookup, hidden.lookup), 1) != 0,
        )
        return self.value(h[:, VALUE])


class Auxiliary(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.belief = nn.Sequential(
            nn.Linear(4 * d, d), nn.GELU(), zero_out(nn.Linear(d, GROUP_COUNT * BINS))
        )
        self.dynamics = nn.Sequential(
            nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 2 * HP_CLASSES + 2 + len(TURNS) + 1)
        )

    def belief_logits(self, x, prior):
        context = x[:, [GLOBAL, MEM, MEM + 1, OTHER]].flatten(1)
        delta = self.belief(context).float().view(-1, GROUP_COUNT, BINS)
        # Preserve structural zeros from the hypergeometric prior.
        return (prior.clamp_min(1e-38).log() + delta).masked_fill(prior == 0, -1e9)

    def dynamic_logits(self, x, choices, capacity):
        chosen = x[torch.arange(len(x), device=x.device), x.shape[1] - capacity + choices]
        z = self.dynamics(torch.cat([x[:, GLOBAL], chosen], -1)).float()
        return z.split([HP_CLASSES, HP_CLASSES, 2, len(TURNS) + 1], dim=-1)

    def losses(self, x, choices, capacity, prior, labels, dynamics):
        belief = self.belief_logits(x, prior)
        nll = F.cross_entropy(belief.transpose(1, 2), labels, reduction="none")
        uncertain = (prior > 0).sum(-1) > 1
        belief_loss = (nll * uncertain).sum(-1) / uncertain.sum(-1).clamp_min(1)
        preds = self.dynamic_logits(x, choices, capacity)
        parts = torch.stack(
            [
                F.cross_entropy(pred, truth, ignore_index=-1, reduction="none")
                for pred, truth in zip(preds, dynamics.T, strict=True)
            ],
            1,
        )
        dynamic_loss = parts.sum(-1) / (dynamics >= 0).sum(-1).clamp_min(1)
        return belief_loss, dynamic_loss, parts.detach(), nll.detach(), uncertain


def distribution_loss(logits, target):
    return -(target * logits.float().log_softmax(-1)).sum(-1)


def distill(public_logits, critic_logits, outcome_target, observed):
    """Distill an observed terminal score only where the game really ended."""
    teacher = critic_logits.detach().float().softmax(-1)
    mixed = 0.75 * teacher + 0.25 * outcome_target.detach()
    return distribution_loss(public_logits, torch.where(observed[:, None], mixed, teacher))
