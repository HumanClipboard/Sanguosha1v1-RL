"""CUDA rollout preparation for public rank, suit and event bags.

The actor and critic consume the same word IDs as the NumPy builder.
Only immutable schema tables live here. No model weights or private rows.
"""

import numpy as np
import torch

from .observation import (
    _SLOT_INDEX,
    _SLOT_SHIFT,
    _SLOT_STATES,
    _SLOT_WORD,
    MAX_SLOTS,
    SLOT_SUIT,
    Ledger,
)
from .vocab import CATEGORIES, KNOTS, RATIO, TYPES, Bags

EVENT_FIELDS = ("seat", "event", "target", "kind", "suit", "rank", "choice")


def _numeric(values, offsets, knots):
    # Same two neighbouring knots as Builder.add. Keep zero-weight columns
    # to avoid data-dependent shapes and a device synchronization.
    x = values.float().clamp(knots[0], knots[-1]).contiguous()
    hi = torch.searchsorted(knots, x, right=True, out_int32=True).clamp_(1, len(knots) - 1)
    lo = hi - 1
    lower = knots[lo]
    fraction = (x - lower) / (knots[hi] - lower)
    ids = torch.stack((lo, hi), -1) + offsets[:, None]
    weights = torch.stack((1 - fraction, fraction), -1)
    return ids.flatten(-2), weights.flatten(-2)


class DeviceFeatures:
    def __init__(self, vocab, device):
        self.device = device

        def ints(data):
            return torch.as_tensor(data, dtype=torch.int32, device=device)

        def offsets(names):
            return ints([vocab.offset[key] for key in names])

        def prefix(kind, name, count):
            tag = vocab.offset["type"] + TYPES.index(kind)
            return ints([[tag, vocab.offset[name] + k + 1] for k in range(count)])

        self.word, self.shift = ints(_SLOT_WORD), ints(_SLOT_SHIFT)
        self.slot_index, self.states = ints(_SLOT_INDEX), ints(_SLOT_STATES)
        self.suit_base = ints((SLOT_SUIT - 1) * 7)
        self.printed = ints(vocab.offset["printed"] + 6 * np.arange(13 * MAX_SLOTS)).view(13, -1)
        self.rank = prefix("RANK", "rank", 13)
        self.suit = prefix("SUIT", "suit", 4)
        self.rank_counts = offsets(f"rank_{n}" for n in range(6))
        self.suit_counts = offsets(f"suit_{n}" for n in range(6))
        self.ratios = offsets(f"suit_{n}_ratio" for n in range(6))
        self.vocab = vocab
        self.event_type = vocab.offset["type"] + TYPES.index("EVENT")
        self.event_cats = offsets(EVENT_FIELDS)
        self.event_numbers = offsets(("age", "event_amount"))
        self.knots = torch.as_tensor(KNOTS, device=device)
        self.ratio_knots = torch.as_tensor(RATIO, device=device)

    def _ledger(self, deck, words):
        b = len(deck)
        codes = (words[:, self.word] >> self.shift) & 0x7FFF
        slots = self.states[self.slot_index[deck], codes]
        printed = (self.printed + slots).masked_fill_(slots < 0, 0)
        # As in Ledger.decode, a seventh bin absorbs disabled or absent copies.
        ones = torch.ones_like(slots)
        ranks = slots.new_zeros((b, 13, 7))
        ranks.scatter_add_(2, (slots + 1).long(), ones)
        suits = slots.new_zeros((b, 4 * 7))
        suits.scatter_add_(1, (self.suit_base + slots + 1).flatten(1).long(), ones.flatten(1))
        ranks = ranks[:, :, 1:]
        suits = suits.view(b, 4, 7)[:, :, 1:]
        rank_id, rank_weight = _numeric(ranks, self.rank_counts, self.knots)
        suit_id, suit_weight = _numeric(suits, self.suit_counts, self.knots)
        fractions = suits / suits.sum(-1, keepdim=True)
        ratio_id, ratio_weight = _numeric(fractions, self.ratios, self.ratio_knots)
        return [
            ("RANK", [self.rank.expand(b, -1, -1), printed, rank_id], [rank_weight]),
            ("SUIT", [self.suit.expand(b, -1, -1), suit_id, ratio_id], [suit_weight, ratio_weight]),
        ]

    def __call__(self, entities, events):
        def upload(x):
            return torch.from_numpy(np.ascontiguousarray(x)).to(self.device, non_blocking=True)

        parts = self._ledger(*map(upload, Ledger.packed(entities)))
        if len(events):
            for i, name in enumerate(EVENT_FIELDS, 1):
                if events[:, i].max() >= CATEGORIES[name]:
                    raise ValueError(f"out of vocabulary {name}")
            skill = self.vocab.identity("E_skill", events[:, 10], optional=True)
            rows = upload(events)
            tags = rows.new_full((len(rows), 1), self.event_type)
            cats = rows[:, 1:8]
            ids = (cats + self.event_cats).masked_fill_(cats < 0, 0)
            numbers, weights = _numeric(rows[:, 8:10], self.event_numbers, self.knots)
            parts.append(("EVENT", [tags, ids, upload(skill[:, None]), numbers], [weights]))

        indices, offsets, weights, groups = [], [], [], []
        size = 0
        for kind, columns, fractions in parts:
            words = torch.cat(columns, -1)
            n = words.numel() // words.shape[-1]
            plain = sum(col.shape[-1] for col in columns[: -len(fractions)])
            unit = fractions[0].new_ones((*words.shape[:-1], plain))
            weights.append(torch.cat([unit, *fractions], -1).ravel())
            indices.append(words.ravel())
            offsets.append(
                torch.arange(
                    size, size + words.numel(), words.shape[-1], device=self.device, dtype=torch.int32
                )
            )
            groups.append((kind, n))
            size += words.numel()
        return Bags(torch.cat(indices), torch.cat(offsets), torch.cat(weights), groups)
