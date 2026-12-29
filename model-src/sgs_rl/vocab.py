"""Named rows in one embedding. Piecewise linear interpolation uses two knots."""

from dataclasses import dataclass

import numpy as np
import torch
from sgs import _native

from .observation import MAX_SLOTS

TYPES = (
    "GLOBAL",
    "VALUE",
    "PLAYER",
    "SKILL",
    "MARK",
    "CONT",
    "CARD",
    "RANK",
    "SUIT",
    "EVENT",
    "MEM",
    "ACTION",
)
# The first row of each categorical range denotes a real zero (false, weapon
# slot 0, etc.). Missing input always uses the single reserved padding row.
CATEGORIES = {
    "type": len(TYPES),
    "seat": 3,
    "target": 3,
    "owner": 3,
    "turn_seat": 3,
    "source": 3,
    "phase": 64,
    "flag": 64,
    "leader": 2,
    "detail": 3,
    "deck": 3,
    "my_turn": 2,
    "wine": 2,
    "drank": 2,
    "stored": 2,
    "skip_draw": 2,
    "skip_play": 2,
    "judged": 2,
    "slash": 2,
    "chain": 2,
    "kind": 64,
    "suit": 5,
    "rank": 14,
    "category": 8,
    "slot": 12,
    "red": 2,
    "zone": 32,
    "stage": 6,
    "selected": 2,
    "special": 2,
    "mark": 32,
    "tag0": 2,
    "tag1": 2,
    "tag2": 2,
    "tag3": 2,
    "recipient": 3,
    "event": 64,
    "choice": 64,
    "mode": 256,
    "black": 2,
    "verb": 128,
    "mem": 2,
    "printed": 13 * MAX_SLOTS * 6,
}
# Exact small counts, coarser knots for large blank HP, event amounts and turns.
KNOTS = np.array(
    [
        -10000,
        -64,
        -16,
        -8,
        *range(-4, 45),
        48,
        56,
        64,
        80,
        96,
        112,
        128,
        144,
        160,
        164,
        192,
        256,
        400,
        640,
        1000,
        1600,
        2500,
        4000,
        6400,
        10000,
        20000,
        50000,
        100000,
    ],
    np.float32,
)
RATIO = np.linspace(-1, 1, 65, dtype=np.float32)


def _interpolate(bins, values):
    x = values.astype(np.float32, copy=False).clip(bins[0], bins[-1])
    hi = np.searchsorted(bins, x, side="right").clip(1, len(bins) - 1).astype(np.int32)
    lo = hi - 1
    return lo, (x - bins[lo]) / (bins[hi] - bins[lo])


# Integer counts dominate the event and card features. Cache the same pair
# of knots and weight used by the general, unbounded-input path.
_LOW, _FRACTION = _interpolate(KNOTS, np.arange(257, dtype=np.int32))


NUMBERS = (
    "amount",
    "turn",
    "slashes",
    "deck_size",
    "passes",
    "reshuffles",
    "discard",
    "known_top",
    "known_bottom",
    "placed_top",
    "placed_bottom",
    "hp",
    "hp_max",
    "hp_ratio",
    "hand",
    "stash",
    "limit",
    "distance",
    "reach",
    "skill0",
    "skill1",
    "skill2",
    "mark_count",
    "order",
    "depth",
    "range",
    "age",
    "event_amount",
    "damage",
    "stack",
    "top_count",
    "bottom_count",
    *(f"rank_{s}" for s in range(6)),
    *(f"suit_{s}" for s in range(6)),
    *(f"suit_{s}_ratio" for s in range(6)),
)


class Vocabulary:
    def __init__(self, generals=None, skills=None):
        self.offset = {}
        self.rows = ["<missing>"]
        for name, size in CATEGORIES.items():
            self.offset[name] = len(self.rows)
            self.rows.extend(f"{name}:{i}" for i in range(size))
        for name in NUMBERS:
            self.offset[name] = len(self.rows)
            self.rows.extend(f"{name}:{v:g}" for v in self.knots(name))
        self.identities = {}
        for name, names in (
            ("E_general", generals or _native.GENERAL_NAMES),
            ("E_skill", skills or _native.SKILL_NAMES),
        ):
            lookup = np.zeros(max(names) + 1, np.int32)
            for raw, key in sorted(names.items()):
                lookup[raw] = len(self.rows)
                self.rows.append(f"{name}:{key}")
            self.identities[name] = lookup
        if len(set(self.rows)) != len(self.rows):
            raise ValueError("duplicate feature identities")

    @staticmethod
    def knots(name):
        return RATIO if name.endswith("_ratio") else KNOTS

    def identity(self, name, values, *, optional=False):
        lookup = self.identities[name]
        if values.size and (values.min() < int(not optional) or values.max() >= len(lookup)):
            raise ValueError(f"unknown engine identity {name}")
        ids = lookup[values]
        if np.any((values != 0) & (ids == 0)):
            raise ValueError(f"unknown engine identity {name}")
        return ids

    def __len__(self):
        return len(self.rows)


@dataclass(slots=True)
class Bags:
    indices: torch.Tensor
    offsets: torch.Tensor
    weights: torch.Tensor
    groups: list[tuple[str, int]]

    def map_tensors(self, fn):
        return Bags(fn(self.indices), fn(self.offsets), fn(self.weights), self.groups)


class Builder:
    """One weighted embedding_bag call for every token in a batch."""

    def __init__(self, vocabulary, prefix: Bags | None = None):
        self.v = vocabulary
        self.prefix = prefix
        self.indices = []
        self.weights = []
        self.offsets = []
        self.groups = prefix.groups.copy() if prefix else []
        self.count = prefix.offsets.numel() if prefix else 0
        self.size = prefix.indices.numel() if prefix else 0

    def add(self, kind, n, *, cat=None, num=None, ids=None, slots=None, skill=None):
        if not n:
            return np.empty(0, dtype=np.int32)
        columns = [np.full(n, self.v.offset["type"] + TYPES.index(kind), np.int32)]
        for name, values in (cat or {}).items():
            # -1 means absent, zero is a valid categorical value.
            if values.max() >= CATEGORIES[name]:
                raise ValueError(f"out of vocabulary {name}")
            columns.append(np.where(values < 0, 0, self.v.offset[name] + values))
        for name, values in (ids or {}).items():
            columns.append(self.v.identity(name, values))
        if skill is not None:
            columns.append(self.v.identity("E_skill", skill, optional=True))
        if slots is not None:
            # Each printed (rank, copy slot, state) has its own word.
            location = np.arange(13 * MAX_SLOTS, dtype=np.int32).reshape(1, 13, -1)
            codes = self.v.offset["printed"] + location * 6 + slots
            columns.extend(np.where(slots < 0, 0, codes).reshape(n, -1).T)
        fractional = []
        for name, values in (num or {}).items():
            bins = self.v.knots(name)
            if bins is KNOTS and values.dtype.kind in "iu" and values.min() >= 0 and values.max() < len(_LOW):
                lo, t = _LOW[values], _FRACTION[values]
            else:
                lo, t = _interpolate(bins, values)
            # At exact knots the high word contributes no value or gradient.
            # Drop a column only when it is zero for the entire group.
            lower = self.v.offset[name] + lo
            columns.append(lower)
            if t.any():
                fractional.append((len(columns) - 1, t))
                columns.append(lower + 1)
        index = np.stack(columns, 1).astype(np.int32, copy=False)
        weights = np.ones(index.shape, dtype=np.float32)
        for column, t in fractional:
            weights[:, column] = 1 - t
            weights[:, column + 1] = t
        self.indices.append(index.ravel())
        self.weights.append(weights.ravel())
        self.offsets.append(self.size + np.arange(n, dtype=np.int32) * index.shape[1])
        self.groups.append((kind, n))
        self.size += index.size
        self.count += n
        return np.arange(self.count - n + 1, self.count + 1, dtype=np.int32)

    def finish(self, device):
        def tensor(arrays):
            return torch.from_numpy(np.concatenate(arrays)).to(device, non_blocking=True)

        indices, offsets, weights = tensor(self.indices), tensor(self.offsets), tensor(self.weights)
        if self.prefix:
            indices = torch.cat((self.prefix.indices, indices))
            offsets = torch.cat((self.prefix.offsets, offsets))
            weights = torch.cat((self.prefix.weights, weights))
        return Bags(indices, offsets, weights, self.groups)
