"""Stateless, actor-relative inputs. Never retain an Arena on a model or sample."""

from dataclasses import dataclass

import numpy as np
from sgs import _native
from sgs.env import unpack

if not hasattr(_native, "SKILL_CHOICES"):
    raise ImportError("请先重新构建支持通用技能决策的 Rust 扩展，见 model-src/README.md")

if getattr(_native, "PUBLIC_EVENT_WINDOW", 0) != 64:
    raise ImportError("请先重新构建带 64 条公开事件窗的 Rust 扩展，见 model-src/README.md")

WINDOW = _native.PUBLIC_EVENT_WINDOW
RECENT = 16
MAX_BATCH = 256
FACES = np.asarray(_native.FACES, dtype=np.int32)
GROUPS = tuple(int(x) for x in FACES[:, :3].max(axis=0))
PAGES = (len(FACES) + 15) // 16
RANKS = _native.RANK_FACES
MAX_SLOTS = max(map(len, RANKS))
# Physical IDs never participate in sorting or slot assignment.
SLOT_FACE = np.full((13, MAX_SLOTS), -1, dtype=np.int32)
COPY_INDEX = np.zeros_like(SLOT_FACE)
for r, faces in enumerate(RANKS):
    SLOT_FACE[r, : len(faces)] = faces
    for j, f in enumerate(faces):
        COPY_INDEX[r, j] = faces[:j].count(f)
FACE_MASK = SLOT_FACE >= 0
SLOT_ENABLED = np.stack([FACE_MASK & (COPY_INDEX < FACES[SLOT_FACE, col]) for col in (9, 10)])
SLOT_SUIT = FACES[SLOT_FACE, 1]
UNKNOWN, TRASH, OWN, OPEN, KNOWN_HAND, KNOWN_DECK = range(6)
EMPTY = -1


def _slot_lookup():
    """Decode one 15-bit printed-face record per slot, including virtual copies."""
    # The five packed counts are trash, own, known hand, open and known deck.
    # Sort states in canonical order; excess copies must not spill into a
    # different printed face. Index zero is reserved for an absent slot.
    packed = np.arange(1 << 15, dtype=np.int32)
    visible = (packed[:, None] >> np.array([0, 3, 9, 6, 12], np.int32)) & 7
    seen = visible.sum(1, dtype=np.int32)
    rows = [np.full(len(packed), EMPTY, dtype=np.int8)]
    index = np.zeros_like(SLOT_ENABLED, dtype=np.int32)
    for deck in (0, 1):
        capacity = FACES[SLOT_FACE, 9 + deck]
        for size in np.unique(capacity[SLOT_ENABLED[deck]]):
            unknown = np.maximum(size - seen, 0)
            ends = np.column_stack((unknown, visible[:, :4])).cumsum(1, dtype=np.int32)
            for copy in range(size):
                active = SLOT_ENABLED[deck] & (capacity == size) & (COPY_INDEX == copy)
                index[deck, active] = len(rows)
                rows.append((ends <= copy).sum(1, dtype=np.int8))
    return index, np.stack(rows)


_SLOT_INDEX, _SLOT_STATES = _slot_lookup()
_SLOT_WORD = np.maximum(SLOT_FACE, 0) // 2
_SLOT_SHIFT = (SLOT_FACE % 2) * 15


def _histogram(states, groups, count):
    # A seventh bin absorbs missing slots. Include the batch number so the
    # whole batch needs just one bincount per histogram.
    batch = np.arange(len(states), dtype=np.int32)[:, None, None]
    bins = (batch * count + groups) * 7 + (states + 1)
    totals = np.bincount(bins.ravel(), minlength=len(states) * count * 7)
    return totals.reshape(len(states), count, 7)[:, :, 1:].astype(np.int32)


def events_from_bytes(data, size):
    return np.frombuffer(data, dtype="<i4").reshape(size, WINDOW, 16)


def pad(rows, width):
    """Right-pad a list of variable length arrays without any token truncation."""
    out = np.zeros((len(rows), max(1, max(map(len, rows))), width), dtype="<i4")
    for dst, row in zip(out, rows, strict=True):
        dst[: len(row)] = row
    return out


def native_groups(slots):
    """The pinned Rust binaries accept up to 256 boards per observation."""
    for start in range(0, len(slots), MAX_BATCH):
        yield slots[start : start + MAX_BATCH]


def join_rows(parts):
    """Merge packed batches without changing local entity/action references."""
    if len(parts) == 1:
        return parts[0]
    out = np.zeros((sum(map(len, parts)), max(p.shape[1] for p in parts), parts[0].shape[2]), np.int32)
    start = 0
    for p in parts:
        out[start : start + len(p), : p.shape[1]] = p
        start += len(p)
    return out


@dataclass(frozen=True, slots=True)
class View:
    entities: np.ndarray
    actions: np.ndarray
    events: np.ndarray


@dataclass(frozen=True, slots=True)
class Visible:
    entities: np.ndarray
    actions: np.ndarray
    events: np.ndarray

    @classmethod
    def read(cls, arena, slots, *, bootstrap=False):
        if len(slots) > MAX_BATCH:
            parts = [cls.read(arena, g, bootstrap=bootstrap) for g in native_groups(slots)]
            return cls(
                join_rows([p.entities for p in parts]),
                join_rows([p.actions for p in parts]),
                np.concatenate([p.events for p in parts]),
            )
        method = arena.packed_bootstrap if bootstrap else arena.packed_visible
        e, a = unpack(len(slots), *method(slots))
        return cls(e, a, events_from_bytes(arena.recent_public_events(slots), len(slots)))

    @classmethod
    def stack(cls, rows: list[View]):
        return cls(
            pad([r.entities for r in rows], 16),
            pad([r.actions for r in rows], 4),
            pad([r.events for r in rows], 16),
        )

    def split(self, *, copy=True) -> list[View]:
        ne, na, nh = (
            np.count_nonzero(t[:, :, 0], axis=1) for t in (self.entities, self.actions, self.events)
        )
        rows = zip(self.entities, self.actions, self.events, ne, na, nh, strict=True)
        if copy:
            return [View(e[:i].copy(), a[:j].copy(), h[:k].copy()) for e, a, h, i, j, k in rows]
        # These slices keep the immutable observation buffers alive for PPO.
        return [View(e[:i], a[:j], h[:k]) for e, a, h, i, j, k in rows]


@dataclass(frozen=True)
class Ledger:
    slots: np.ndarray  # [B, 13, MAX_SLOTS], EMPTY or one of six states
    rank_counts: np.ndarray  # [B, 13, 6]
    suit_counts: np.ndarray  # [B, 4, 6]
    suit_fractions: np.ndarray

    @staticmethod
    def packed(entities):
        """Validate public v4 pages before CPU or device decoding."""
        b = len(entities)
        deck = entities[:, 0, 7] - 1
        i, j = np.nonzero(entities[:, :, 0] == 16)
        pages = entities[i, j, 2] - 1
        if (
            len(pages) != b * PAGES
            or np.any((deck < 0) | (deck > 1))
            or not np.array_equal(pages.reshape(b, -1), np.broadcast_to(np.arange(PAGES), (b, PAGES)))
            or not np.array_equal(i, np.repeat(np.arange(b), PAGES))
        ):
            raise ValueError("missing or corrupt public face ledger")
        return deck, entities[i, j, 8:].reshape(b, -1)

    @classmethod
    def decode(cls, entities):
        """Decode v4 bit pages. Sort within one printed face, never across faces."""
        deck, words = cls.packed(entities)
        codes = (words[:, _SLOT_WORD] >> _SLOT_SHIFT) & 0x7FFF
        states = _SLOT_STATES[_SLOT_INDEX[deck], codes].astype(np.int32)
        ranks = _histogram(states, np.arange(13, dtype=np.int32)[:, None], 13)
        suits = _histogram(states, SLOT_SUIT - 1, 4)
        return cls(states, ranks, suits, (suits / suits.sum(-1, keepdims=True)).astype(np.float32))

def legacy_skill_view(view: Visible) -> Visible:
    """Project an old exported policy's original inputs, without mutating a shared batch."""
    e, a, h = view.entities.copy(), view.actions.copy(), view.events.copy()
    owned = (e[:, :, 0] == 3) & (e[:, :, 1] == 1)
    for skill, choice, code in _native.OLD_SKILL_PHASES:
        i, j = np.nonzero(owned & (e[:, :, 2] == skill) & (e[:, :, 3] == choice))
        e[i, 0, 2] = code
        e[i, j, 3] = 0
    src = e[np.arange(len(a))[:, None], a[:, :, 3]]
    for skill, verb in _native.OLD_SKILL_INVOKES:
        matches = (src[:, :, 0] == 3) & (src[:, :, 2] == skill)
        a[matches, 0] = verb
        a[matches, 3] = 0
    for skill, event in _native.OLD_SKILL_EVENTS:
        matches = h[:, :, 10] == skill
        h[matches, 2] = event
        h[matches, 10] = 0
    return Visible(e, a, h)
