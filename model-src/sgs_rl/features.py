"""Public v4 rows -> typed bags and topology. Row references are edges, never words."""

from dataclasses import dataclass

import numpy as np
import torch

from .observation import RECENT, WINDOW, Ledger, Visible
from .vocab import Bags, Builder, Vocabulary

# Fixed positions are readout addresses only. There is no main positional embedding.
GLOBAL, VALUE, ME, OTHER = range(4)
RANK, SUIT, MEM, EVENT = 4, 17, 21, 23
VARIABLE = EVENT + RECENT
SEAT, RANK_ID, SUIT_ID, SERIES, ORDER, SRC, TARGET, CORE = range(8)
RELATIONS = ("same_seat", "action_src", "action_sib", "action_tgt", "same_rank", "same_suit", "seq_order")


def bucket(length, sizes=(48, 56, 64, 80, 96, 112, 128, 160, 192, 256)):
    """Static attention shapes, with a lossless oversized fallback."""
    return next((cap for cap in sizes if length <= cap), (length + 15) // 16 * 16)


def tensor(x, device):
    return torch.from_numpy(np.ascontiguousarray(x)).to(device, non_blocking=True)


@dataclass(slots=True)
class Tokens:
    bags: Bags
    lookup: torch.Tensor
    meta: torch.Tensor
    history: torch.Tensor
    phase: torch.Tensor
    legal: torch.Tensor

    def map_tensors(self, fn):
        return Tokens(
            self.bags.map_tensors(fn),
            fn(self.lookup),
            fn(self.meta),
            fn(self.history),
            fn(self.phase),
            fn(self.legal),
        )


def relation_codes(meta, *, legacy_self_edges=False):
    """Seven independent bits, one small lookup table per attention layer."""
    seat, rank, suit, series, order, src, target, core = meta.unbind(-1)
    pos = torch.arange(1, meta.shape[1] + 1, device=meta.device)

    def same(x):
        return (x[:, :, None] == x[:, None, :]) & (x[:, :, None] != 0)

    def both(x):
        return x | x.transpose(1, 2)

    def bit(mask, shift):
        # PyTorch 2.5's FakeTensor rejects boolean shifts during graph capture.
        # Eager execution already promotes them, so keep its existing kernels.
        if torch.compiler.is_compiling():
            mask = mask.int()
        return mask << shift

    code = same(seat).to(torch.int32)
    code |= bit(both(src[:, :, None] == pos), 1)
    code |= bit(same(src) & (pos[:, None] != pos), 2)
    code |= bit(both((target[:, :, None] != 0) & (target[:, :, None] == core[:, None, :])), 3)
    code |= bit(same(rank), 4)
    code |= bit(same(suit), 5)
    adjacent = (order[:, :, None] - order[:, None, :]).abs() == 1
    code |= bit(same(series) & adjacent, 6)
    if not legacy_self_edges:
        # Content self-attention is still allowed. Only structural biases
        # describe pairs of distinct entities.
        code.diagonal(dim1=1, dim2=2).zero_()
    return code


def card_features(rows):
    return dict(
        kind=rows[:, 2],
        suit=rows[:, 3],
        rank=rows[:, 4],
        category=rows[:, 5],
        slot=rows[:, 6],
        red=rows[:, 7],
    )


def place_cards(builder, rows, lookup, meta, b, t, deck_length):
    if not len(rows):
        return
    zone = rows[:, 0]
    table, peek = zone == 8, zone == 11
    stage = np.where(peek, rows[:, 9], 0)
    order = rows[:, 8]
    # During arrangement the final deck length is fixed even though the
    # remaining cards do not yet have a known destination.
    depth = np.where(
        stage == 2, order, np.where(stage == 3, deck_length[b] + 1 - order, np.where(peek, rows[:, 12], 0))
    )
    # Per-card marks are an opaque set of generic engine tags. They are never
    # decoded into named skill state in the player / card schema.
    attached = np.isin(zone, (4, 7, 13))
    tags = (rows[:, 12:16] * np.array([1, 2, 4, 8], np.int32)).sum(1, dtype=np.int32)
    lookup[b, t] = builder.add(
        "CARD",
        len(rows),
        cat={
            **card_features(rows),
            "zone": zone,
            "seat": rows[:, 1],
            "stage": stage,
            "selected": np.where(peek, -1, rows[:, 9]),
            "special": rows[:, 10],
            "mark": np.where(attached, tags, -1),
            "recipient": np.where(table, rows[:, 12], -1),
            "event": np.where(table, rows[:, 13], -1),
            "mode": np.where(table, rows[:, 14], -1),
            "target": np.where(table, rows[:, 15], -1),
        },
        num=dict(order=order, depth=depth, range=rows[:, 11]),
    )
    meta[b, t, SEAT] = rows[:, 1]
    meta[b, t, RANK_ID] = rows[:, 4]
    meta[b, t, SUIT_ID] = rows[:, 3]
    meta[b, t, SERIES] = np.where(peek, stage + 2, 0)
    meta[b, t, ORDER] = order


def encode(view: Visible, vocab: Vocabulary, device="cpu", *, device_features=None) -> Tokens:
    e, a, h = view.entities, view.actions, view.events
    b = len(e)
    rows = e[:, :, 0]
    if np.any((rows < 0) | (rows > 18)) or np.any(e[:, 0, 0] != 1):
        raise ValueError("invalid public entity type")
    if np.any((h[:, :, 0] != 0) & (h[:, :, 0] != 14)) or h.shape[1] > WINDOW:
        raise ValueError("invalid event window")
    variable = ((rows >= 3) & (rows <= 11)) | (rows == 13) | (rows == 17) | (rows == 18)
    positions = np.where(variable, VARIABLE - 1 + variable.cumsum(1), 0)
    base = bucket(VARIABLE + int(variable.sum(1).max()))
    m = bucket(int((a[:, :, 0] > 0).sum(1).max()), (4, 8, 16, 24, 32, 48, 64, 80))
    lookup = np.zeros((b, base + m), np.int32)
    meta = np.zeros((*lookup.shape, 8), np.int32)
    event_i, event_j = np.nonzero(h[:, :, 0])
    events = h[event_i, event_j, :11]
    prefix = device_features(e, events) if device_features is not None else None
    bags = Builder(vocab, prefix)

    g = e[:, 0]
    ctx = e[rows == 15]
    if len(ctx) != b:
        raise ValueError("missing public resolution context")
    lookup[:, GLOBAL] = bags.add(
        "GLOBAL",
        b,
        cat=dict(
            phase=g[:, 2],
            flag=g[:, 3],
            leader=g[:, 4],
            kind=g[:, 5],
            detail=g[:, 6],
            deck=g[:, 7],
            my_turn=g[:, 10],
            wine=g[:, 12],
            drank=g[:, 13],
            stored=g[:, 14],
            turn_seat=ctx[:, 1],
            source=ctx[:, 3],
            target=ctx[:, 4],
            judged=ctx[:, 5],
            slash=ctx[:, 6],
            skip_draw=ctx[:, 8],
            skip_play=ctx[:, 9],
        ),
        num=dict(
            amount=g[:, 8],
            turn=g[:, 9],
            slashes=g[:, 11],
            deck_size=g[:, 15],
            passes=ctx[:, 7],
            reshuffles=ctx[:, 10],
            discard=ctx[:, 11],
            known_top=ctx[:, 12],
            known_bottom=ctx[:, 13],
            placed_top=ctx[:, 14],
            placed_bottom=ctx[:, 15],
        ),
    )
    lookup[:, VALUE] = bags.add("VALUE", b)
    p, ext = e[rows == 2], e[rows == 12]
    if len(p) != 2 * b or len(ext) != 2 * b or not np.array_equal(p[:, 1], ext[:, 1]):
        raise ValueError("invalid player rows")
    # Deliberately never read the legacy per-general columns ext[:, 12:15].
    lookup[:, ME : OTHER + 1] = bags.add(
        "PLAYER",
        2 * b,
        cat=dict(seat=p[:, 1], chain=p[:, 13]),
        ids=dict(E_general=ext[:, 2]),
        num=dict(
            hp=p[:, 8],
            hp_max=p[:, 9],
            hp_ratio=p[:, 8] / p[:, 9].clip(min=1),
            hand=p[:, 11],
            stash=p[:, 12],
            limit=ext[:, 15],
            distance=ext[:, 8],
            reach=ext[:, 9],
        ),
    ).reshape(b, 2)
    meta[:, ME : OTHER + 1, SEAT] = meta[:, ME : OTHER + 1, CORE] = [1, 2]

    def select(mask):
        i, j = np.nonzero(mask)
        t = positions[i, j]
        meta[i, t, SEAT] = e[i, j, 1]
        return i, t, e[i, j]

    i, t, x = select(rows == 3)
    lookup[i, t] = bags.add(
        "SKILL",
        len(i),
        # Only the requesting skill has a nonzero interaction type.
        cat=dict(seat=x[:, 1], phase=np.where(x[:, 3] > 0, x[:, 3], -1)),
        ids=dict(E_skill=x[:, 2]),
        num={f"skill{j}": x[:, 8 + j] for j in range(3)},
    )
    meta[i, t, CORE] = x[:, 1]
    i, t, x = select(rows == 17)
    lookup[i, t] = bags.add(
        "MARK",
        len(i),
        cat=dict(seat=x[:, 1], mark=x[:, 2], kind=x[:, 3], suit=x[:, 4], rank=x[:, 5]),
        num=dict(mark_count=x[:, 8]),
    )
    i, t, x = select(rows == 18)
    lookup[i, t] = bags.add(
        "CONT",
        len(i),
        cat=dict(
            seat=x[:, 1],
            phase=x[:, 2],
            target=x[:, 3],
            kind=x[:, 4],
            suit=x[:, 5],
            rank=x[:, 6],
            mode=x[:, 7],
            black=x[:, 10],
            slash=x[:, 11],
            judged=x[:, 12],
            chain=x[:, 13],
        ),
        num=dict(stack=x[:, 8], damage=x[:, 9], passes=x[:, 14]),
    )
    meta[i, t, SERIES], meta[i, t, ORDER] = 2, x[:, 8]
    i, t, x = select(((rows >= 4) & (rows <= 11)) | (rows == 13))
    arranging = ((rows == 11) & (e[:, :, 9] <= 3)).sum(1)
    place_cards(bags, x, lookup, meta, i, t, g[:, 15] + arranging)

    i, j, x = event_i, event_j, events
    # Device-prepared groups occupy the first rows of the embedding bank.
    # Topology and all masks use the same addresses within the main sequence.
    if prefix is None:
        ledger = Ledger.decode(e)
        rank = np.tile(np.arange(1, 14, dtype=np.int32), b)
        lookup[:, RANK:SUIT] = bags.add(
            "RANK",
            b * 13,
            cat=dict(rank=rank),
            slots=ledger.slots,
            num={f"rank_{j}": ledger.rank_counts[:, :, j].ravel() for j in range(6)},
        ).reshape(b, 13)
        suits = np.tile(np.arange(1, 5, dtype=np.int32), b)
        lookup[:, SUIT:MEM] = bags.add(
            "SUIT",
            b * 4,
            cat=dict(suit=suits),
            num={
                **{f"suit_{j}": ledger.suit_counts[:, :, j].ravel() for j in range(6)},
                **{f"suit_{j}_ratio": ledger.suit_fractions[:, :, j].ravel() for j in range(6)},
            },
        ).reshape(b, 4)

        event_ids = bags.add(
            "EVENT",
            len(i),
            cat=dict(
                seat=x[:, 1],
                event=x[:, 2],
                target=x[:, 3],
                kind=x[:, 4],
                suit=x[:, 5],
                rank=x[:, 6],
                choice=x[:, 7],
            ),
            skill=x[:, 10],
            num=dict(age=x[:, 8], event_amount=x[:, 9]),
        )
    else:
        lookup[:, RANK:SUIT] = np.arange(1, 13 * b + 1, dtype=np.int32).reshape(b, 13)
        lookup[:, SUIT:MEM] = np.arange(13 * b + 1, 17 * b + 1, dtype=np.int32).reshape(b, 4)
        event_ids = 17 * b + 1 + np.arange(len(x), dtype=np.int32)
    meta[:, RANK:SUIT, RANK_ID] = np.arange(1, 14)
    meta[:, SUIT:MEM, SUIT_ID] = np.arange(1, 5)
    # Encode each event just once. The youngest 16 also get direct main slots.
    history = np.zeros((b, WINDOW), np.int32)
    history[i, j] = event_ids
    lookup[:, EVENT:VARIABLE] = history[:, :RECENT]
    direct = j < RECENT
    dest = (i[direct], EVENT + j[direct])
    meta[dest + (SEAT,)] = x[direct, 1]
    meta[dest + (SERIES,)] = 1
    meta[dest + (ORDER,)] = x[direct, 8]
    lookup[:, MEM:EVENT] = bags.add(
        "MEM", 2 * b, cat=dict(mem=np.tile(np.arange(2, dtype=np.int32), b))
    ).reshape(b, 2)

    i, j = np.nonzero(a[:, :, 0])
    y = a[i, j]
    ref = y[:, 3]
    if np.any((ref < 0) | (ref >= e.shape[1])):
        raise ValueError("invalid action reference")
    src = e[i, ref]
    # Invoke points to an owned SKILL. Keep its identity and the source
    # edge, without interpreting the skill row as a card or a mode.
    skill_src = src[:, 0] == 3
    card_src = (ref != 0) & ~skill_src
    if np.any(card_src & ~np.isin(src[:, 0], (4, 5, 6, 7, 8, 9, 11, 13))):
        raise ValueError("action source must be a public card or skill")
    if np.any(skill_src & (src[:, 1] != 1)):
        raise ValueError("action must reference an owned skill")
    summary = {key: np.where(card_src, value, -1) for key, value in card_features(src).items()}
    lookup[i, base + j] = bags.add(
        "ACTION",
        len(i),
        cat={
            **summary,
            "verb": y[:, 0],
            "target": y[:, 1],
            "mode": y[:, 2],
            "owner": np.where(ref != 0, src[:, 1], -1),
            "zone": np.where(card_src, src[:, 0], -1),
        },
        skill=np.where(skill_src, src[:, 2], 0),
        num=dict(range=np.where(card_src, src[:, 11], 0)),
    )
    meta[i, base + j, SEAT] = 1
    meta[i, base + j, SRC] = np.where(ref == 0, 0, positions[i, ref] + 1)
    meta[i, base + j, TARGET] = y[:, 1]
    phase = np.where(g[:, 2] == 2, 0, np.where(np.isin(g[:, 2], (4, 7, 11, 12, 17, 18)), 1, 2))
    return Tokens(
        bags.finish(device),
        tensor(lookup, device),
        tensor(meta, device),
        tensor(history, device),
        tensor(phase, device),
        tensor(lookup[:, base:] != 0, device),
    )
