"""Compatibility and redaction against the real compiled engines."""

import unittest

import numpy as np
from sgs.env import Boards, training_engine
from sgs.replay import digest

from sgs_rl.observation import (
    COPY_INDEX,
    EMPTY,
    FACES,
    KNOWN_DECK,
    KNOWN_HAND,
    OPEN,
    OWN,
    SLOT_ENABLED,
    SLOT_FACE,
    SLOT_SUIT,
    TRASH,
    UNKNOWN,
    WINDOW,
    Ledger,
    Visible,
)

# Captured before adding the non-serialized event window or changing skill flags.
GOLDEN = {
    "standard": (
        "1f1a0f36e63b06378c785f703f53677e24136ac1bd68e371b68195f81543e5e5",
        "50c4f862a3bcd6a37440ab1b6bfe007672807d856e7ce5afd3bb74f6bae084f3",
        "104da3cbdc5c3a9de2f087889576173a63ace991d1f9cd033f83292e0f84ac55",
    ),
    "no-muniu": (
        "38d308f5698bf4226226737583f3d7ddc25f4dbedc78e0e8da89cb27080f4f21",
        "5f0633f03a62deb579a15f9079426aedc1d8e1bb4ad2ae3d9514b36999f083d7",
        "9fc315d5a518133dfeef6f035ea97c96378b2569c0d1d9deceb4b4f0067e60e4",
    ),
}


def game(deck="standard"):
    return training_engine(deck).Arena(
        [(42, 0, 3, "shenganning", "wuluxun"), (119, 1, 4, "wuzhugeliang", "sunjian")]
    )


class NativeContract(unittest.TestCase):
    def test_snapshots_and_event_order(self):
        for deck, expected in GOLDEN.items():
            g = game(deck)
            for step in range(36):
                g.step([(step * 71 + 3) % (row[1] or 1) for row in g.status()])
            self.assertEqual(tuple(digest(g, version=v) for v in (1, 3, 4)), expected)
            view = Visible.read(g, [1, 0])
            for e, events in zip(view.entities, view.events, strict=True):
                old = e[e[:, 0] == 14][:8]
                np.testing.assert_array_equal(old, events[:8])
                recent = events[events[:, 0] != 0]
                self.assertLessEqual(len(recent), WINDOW)
                np.testing.assert_array_equal(recent[:, 8], np.arange(len(recent)))
                self.assertTrue(np.all(recent[np.isin(recent[:, 2], [2, 12]), 4:7] == 0))
            for bad in ([], [2], [0] * 257):
                with self.assertRaises(ValueError):
                    g.recent_public_events(bad)
                with self.assertRaises(ValueError):
                    g.packed_privileged(bad)

    def test_public_skill_slots(self):
        engine = training_engine("standard")
        g = engine.Arena([(42, 0, 8, "shenganning")])
        view = Visible.read(g, [0])
        sources = view.entities[0, view.actions[0, :, 3]]
        index = np.flatnonzero(sources[:, 0] == 3)
        self.assertEqual(len(index), 1)
        self.assertEqual(engine.SKILL_NAMES[sources[index[0], 2]], "Poxi")
        g.step([int(index[0])])
        e = Visible.read(g, [0]).entities[0]
        flags = {engine.SKILL_NAMES[row[2]]: tuple(row[8:11]) for row in e if row[0] == 3}
        self.assertEqual(flags["Poxi"], (1, 0, 0))
        self.assertEqual(flags["Jieying"], (1, 0, 0))

    def test_generic_skill_choices_and_legacy_projection(self):
        from sgs_rl.observation import legacy_skill_view
        for deck in GOLDEN:
            engine = training_engine(deck)
            g = engine.Arena([(42, 0, 4, hero, "blank4") for hero in
                              ("yingzi4", "wuluxun", "sunquan", "shenganning")])
            view = Visible.read(g, [0, 1, 2, 3])
            old = legacy_skill_view(view)
            self.assertEqual(old.entities[1, 0, 2], 24)
            self.assertIn(12, old.actions[3, :, 0])
            self.assertEqual(view.entities[0, 0, 2], view.entities[1, 0, 2])
            self.assertEqual(engine.SKILL_CHOICES[view.entities[0, 0, 2]], "Invoke")
            actions = []
            for i, skill in enumerate(("Yingzi", "Xiongmu", "Zhiheng", "Poxi")):
                e = view.entities[i]
                src = e[view.actions[i, :, 3]]
                j, = np.flatnonzero(src[:, 0] == 3)
                self.assertEqual(engine.SKILL_NAMES[src[j, 2]], skill)
                actions.append(int(j))
            g.step(actions)
            view = Visible.read(g, [0, 1, 2, 3])
            for e, skill in zip(view.entities[1:], ("Xiongmu", "Zhiheng", "Poxi"), strict=True):
                self.assertEqual(engine.SKILL_CHOICES[e[0, 2]], "PickMany")
                active, = e[(e[:, 0] == 3) & (e[:, 3] > 0)]
                self.assertEqual((active[1], engine.SKILL_NAMES[active[2]]), (1, skill))
            events = view.events[0]
            announced, = events[events[:, 10] > 0]
            self.assertEqual(engine.SKILL_NAMES[announced[10]], "Yingzi")
            self.assertFalse(announced[4:7].any())
            self.assertEqual(legacy_skill_view(view).entities[1, 0, 2], 25)

    def test_replay_restores_extended_window_and_label_alignment(self):
        for deck in GOLDEN:
            boards = Boards([(22, 0, 10000)], deck=deck)
            for k in range(90):
                if boards.state[0][1] >= 0:
                    break
                n = boards.env.status()[0][1]
                self.assertGreater(n, 1)
                boards.advance([0], [(k * 61 + 1) % n])
            copied = Boards(boards.specs, boards.state_dict(), deck=deck)
            self.assertEqual(boards.env.recent_public_events([0]), copied.env.recent_public_events([0]))
            self.assertEqual(boards.env.packed_privileged([0]), copied.env.packed_privileged([0]))
            self.assertEqual(boards.env.belief_labels([0]), copied.env.belief_labels([0]))
            self.assertEqual(boards.digest(), copied.digest())


class RankLedger(unittest.TestCase):
    def test_ledger_lookup_matches_reference_with_extra_copies(self):
        rng = np.random.default_rng(798)
        raw = np.repeat(Visible.read(game(), [0]).entities, 257, axis=0)
        raw[:, 0, 7] = 1 + np.arange(len(raw)) % 2
        pages = raw[:, :, 0] == 16
        raw[:, :, 8:][pages] = rng.integers(0, 1 << 30, (pages.sum(), 8), dtype=np.int32)
        parsed = Ledger.decode(raw)
        words = raw[pages][:, 8:].reshape(len(raw), -1)
        deck = raw[:, 0, 7] - 1
        bins = (words[:, :, None] >> np.array([0, 3, 9, 6, 12, 15, 18, 24, 21, 27])) & 7
        visible = bins.reshape(len(raw), -1, 5)[:, : len(FACES)]
        unknown = np.maximum(0, FACES[:, 9:11].T[deck] - visible.sum(-1))
        ends = np.concatenate([unknown[..., None], visible], -1).cumsum(-1)[:, SLOT_FACE, :5]
        states = (COPY_INDEX[None, :, :, None] >= ends).sum(-1)
        states[~SLOT_ENABLED[deck]] = EMPTY
        np.testing.assert_array_equal(parsed.slots, states)
        one_hot = states[..., None] == np.arange(6)
        np.testing.assert_array_equal(parsed.rank_counts, one_hot.sum(2))
        suits = np.stack([one_hot[:, SLOT_SUIT == i].sum(1) for i in range(1, 5)], axis=1)
        np.testing.assert_array_equal(parsed.suit_counts, suits)

    def test_catalogues_and_padded_optional_slot(self):
        full, reduced = (training_engine(k) for k in GOLDEN)
        self.assertEqual(full.RANK_FACES, reduced.RANK_FACES)
        self.assertEqual(full.FACES, reduced.FACES)
        self.assertEqual(
            [len(v) for v in full.RANK_FACES], [12, 14, 12, 12, 13, 12, 12, 12, 12, 12, 12, 14, 12]
        )
        self.assertEqual(len(set(full.RANK_FACES[7])), 9)
        for deck, expected in (("standard", 161), ("no-muniu", 160)):
            view = Visible.read(game(deck), [0, 1])
            ledger = Ledger.decode(view.entities)
            self.assertEqual(ledger.slots.shape, (2, 13, 14))
            np.testing.assert_array_equal(ledger.rank_counts.sum((1, 2)), [expected] * 2)
            np.testing.assert_array_equal(ledger.suit_counts.sum(-1), [[40, 40, 40, expected - 120]] * 2)
            np.testing.assert_allclose(ledger.suit_fractions.sum(-1), 1, atol=1e-6)
            self.assertEqual(ledger.slots[0, 4, 12] == EMPTY, deck == "no-muniu")
            for j, rows in enumerate(view.entities):
                self.assertEqual(ledger.rank_counts[j, :, OWN].sum(), np.isin(rows[:, 0], (4, 7)).sum())
                self.assertEqual(
                    ledger.rank_counts[j, :, OPEN].sum(), np.isin(rows[:, 0], (5, 6, 8, 9)).sum()
                )

    def test_each_face_and_zone_round_trips(self):
        raw = Visible.read(game(), [0]).entities.copy()
        raw[0, raw[0, :, 0] == 16, 8:] = 0
        batch = np.repeat(raw, 5, axis=0)
        for f, face in enumerate(FACES):
            page = np.flatnonzero((raw[0, :, 0] == 16) & (raw[0, :, 2] == f // 16 + 1))[0]
            col = 8 + f % 16 // 2
            batch[:, page, col] |= face[9] << (15 * (f % 2) + 3 * np.arange(5))
        result = Ledger.decode(batch)
        for i, state in enumerate((TRASH, OWN, KNOWN_HAND, OPEN, KNOWN_DECK)):
            self.assertTrue(np.all(result.slots[i][SLOT_FACE >= 0] == state))

    def test_duplicate_canonicalization_overflow_and_missing_page(self):
        raw = Visible.read(game(), [0]).entities.copy()
        raw[0, raw[0, :, 0] == 16, 8:] = 0
        f = int(np.flatnonzero(FACES[:, 9] == 2)[0])
        page = np.flatnonzero((raw[0, :, 0] == 16) & (raw[0, :, 2] == f // 16 + 1))[0]
        for word, expected in (
            (0, [UNKNOWN, UNKNOWN]),
            (1, [UNKNOWN, TRASH]),
            (1 + (1 << 9), [TRASH, OPEN]),
            (2 + (1 << 9), [TRASH, TRASH]),
        ):
            raw[0, page, 8 + f % 16 // 2] = word << (15 * (f % 2))
            slots = Ledger.decode(raw).slots[0]
            self.assertEqual(slots[SLOT_FACE == f].tolist(), expected)
            self.assertTrue(np.all(slots[(SLOT_FACE != f) & (SLOT_FACE >= 0)] == UNKNOWN))
        raw[0, page, 0] = 0
        with self.assertRaises(ValueError):
            Ledger.decode(raw)
