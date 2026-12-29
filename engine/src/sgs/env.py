"""Batch transport and resumable lanes. Does not import policies or rewards."""
from array import array
from hashlib import sha256

import numpy as np


from . import _native
from .config import DUEL_DECISION_LIMIT, DUEL_TURN_LIMIT



def training_engine(deck):
    """Select only a bundled build. The checkpoint also pins its binary digest."""
    if deck == "standard":
        if getattr(_native, "DEAL_SIZE", 161) != 161:
            raise ValueError("默认扩展必须使用完整牌堆")
        return _native
    if deck != "no-muniu":
        raise ValueError("未知训练牌堆")
    from .no_muniu import _native as reduced
    if reduced.DEAL_SIZE != 160 or any(getattr(reduced, k, None) != getattr(_native, k, None) for k in (
            "VIEW_VERSION", "FACES", "INFERENCE_BUCKETS", "SEARCH_BUCKETS", "RECENT_EVENTS",
            "PUBLIC_EVENT_WINDOW", "RANK_FACES", "GENERAL_NAMES", "SKILL_NAMES", "SKILL_CHOICES",
            "ACTION_MEMORY", "SKILL_MEMORY", "HEROES_JSON", "WIN", "VALUE_BOUND")):
        raise ValueError("无木牛流马扩展与训练协议不匹配")
    return reduced


class Boards:
    def __init__(self, specs, saved=None, *, deck="standard"):
        self.deck = deck
        self.specs = list(specs)
        self.env = training_engine(deck).Arena(self.specs)
        self.paths = [array("H") for _ in specs]
        slots = list(range(len(specs)))
        ready = self.env.advance_with_public(slots)
        self.state = [row[:3] for row in ready]
        self.turns = [row[3] for row in ready]
        self.responses = [row[4] for row in ready]
        if saved:
            paths = saved["paths"]
            while slots:
                slots = [i for i in slots if len(self.paths[i]) < len(paths[i])]
                if slots:
                    self.advance(slots, [paths[i][len(self.paths[i])] for i in slots])
            if saved["hash"] != self.digest():
                raise ValueError("在途牌局重放不一致")

    def digest(self):
        return sha256(self.env.observe()).hexdigest()

    def state_dict(self):
        return dict(specs=self.specs, paths=self.paths, hash=self.digest())

    def reset(self, slots, specs):
        for i, s in zip(slots, specs, strict=True):
            self.specs[i] = s
            self.paths[i] = array("H")
            self.env.reset(i, s)
        if slots:
            for i, row in zip(slots, self.env.advance_with_public(slots), strict=True):
                self.state[i], self.turns[i], self.responses[i] = row[:3], row[3], row[4]

    def advance(self, slots, actions):
        states = self.env.advance_with_public(slots, actions)
        # The real engine outcome takes precedence. Only training/evaluation
        # of named duels has this budget. Replaying the paths reproduces it.
        for j, (i, a, row) in enumerate(zip(slots, actions, states, strict=True)):
            self.paths[i].append(a)
            self.turns[i] = row[3]
            self.responses[i] = row[4]
            if (row[1] < 0 and len(self.specs[i]) == 5
                    and self.specs[i][4] is not None and (row[3] > DUEL_TURN_LIMIT
                    or len(self.paths[i]) >= DUEL_DECISION_LIMIT)):
                row = (row[0], 3, row[2])
            self.state[i] = states[j] = row[:3]
        return states

    def visible(self, slots):
        return unpack(len(slots), *self.env.packed_visible(slots))


def unpack(size, n, m, buf):
    raw = np.frombuffer(buf, dtype="<i4").reshape(size, -1)
    return raw[:, :16*n].reshape(-1, n, 16), raw[:, 16*n:-2].reshape(-1, m, 4)


