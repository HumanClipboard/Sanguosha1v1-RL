"""Seat-relative trajectories. Only learnable decisions advance the GAE clock."""

from bisect import bisect_left
from dataclasses import dataclass

import numpy as np

from .observation import View
from .supervision import TURNS


@dataclass(slots=True)
class Decision:
    view: View
    hidden: np.ndarray
    prior: np.ndarray
    belief: np.ndarray
    seat: int
    role: int
    action: int
    old_logp: float
    value: float
    turn: int
    hp: tuple[int, int]
    responses: int
    dynamics: tuple[int, int, int, int] = (-1, -1, -1, -1)
    advantage: float = 0.0
    target: float = 0.0
    outcome: int | None = None

    def resolve_turn(self, hp):
        own = self.seat

        def delta(s):
            return min(8, max(0, 4 + hp[s] - self.hp[s]))

        self.dynamics = (delta(own), delta(1 - own), self.dynamics[2], -1)

    def observe_response(self, responses, *, closed):
        replied = responses[1 - self.seat] > self.responses
        if not (replied or closed):
            return False
        self.dynamics = (*self.dynamics[:2], int(replied), self.dynamics[3])
        return True


def gae(values, reward, bootstrap, gamma=0.995, lam=0.95):
    """reward=None denotes truncation. A true draw has reward=0 and no bootstrap."""
    result = [0.0] * len(values)
    successor = float(bootstrap) if reward is None else 0.0
    advantage = 0.0
    for i in reversed(range(len(values))):
        r = reward if reward is not None and i == len(values) - 1 else 0.0
        delta = r + gamma * successor - values[i]
        advantage = delta + gamma * lam * advantage
        result[i] = advantage
        successor = values[i]
    return result


class Trajectory:
    def __init__(self):
        self.seats = ([], [])
        self.pending = []
        self.awaiting = [None, None]

    def add(self, sample):
        self.seats[sample.seat].append(sample)
        self.pending.append(sample)
        self.awaiting[sample.seat] = sample

    def observe(self, status, responses):
        actor, legal, turn, h0, h1, end = status
        # An opponent facing a choice to dodge has not yet responded. Keep
        # attribution open until that choice is resolved or our next move.
        for seat, sample in enumerate(self.awaiting):
            if sample is None:
                continue
            closed = turn > sample.turn or end in (0, 1, 2) or (end < 0 and actor == seat and legal > 1)
            if sample.observe_response(responses, closed=closed):
                self.awaiting[seat] = None
        if self.pending and (turn > self.pending[0].turn or end in (0, 1, 2)):
            for sample in self.pending:
                sample.resolve_turn((h0, h1))
            self.pending.clear()

    def finish(self, cfg, end, turn, actor, bootstrap=0.0):
        for seat, samples in enumerate(self.seats):
            if not samples:
                continue
            result = None if end in (-1, 3) else (0 if end == 2 else (1 if end == seat else -1))
            values = [d.value for d in samples]
            baseline = bootstrap if actor == seat else -bootstrap
            for sample, adv in zip(samples, gae(values, result, baseline, cfg.gamma, cfg.lam), strict=True):
                sample.advantage = adv
                sample.target = adv + sample.value
                sample.outcome = result
                if result is not None:
                    sample.dynamics = (*sample.dynamics[:3], bisect_left(TURNS, turn - sample.turn))
        self.pending.clear()
        self.awaiting = [None, None]
