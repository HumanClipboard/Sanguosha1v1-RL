"""Local battles with independent frozen models or random moves."""
from collections import deque
from dataclasses import dataclass
from functools import cached_property
import logging
import random
from threading import Event, Lock, Thread
from time import monotonic
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from .replay import make_arena
from .published import MODEL_ID
from .table_policy import select_models, probabilities, table_greedy, table_deck
from .heroes import Hero, LEGACY_HERO, fixed_rival, scenario


class MatchOptions(BaseModel):
    seed: int = Field(ge=0, le=2**53 - 1)
    hp: int = Field(ge=1, le=10000)
    hero: Hero = LEGACY_HERO
    rival: Hero | None = None
    policy: Literal["argmax", "sample"] = "argmax"

    @model_validator(mode="before")
    @classmethod
    def fixed_duel(cls, data):
        return fixed_rival(data, "hp")


class Battle(MatchOptions):
    run: str = Field("", pattern=rf"^(?:{MODEL_ID})?$")
    opponent: str | None = Field(None, pattern=rf"^(?:{MODEL_ID})?$")

    @property
    def watch(self):
        return True
    games: int = Field(100, ge=1, le=10000)
    seat: Literal["paired", "random", 0, 1] = "paired"
    device: Literal["cpu", "auto"] = "auto"

    @cached_property
    def random_seeds(self):
        return random.Random(self.seed).sample(range(2**53), self.games)

    def deal(self, index):
        if self.seat == "random":
            return scenario(self.random_seeds[index], index % 2, self.hp, self.hero, self.rival)
        paired = self.seat == "paired"
        seed = (self.seed + (index // 2 if paired else index)) % (2**53)
        return scenario(seed, index % 2 if paired else self.seat, self.hp, self.hero, self.rival)


@dataclass
class Results:
    wins: int = 0
    losses: int = 0
    draws: int = 0
    cutoffs: int = 0
    turns: int = 0

    def add(self, seat, winner, turns):
        if winner == 3:
            self.cutoffs += 1
            return
        if winner == 2:
            self.draws += 1
        elif winner == seat:
            self.wins += 1
        else:
            self.losses += 1
        self.turns += turns

    def summary(self):
        n = self.wins + self.losses + self.draws
        return dict(wins=self.wins, losses=self.losses, draws=self.draws, cutoffs=self.cutoffs,
                    finished=n + self.cutoffs, win_rate=self.wins / n if n else None,
                    avg_turns=self.turns / n if n else None)


def battle_models(pair, device):
    models = {id(m): m for m in pair if m is not None}
    if device == "cpu" or not models or not all(hasattr(m, "for_device") for m in models.values()):
        return pair, "cpu"
    import torch
    try:
        if torch.cuda.is_available():
            copies = {key: m.for_device("cuda") for key, m in models.items()}
            return tuple(copies.get(id(m)) for m in pair), "cuda"
    except RuntimeError:
        logging.getLogger(__name__).warning("CUDA setup failed, using CPU", exc_info=True)
    return pair, "cpu"


def pick_moves(env, ids, specs, streams, pair, policy, infer):
    # Visible observations are actor-relative, even across opposite seats.
    shared = pair[0] is pair[1]
    status = env.status() if not shared or pair[0] is None else None
    moves = [0]*len(ids)
    for role, model in enumerate(pair[:1] if shared else pair):
        indices = range(len(ids)) if shared else [
            j for j, i in enumerate(ids) if status[i][0] ^ specs[i][1] == role
        ]
        if model is None:
            for j in indices:
                i = ids[j]
                moves[j] = streams[i].randrange(status[i][1])
            continue
        if not indices:
            continue
        slots = [ids[j] for j in indices]
        if getattr(model, "needs_events", False):
            from sgs_rl.observation import Visible
            rows, _ = infer(role, Visible.read(env, slots))
            for j, i, probs in zip(indices, slots, rows, strict=True):
                moves[j] = (int(probs.argmax()) if policy == "argmax"
                            else streams[i].choices(range(len(probs)), weights=probs)[0])
            continue
        from .data import decode_observations
        for j, i, obs in zip(indices, slots, decode_observations(env.observe_selected(slots)), strict=True):
            probs = probabilities(model, obs)
            moves[j] = (table_greedy(model, obs, probs) if policy == "argmax"
                        else streams[i].choices(range(len(probs)), weights=probs)[0])
    return moves


def simulate(cfg, cancel, report):
    """Refill slots from the fixed deal list. Skip deterministic moves in Rust."""
    started = monotonic()
    cached = select_models(cfg)
    if cancel.is_set():
        return
    pair, device = battle_models(cached, cfg.device)
    report(dict(device=device, versions=[m.version if m is not None else None for m in pair]))

    def infer(role, visible):
        nonlocal pair, device
        if device == "cuda":
            import torch
            try:
                return pair[role].batch(visible)
            except torch.cuda.OutOfMemoryError:
                # Retry only this role so the other seat's RNG isn't advanced twice.
                pair, device = cached, "cpu"
                report(dict(device=device))
        return cached[role].batch(visible)

    totals = [Results(), Results(), Results()]
    slots = list(range(min(cfg.games, 128)))
    specs = [cfg.deal(i) for i in slots]
    streams = [random.Random(s[0]) for s in specs]
    env = make_arena(specs, table_deck(pair))
    ready = deque()
    issued, steps = len(slots), 0

    def advance(ids, moves=None):
        nonlocal steps, issued
        while ids:
            restart = []
            states = env.advance_ready(ids, moves)
            status = env.status() if any(end >= 0 for _, end, _ in states) else None
            for i, (_, end, count) in zip(ids, states, strict=True):
                steps += count
                home = specs[i][1]
                if end < 0:
                    ready.append(i)
                    continue
                for results in (totals[0], totals[home + 1]):
                    results.add(home, end, status[i][2])
                if issued < cfg.games and not cancel.is_set():
                    specs[i] = cfg.deal(issued)
                    streams[i].seed(specs[i][0])
                    env.reset(i, specs[i])
                    restart.append(i)
                    issued += 1
            ids, moves = restart, None

    def publish():
        report(dict(steps=steps, seconds=monotonic() - started,
                    groups=[r.summary() for r in totals]))

    advance(slots)
    last = started
    while ready and not cancel.is_set():
        ids = [ready.popleft() for _ in range(len(ready))]
        moves = pick_moves(env, ids, specs, streams, pair, cfg.policy, infer)
        advance(ids, moves)
        if monotonic() - last >= .3:
            publish()
            last = monotonic()
    publish()


class BattleJob:
    """One independent match batch for this single-user console."""
    def __init__(self):
        self.lock = Lock()
        self.cancel = Event()
        self.state = dict(stage="idle")

    def status(self):
        with self.lock:
            return self.state.copy()

    def start(self, cfg):
        with self.lock:
            if self.state["stage"] in ("running", "stopping"):
                raise ValueError("已有实战测试正在进行")
            self.cancel.clear()
            self.state = dict(stage="running", config=cfg.model_dump(), steps=0, seconds=0,
                              versions=[None, None],
                              groups=[Results().summary() for _ in range(3)])
            Thread(target=self._run, args=(cfg,), daemon=True, name="battle").start()
            return self.state.copy()

    def stop(self):
        with self.lock:
            if self.state["stage"] == "running":
                self.cancel.set()
                self.state["stage"] = "stopping"
            return self.state.copy()

    def _run(self, cfg):
        def report(values):
            with self.lock:
                self.state.update(values)
        try:
            simulate(cfg, self.cancel, report)
            with self.lock:
                complete = self.state["groups"][0]["finished"] == cfg.games
                self.state["stage"] = "done" if complete else "stopped"
        except Exception as exc:
            logging.getLogger(__name__).exception("Battle failed")
            report(dict(stage="failed", error=str(getattr(exc,"detail",exc))))
