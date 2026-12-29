"""Parallel, replayable self-play lanes. No frozen action enters learner storage."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import nullcontext
from multiprocessing import get_context
from time import monotonic

import numpy as np
import torch
from sgs.battle import Results
from sgs.env import Boards
from sgs.heroes import scenario

from .league import (
    actor_choices,
    chunks,
    init_opponent_worker,
    pick_actor,
    prepare_opponent,
    score_opponents,
    summary,
)
from .observation import Visible
from .returns import Decision, Trajectory
from .supervision import belief_data, read_private


def opponent_pool(learner):
    """Reuse CPU workers across rounds. Spawn prevents inheriting CUDA and engine threads."""
    if not learner.rollout_workers or not learner.cfg.history:
        return nullcontext()
    return ProcessPoolExecutor(
        max_workers=learner.rollout_workers,
        mp_context=get_context("spawn"),
        initializer=init_opponent_worker,
        initargs=(learner.vocab,),
    )


class Scoreboard:
    def __init__(self):
        self.total = Results()
        self.mirror = Results()
        self.by_seat = [Results(), Results()]
        self.by_role = [Results(), Results()]
        self.by_history = [Results(), Results()]
        self.by_hp = defaultdict(Results)
        self.steps = self.positions = self.calls = 0
        self.overlapped_steps = 0
        self.engine_time = 0.0
        self.opponents = set()
        self.choices = [{}, {}]

    def add(self, spec, opponent, end, turns):
        home = spec[1]
        self.total.add(home, end, turns)
        self.by_hp[spec[2]].add(home, end, turns)
        if opponent is None:
            self.mirror.add(home, end, turns)
            self.by_seat[home].add(home, end, turns)
            for stat in self.by_role:
                stat.add(home, end, turns)
        else:
            role = (1 - opponent[1]) ^ home
            self.by_role[role].add(home, end, turns)
            self.by_history[role].add(home, end, turns)

    def metrics(self):
        return dict(
            **summary(self.total),
            by_hp={str(k): summary(v) for k, v in self.by_hp.items()},
            by_learner=list(map(summary, self.by_role)),
            by_history=list(map(summary, self.by_history)),
            self_play=summary(self.mirror),
            self_play_seats=list(map(summary, self.by_seat)),
            steps=self.steps,
            opponents=sorted(self.opponents),
            engine_s=self.engine_time,
            inference_positions=self.positions,
            inference_calls=self.calls,
            overlapped_steps=self.overlapped_steps,
            inference_batch=self.positions / max(1, self.calls),
        )


def record_choices(stats, view, decisions):
    """Reduce the public choice counters once per batch, independently of rewards."""
    e, a = view.entities, view.actions
    row = np.arange(len(decisions))
    roles = np.fromiter((d.role for d in decisions), dtype=np.int32)
    chosen = np.fromiter((d.action for d in decisions), dtype=np.int32)
    hp = np.fromiter((d.hp[d.seat] for d in decisions), dtype=np.int32)
    request, detail = e[:, 0, 2], e[:, 0, 6]
    rescue = (request == 17) & (detail != 2)
    one = np.count_nonzero(a[:, :, 0], axis=1) == 2
    fire = (a[:, :, 0] == 5) & (a[:, :, 1] == 1) & (e[row[:, None], a[:, :, 3], 2] == 41)
    masks = {
        "fire": (request == 2) & (hp <= 7) & fire.any(1),
        "pay": (request == 9) & (detail == 2),
        "rescue": rescue,
        "rescue_one": rescue & one,
        "rescue_many": rescue & ~one,
        "save_self": (request == 17) & (detail == 2),
    }
    taken = a[row, chosen, 0] != 1
    for role, totals in enumerate(stats):
        for key, possible in masks.items():
            included = possible & (roles == role)
            accepted = fire[row, chosen] if key == "fire" else taken
            count = totals.setdefault(key, [0, 0])
            count[0] += int(np.count_nonzero(included & accepted))
            count[1] += int(np.count_nonzero(included))


class Collector:
    def __init__(self, learner, league, rng, hp, saved=None):
        self.learner, self.league, self.rng = learner, league, rng
        self.cfg = learner.cfg
        self.hp = hp
        self.slots = list(range(self.cfg.tables))
        self.opponents = [None] * self.cfg.tables
        self.drawn = None
        self.cohort_rounds = 1
        self.cohort_left = 0
        if saved is None:
            specs = [self.deal(i) for i in self.slots]
            self.boards = Boards(specs, deck=self.cfg.deck)
        else:
            self.opponents = saved["opponents"]
            if "cohort" in saved:
                self.cohort_rounds, self.cohort_left, self.drawn = saved["cohort"]
                if not 0 <= self.cohort_left < self.cohort_rounds <= 8:
                    raise ValueError("invalid historical cohort")
            self.boards = Boards(saved["boards"]["specs"], saved["boards"], deck=self.cfg.deck)
        if not self.pinned.issubset(league.records):
            raise ValueError("unavailable in-flight opponent")

    @property
    def pinned(self):
        versions = {v[0] for v in self.opponents if v is not None}
        if self.cohort_left and self.drawn is not None:
            versions.add(self.drawn)
        return versions

    def set_cohort_rounds(self, rounds):
        if not 1 <= rounds <= 8:
            raise ValueError("cohort length must be between 1 and 8 rounds")
        if self.cohort_rounds != rounds:
            self.cohort_rounds = rounds
            self.cohort_left = 0
            self.drawn = None

    def state_dict(self):
        data = self.boards.state_dict()
        data["paths"] = [list(path) for path in data["paths"]]
        state = dict(boards=data, opponents=self.opponents)
        if self.cohort_rounds > 1:
            state["cohort"] = (self.cohort_rounds, self.cohort_left, self.drawn if self.cohort_left else None)
        return state

    def deal(self, i):
        cfg, rng = self.cfg, self.rng
        hero, rival = cfg.hero, cfg.rival
        if cfg.hero_pool:
            hero, rival = rng.choices(cfg.hero_pool, k=2)
        self.opponents[i] = None
        if rng.random() < cfg.history:
            # Cohort sampling keeps PFSP inference batched. The opponent is
            # pinned at deal time even when the match crosses a PPO boundary.
            if self.drawn is None:
                self.drawn = self.league.sample(rng)
            self.opponents[i] = (self.drawn, rng.randrange(2))
        return scenario(rng.randrange(2**53), rng.randrange(2), self.hp, hero, rival)

    def _read_learner(self, group):
        started = monotonic()
        view = Visible.read(self.boards.env, group)
        hidden = read_private(self.boards.env, group)
        self.stats.engine_time += monotonic() - started
        return view, hidden

    def _record_moves(self, group, status, view, hidden, pending):
        boards = self.boards
        moves = []
        # Build labels and sample views while the device finishes inference.
        started = monotonic()
        prior, belief = belief_data(
            self.engine,
            boards.env,
            group,
            view,
            device_map=self.learner.belief_projection,
        )
        self.stats.engine_time += monotonic() - started
        private_length = np.count_nonzero(hidden[:, :, 0], axis=1)
        views = view.split(copy=False)
        predictions = pending.cpu().numpy()
        if isinstance(belief, torch.Tensor):
            belief = belief.cpu().numpy()
        for j, (i, row, output) in enumerate(zip(group, views, predictions, strict=True)):
            seat, legal, turn, hp0, hp1, end = status[i]
            if legal <= 1 or len(row.actions) != legal or end >= 0:
                raise RuntimeError("forced or invalid learning decision")
            action, old_logp, value = output
            decision = Decision(
                row,
                hidden[j, : private_length[j]],
                prior[j],
                belief[j],
                seat,
                seat ^ boards.specs[i][1],
                int(action),
                float(old_logp),
                float(value),
                turn,
                (hp0, hp1),
                boards.responses[i][1 - seat],
            )
            self.traces[i].add(decision)
            self.samples.append(decision)
            moves.append(decision.action)
        record_choices(self.stats.choices, view, self.samples[-len(group) :])
        self.stats.calls += 1
        return moves

    def _score_step(self, groups, prepared, pipeline):
        # Keep the Arena and league cache on the main thread. Frozen actors can
        # start as soon as their respective CPU workers return public features.
        jobs = {}
        for version, group in groups.items():
            if version is not None:
                view = None if version in prepared else Visible.read(self.boards.env, group)
                jobs[version] = self.league.opponent(version), view, prepared.get(version)
        learner = self.learner
        stream = torch.cuda.current_stream(learner.device) if learner.device.type == "cuda" else None
        frozen = pipeline.submit(score_opponents, learner, jobs, stream)
        view, hidden = self._read_learner(groups[None])
        with torch.inference_mode():
            scores = learner.predict_scores(view, hidden)
        return view, hidden, scores, frozen.result()

    def _close(self, ids):
        boards = self.boards
        cut = [i for i in ids if boards.state[i][1] in (-1, 3) and any(self.traces[i].seats)]
        bootstrap = {}
        for group in chunks(cut, self.learner.inference_batch):
            view = Visible.read(boards.env, group, bootstrap=True)
            values = self.learner.bootstrap(view, read_private(boards.env, group))
            bootstrap.update(zip(group, values, strict=True))
        for i in ids:
            actor, end, _ = boards.state[i]
            self.traces[i].finish(self.cfg, end, boards.turns[i], actor, bootstrap.get(i, 0.0))
            self.traces[i] = Trajectory()
            if end >= 0:
                opponent = self.opponents[i]
                self.stats.add(boards.specs[i], opponent, end, boards.turns[i])
                if opponent is not None:
                    version, frozen = opponent
                    self.league.records[version].update(1 - frozen, end)

    def _refill(self, ids):
        while ids:
            self._close(ids)
            self.boards.reset(ids, [self.deal(i) for i in ids])
            ids = [i for i in ids if self.boards.state[i][1] >= 0]

    def _frozen_version(self, i):
        opponent = self.opponents[i]
        if opponent and self.boards.state[i][0] == opponent[1]:
            return opponent[0]
        return None

    def collect(self, hp, progress=None, *, executor=None):
        # The fast path requires each policy cohort to fit into one forward pass.
        overlap = self.learner.rollout_pipeline and len(self.slots) <= self.learner.inference_batch
        with ThreadPoolExecutor(max_workers=1) if overlap else nullcontext() as pipeline:
            return self._collect(hp, progress, executor, pipeline)

    def _collect(self, hp, progress, executor, pipeline):
        from sgs.env import training_engine

        self.engine = training_engine(self.cfg.deck)
        self.learner.actor.eval()
        self.learner.critic.eval()
        self.traces = [Trajectory() for _ in self.slots]
        self.samples, self.stats, self.hp = [], Scoreboard(), hp
        if not self.cohort_left:
            self.drawn = None
            self.cohort_left = self.cohort_rounds
        self.cohort_left -= 1
        boards = self.boards
        self._refill([i for i in self.slots if boards.state[i][1] >= 0])
        ids = self.slots
        loads = self.league.loads
        while ids:
            status = boards.env.status()
            groups = defaultdict(list)
            for i in ids:
                groups[self._frozen_version(i)].append(i)
            actions = {}
            frozen_ids, pending = [], []
            prepared = {
                version: executor.submit(prepare_opponent, Visible.read(boards.env, group))
                for version, group in groups.items()
                if executor
                and version is not None
                and self.learner.opponent_ipc_min <= len(group) <= min(127, self.learner.inference_batch)
            }
            overlap = pipeline is not None and None in groups and len(groups) > 1
            if overlap:
                view, hidden, scores, frozen = self._score_step(groups, prepared, pipeline)
                self.stats.overlapped_steps += 1
            # Keep the original group order and batch shapes for every random draw.
            for version, group in groups.items():
                if version is None:
                    if overlap:
                        predictions = self.learner.sample_scores(*scores)
                    else:
                        for batch in chunks(group, self.learner.inference_batch):
                            view, hidden = self._read_learner(batch)
                            predictions = self.learner.predict_tensor(view, hidden)
                            moves = self._record_moves(batch, status, view, hidden, predictions)
                            actions.update(zip(batch, moves, strict=True))
                else:
                    self.stats.opponents.add(version)
                    if overlap:
                        choices = [pick_actor(frozen[version])]
                    else:
                        choices = actor_choices(
                            self.learner,
                            self.league.opponent(version),
                            boards.env,
                            group,
                            greedy=False,
                            prepared=prepared.get(version),
                        )
                    pending.extend(choices)
                    frozen_ids.extend(group)
                    self.stats.calls += len(choices)
            if overlap:
                moves = self._record_moves(groups[None], status, view, hidden, predictions)
                actions.update(zip(groups[None], moves, strict=True))
            if pending:
                actions.update(zip(frozen_ids, torch.cat(pending).cpu().tolist(), strict=True))
            self.stats.positions += len(ids)
            start = monotonic()
            states = boards.advance(ids, [actions[i] for i in ids])
            self.stats.steps += sum(row[2] for row in states)
            status = boards.env.status()
            self.stats.engine_time += monotonic() - start
            for i in ids:
                self.traces[i].observe(status[i], boards.responses[i])
            self._refill([i for i in ids if boards.state[i][1] >= 0])
            if progress:
                progress(len(self.samples))
            if len(self.samples) >= self.cfg.budget:
                # Finish only pending frozen moves. The PPO horizon is evaluated
                # at a learner decision, never by a frozen policy's critic.
                ids = [i for i in ids if any(self.traces[i].seats) and self._frozen_version(i) is not None]
        self._close(self.slots)
        decisions, rival = self.stats.choices
        metrics = dict(
            **self.stats.metrics(),
            samples=len(self.samples),
            effective_samples=len(self.samples),
            weight_loads=self.league.loads - loads,
            rollout_workers=self.learner.rollout_workers if executor else 0,
            cohort_rounds=self.cohort_rounds,
            cohort_left=self.cohort_left,
            cohort_version=self.drawn,
            decisions=decisions,
            rival_decisions=rival,
            terminal_samples=sum(d.outcome is not None for d in self.samples),
        )
        return self.samples, metrics
