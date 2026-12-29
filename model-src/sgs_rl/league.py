"""Frozen actor league, PFSP and paired-seed evaluation."""

import os
from collections import OrderedDict, defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import torch
from sgs.battle import Battle, Results
from sgs.env import Boards

from .features import encode
from .observation import MAX_BATCH, Visible
from .policy import actor_package, autocast, read_package, restore_actor


def save(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def summary(results):
    d = results.summary()
    d["games"] = d.pop("finished") - results.cutoffs
    d["mean_turns"] = d.pop("avg_turns")
    d["score"] = ((results.wins + 0.5 * results.draws) / d["games"]) if d["games"] else None
    return d


def elo_update(rating, opponent, score, k=32.0):
    if score is None:
        return rating
    expected = 1.0 / (1.0 + 10.0 ** ((opponent - rating) / 400.0))
    return rating + k * (score - expected)


@dataclass
class Record:
    games: int = 0
    points: float = 0.0
    elo: float = 1000.0
    recent_games: float = 0.0
    recent_points: float = 0.0

    @property
    def recent_score(self):
        return (self.recent_points + 1.0) / (self.recent_games + 2.0)

    @property
    def weight(self):
        # Smoothed loss probability squared. Unseen versions retain support.
        return (1.0 - self.recent_score) ** 2

    def update(self, seat, end):
        if end in (0, 1, 2):
            score = 0.5 if end == 2 else float(seat == end)
            self.games += 1
            self.points += score
            self.recent_games = 0.98 * self.recent_games + 1.0
            self.recent_points = 0.98 * self.recent_points + score


class League:
    def __init__(self, learner, storage):
        self.learner = learner
        self.directory = Path(storage) / "pool"
        self.records = {}
        self.anchor = 0
        self.elo = 1000.0
        self.cache = OrderedDict()
        self.cache_limit = getattr(learner, "opponent_cache_size", 4)
        self.retired = []
        self.loads = 0

    def state_dict(self):
        return dict(anchor=self.anchor, elo=self.elo, records={k: vars(v) for k, v in self.records.items()})

    def restore(self, state):
        self.anchor, self.elo = state["anchor"], state["elo"]
        self.records = {k: Record(**v) for k, v in state["records"].items()}
        for v in self.records:
            if not self.path(v).is_file():
                raise FileNotFoundError(f"missing historical actor {v}")

    def path(self, version):
        return self.directory / f"{version}.pt"

    def package(self, version):
        cfg = self.learner.cfg
        return actor_package(
            self.learner.actor,
            self.learner.vocab,
            version=version,
            deck=cfg.deck,
            roles=(cfg.hero, cfg.rival),
            heroes=cfg.hero_pool,
        )

    def freeze(self, version, pinned, *, refresh=False):
        if version not in self.records:
            if len(self.records) >= min(40, self.learner.cfg.pool_size):
                evict = next((v for v in self.records if v != self.anchor and v not in pinned), None)
                if evict is None:
                    return False
                self.retired.append(evict)
                self.cache.pop(evict, None)
                del self.records[evict]
            save(self.path(version), self.package(version))
            self.records[version] = Record(elo=self.elo)
        if refresh:
            self.anchor = version
        return True

    def committed(self):
        # Never invalidate the previous state.pt before committing its replacement.
        for version in self.retired:
            self.path(version).unlink(missing_ok=True)
        self.retired.clear()

    def sample(self, rng):
        return rng.choices(list(self.records), weights=[v.weight for v in self.records.values()])[0]

    def sampling_report(self):
        total = sum(r.weight for r in self.records.values())
        return [
            dict(version=v, games=r.games, recent_score=r.recent_score, probability=r.weight / total)
            for v, r in self.records.items()
        ]

    def advance_anchor(self, course, evaluation, pinned):
        """Rate the candidate against the old anchor before rotating it."""
        cfg = self.learner.cfg
        reliable = all(
            s["games"] > 0 and s["cutoffs"] <= 0.05 * (s["games"] + s["cutoffs"])
            for s in (evaluation["forward"], evaluation["reverse"])
        )
        passed = (
            cfg.anchor_streak > 0
            and evaluation["pairs"] >= 32
            and reliable
            and not (evaluation["promoted"] or evaluation["demoted"])
            and evaluation["win_rate"] is not None
            and evaluation["win_rate"] >= cfg.anchor_threshold
        )
        streak = course.get("anchor_streak", 0) + 1 if passed else 0
        course["anchor_streak"] = streak
        evaluation["anchor_streak"] = streak
        if passed and streak >= cfg.anchor_streak:
            if self.freeze(evaluation["candidate"], pinned, refresh=True):
                course.update(anchor=self.anchor, anchor_streak=0)
                evaluation["next_anchor"] = self.anchor
            else:
                evaluation["anchor_deferred"] = True

    def opponent(self, version):
        if version not in self.cache:
            if len(self.cache) >= self.cache_limit:
                self.cache.popitem(last=False)
            package = read_package(self.path(version), version)
            # Constructing a historical actor must not perturb rollout sampling
            # when the device cache starts empty after resume.
            with torch.random.fork_rng(devices=[]):
                self.cache[version] = restore_actor(package, self.learner.vocab, self.learner.device)
            self.loads += 1
        self.cache.move_to_end(version)
        return self.cache[version]


def chunks(ids, size=MAX_BATCH):
    for start in range(0, len(ids), size):
        yield ids[start : start + size]


def init_opponent_worker(vocab):
    """Each spawned worker gets just the vocabulary, never a model or an Arena."""
    global _opponent_vocab
    torch.set_num_threads(1)
    _opponent_vocab = vocab


def prepare_opponent(view):
    """Send compact NumPy buffers over IPC without allocating shared torch storages."""
    return encode(view, _opponent_vocab).map_tensors(torch.Tensor.numpy)


def actor_logits(learner, actor, view, prepared):
    if prepared is not None:
        tokens = prepared.result().map_tensors(
            lambda x: torch.from_numpy(x).to(learner.device, non_blocking=True)
        )
    else:
        # Very small historical cohorts cost more kernel launches than they save.
        accelerator = getattr(learner, "device_features", None) if len(view.entities) >= 128 else None
        if getattr(actor, "legacy_skills", False):
            from .observation import legacy_skill_view
            view = legacy_skill_view(view)
        tokens = encode(view, learner.vocab, learner.device, device_features=accelerator)
    with autocast(learner.device):
        return actor(tokens)


@torch.inference_mode()
def score_opponents(learner, jobs, stream):
    """Only forward passes run in this thread. Use the caller's stream for all transfers."""
    with torch.cuda.stream(stream) if stream is not None else nullcontext():
        return {version: actor_logits(learner, *job) for version, job in jobs.items()}


def pick_actor(logits, greedy=False):
    return logits.argmax(-1) if greedy else torch.multinomial(logits.softmax(-1), 1).flatten()


@torch.no_grad()
def actor_choices(learner, actor, arena, ids, *, greedy, prepared=None):
    """Queue historical or evaluation moves without a per-policy host wait."""
    moves = []
    for group in chunks(ids, getattr(learner, "inference_batch", MAX_BATCH)):
        if prepared is not None:
            assert len(group) == len(ids)
        view = None if prepared is not None else Visible.read(arena, group)
        moves.append(pick_actor(actor_logits(learner, actor, view, prepared), greedy))
    return moves


def actor_moves(learner, actor, arena, ids, *, greedy):
    moves = actor_choices(learner, actor, arena, ids, greedy=greedy)
    return torch.cat(moves).cpu().tolist() if moves else []


def paired_deals(cfg, hp):
    """Use Battle's deal order. A pair holds seed, matchup and learner role fixed."""
    pool = cfg.hero_pool
    for pair in range(cfg.eval_pairs):
        role = pair % 2
        if pool:
            match = pair // 2
            hero = pool[match % len(pool)]
            rival = pool[((match // len(pool)) + match) % len(pool)]
        else:
            hero, rival = cfg.hero, cfg.rival
        battle = Battle(
            seed=cfg.seed + 2**32, hp=hp, hero=hero, rival=rival, games=cfg.eval_pairs * 2, seat="paired"
        )
        for j in (2 * pair, 2 * pair + 1):
            spec = battle.deal(j)
            yield spec, spec[1] ^ role


@torch.inference_mode()
def paired_score(learner, opponent, hp, report=None):
    cfg = learner.cfg
    actor = learner.actor.eval()
    pairs = list(paired_deals(cfg, hp))
    total, sides = Results(), [Results(), Results()]
    matchups = defaultdict(Results)
    for chunk in chunks(pairs, min(256, max(32, cfg.tables))):
        specs, seats = zip(*chunk, strict=True)
        boards = Boards(specs, deck=cfg.deck)
        ids = list(range(len(specs)))
        step = 0
        while ids:
            step += 1
            active = []
            by_actor = defaultdict(list)
            for i in ids:
                seat, end, _ = boards.state[i]
                if end < 0:
                    by_actor[seat == seats[i]].append(i)
                    active.append(i)
                else:
                    total.add(seats[i], end, boards.turns[i])
                    role = seats[i] ^ specs[i][1]
                    sides[role].add(seats[i], end, boards.turns[i])
                    if cfg.hero_pool:
                        hero, rival = specs[i][3 + role], specs[i][4 - role]
                        matchups[hero, rival].add(seats[i], end, boards.turns[i])
            if report and (len(active) < len(ids) or step % 32 == 0):
                # Keep the monitor live even if the last few duels are long.
                report(total.summary()["finished"])
            if not active:
                break
            for learner_turn, slots in by_actor.items():
                policy = actor if learner_turn else opponent
                moves = actor_moves(learner, policy, boards.env, slots, greedy=True)
                boards.advance(slots, moves)
            ids = active
    return dict(
        **summary(total),
        hp=hp,
        pairs=cfg.eval_pairs,
        first_seed=cfg.seed + 2**32,
        forward=summary(sides[0]),
        reverse=summary(sides[1]),
        by_matchup=[
            dict(hero=hero, rival=rival, **summary(results))
            for (hero, rival), results in sorted(matchups.items())
        ],
    )


def evaluate(learner, league, hp, version, report=None):
    scores = paired_score(learner, league.opponent(league.anchor), hp, report)
    # Against a fixed baseline, each paired batch is one Elo observation.
    ref = league.records[league.anchor]
    league.elo = elo_update(league.elo, ref.elo, scores["score"])
    return dict(
        **scores,
        candidate=version,
        completed_at=version,
        anchor=league.anchor,
        elo=league.elo,
        anchor_elo=ref.elo,
        promoted=False,
        demoted=False,
    )
