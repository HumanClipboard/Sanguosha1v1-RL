"""Loopback-only game table and authenticated training gateway."""
import json
import os
import random
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from pydantic import Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import _native
from .battle import Battle, BattleJob, MatchOptions
from .config import TRAIN_SCHEMA, VIEW_VERSION
from .data import observations
from .heroes import DUEL_ROSTER, LEGACY_HERO, scenario
from .jobs import router as jobs_router
from .published import MODEL_ID
from .replay import digest, make_arena
from .studio_version import STUDIO_REVISION
from .table_policy import normalize, probabilities, select_models, table_deck, table_greedy

root = Path(__file__).resolve().parents[2]
app = FastAPI()
app.include_router(jobs_router)
app.add_middleware(
    TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"]
)
lock = Lock()
battle = BattleJob()
table = None
ModelKey = Annotated[str, Field(pattern=rf"^(?:{MODEL_ID})?$")]


@app.get("/api/studio", include_in_schema=False)
def studio():
    """Local readiness probe. Never open an SSH connection to identify a page."""
    return {"app": "AISanguosha2", "revision": STUDIO_REVISION,
            "remote4090": os.environ.get("SGS_RL_4090") == "1"
            and os.environ.get("SGS_LOCAL_MODELS") != "1"}


class Match(MatchOptions):
    watch: bool = False
    seat: Literal[0, 1] = 0
    run: ModelKey = ""
    opponent: ModelKey | None = None


class Table:
    def __init__(self, spec, watch, record=None, policy="argmax", models=(None, None)):
        self.policy = policy
        self.models = models
        self.probs = None
        self.estimate = None
        self.preferred = None
        self.hero = spec[3] if len(spec) >= 4 else LEGACY_HERO
        self.rival = spec[4] if len(spec) == 5 else None
        self.spec = spec
        self.watch = watch
        self.deck = record.get("deck", "standard") if record else table_deck(models)
        self.env = make_arena([spec], self.deck)
        self.record = record
        self.actions = []
        self.index = 0
        self.arranged = None
        self.rng = random.Random(spec[0])

    def distribution(self, actor, obs=None):
        model = self.models[actor ^ self.spec[1]]
        if model is not None and self.probs is None:
            obs = obs if obs is not None else next(observations(self.env))
            if getattr(model, "needs_events", False):
                raw, self.estimate = model.evaluate(
                    *obs, self.env.recent_public_events([0]), estimate=self.watch)
                self.probs = normalize(raw, obs)
            elif getattr(model, "view_version", VIEW_VERSION) < VIEW_VERSION:
                self.probs = probabilities(model, obs, self.env)
            else:
                self.probs = probabilities(model, obs)
            if self.policy == "argmax":
                self.preferred = table_greedy(model, obs, self.probs)
        return self.probs

    def state(self):
        actor, _, turn, _, _, result = self.env.status()[0]
        snapshot = json.loads(self.env.snapshot(0))
        obs = next(observations(self.env))
        request = obs[0][0]
        detail = request[5] or request[8]
        ai = self.watch or actor != self.spec[1]
        visible = actor if self.watch else self.spec[1]
        choice = _native.SKILL_CHOICES.get(int(request[2])) if actor == visible else None
        skill = next((_native.SKILL_NAMES[int(e[2])] for e in obs[0]
                      if e[0] == 3 and e[1] == 1 and e[3]), None) if choice else None
        cards = (
            [] if actor != visible else [e.tolist() for e in obs[0] if e[0] in (4, 7)]
        )
        choices = []
        if actor == visible and result < 0:
            probs = self.distribution(actor, obs) if ai else None
            for i, (move, ref) in enumerate(zip(snapshot["legal"], obs[1], strict=True)):
                source = obs[0][ref[3]]
                invoke = source[0] == 3
                choices.append(
                    dict(
                        ref=0 if invoke else int(ref[3]),
                        verb="Invoke" if invoke else move["verb"],
                        skill=_native.SKILL_NAMES[int(source[2])] if invoke else None,
                        target=move["target"],
                        mode=move["mode"],
                        card=source.tolist() if ref[3] and not invoke else None,
                        probability=probs[i] if probs is not None else None,
                        preferred=probs is not None and self.preferred == i,
                    )
                )
        limits = self.env.hand_limits()
        players = [
            dict(
                hp=p["hp"],
                max=p["max"],
                hand=len(p["hand"]),
                chain=p["chained"],
                equip=len(p["equip"]),
                judge=len(p["judge"]),
                camp=snapshot.get("camp") == seat,
                limit=limits[seat],
                skills={p["skills"][j]: row[8:11].tolist() for j, row in enumerate(
                    e for e in obs[0] if e[0] == 3 and e[1] == 1 + (actor != seat)
                )},
            )
            for seat, p in enumerate(snapshot["p"])
        ]
        return dict(
            players=players,
            sj=self.spec[1],
            hero=self.hero,
            rival=self.rival,
            viewed=[dict(ref=i, card=e.tolist()) for i, e in enumerate(obs[0])
                    if e[0] == 11] if actor == visible else [],
            policy=self.policy,
            inspected=[dict(ref=i, card=e.tolist()) for i, e in enumerate(obs[0])
                       if e[0] in (4, 13)] if skill == "Poxi" else [],
            actor=actor,
            turn=turn,
            result=result,
            cards=cards,
            home=cards if actor == self.spec[1] else self.env.home_hand(self.spec[1]),
            away=(
                cards
                if actor != self.spec[1]
                else self.env.home_hand(1 - self.spec[1])
            )
            if self.watch
            else [],
            arranged=self.arranged,
            watch=self.watch,
            versions=[m.version if m is not None else None for m in self.models],
            refs=[idx for idx, e in enumerate(obs[0]) if e[0] in (4, 7)]
            if actor == visible
            else [],
            deck_count=len(snapshot["deck"]),
            trash=len(snapshot["trash"]),
            active=snapshot["turn"],
            estimate=self.estimate if self.watch else None,
            events=[],
            public=[e.tolist() for e in obs[0] if e[0] in (5, 6, 8, 9)],
            context=[e.tolist() for e in obs[0] if e[0] == 10 and visible == actor],
            remaining=int(detail) if visible == actor else 0,
            choices=choices,
            ai=ai,
            decision=int(request[2]) if actor == visible else 0,
            skill=skill,
            choice=choice,
            index=self.index,
            total=len(self.record["actions"]) if self.record else None,
        )

    def play_action(self, index, capture=True):
        self.arranged = None
        actor, n, *_, result = self.env.status()[0]
        if result >= 0:
            raise HTTPException(409, "对局已结束")
        if self.record:
            index = self.record["actions"][self.index]
        elif self.watch or actor != self.spec[1]:
            if n == 1:
                index = 0
            elif (probs := self.distribution(actor)) is None:
                index = self.rng.randrange(n)
            elif self.policy == "sample":
                index = self.rng.choices(range(n), weights=probs)[0]
            else:
                index = self.preferred
        if not 0 <= index < n:
            raise HTTPException(400, "非法动作")
        visible = actor if self.watch else self.spec[1]
        if capture and actor == visible:
            obs = next(observations(self.env))
            if _native.SKILL_CHOICES.get(int(obs[0][0, 2])) == "Arrange":
                snapshot = json.loads(self.env.snapshot(0))
                move = snapshot["legal"][index]
                if move["verb"] in ("Top", "Bottom"):
                    ref = int(obs[1][index][3])
                    self.arranged = dict(
                        seat=actor,
                        verb=move["verb"],
                        card=obs[0][ref].tolist() if ref else None,
                    )
        events = self.env.render_step(index)
        self.probs = None
        self.estimate = None
        self.preferred = None
        if not self.record:
            self.actions.append(index)
        self.index += 1
        self.check_replay()
        return events

    def advance(self, index, count=1):
        # Batch only automatic decisions. Bound time under the table lock so
        # pause and speed changes stay responsive even with a slow CPU policy.
        deadline = monotonic() + 0.1
        events = self.play_action(index, capture=(count == 1))
        for _ in range(count - 1):
            actor, *_, result = self.env.status()[0]
            if result >= 0 or (not self.watch and actor == self.spec[1]):
                break
            if monotonic() >= deadline:
                break
            events.extend(self.play_action(-1, capture=False))
        return self.state() | dict(events=events)

    def check_replay(self):
        if self.record and self.index == len(self.record["actions"]):
            if digest(self.env, version=self.record.get("version", 3)) != self.record["digest"]:
                raise HTTPException(409, "终局回放校验失败")


@app.get("/api/health")
def health():
    return {"mode": "engine", "train_schema": TRAIN_SCHEMA, "view": VIEW_VERSION,
            "native_view": getattr(_native, "VIEW_VERSION", 1)}


@app.get("/api/roster")
def roster():
    # Static files can change while this process still holds an older DLL.
    return DUEL_ROSTER


@app.get("/api/battle")
def battle_status():
    return battle.status()


@app.post("/api/battle/start")
def start_battle(req: Battle):
    try:
        return battle.start(req)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.post("/api/battle/stop")
def stop_battle():
    return battle.stop()


@app.post("/api/new")
def new(match: Match):
    global table
    with lock:
        spec = scenario(match.seed, match.seat, match.hp, match.hero, match.rival)
        candidate = Table(spec, match.watch, policy=match.policy, models=select_models(match))
        state = candidate.state()
        table = candidate
        return state


@app.post("/api/step")
def step(index: int, revision: int, count: Annotated[int, Query(ge=1, le=512)] = 1):
    with lock:
        if not table or revision != table.index:
            raise HTTPException(409, "对局已变化")
        return table.advance(index, count)


@app.post("/api/replay")
def review():
    """Replay one completed table in memory. Never reveal an unfinished game."""
    global table
    with lock:
        if table is None or table.env.status()[0][-1] < 0:
            raise HTTPException(409, "请先完成本局")
        record = table.record or dict(actions=tuple(table.actions), deck=table.deck, version=4,
                                      digest=digest(table.env, version=4))
        table = Table(table.spec, True, record=record)
        return table.state()


@app.post("/api/seek")
def seek(position: int):
    with lock:
        if (
            not table
            or not table.record
            or not 0 <= position <= len(table.record["actions"])
        ):
            raise HTTPException(400, "回放位置无效")
        if position < table.index:
            table.env = make_arena([table.spec], table.deck)
            table.index = 0
        for action in table.record["actions"][table.index : position]:
            table.env.step([action])
        table.index = position
        table.arranged = None
        table.check_replay()
        return table.state()


# The local gateway can stage a complete newer frontend alongside a
# running v3 table. A standalone Vite build still uses the default root.
dist = root / "frontend/dist"
if (dist / "v4/index.html").is_file():
    dist = dist / "v4"
for name in ("art", "table"):
    app.mount("/"+name, StaticFiles(directory=root/"frontend/public"/name, check_dir=False))
app.mount("/", StaticFiles(directory=dist, html=True, check_dir=False))
