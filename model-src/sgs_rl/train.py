"""Single-device training worker. No network access or remote dispatch."""

import argparse
import json
import os
import random
import re
import time
from dataclasses import asdict
from importlib.util import find_spec
from pathlib import Path

import torch
from sgs.config import COMPACT_TRAINING, SCHEMA, TRAIN_SCHEMA, VIEW_VERSION, Settings
from sgs.heroes import DUEL_ROSTER, ROSTER
from sgs.records import RUNS, append, dump, init_history, read, rows, run_lock, stamp

from .checkpoint import commit, load_initial, restore
from .league import League, evaluate, save
from .network import Architecture
from .policy import use_bf16
from .ppo import Learner, architecture
from .rollout import Collector, opponent_pool


def use_compile_ppo(device, override=None):
    """Managed CUDA jobs and CLI resumes share the same device-dependent default."""
    if override is not None:
        return override
    return torch.device(device).type == "cuda" and find_spec("triton") is not None


def next_level(course, evaluation, cfg):
    """For the optional blank-HP curriculum use only candidate-as-hero games."""
    course["last"] = evaluation
    course["due"] = evaluation["candidate"] + cfg.eval_every
    if cfg.rival or len(cfg.levels) == 1:
        return
    score = evaluation["forward"]
    rate = score["win_rate"]
    if rate is None or score["cutoffs"] > 0.05 * (score["games"] + score["cutoffs"]):
        return
    i = course["stage"]
    course["low"] = course["low"] + 1 if rate < cfg.demote else 0
    if rate >= cfg.promote and i < len(cfg.levels) - 1:
        i += 1
        evaluation["promoted"] = True
    elif i > 0 and course["low"] >= cfg.demote_after:
        i -= 1
        course["low"] = 0
        evaluation["demoted"] = True
    course.update(stage=i, hp=cfg.levels[i])


def fresh_progress(cfg):
    return dict(
        version=0,
        elapsed=0.0,
        total_samples=0,
        row=None,
        course=dict(
            mode="ppo",
            stage=0,
            hp=cfg.levels[0],
            low=0,
            anchor=0,
            anchor_streak=0,
            due=cfg.eval_every,
            evaluating=False,
            done=0,
            last=None,
        ),
    )


class Worker:
    def __init__(
        self,
        cfg,
        folder,
        device,
        *,
        resume=False,
        refresh_anchor=False,
        warm_start=None,
        micro_batch=None,
        prefetch=None,
        compile_ppo=None,
        sort_micro_batches=None,
        cohort_rounds=None,
    ):
        self.cfg, self.folder = cfg, Path(folder)
        self.device = torch.device(device)
        self.rng = random.Random(cfg.seed)
        torch.manual_seed(cfg.seed)
        self.compile_ppo = use_compile_ppo(self.device, compile_ppo)
        if self.compile_ppo:
            # Match the tested 4090 compiler pool while respecting host overrides.
            os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "4")
        self.learner = Learner(cfg, device, micro_batch=micro_batch, prefetch=prefetch)
        if self.compile_ppo:
            self.learner.compile_ppo()
        storage = self.folder / "storage"
        self.league = League(self.learner, storage if storage.is_dir() else self.folder)
        self.last_live = 0.0
        if resume:
            self.collector, self.progress = restore(
                self.folder / "state.pt", self.learner, self.league, self.rng
            )
            if refresh_anchor:
                if not self.league.freeze(self.progress["version"], self.collector.pinned, refresh=True):
                    raise ValueError("所有历史对手均有在途牌局，无法更新评估锚点")
                self.progress["course"].update(anchor=self.league.anchor, anchor_streak=0)
        else:
            if warm_start:
                load_initial(self.learner, warm_start)
            self.progress = fresh_progress(cfg)
            self.league.freeze(0, set())
            self.collector = Collector(self.learner, self.league, self.rng, cfg.levels[0])
        if cohort_rounds is not None:
            self.collector.set_cohort_rounds(cohort_rounds)
        if sort_micro_batches is None:
            sort_micro_batches = self.progress.get("sort_micro_batches", False)
        self.learner.sort_micro_batches = sort_micro_batches
        self.progress["sort_micro_batches"] = sort_micro_batches
        self.checkpoint = self.progress["version"]
        init_history(self.folder, self.checkpoint)
        last = rows(self.folder)
        if self.progress["row"] and (not last or last[-1]["version"] < self.checkpoint):
            append(self.folder, self.progress["row"])
        self.start = time.monotonic()
        self.previous = self.progress["elapsed"]
        if resume:
            save(self.folder / "policy.pt", self.league.package(self.checkpoint))

    def elapsed(self):
        return self.previous + time.monotonic() - self.start

    def live(self, phase, status="running", *, samples=0, force=True, updates=None):
        now = stamp()
        if not force and now - self.last_live < 2:
            return
        self.last_live = now
        p = self.progress
        dump(
            self.folder / "live.json",
            dict(
                schema=SCHEMA,
                train_schema=TRAIN_SCHEMA,
                view=VIEW_VERSION,
                deck=self.cfg.deck,
                pid=os.getpid(),
                version=p["version"],
                checkpoint=self.checkpoint,
                status=status,
                updates=updates,
                phase=phase,
                time=now,
                device=str(self.device),
                bf16=use_bf16(self.device),
                compile_ppo=self.compile_ppo,
                elapsed=self.elapsed(),
                samples=samples,
                total_samples=p["total_samples"],
                course=p["course"],
                elo=self.league.elo,
                games=p["row"],
            ),
        )

    def run_round(self, executor=None):
        cfg, p, league = self.cfg, self.progress, self.league
        course = p["course"]
        hp, version = course["hp"], p["version"] + 1
        start = time.monotonic()
        progress = self.elapsed() / (cfg.hours * 3600)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        self.live("collect")
        samples, report = self.collector.collect(
            hp, lambda n: self.live("collect", samples=n, force=False), executor=executor
        )
        collected = time.monotonic()
        self.live("optimize", samples=len(samples))

        def update_progress(step, total):
            self.live("optimize", samples=len(samples), force=False, updates=(step, total))

        metrics = self.learner.update(samples, progress, self.rng, update_progress)
        updated = time.monotonic()
        evaluation = None
        if version >= course["due"]:
            course.update(evaluating=True, done=0)
            self.live("evaluate", samples=len(samples))

            def report_progress(done):
                course["done"] = done
                self.live("evaluate", samples=len(samples), force=False)

            evaluation = evaluate(self.learner, league, hp, version, report_progress)
            course["evaluating"] = False
            next_level(course, evaluation, cfg)
            league.advance_anchor(course, evaluation, self.collector.pinned)
        evaluated = time.monotonic()
        if version % cfg.freeze_every == 0 and cfg.history:
            league.freeze(version, self.collector.pinned)
        seconds = time.monotonic() - start
        cuda = self.device.type == "cuda"
        row = dict(
            **report,
            **self.learner.encoding,
            version=version,
            time=stamp(),
            mode="ppo",
            hp=hp,
            next_hp=course["hp"],
            episodes=report["games"] + report["cutoffs"],
            lam=cfg.lam,
            seconds=seconds,
            sample_rate=len(samples) / max(seconds, 1e-6),
            rollout_s=collected - start,
            optimize_s=updated - collected,
            eval_s=evaluated - updated,
            peak_mib=torch.cuda.max_memory_allocated(self.device) / 2**20 if cuda else 0.0,
            reserved_mib=torch.cuda.max_memory_reserved(self.device) / 2**20 if cuda else 0.0,
            roles=metrics,
            evaluation=evaluation,
            elo=league.elo,
            history_versions=list(league.records),
            pool_size=len(league.records),
            pfsp=league.sampling_report(),
        )
        # Ensure the report is JSON-safe before replacing either checkpoint.
        json.dumps(row, allow_nan=False)
        p.update(
            version=version, total_samples=p["total_samples"] + len(samples), elapsed=self.elapsed(), row=row
        )
        self.live("saving", samples=len(samples))
        commit(self.folder / "state.pt", self.learner, league, self.collector, p)
        self.checkpoint = version
        save(self.folder / "policy.pt", league.package(version))
        append(self.folder, row)
        self.live("ready", samples=len(samples))
        print(
            json.dumps(
                {
                    k: row[k]
                    for k in (
                        "version",
                        "samples",
                        "games",
                        "cutoffs",
                        "sample_rate",
                        "peak_mib",
                        "elo",
                        "evaluation",
                    )
                },
                allow_nan=False,
            ),
            flush=True,
        )
        return row

    def run(self, limit=0):
        self.live("setup")
        count = 0
        with opponent_pool(self.learner) as executor:
            while self.elapsed() < self.cfg.hours * 3600:
                if (limit and count >= limit) or (self.folder / "pause").exists():
                    break
                self.run_round(executor)
                count += 1
        if not (self.folder / "state.pt").is_file():
            commit(self.folder / "state.pt", self.learner, self.league, self.collector, self.progress)
            save(self.folder / "policy.pt", self.league.package(self.checkpoint))
        done = self.elapsed() >= self.cfg.hours * 3600
        self.live("idle", "completed" if done else "paused")


def options(argv=None):
    parser = argparse.ArgumentParser(description="AISanguosha 1v1 PPO / PFSP")
    parser.add_argument("name", help="experiment name under engine/runs")
    parser.add_argument("--preset", choices=["typed", "compact", "v1-base", "v1-fast", "smoke"])
    parser.add_argument("--config", type=Path, help="JSON settings overrides")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--refresh-anchor", action="store_true")
    parser.add_argument("--warm-start", type=Path, help="initialize a new run from policy.pt or state.pt")
    parser.add_argument("--lease", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--limit", type=int, help="additional rounds, 0 runs until the time budget")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    parser.add_argument("--micro-batch", type=int, help="max samples per backward pass")
    parser.add_argument(
        "--compile-ppo",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="compile actor and critic attention during PPO only (default: CUDA with Triton)",
    )
    parser.add_argument(
        "--sort-micro-batches",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="sort by observation length within each PPO optimizer step",
    )
    parser.add_argument(
        "--cohort-rounds",
        type=int,
        choices=range(1, 9),
        help="rounds sharing one PFSP draw for new games (default 1, inherited on resume)",
    )
    parser.add_argument(
        "--prefetch",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="prepare the next PPO micro-batch in a background thread",
    )
    parser.add_argument("--threads", type=int, default=2)
    overrides = parser.add_argument_group("new experiment")
    overrides.add_argument("--hero", choices=DUEL_ROSTER)
    overrides.add_argument("--rival", choices=(*DUEL_ROSTER, "blank"))
    overrides.add_argument("--heroes", help="all or comma-separated general keys for joint training")
    overrides.add_argument("--hp", type=int, help="fixed blank HP")
    overrides.add_argument("--deck", choices=["standard", "no-muniu"])
    overrides.add_argument(
        "--anchor-streak", type=int, help="successive reliable evaluations to rotate the anchor, 0 to disable"
    )
    overrides.add_argument("--anchor-threshold", type=float, help="anchor promotion win rate, default 0.65")
    for key in ("tables", "batch", "budget", "seed", "epochs", "eval-every", "eval-pairs", "freeze-every"):
        overrides.add_argument("--" + key, type=int)
    for key in ("hours", "lr", "critic-lr", "history"):
        overrides.add_argument("--" + key, type=float)
    args = parser.parse_args(argv)
    if not re.fullmatch("[A-Za-z0-9_-]{1,56}", args.name):
        parser.error("invalid experiment name")
    if (
        (args.limit is not None and args.limit < 0)
        or args.threads < 1
        or (args.micro_batch is not None and args.micro_batch < 1)
    ):
        parser.error("invalid execution limits")
    if args.refresh_anchor and not args.resume:
        parser.error("--refresh-anchor requires --resume")
    if args.hp is not None and (args.heroes or args.rival not in (None, "blank")):
        parser.error("--hp is only valid for blank opponents")
    if args.heroes is not None and args.rival == "blank":
        parser.error("--heroes requires named opponents")
    fields = {
        x.dest: getattr(args, x.dest) for x in overrides._group_actions if getattr(args, x.dest) is not None
    }
    if args.resume or args.lease is not None:
        if fields or args.config or args.preset or args.warm_start:
            parser.error("resume and managed runs use the saved settings")
        return args, None
    # A historical config without a compact flag describes the original layout.
    preset = args.preset or ("v1-base" if args.config else "typed")
    config = asdict(Architecture.preset(preset))
    if preset in ("typed", "compact"):
        config.update(COMPACT_TRAINING)
    if args.preset == "smoke":
        config.update(
            tables=8,
            budget=128,
            batch=32,
            epochs=1,
            eval_every=2,
            eval_pairs=2,
            freeze_every=1,
            rival="shenganning",
        )
    if args.config:
        overrides_json = read(args.config)
        if not isinstance(overrides_json, dict):
            parser.error("--config must contain a JSON object")
        if overrides_json.get("hero_pool"):
            config.pop("rival", None)
        config.update(overrides_json)
    config.update(fields)
    if config.get("rival") == "blank":
        config["rival"] = None
    if args.hp is not None:
        config["levels"] = [config.pop("hp")]
        if not args.rival:
            config["rival"] = None
    if args.heroes is not None:
        keys = list(ROSTER) if args.heroes == "all" else [x.strip() for x in args.heroes.split(",")]
        if not all(keys):
            parser.error("--heroes requires all or a nonempty list of general keys")
        config.pop("heroes")
        config["hero_pool"] = keys
        config.update(hero=args.hero or keys[0], rival=args.rival or keys[-1])
    return args, Settings.model_validate(config)


def initial_checkpoint(args, cfg, runs):
    if args.resume or args.warm_start:
        return args.warm_start
    base = runs / "base"
    if (
        cfg.rival
        and not cfg.hero_pool
        and architecture(cfg) == Architecture.preset("typed")
        and base.is_dir()
    ):
        path = base / "state.pt"
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    return None


def main(argv=None):
    args, cfg = options(argv)
    torch.set_num_threads(args.threads)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    folder = RUNS / args.name
    if folder.is_symlink():
        raise ValueError("invalid experiment directory")
    if cfg is None:
        if args.lease is not None:
            os.fstat(args.lease)
        cfg = Settings.model_validate(read(folder / "settings.json"))
    cfg.validate_training()
    if args.resume and args.name == "base":
        raise ValueError("基模仅用于初始化，请使用新实验名")
    warm_start = initial_checkpoint(args, cfg, RUNS)
    if args.resume and not (folder / "state.pt").is_file():
        raise ValueError("没有可恢复的检查点")
    if args.resume and (folder / "live.json").is_file():
        protocol = read(folder / "live.json").get("train_schema")
        if protocol != TRAIN_SCHEMA:
            raise ValueError("训练协议不一致，请保留原实验并通过 --warm-start 新建实验")
    if not args.resume and args.lease is None:
        folder.mkdir(parents=True, exist_ok=False)
        dump(folder / "settings.json", cfg.model_dump(mode="json"))
    with run_lock(folder):
        if args.resume and args.lease is None:
            (folder / "pause").unlink(missing_ok=True)
        try:
            worker = Worker(
                cfg,
                folder,
                device,
                resume=args.resume,
                refresh_anchor=args.refresh_anchor,
                warm_start=warm_start,
                micro_batch=args.micro_batch,
                prefetch=args.prefetch,
                compile_ppo=args.compile_ppo,
                sort_micro_batches=args.sort_micro_batches,
                cohort_rounds=args.cohort_rounds,
            )
            if warm_start and not (folder / "warm_start.json").exists():
                dump(folder / "warm_start.json", dict(source=warm_start.parent.name, file=warm_start.name))
            limit = args.limit if args.limit is not None else (1 if args.preset == "smoke" else 0)
            worker.run(limit)
        except (Exception, KeyboardInterrupt) as exc:
            path = folder / "live.json"
            live = (
                read(path)
                if path.exists()
                else dict(
                    schema=SCHEMA,
                    train_schema=TRAIN_SCHEMA,
                    view=VIEW_VERSION,
                    version=0,
                    elapsed=0,
                    checkpoint=0,
                    deck=cfg.deck,
                )
            )
            live.update(status="failed", phase="idle", time=stamp(), error=str(exc)[:500])
            dump(path, live)
            raise


if __name__ == "__main__":
    main()
