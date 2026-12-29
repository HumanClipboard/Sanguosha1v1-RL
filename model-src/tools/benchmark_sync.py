"""Isolated synchronous PPO comparisons. Use a stopped copy of a CUDA checkpoint."""

import argparse
import gc
import json
import random
import time
from pathlib import Path

import torch
from benchmark_pipeline import fingerprint
from sgs.config import Settings
from sgs.records import read

from sgs_rl.checkpoint import restore
from sgs_rl.league import League
from sgs_rl.ppo import Learner
from sgs_rl.rollout import opponent_pool


def emit(test, **values):
    print(json.dumps(dict(test=test, **values), allow_nan=False), flush=True)


def start_timer():
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    return time.perf_counter()


def synchronize(start):
    torch.cuda.synchronize()
    return time.perf_counter() - start


def ppo_trials(model, samples, reset, rng_state, compile_train, compile_only):
    cfg = model.cfg
    params = model.public_params + model.critic_params
    reference = {}
    initial = torch.cat([p.detach().flatten() for p in params])
    base_cap = model.micro_batch

    def run(sort, cap, trial):
        _, progress = reset()
        rng = random.Random()
        rng.setstate(rng_state)
        model.sort_micro_batches = sort
        model.micro_batch = cap
        gradients = []

        def first_step(*_):
            if not gradients:
                gradients.append(torch.cat([p.grad.flatten() for p in params if p.grad is not None]))

        hook = model.actor_opt.register_step_pre_hook(first_step)
        try:
            start = start_timer()
            roles = model.update(samples, progress["elapsed"] / (cfg.hours * 3600), rng)
            seconds = synchronize(start)
        finally:
            hook.remove()
        peak = torch.cuda.max_memory_allocated() / 2**20
        weight = torch.cat([p.detach().flatten() for p in params])
        grad = gradients[0]
        if not reference:
            reference.update(grad=grad, weight=weight, rng=rng.getstate())
        if rng.getstate() != reference["rng"]:
            raise ValueError("PPO shuffle changed")
        delta = weight - reference["weight"]
        metrics = {
            key: sum(r[key] * r["samples"] for r in roles if r["samples"]) / len(samples)
            for key in ("kl", "policy_clip_fraction", "value_loss", "entropy", "grad_norm")
        }
        if trial.startswith("compile"):
            from torch._dynamo.utils import counters

            metrics["graphs"] = counters["stats"]["unique_graphs"]
        emit(
            "update",
            trial=trial,
            seconds=seconds,
            samples=len(samples),
            peak_mib=peak,
            first_grad_relative=((grad - reference["grad"]).norm() / reference["grad"].norm()).item(),
            final_max_diff=delta.abs().max().item(),
            relative_update_diff=(delta.norm() / (reference["weight"] - initial).norm()).item(),
            **model.encoding,
            **metrics,
        )

    for sort in (False,) if compile_only else (False, True, True, False):
        run(sort, base_cap, "sorted" if sort else "baseline")
    if not compile_only and base_cap >= 1024:
        run(True, base_cap // 2, "sorted_half")
    if compile_train:
        # Exclude the data-dependent EmbeddingBag splits. Both networks' attention,
        # relation biases and feed-forward layers are compiled only for these updates.
        emit("compile_start")
        try:
            model.compile_ppo()
            run(False, base_cap, "compile_cold")
            run(False, base_cap, "compile_warm")
            run(False, base_cap, "compile_warm")
        except Exception as exc:
            emit("compile_error", kind=type(exc).__name__, message=str(exc)[:600])


def replay(folder, rounds, cohort, compile_train, compile_only):
    cfg = Settings.model_validate(read(folder / "settings.json"))
    model = Learner(cfg, "cuda")
    league = League(model, folder / "storage" if (folder / "storage").is_dir() else folder)

    def reset():
        return restore(folder / "state.pt", model, league, random.Random())

    warm, progress = reset()
    emit(
        "setup",
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        version=progress["version"],
        tables=cfg.tables,
        budget=cfg.budget,
        epochs=cfg.epochs,
        batch=cfg.batch,
        workers=model.rollout_workers,
        pool_size=len(league.records),
        pinned=len(warm.pinned),
        history=cfg.history,
    )
    if not model.rollout_workers:
        raise ValueError("need the large GPU rollout pipeline for IPC comparison")
    for version in league.records:
        league.opponent(version)
    with opponent_pool(model) as pool:
        warm.cfg = cfg.model_copy(update={"budget": min(4096, cfg.budget)})
        data, _ = warm.collect(warm.hp, executor=pool)
        model.update(data, 0.0, warm.rng)
        del warm, data

        def collect(c, test, **tags):
            start = start_timer()
            samples, info = c.collect(c.hp, executor=pool)
            elapsed = synchronize(start)
            emit(
                test,
                **tags,
                seconds=elapsed,
                samples=len(samples),
                games=info["games"],
                calls=info["inference_calls"],
                batch=info["inference_batch"],
                versions=len(info["opponents"]),
                drawn=info["cohort_version"],
                engine_s=info["engine_s"],
            )
            return samples

        digest = None
        for threshold in (1,) if compile_only else (1, 32, 32, 1):
            c, _ = reset()
            c.set_cohort_rounds(1)
            model.opponent_ipc_min = threshold
            samples = collect(c, "ipc", minimum=threshold)
            checksum = fingerprint(c, samples)
            emit("check", minimum=threshold, sha256=checksum)
            if digest is not None and checksum != digest:
                raise ValueError("IPC changed samples, RNG or games")
            digest = checksum
        rng_state = c.rng.getstate()
        del c
        for window in () if compile_only else (1, cohort):
            c, _ = reset()
            c.set_cohort_rounds(window)
            for step in range(rounds):
                # Fixed weights and pool. Preserve the normal inter-round Python RNG draws.
                batch = collect(c, "cohort", window=window, step=step + 1)
                order = list(range(len(batch)))
                for _ in range(cfg.epochs):
                    c.rng.shuffle(order)
                del batch
            del c
    ppo_trials(model, samples, reset, rng_state, compile_train or compile_only, compile_only)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--cohort", type=int, default=4, choices=range(2, 9))
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--compile-only", action="store_true", help="only compare eager and compiled PPO")
    args = parser.parse_args()
    if args.rounds < 0:
        parser.error("rounds cannot be negative")
    torch.set_num_threads(2)
    replay(args.folder, args.rounds, args.cohort, args.compile, args.compile_only)
