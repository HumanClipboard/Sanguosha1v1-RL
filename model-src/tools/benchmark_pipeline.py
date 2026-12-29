"""Replay a fixed checkpoint in alternating order. Never write to the source run."""

import argparse
import gc
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from benchmark import measured
from sgs.config import Settings

from sgs_rl.checkpoint import restore
from sgs_rl.league import League
from sgs_rl.ppo import Learner
from sgs_rl.rollout import opponent_pool


def fingerprint(collector, samples):
    digest = hashlib.sha256()
    digest.update(collector.boards.digest().encode())
    digest.update(repr(collector.rng.getstate()).encode())
    digest.update(repr(collector.opponents).encode())
    digest.update(repr(collector.league.state_dict()).encode())
    digest.update(torch.get_rng_state().numpy().tobytes())
    digest.update(torch.cuda.get_rng_state().numpy().tobytes())
    for key in (
        "action",
        "old_logp",
        "value",
        "advantage",
        "target",
        "dynamics",
        "seat",
        "role",
        "hp",
        "responses",
        "turn",
        "belief",
        "prior",
    ):
        digest.update(np.asarray([getattr(d, key) for d in samples]).tobytes())
    digest.update(bytes(255 if d.outcome is None else d.outcome + 1 for d in samples))
    for d in samples:
        for a in (d.view.entities, d.view.actions, d.view.events, d.hidden):
            digest.update(str(a.shape).encode())
            digest.update(a.tobytes())
    return digest.hexdigest()


def replay(folder, repeat, update):
    cfg = Settings(**json.loads((folder / "settings.json").read_text(encoding="utf-8")))
    model = Learner(cfg, "cuda")
    league = League(model, folder / "storage" if (folder / "storage").is_dir() else folder)

    def reset():
        return restore(folder / "state.pt", model, league, random.Random())

    baseline = weights = None
    with opponent_pool(model) as pool:
        warmup, _ = reset()
        for version in league.records:
            league.opponent(version)
        warmup.cfg = cfg.model_copy(update={"budget": min(4096, cfg.budget)})
        batch, _ = warmup.collect(warmup.hp, executor=pool)
        if update:
            model.update(batch, 0.0, warmup.rng)
        del warmup, batch
        for pair in range(repeat):
            for enabled in (False, True) if pair % 2 == 0 else (True, False):
                collector, state = reset()
                model.rollout_pipeline = enabled
                gc.collect()
                with measured(checkpoint=state["version"], pipeline=enabled, update=update) as row:
                    start = time.perf_counter()
                    samples, stats = collector.collect(collector.hp, executor=pool)
                    torch.cuda.synchronize()
                    row["collect_s"] = time.perf_counter() - start
                    for key in (
                        "samples",
                        "opponents",
                        "inference_calls",
                        "overlapped_steps",
                        "weight_loads",
                    ):
                        row[key] = stats[key]
                    if update:
                        start = time.perf_counter()
                        model.update(samples, state["elapsed"] / (3600 * cfg.hours), collector.rng)
                        torch.cuda.synchronize()
                        row["update_s"] = time.perf_counter() - start
                # Verification is deliberately outside both timers.
                checksum = fingerprint(collector, samples)
                if baseline is None:
                    baseline = checksum
                if checksum != baseline:
                    raise RuntimeError(f"rollout mismatch {baseline} != {checksum}")
                verify = dict(checkpoint=state["version"], pipeline=enabled, sha256=checksum)
                if update:
                    flat = torch.cat(
                        [p.detach().flatten() for p in model.public_params + model.critic_params]
                    )
                    if weights is None:
                        weights = flat.cpu()
                    verify["max_param_diff"] = (flat.cpu() - weights).abs().max().item()
                print(json.dumps(verify, allow_nan=False), flush=True)
                del collector, samples


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Frozen copy of settings.json, state.pt and pool/")
    parser.add_argument("--repeat", type=int, default=2, help="Number of serial/pipelined pairs")
    parser.add_argument("--update", action="store_true", help="Also time a full PPO update in memory")
    args = parser.parse_args()
    torch.set_num_threads(2)
    replay(args.folder, args.repeat, args.update)
