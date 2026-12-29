"""Isolated 4090 rollout and fixed-data PPO sweep. Run with exclusive GPU access."""

import argparse
import gc
import json
import random
import statistics
import subprocess
import tempfile
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import torch
from sgs.config import Settings

from sgs_rl.league import League
from sgs_rl.network import Architecture
from sgs_rl.ppo import Learner
from sgs_rl.rollout import Collector, opponent_pool


@contextmanager
def measured(**fields):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    gpu = subprocess.Popen(
        ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits", "-lms", "200"],
        stdout=subprocess.PIPE,
        text=True,
    )
    start = time.perf_counter()
    try:
        yield fields
        torch.cuda.synchronize()
        fields["seconds"] = time.perf_counter() - start
        fields["peak_mib"] = torch.cuda.max_memory_allocated() / 2**20
    finally:
        gpu.terminate()
        readings = [float(v) for v in gpu.communicate()[0].split() if v.isdigit()]
    if readings:
        fields["gpu_pct"] = statistics.mean(readings)
    fields["decisions_s"] = fields["samples"] / fields["seconds"]
    print(json.dumps(fields, allow_nan=False), flush=True)


def learner(cfg, cap=None):
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(cfg.seed)
    return Learner(cfg, "cuda", micro_batch=cap)


def collect(cfg, limit, *, cpu_features=False, workers=None):
    model = learner(cfg)
    model.inference_batch = limit
    if workers is not None:
        model.rollout_workers = workers
    if cpu_features:
        model.device_features = None
        model.belief_projection = None
    with tempfile.TemporaryDirectory() as folder, opponent_pool(model) as pool:
        league = League(model, Path(folder))
        league.freeze(0, set())
        collector = Collector(model, league, random.Random(cfg.seed), 4)
        # Start with played-in boards, initialized CUDA kernels and a cached opponent.
        collector.cfg = cfg.model_copy(update={"budget": 4096})
        collector.collect(4, executor=pool)
        collector.cfg = cfg
        with measured(
            phase="collect", tables=cfg.tables, limit=limit, device_features=model.device_features is not None
        ) as row:
            samples, stats = collector.collect(4, executor=pool)
            for key in (
                "samples",
                "inference_calls",
                "inference_batch",
                "engine_s",
                "terminal_samples",
                "rollout_workers",
                "weight_loads",
            ):
                row[key] = stats[key]
    return samples[: cfg.budget]


def train(cfg, samples, cap):
    model = learner(cfg, cap)
    # Same initial weights for each timed run, including the warm-up.
    model.update(samples[:1024], 0.0, random.Random(1))
    with measured(phase="update", samples=len(samples), batch=cfg.batch, lr=cfg.lr, epochs=cfg.epochs) as row:
        roles = model.update(samples, 0.0, random.Random(2))
        row.update(model.encoding)
        for key in ("kl", "policy_clip_fraction", "entropy", "value_loss", "grad_norm", "policy_steps"):
            row[key] = statistics.mean(r[key] for r in roles if r["samples"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, default=16384)
    parser.add_argument("--preset", choices=["typed", "compact", "v1-base", "v1-fast"], default="typed")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--cpu-features", action="store_true", help="Disable device-side rollout encoding")
    parser.add_argument(
        "--opponent-workers", type=int, choices=range(9), help="CPU processes for historical inputs"
    )
    parser.add_argument("--rollouts", nargs="+", default=["512/256", "512/512", "1024/512", "1024/1024"])
    parser.add_argument(
        "--updates",
        nargs="*",
        default=[
            "1024/256/0.00015",
            "1024/512/0.00015",
            "1024/1024/0.00015",
            "2048/512/0.00022",
            "2048/1024/0.00022",
            "2048/2048/0.00022",
            "4096/1024/0.0003",
        ],
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    cfg = Settings(
        hero="blank4", rival="blank4", budget=args.budget, **asdict(Architecture.preset(args.preset))
    )
    for _ in range(args.repeat):
        for pair in args.rollouts:
            tables, limit = map(int, pair.split("/"))
            samples = collect(
                Settings(**(cfg.model_dump() | dict(tables=tables))),
                limit,
                cpu_features=args.cpu_features,
                workers=args.opponent_workers,
            )
        for triple in args.updates:
            batch, cap, lr = triple.split("/")
            train(Settings(**(cfg.model_dump() | dict(batch=int(batch), lr=float(lr)))), samples, int(cap))


if __name__ == "__main__":
    main()
