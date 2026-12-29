"""Standalone paired evaluation from two inference-only exports."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from sgs.config import Settings

from .league import paired_score
from .policy import read_package, restore_actor
from .vocab import Vocabulary


def main(argv=None):
    parser = argparse.ArgumentParser(description="Paired-seed evaluation from two Actor packages")
    parser.add_argument("candidate", type=Path)
    parser.add_argument("opponent", type=Path)
    parser.add_argument("--pairs", type=int, default=256)
    parser.add_argument("--seed", type=int, default=12160410, help="evaluation seed offset")
    parser.add_argument("--hp", type=int, default=8, help="blank opponent HP")
    parser.add_argument("--tables", type=int, default=128)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, help="also save the evaluation to a new JSON file")
    args = parser.parse_args(argv)
    if args.output and (args.output.suffix.lower() != ".json" or args.output.exists()):
        parser.error("--output requires a new .json file")
    torch.set_num_threads(2)
    current, old = (read_package(path) for path in (args.candidate, args.opponent))
    if current["deck"] != old["deck"]:
        parser.error("use actors trained on the same deck")
    hero, rival = current["roles"]
    if not set([hero, rival, *current["heroes"]]).issubset(set(old["roles"] + old["heroes"])):
        parser.error("opponent does not cover the requested matchup")
    cfg = Settings(
        hero=hero,
        rival=rival,
        hero_pool=current["heroes"],
        deck=current["deck"],
        seed=args.seed,
        levels=(args.hp,),
        tables=args.tables,
        eval_pairs=args.pairs,
    )
    vocab = Vocabulary()
    agent = SimpleNamespace(
        vocab=vocab,
        device=torch.device(args.device),
        cfg=cfg,
        actor=restore_actor(current, vocab, args.device),
    )
    scores = paired_score(agent, restore_actor(old, vocab, args.device), cfg.levels[0])
    result = dict(candidate=current["version"], opponent=old["version"], **scores)
    if args.output:
        with args.output.open("x", encoding="utf8") as f:
            json.dump(result, f, allow_nan=False, indent=2)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
