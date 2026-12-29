"""Versioned action replay. Full snapshots are privileged diagnostics."""
from hashlib import sha256
from ._native import Arena


def make_arena(specs, deck="standard"):
    if deck == "standard":
        return Arena(specs)
    if deck != "no-muniu":
        raise ValueError("无效牌堆")
    from .no_muniu import _native as reduced
    from .config import VIEW_VERSION
    if reduced.VIEW_VERSION != VIEW_VERSION or reduced.DEAL_SIZE != 160:
        raise ValueError("请更新无木牛流马原生扩展")
    return reduced.Arena(specs)


def digest(arena, index=0, version=1):
    snap = arena.snapshot_v1 if version == 1 else arena.snapshot_v3 if version <= 3 else arena.snapshot
    return sha256(snap(index).encode()).hexdigest()


def replay(record):
    if (record["version"], len(record["spec"])) not in ((1, 3), (2, 3), (3, 3), (3, 4), (3, 5), (4, 3), (4, 4), (4, 5)):
        raise ValueError("incompatible engine")
    game = make_arena([tuple(record["spec"])], record.get("deck", "standard"))
    for action in record["actions"]:
        if game.status()[0][-1] >= 0:
            raise ValueError("action after game over")
        game.step([action])
    if digest(game, version=record["version"]) != record["digest"]:
        raise ValueError("divergent replay")
    return game
