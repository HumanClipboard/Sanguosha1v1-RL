"""Read-only access to published inference snapshots on the training host."""
import json
import re
import sys

from .config import LEGACY_SCHEMA, SCHEMA, Settings
from .heroes import DUEL_ROSTER
from .records import RUNS, read

GROUP = r"[0-9]{1,5}-[0-9]{1,12}"
MODEL_ID = rf"[A-Za-z0-9_-]{{1,56}}(?:~r?{GROUP})?@[0-9]{{1,12}}"
MAX_POLICY = 96 * 1024 * 1024


def snapshot(folder):
    path = folder / "policy.pt"
    if (not folder.is_dir() or folder.is_symlink()
            or any((folder / f).is_symlink() for f in ("policy.pt", "live.json", "settings.json"))
            or not path.is_file()
            or not 0 < path.stat().st_size <= MAX_POLICY):
        return None
    live = read(folder / "live.json")
    if live.get("schema") not in (LEGACY_SCHEMA, SCHEMA):
        return None
    version = live["checkpoint"]
    key = f"{folder.name}@{version}"
    if type(version) is not int or not re.fullmatch(MODEL_ID, key):
        return None
    cfg = Settings.archived(read(folder / "settings.json"))
    item = dict(id=key, name=folder.name, version=version, hero=cfg.hero)
    if cfg.rival:
        item["rival"] = cfg.rival
    if cfg.hero_pool:
        item["heroes"] = list(cfg.hero_pool)
    return item


def champions(folder, item):
    root = folder / "best"
    if not root.is_dir() or root.is_symlink():
        return
    course = read(folder / "live.json").get("course", {})
    for role, field in enumerate(("best", "reverse_best")):
        if role and "rival" not in item:
            continue
        yield from _direction(folder, item, root, course.get(field, {}), role)


def _direction(folder, item, root, best, role):
    for key, record in best.items():
        if not re.fullmatch(GROUP, key):
            continue
        version = record["candidate"]
        ident = f"{folder.name}~{'r' if role else ''}{key}@{version}"
        if type(version) is not int or not re.fullmatch(MODEL_ID, ident):
            continue
        group = root / key
        entry = group / str(version)
        path = entry / ("reverse.pt" if role else "policy.pt")
        if (group.is_symlink() or entry.is_symlink() or path.is_symlink()
                or not path.is_file() or not 0 < path.stat().st_size <= MAX_POLICY):
            continue
        rival = DUEL_ROSTER[item["rival"]]["name"] if "rival" in item else "白板"
        if role:
            name = f'{folder.name} · {rival}反向最佳 {record["win_rate"]:.1%} · {DUEL_ROSTER[item["hero"]]["name"]} #{record["anchor"]}'
        else:
            name = f'{folder.name} · {record["hp"]} 血最佳 {record["win_rate"]:.1%} · {rival} #{record["anchor"]}'
        model = dict(item, id=ident, name=name, version=version, anchor=record["anchor"])
        if role:
            model["candidate_role"] = role
        yield model, path


def handle(request):
    if request["op"] == "models":
        # Rounds are local to one run. Compare publication times across runs,
        # keeping each run's frozen evaluation pairs behind its live policy.
        groups = []
        for folder in RUNS.glob("*"):
            try:
                if item := snapshot(folder):
                    saved = (folder / "policy.pt").stat().st_mtime_ns
                    group = [item]
                    groups.append((saved, folder.name, group))
                    group.extend(sorted(
                        (m for m, _ in champions(folder, item)),
                        key=lambda m: -m["version"],
                    ))
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return dict(models=[m for _, _, group in sorted(groups, reverse=True) for m in group])
    if request["op"] == "policy" and re.fullmatch(MODEL_ID, request["id"]):
        run, _, group = request["id"].split("@")[0].partition("~")
        folder = RUNS / run
        item = snapshot(folder)
        if item and group:
            for m, path in champions(folder, item):
                if m["id"] == request["id"]:
                    with path.open("rb") as f:
                        return f.read(MAX_POLICY + 1)
            return b""
        if item and (item["id"] == request["id"] or request.get("latest") is True):
            # Only the rolling policy follows publication. os.replace keeps
            # the open file stable even if live.json changes during transfer.
            with (folder / "policy.pt").open("rb") as f:
                return f.read(MAX_POLICY + 1)
        return b""
    raise ValueError("无效模型请求")


if __name__ == "__main__":
    result = handle(json.loads(sys.stdin.readline()))
    if isinstance(result, bytes):
        sys.stdout.buffer.write(result)
    else:
        print(json.dumps(result))
