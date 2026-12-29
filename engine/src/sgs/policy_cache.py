"""Single rolling 4090 policy shared by the local table and battle runner."""

import hashlib
import logging
import os
import pickle
import re
import time
from threading import Lock

from fastapi import HTTPException

from . import enable_model
from .published import MAX_POLICY, MODEL_ID
from .records import ROOT, dump, read, run_lock

CACHE = ROOT / "model_cache" / "4090"
REFRESH_SECONDS = 300
_sync = Lock()
_log = logging.getLogger(__name__)


def enabled():
    return os.getenv("SGS_RL_4090") == "1" and os.getenv("SGS_LOCAL_MODELS") != "1"


def _snapshot():
    try:
        index = read(CACHE / "catalog.json")
        current = index["models"][0]
        digest = index["sha256"]
        if (
            not isinstance(index["checked"], (int, float))
            or not re.fullmatch(r"[a-f0-9]{64}", digest)
            or not re.fullmatch(MODEL_ID, current["id"])
            or "~" in current["id"]
            or current["id"] != f"{current['name']}@{current['version']}"
        ):
            return None
        path = CACHE / (digest + ".pt")
        if (
            not path.is_symlink()
            and 0 < path.stat().st_size == index["size"] <= MAX_POLICY
        ):
            return index
    except (OSError, ValueError, IndexError, TypeError, KeyError):
        pass
    return None


def _data(index):
    path = CACHE / (index["sha256"] + ".pt")
    with path.open("rb") as file:
        data = file.read(MAX_POLICY + 1)
    if hashlib.sha256(data).hexdigest() != index["sha256"]:
        raise ValueError("本地模型校验失败")
    return data


def resolve(key=None):
    """A rolling request may advance within its run, never downgrade or replace a champion."""
    if not enabled() or (key and "~" in key):
        return None
    index = _snapshot()
    if key is None:
        return index
    if index:
        item = index["models"][0]
        run, version = key.split("@")
        if item["name"] == run and item["version"] >= int(version):
            return index
    return None


def policy(index):
    try:
        return _data(index)
    except (OSError, ValueError) as exc:
        raise HTTPException(409, "本地模型已更新或损坏，请刷新模型。") from exc


def _catalog(index):
    first, *others = index["models"]
    return {
        "models": [dict(first, local=True), *others],
        "stale": time.time() - index["checked"] >= REFRESH_SECONDS,
    }


def _commit(index):
    # Publish the pointer last. A crash before cleanup is repaired on next sync.
    path = CACHE / (index["sha256"] + ".pt")
    dump(CACHE / "catalog.json", index)
    for old in CACHE.glob("*.pt"):
        if old != path and re.fullmatch(r"[a-f0-9]{64}\.pt", old.name):
            try:
                old.unlink()
            except OSError:
                _log.warning("旧权重仍在使用，下次刷新再清理")
    return _catalog(index)


def _pull(dispatch, previous):
    items = dispatch({"op": "models"})["models"]
    if not items:
        raise ValueError("服务器尚未发布模型")
    current = items[0]
    key = current["id"]
    if (
        not re.fullmatch(MODEL_ID, key)
        or "~" in key
        or key != f"{current['name']}@{current['version']}"
    ):
        raise ValueError("无法识别最新发布")
    if previous:
        old = previous["models"][0]
        if old["name"] == current["name"] and old["version"] > current["version"]:
            raise ValueError("服务器轮次早于本地版本")
        if old["id"] == key:
            try:
                _data(previous)
            except (OSError, ValueError):
                pass
            else:
                updated = dict(previous, checked=time.time(), models=items)
                return _commit(updated)
    data = dispatch({"op": "policy", "id": key, "latest": True})
    if not data or len(data) > MAX_POLICY:
        raise ValueError("无效的模型文件")
    enable_model()
    from sgs_rl.policy import load_pair

    roles, pair = load_pair(data, None)
    model = pair[0]
    if (
        model.version < current["version"]
        or roles != (current["hero"], current.get("rival"))
        or tuple(current.get("heroes", ())) != model.heroes
    ):
        raise ValueError("权重与实验信息不一致")
    # The worker can commit another round between listing and downloading.
    items[0] = dict(
        current, version=model.version, id=f"{current['name']}@{model.version}"
    )
    digest = hashlib.sha256(data).hexdigest()
    path = CACHE / (digest + ".pt")
    tmp = CACHE / "incoming.tmp"
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
        try:
            return _commit(
                {
                    "models": items,
                    "checked": time.time(),
                    "sha256": digest,
                    "size": len(data),
                }
            )
        except OSError:
            if (_snapshot() or {}).get("sha256") != digest:
                path.unlink(missing_ok=True)
            raise
    finally:
        tmp.unlink(missing_ok=True)


def catalog(dispatch, refresh=False):
    if not enabled():
        return dispatch({"op": "models"})
    previous = _snapshot()
    if previous and not refresh:
        return _catalog(previous)
    try:
        with _sync:
            CACHE.mkdir(parents=True, exist_ok=True)
            with run_lock(CACHE):
                latest = _snapshot()
                if latest and latest != previous:
                    return _catalog(latest)
                return _pull(dispatch, latest)
    except (
        HTTPException,
        OSError,
        ValueError,
        IndexError,
        KeyError,
        TypeError,
        RuntimeError,
        ImportError,
        EOFError,
        pickle.UnpicklingError,
    ) as exc:
        _log.warning("同步权重失败 (%s)", type(exc).__name__)
        if cached := _snapshot():
            return dict(_catalog(cached), warning="同步失败，继续使用本地权重。")
        raise HTTPException(502, "无法同步模型，请检查训练机连接。") from exc
