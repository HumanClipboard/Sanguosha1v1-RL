import math
import os
import pickle
import re
from collections import OrderedDict
from threading import Lock

from fastapi import HTTPException

from . import policy_cache

_CACHE_MAX = 8
_CACHE: OrderedDict = OrderedDict()
_CACHE_LOCK = Lock()
_LOCAL_LOAD = Lock()


def _cache_key(key):
    return (
        os.environ.get("SGS_LOCAL_MODELS", ""),
        os.environ.get("SGS_RL_4090", ""),
        key,
    )


def clear_cache():
    with _CACHE_LOCK:
        _CACHE.clear()


def _remember(keys, value):
    with _CACHE_LOCK:
        for k in keys:
            _CACHE[k] = value
            _CACHE.move_to_end(k)
        while len(_CACHE) > _CACHE_MAX:
            _CACHE.popitem(last=False)
    return value


def _local_pair(index):
    # The file digest changes even when the browser still has a previous round selected.
    cache_id = _cache_key(index["models"][0]["id"]) + (index["sha256"],)
    with _LOCAL_LOAD:
        with _CACHE_LOCK:
            if cache_id in _CACHE:
                _CACHE.move_to_end(cache_id)
                return _CACHE[cache_id]
        from . import enable_model
        enable_model()
        try:
            from sgs_rl.policy import load_pair as restore
            value = restore(policy_cache.policy(index), index["models"][0]["version"])
        except (ImportError, ValueError, RuntimeError, TypeError, KeyError, EOFError, pickle.UnpicklingError) as exc:
            raise HTTPException(409, "本地模型无法加载，请刷新模型。") from exc
        return _remember([cache_id], value)


def prewarm(key=None):
    if index := policy_cache.resolve(key):
        try:
            _local_pair(index)
        except HTTPException:
            # A concurrent refresh may already have retired this snapshot.
            pass


def load_pair(key):
    from . import enable_model
    from .jobs import dispatch
    from .published import MAX_POLICY, MODEL_ID
    if not re.fullmatch(MODEL_ID, key):
        raise HTTPException(409, "模型标识无效")
    if index := policy_cache.resolve(key):
        try:
            return _local_pair(index)
        except HTTPException:
            latest = policy_cache.resolve(key)
            if latest and latest["sha256"] != index["sha256"]:
                return _local_pair(latest)
            raise
    requested_key = key
    # Local policy.pt can advance before live.json does. A rolling key
    # therefore needs its file version as well as the requested round.
    cache_id = _cache_key(requested_key)
    if os.environ.get("SGS_LOCAL_MODELS") == "1" and "~" not in key:
        from .published import RUNS
        path = RUNS / key.split("@")[0] / "policy.pt"
        if path.is_file() and not path.is_symlink():
            stat = path.stat()
            cache_id += (stat.st_ino, stat.st_mtime_ns)
    with _CACHE_LOCK:
        if cache_id in _CACHE:
            _CACHE.move_to_end(cache_id)
            return _CACHE[cache_id]
    name, version = key.split("@")
    rolling = "~" not in name
    data = dispatch({"op": "policy", "id": key, "latest": rolling})
    # Already deployed publishers only accept the exact ID. Refresh on an
    # empty read, bounded even if the trainer saves between both RPCs.
    for _ in range(2):
        if data or not rolling:
            break
        items = dispatch({"op": "models"})["models"]
        current = next((m["id"] for m in items if m["id"].startswith(name + "@")
                        and re.fullmatch(MODEL_ID, m["id"])), None)
        if not current or current == key:
            break
        key = current
        data = dispatch({"op": "policy", "id": key, "latest": True})
    if not data:
        raise HTTPException(409, "所选模型已下线或尚未发布，请重新选择")
    if len(data) > MAX_POLICY:
        raise HTTPException(409, "模型文件过大")
    enable_model()
    try:
        from sgs_rl.policy import load_pair as restore
        roles, pair = restore(data, None if rolling else int(version))
        if rolling and pair[0].version < max(int(version), int(key.split("@")[1])):
            raise HTTPException(409, "当前权重早于所选轮次，请检查实验版本")
    except ImportError as exc:
        raise HTTPException(409, f"请检查模型依赖与原生扩展。{exc}") from exc
    except (ValueError, RuntimeError, TypeError, KeyError, EOFError, pickle.UnpicklingError) as exc:
        raise HTTPException(409, "模型文件损坏或与当前推理程序不兼容") from exc
    return _remember({cache_id, _cache_key(key)}, (roles, pair))


def select_models(match):
    loaded = {}
    home = match.run if match.watch else None
    away = match.opponent
    if home and away and "~" not in home and home.split("@")[0] == away.split("@")[0]:
        # Resolve one snapshot for both seats, respecting the newer selection.
        home = away = max((home, away), key=lambda k: int(k.split("@")[1]))

    def model(key, wanted, side):
        if not key:
            return None
        if key not in loaded:
            loaded[key] = load_pair(key)
        roles, pair = loaded[key]
        # A hero trained against a blank can also take the other side of a
        # duel. For mirrors, prefer the role matching the selected side.
        for role in (side, 1 - side):
            if roles[role] == wanted or wanted in getattr(pair[role], "heroes", ()):
                return pair[role]
        raise HTTPException(409, "所选模型与出战角色不匹配，请重新选择。")

    return model(home, match.hero, 0), model(away, match.rival, 1)


def table_deck(models):
    # A v4 network reads the actual deck flag in each observation. Use the
    # common reduced deck when a comparison includes a reduced-deck v4 pack.
    return "no-muniu" if any(getattr(m, "deck", "") == "no-muniu" for m in models) else "standard"


def probabilities(model, obs, env=None):
    if getattr(model, "needs_events", False):
        return normalize(model(*obs, env.recent_public_events([0])), obs)
    return normalize(model(*obs), obs)


def normalize(output, obs):
    weights = list(map(float, output))
    total = sum(weights)
    if len(weights) != len(obs[1]) or not math.isfinite(total) or total <= 0 or min(weights) < 0:
        raise ValueError("策略概率无效")
    return [w / total for w in weights]


def table_greedy(model, obs, probs):
    return max(range(len(probs)), key=probs.__getitem__)
