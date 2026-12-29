"""Training host job control and cross-platform experiment reports."""
import json
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from .config import TYPED_ARCH, COMPACT_TRAINING, SCHEMA, LEGACY_SCHEMA, TRAIN_SCHEMA, VIEW_VERSION, Settings
from .records import ROOT, RUNS, dump, evaluation_history, read, rows, stamp, training_active

if os.name == "posix":
    import fcntl


def valid_name(name):
    if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,56}", name):
        raise ValueError("实验名只允许英文字母、数字、下划线和短横线")
    if (RUNS/name).is_symlink():
        raise ValueError("无效实验目录")
    return name


def busy():
    try:
        with (RUNS/".gpu").open("a") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return False
    except BlockingIOError:
        return True


def engine_threads():
    """Respect both container quota and affinity on shared training hosts."""
    workers = min(16, len(os.sched_getaffinity(0)))
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            workers = min(workers, max(1, int(quota) // int(period)))
    except (OSError, ValueError, ZeroDivisionError):
        pass
    return workers


def start(name, config=None, *, resume=False, limit=0, refresh_anchor=False):
    if not (ROOT / "src/sgs/train.py").is_file():
        raise ValueError("尚未接入新训练器 sgs.train")
    if refresh_anchor and not resume:
        raise ValueError("只能在续训时手动更新冻结对手")
    RUNS.mkdir(exist_ok=True)
    folder = RUNS / valid_name(name)
    with (RUNS/".gpu").open("a") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("已有训练占用显卡，请先暂停")
        if resume:
            if config is not None:
                raise ValueError("续训沿用原实验配置")
            if not (folder/"state.pt").is_file():
                raise ValueError("没有可恢复的检查点")
            live = read(folder/"live.json")
            if (live.get("schema") != SCHEMA or live.get("train_schema") != TRAIN_SCHEMA
                    or live.get("view") != VIEW_VERSION):
                raise ValueError("协议不同，请用该实验的原版本恢复")
            cfg = Settings.archived(read(folder / "settings.json"))
            cfg.validate_training()
            if live.get("deck") != cfg.deck:
                raise ValueError("牌堆与实验设置不一致")
            if refresh_anchor and (cfg.algorithm != "ppo" or not cfg.rival or live["status"] != "paused"
                                   or live.get("course", {}).get("evaluating", True)):
                raise ValueError("手动更新锚点需要已暂停且没有在评对局的纯 PPO 武将单挑")
            if live["status"] == "completed":
                raise ValueError("已完成计划时长")
            (folder/"pause").unlink(missing_ok=True)
        else:
            settings = Settings.model_validate(config or {})
            settings.validate_training()
            if folder.exists():
                raise ValueError("实验已存在，请更换名称")
            # Server-side option only. Never accept paths from the web API.
            extra = os.environ.get("SGS_PRIVATE_STORAGE")
            if extra:
                storage = Path(extra).resolve(strict=True) / name
                storage.mkdir(mode=0o700)
            folder.mkdir(mode=0o700)
            if extra:
                (folder / "storage").symlink_to(storage, target_is_directory=True)
            dump(folder/"settings.json", settings.model_dump(mode="json"))
            live = dict(schema=SCHEMA, train_schema=TRAIN_SCHEMA, view=VIEW_VERSION,
                        deck=settings.deck, version=0, elapsed=0, checkpoint=0)
        live.pop("error", None)
        dump(folder/"live.json", dict(live, status="starting", phase="setup", time=stamp()))
        args = [sys.executable, "-u", "-m", "sgs.train", name, "--lease", str(lease.fileno())]
        if resume:
            args.append("--resume")
        if refresh_anchor:
            args.append("--refresh-anchor")
        if limit:
            args.extend(["--limit", str(limit)])
        env = dict(os.environ, PYTHONPATH=str(ROOT/"src")+":"+str(ROOT/".python"),
                   OMP_NUM_THREADS="2", RAYON_NUM_THREADS=str(engine_threads()), PYTHONUNBUFFERED="1")
        with (folder/"worker.log").open("ab") as log:
            proc = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=log, stderr=log, env=env,
                                    cwd=ROOT, pass_fds=(lease.fileno(),), start_new_session=True)
        with (folder/"launches.jsonl").open("a") as log:
            print(json.dumps(dict(pid=proc.pid, time=stamp(), resume=resume, limit=limit, refresh_anchor=refresh_anchor,
                                  rayon_threads=int(env["RAYON_NUM_THREADS"]))), file=log)
        dump(RUNS/"active.json", dict(name=name, pid=proc.pid))
    return name


def hardware():
    try:
        query = "name,utilization.gpu,memory.used,memory.total,temperature.gpu"
        line = subprocess.check_output(["nvidia-smi", "--query-gpu="+query, "--format=csv,noheader,nounits",
                                       "-i", "0"], text=True, timeout=4)
        model, usage, used, total, temp = line.strip().split(", ")
        return dict(name=model, usage=int(usage), used=int(used), total=int(total), temp=int(temp))
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def handle(req):
    RUNS.mkdir(exist_ok=True)
    op, name = req.get("op", "status"), req.get("name")
    if op != "start" and req.get("config") is not None:
        raise ValueError("只有新建训练可以提供参数")
    if op == "start":
        cfg = Settings.model_validate(req["config"])
        matchup = f"{cfg.hero}_vs_{cfg.rival}" if cfg.rival else cfg.hero
        name = name or matchup + datetime.now().strftime("_%m%d_%H%M%S")
        start(name, cfg)
    elif op == "resume":
        start(name, resume=True)
    elif op == "pause":
        with (RUNS/".control").open("a") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX)
            if not busy() or read(RUNS/"active.json")["name"] != valid_name(name):
                raise ValueError("当前实验没有在运行")
            if read(RUNS/name/"live.json").get("schema") != SCHEMA:
                raise ValueError("请用该实验的原版本暂停")
            (RUNS/name/"pause").touch()
    elif op != "status":
        raise ValueError("不支持的操作")

    return status(name, req.get("before"))


def status(name=None, before=None, *, local=False):
    """Local CLI jobs own only their per-run lock. Never consult a remote process."""
    choices = []
    running = set()
    for path in RUNS.glob("*/live.json"):
        if path.is_symlink() or path.parent.is_symlink():
            continue
        try:
            data = read(path)
            if data.get("schema") in (SCHEMA, LEGACY_SCHEMA):
                choices.append((path.stat().st_mtime_ns, path.parent.name))
                if local and data.get("status") in ("starting", "running") and training_active(path.parent):
                    running.add(path.parent.name)
        except (OSError, ValueError, AttributeError):
            continue
    names = [n for _, n in sorted(choices, reverse=True)]
    if local:
        active = next((n for n in names if n in running), None)
        locked = bool(running)
    else:
        # Share the physical GPU lock with other deployments, never their jobs.
        active = read(RUNS/"active.json")["name"] if (RUNS/"active.json").exists() else None
        locked = busy()
    if name is not None and name not in names:
        raise ValueError("只能查看 v3 / v4 实验")
    name = name or (active if active in names else next(iter(names), None))
    result = dict(names=names, active=active if locked and active in names else None,
                  busy=locked, name=name, gpu=None if local else hardware(),
                  defaults=Settings(**TYPED_ARCH, **COMPACT_TRAINING).model_dump(mode="json"), time=stamp(), rows=[])
    if local:
        result["local"] = True
    if name:
        folder = RUNS/valid_name(name)
        live = read(folder/"live.json")
        if live["status"] in ("running", "starting"):
            if local and name not in running:
                live.update(status="failed", error="本地训练进程已退出，请检查启动训练的终端")
            elif not local and (not locked or active != name):
                live.update(status="failed", error="训练进程已退出，请检查 worker.log")
            elif (folder/"pause").exists():
                live.update(status="pausing")
        cfg = Settings.archived(read(folder/"settings.json"))
        if live["schema"] == LEGACY_SCHEMA:
            cfg = cfg.model_copy(update=dict(deck=live.get("deck", "standard"), belief_weight=0.,
                                             entropy_inner=1., entropy_final_ratio=1.))
        result.update(config=cfg.model_dump(mode="json"), live=live, rows=rows(folder, before),
                      evaluations=evaluation_history(folder),
                      can_resume=(not local and live.get("schema") == SCHEMA and live.get("view") == VIEW_VERSION
                                  and live.get("deck") == cfg.deck and live.get("train_schema") == TRAIN_SCHEMA
                                  and (folder/"state.pt").is_file()
                                  and live["status"] != "completed"))
    return result


if __name__ == "__main__":
    try:
        print(json.dumps(handle(json.loads(sys.stdin.readline())), allow_nan=False))
    except (ValueError, OSError, KeyError) as error:
        print(json.dumps(dict(error=str(error)[:400])))
