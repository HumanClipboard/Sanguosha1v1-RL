"""Atomic live snapshots and paginated history, shared by controller and worker."""
import json
import os
from pathlib import Path
import sqlite3
import time
from contextlib import closing, contextmanager

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"


@contextmanager
def run_lock(folder):
    """One writer per experiment, also used by the local read-only monitor."""
    with (folder / ".train.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def training_active(folder):
    lock = folder / ".train.lock"
    if not lock.is_file() or lock.is_symlink():
        return False
    try:
        with run_lock(folder):
            return False
    except (BlockingIOError, PermissionError):
        return True


def dump(path, item):
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(item, ensure_ascii=False, allow_nan=False), encoding="utf8")
    os.replace(temp, path)


def read(path):
    return json.loads(path.read_bytes())


def stamp():
    return time.time()


def history(folder):
    return sqlite3.connect(folder / "rounds.db", timeout=4)


def init_history(folder, last):
    with closing(history(folder)) as db, db:
        db.execute("create table if not exists history (version integer primary key, body text not null)")
        # Only a crash can leave a metric ahead of the last committed checkpoint.
        db.execute("delete from history where version > ?", (last,))


def append(folder, row):
    with closing(history(folder)) as db, db:
        db.execute("insert into history values (?,?)", (row["version"], json.dumps(row, allow_nan=False)))


def rows(folder, before=None):
    if not (folder / "rounds.db").is_file():
        return []
    with closing(history(folder)) as db:
        data = db.execute("select body from history where version < ? order by version desc limit 120",
                          (before or 2**50,)).fetchall()
    return [json.loads(r[0]) for r in reversed(data)]


def evaluation_history(folder):
    """Completed frozen matches remain visible across round pages."""
    if not (folder / "rounds.db").is_file():
        return []
    with closing(history(folder)) as db:
        reports = db.execute("""
            select version, json_extract(body, '$.evaluation')
            from history where json_type(body, '$.evaluation') = 'object'
            order by version desc limit 4096
        """).fetchall()
    return [dict(json.loads(report), completed_at=version)
            for version, report in reversed(reports)]
