"""Identify the code loaded at studio startup, independently of training runs."""
from hashlib import sha256
from pathlib import Path


def studio_revision():
    engine = Path(__file__).resolve().parent
    models = engine.parents[2] / "model-src" / "sgs_rl"
    digest = sha256()
    for folder in (engine, models):
        for path in sorted(folder.glob("*.py")):
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    for path in sorted(engine.rglob("*.pyd")):
        digest.update(path.relative_to(engine).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


# Compute once. A running process must not advertise new code placed on disk.
STUDIO_REVISION = studio_revision()
