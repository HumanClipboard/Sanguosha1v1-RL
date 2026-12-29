"""Build both native decks for the current Python, in the sibling engine checkout."""

import os
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "engine"


def main():
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    if not suffix or sys.version_info < (3, 11):
        raise RuntimeError("a Python 3.11+ interpreter with extension support is required")
    cargo = shutil.which("cargo") or (
        Path.home() / ".cargo" / "bin" / ("cargo.exe" if os.name == "nt" else "cargo")
    )
    env = dict(os.environ, PYO3_PYTHON=sys.executable)
    target = Path(env.get("CARGO_TARGET_DIR", ROOT / "target"))
    target = target if target.is_absolute() else ROOT / target
    package = ROOT / "src" / "sgs"
    if os.name == "nt":
        package /= "win_v4"
        library = "_native.dll"
    else:
        library = "lib_native.dylib" if sys.platform == "darwin" else "lib_native.so"
    for reduced in (False, True):
        cmd = [str(cargo), "build", "--locked", "--release", "-p", "sgs-native"]
        if reduced:
            cmd.extend(["-p", "sgs-engine", "--features", "sgs-engine/no-muniu"])
        subprocess.run(cmd, env=env, cwd=ROOT, check=True)
        out = package / "no_muniu" if reduced else package
        out.mkdir(parents=True, exist_ok=True)
        path = out / ("_native" + suffix)
        temp = path.with_suffix(f".{os.getpid()}.tmp")
        try:
            shutil.copy2(target / "release" / library, temp)
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)
        print(path)
    sys.path.insert(0, str(ROOT / "src"))
    from sgs.env import training_engine

    for deck in ("standard", "no-muniu"):
        engine = training_engine(deck)
        if engine.PUBLIC_EVENT_WINDOW != 64 or not hasattr(engine.Arena, "packed_privileged"):
            raise RuntimeError("compiled engine is missing training features")
        print(deck, engine.DEAL_SIZE, engine.__file__)


if __name__ == "__main__":
    main()
