"""1v1 research platform."""
import os

if os.name == "nt":
    # Keep the running v3 table's DLL intact while installing both v4 decks.
    __path__.insert(0, os.path.join(os.path.dirname(__file__), "win_v4"))


def enable_model():
    """Keep random play and the control process independent of PyTorch."""
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[3] / "model-src"
    if root.is_dir() and str(root) not in sys.path:
        sys.path.insert(0, str(root))
