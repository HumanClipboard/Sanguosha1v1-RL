"""Find the reduced Windows extension installed alongside the standard build."""
import os

if os.name == "nt":
    __path__.insert(0, os.path.join(os.path.dirname(__file__), "..", "win_v4", "no_muniu"))
