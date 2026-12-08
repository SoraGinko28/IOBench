from pathlib import Path

from .schemas import read

BUILTINS = Path(__file__).parent / "configs" / "suites"


def suite(name):
    builtin = BUILTINS / (name + ".json") if "/" not in name else None
    if builtin and builtin.is_file():
        return read(builtin)["cases"], "standard"
    return read(name)["cases"], "custom"
