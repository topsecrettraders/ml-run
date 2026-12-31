"""Loads the calculations that are kept out of this code: from private/formulas.py if it is here, else from storage."""
import os
import types

from . import data

NAME = "private/formulas.py"


def load():
    if os.path.exists(NAME):
        with open(NAME, "rb") as f:
            source = f.read()
    else:
        source = data.raw(NAME)
    if source is None:
        raise RuntimeError(f"{NAME} is not in the storage bucket. Upload it there first.")
    module = types.ModuleType("formulas")
    exec(compile(source, "formulas", "exec"), module.__dict__)
    return module
