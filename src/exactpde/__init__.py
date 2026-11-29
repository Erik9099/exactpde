"""Exact solutions of partial differential equations with conditions, built on SymPy."""
from exactpde.checkpdesol import checkpdesol
from exactpde.pdsolve import pdsolve
from exactpde.utils import timelimit

__all__ = ["checkpdesol", "pdsolve", "timelimit"]
__version__ = "0.1.0"
