"""Base class for solvers of parsed PDE problems."""
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from exactpde.parser import _BVP


@dataclass
class _BVPSolver(ABC):
    """
    Abstract class for BVP solvers.

    Child classes must implement two methods:
        1. ``_matches`` checks if the ``BVP`` meets this solver's
            requirements, without actually solving the problem.
        2. ``_solve`` returns the solution of the problem.

    """
    bvp: _BVP
    _matched: bool | None = field(default=None, init=False)

    def matches(self):
        """
        Checks if the solver's requirements are met for this ``BVP``.

        """
        if self._matched is None:
            self._matched = self._matches()
        return self._matched

    def solve(self):
        """
        Solves the given ``BVP`` if the solver's requirements are met.

        """
        if not self.matches():
            raise ValueError(f"{type(self).__name__} does not apply to this BVP")
        return self._solve()

    @abstractmethod
    def _matches(self):
        """Without solving, checks if the BVP meets this solver's requirements."""

    @abstractmethod
    def _solve(self):
        """Solves the current BVP, to be called only if _matched is true."""
