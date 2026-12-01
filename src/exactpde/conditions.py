"""Parsing of individual conditions such as u(x0, y) = f(y)."""
from __future__ import annotations
from dataclasses import dataclass

from sympy.core.function import Subs, Derivative
from sympy.core.relational import Eq
from sympy.core.symbol import Symbol
from sympy.series.limits import Limit

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from sympy.core.expr import Expr


@dataclass(frozen=True)
class _Cond:
    """
    Stores a condition of the form `u(x, y0) = f(x)`,
    where `y` is ``var``, `y0` is ``var_val``,
    `f(x)` is ``unknown_val``.
    Optionally accepts ``diff``, the order of the
    derivative in ``var``; the default is zero (i.e. Dirichlet).

    Conditions are built by ``parse``, applied via ``eval``.

    """
    var: Symbol
    var_val: Expr
    unknown_val: Expr
    diff: int = 0

    @classmethod
    def parse(cls, cond_lhs, unknown_val, unknown):
        """
        Returns a ``_Cond`` object representing the equation
        ``cond_lhs`` = ``unknown_val``, where ``unknown``
        is the function or its derivative evaluated at
        some value of one of its independent variables.

        Raises ``ValueError`` for conditions that:
            - try to fix more than one variable, eg. `u(x0, y0) = ...`
            - involve a mixed derivative, eg. `u_xy(x0, y) = ...`
            - differentiate in the wrong variable, eg. `u_y(x0, y) = ...`
            - do not involve ``unknown`` in ``cond_lhs``
            - involve the fixed variable on the rhs, eg. `u(x0, y) = x`
            - involve the function and its derivative,
              eg. `u(x0, y) + u_x(x0, y) = ...`
              TODO: make this raise ``NotImplementedError`` instead

        Raises ``NotImplementedError`` for conditions that:
            - relate the unknown to itself, eg. `u(x0, y) = u(xf, y)`
            - involve infinity, eg. `u(x0, y) = oo` or `u(oo, y) = ...`

        """
        if unknown_val.has(unknown.func):
            raise NotImplementedError(f"we can't handle conditions relating the unknown to itself (eg. periodic) yet; received {cond_lhs} = {unknown_val}")
        if isinstance(cond_lhs, Limit):
            raise NotImplementedError(f"we can't handle conditions with limits yet; received {cond_lhs} = {unknown_val}")

        if isinstance(cond_lhs, Subs):
            if len(cond_lhs.variables) != 1:
                raise ValueError(f"{cond_lhs} must fix exactly one variable")
            (var,), (var_val,) = cond_lhs.variables, cond_lhs.point
            cond_derivative = cond_lhs.expr
            if not isinstance(cond_derivative, Derivative):
                raise ValueError(f"we can't interpret this condition; received {cond_lhs} = {unknown_val}")
            base, diff = cond_derivative.expr, cond_derivative.derivative_count
            if set(cond_derivative.variables) != {var}:
                raise ValueError(f"{cond_lhs} differentiates in the wrong variable")

        else:
            diff_var = None
            if isinstance(cond_lhs, Derivative):
                base, diff = cond_lhs.expr, cond_lhs.derivative_count
                if len(set(cond_lhs.variables)) != 1:
                    raise ValueError(f"we can't handle mixed derivatives in conditions yet; received {cond_lhs}")
                (diff_var,) = cond_lhs.variables
            else:
                base, diff = cond_lhs, 0

            fixed_vars = [(v, p) for v, p in zip(unknown.args, base.args) if v != p]
            if len(fixed_vars) != 1:
                raise ValueError(f"{cond_lhs} must fix exactly one variable")
            var, var_val = fixed_vars[0]
            if diff_var is not None and diff_var != var_val:
                raise ValueError(f"{cond_lhs} differentiates in the wrong variable")

        if var_val.is_infinite or unknown_val.is_infinite:
            raise NotImplementedError(f"we can't handle conditions at infinity yet; received {cond_lhs} = {unknown_val}")
        if base.func != unknown.func:
            raise ValueError(f"{cond_lhs} is not a condition on {unknown.func}")
        if unknown_val.has(var):
            raise ValueError(f"{cond_lhs} fixes {var}, so the resulting value {unknown_val} cannot depend on {var}")
        return cls(var, var_val, unknown_val, diff)

    def eval(self, expr):
        """
        Substitutes the given expression into the condition
        as its unknown, returning an unevaluated ``Eq``.

        """
        lhs = expr.diff(self.var, self.diff).subs(self.var, self.var_val)
        return Eq(lhs, self.unknown_val, evaluate=False)
