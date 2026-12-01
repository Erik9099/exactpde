"""Parsing and well-posedness checks for PDE problems with conditions."""
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass

from sympy.simplify import simplify  # type: ignore
from sympy.core import S
from sympy.core.function import Function, expand, AppliedUndef
from sympy.core.symbol import Dummy
from sympy.functions.elementary.complexes import conjugate, re
from sympy.functions.elementary.miscellaneous import Max, Min
from sympy.sets.sets import Interval
from sympy.logic.boolalg import And

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from sympy.core.expr import Expr

from exactpde.conditions import _Cond


@dataclass
class _BVP(ABC):
    """
    Virtual interface for parsing and storing a boundary-value problem.
    The PDE is classified into Elliptic, Hyperbolic, or Parabolic [1]_, and
    missing conditions are filled in appropriately.

    Implements ``check_conditions`` in each subclass corresponding to a distinct
    PDE category, defined in ``classify``. Subclasses require different
    arrangements of conditions (boundary or initial) for well-posedness [2]_.

    References
    ==========

    .. [1] V. Ivrii, Partial Differential Equations, University of Toronto,
           2026, Section 1.3.2 and Appendix 1.B.1, pp. 10, 22.
    .. [2] V. Ivrii, Partial Differential Equations, University of Toronto,
           2026, Section 1.2.2, p. 9.

    """
    unknown: Function
    pde: Expr
    coeffs: dict
    conds: dict
    domains: dict

    def validity_domain(self):
        """
        Returns the combined domain of validity, eg. `a <= x <= b, t >= t0`.

        """
        return And(*[
            relation
            for var, interval in self.domains.items()
            for relation in And.make_args(interval.as_relational(var))
            if not relation.has(S.Infinity, S.NegativeInfinity)],
        )

    @classmethod
    def from_input(cls, pde, unknown, conditions=None, solvefun=None):
        """
        Parses the input into a ``_BVP`` object, using the
        subclass determined by the PDE's classification.

        The optional ``solvefun`` is the base name for the
        arbitrary functions used to fill in missing conditions.
        Uses ``F1``, ``F2``, ... by default.

        """
        cls.check_variables(unknown)
        coeffs = cls.find_coefficients(pde, unknown)
        orders = cls.check_derivative_orders(coeffs, unknown)
        pde_class = cls.classify(coeffs)

        solvefun = solvefun or Function("F")
        taken_function_names = {
            fun.func.__name__
            for expr in (pde, *map(S, (conditions or {}).values()))
            for fun in expr.atoms(AppliedUndef)
        }

        def new_func():
            index = 1
            while f"{solvefun.__name__}{index}" in taken_function_names:
                index += 1
            name = f"{solvefun.__name__}{index}"
            taken_function_names.add(name)
            return Function(name)

        conds, domains = pde_class.parse_conds(orders, coeffs, unknown, conditions, new_func)
        return pde_class(unknown, pde, coeffs, conds, domains)

    @staticmethod
    def check_variables(unknown):
        """
        Confirms the unknown is in exactly two continuous variables.

        """
        assert len(unknown.args) == 2, f"expected exactly 2 independent variables, received {unknown}"

        for var in unknown.args:
            if var.is_Symbol is False:
                raise ValueError(f"{unknown} must be applied to plain symbols, not {var}")
            if var.is_rational:
                raise ValueError(f"{var} must be a continuous variable")
            if var.is_real is False:
                raise NotImplementedError(f"we can't handle complex variables yet; received {var}")

    @staticmethod
    def find_coefficients(pde_expr, unknown):
        """
        Parses and returns a dictionary mapping each term's
        string representation to its coefficient:
            "u_xx", "u_xy", "u_yy", "u_x", "u_y", "u", "c"
        , where "c" is the source term.

        Simplifies the leading coefficients by attempting to
        eliminate a shared complex factor.

        Raises ``NotImplementedError`` if:
            - the expression is nonlinear
            - the expression has variable coefficients
            - the leading term coefficients are complex
              beyond a common factor

        """
        x, y = unknown.args
        terms = {
            "u_xx": unknown.diff(x, 2),
            "u_xy": unknown.diff(x, y),
            "u_yy": unknown.diff(y, 2),
            "u_x": unknown.diff(x),
            "u_y": unknown.diff(y),
            "u": unknown,
        }

        coeffs = {name: expand(pde_expr).coeff(term) for name, term in terms.items()}
        coeffs["c"] = expand(
            pde_expr - sum(coeffs[n] * term for n, term in terms.items())
        )

        if any(coeff.has(unknown.func) for coeff in coeffs.values()):
            raise NotImplementedError(f"we can't handle PDEs that aren't linear in {unknown} yet; received {pde_expr} = 0")
        if any(coeff.has(x, y) for name, coeff in coeffs.items() if name != "c"):
            raise NotImplementedError(f"we can't handle PDEs with non-constant coefficients yet; received {pde_expr} = 0")

        leading_terms = ["u_xx", "u_yy", "u_xy"]
        complex_leading_terms = [coeffs[term] for term in leading_terms if coeffs[term].is_real is False]
        if complex_leading_terms:
            coeffs = {name: simplify(coeff * conjugate(complex_leading_terms[0])) for name, coeff in coeffs.items()}
            if any(coeffs[term].is_real is False for term in leading_terms):
                raise NotImplementedError("second-order coefficients must be real, up to a common factor")
        return coeffs

    @staticmethod
    def check_derivative_orders(coeffs, unknown):
        """
        Returns a dictionary mapping each variable to its highest derivative
        order in ``unknown``.

        Raises ``ValueError`` if either variable has zero order.
        Raises ``NotImplementedError`` if neither variable is second order.

        """
        x, y = unknown.args
        x_order = (
            2 if coeffs["u_xx"] != 0
            else 1 if (coeffs["u_x"] != 0 or coeffs["u_xy"] != 0)
            else 0
        )
        y_order = (
            2 if coeffs["u_yy"] != 0
            else 1 if (coeffs["u_y"] != 0 or coeffs["u_xy"] != 0)
            else 0
        )

        if x_order == 0 or y_order == 0:
            raise ValueError("expected a PDE, received an ODE")
        if x_order < 2 and y_order < 2:
            raise NotImplementedError(f"we can't handle PDEs without a second derivative in {x} or {y} yet")
        return {x: x_order, y: y_order}

    @staticmethod
    def classify(coeffs):
        """
        Classifies the PDE into Parabolic, Hyperbolic, or Elliptic,
        returning the corresponding ``BVP`` subclass.

        Raises a ``ValueError`` if classification fails.

        """
        discriminant = simplify(coeffs["u_xy"] ** 2 - 4 * coeffs["u_xx"] * coeffs["u_yy"])
        if discriminant.is_zero:
            return _ParabolicBVP
        if discriminant.is_nonnegative:
            return _HyperbolicBVP
        if discriminant.is_nonpositive:
            return _EllipticBVP
        raise ValueError(f"we can't classify the PDE, since the sign of its discriminant {discriminant} is unknown; declare the coefficients' signs")

    @staticmethod
    @abstractmethod
    def check_conditions(conds, orders, coeffs, unknown, new_func):
        """
        Checks if the given condition types (initial or boundary) are
        valid for the subclass, fills in missing conditions, and
        returns ``(conds, domains)``: the conditions and each
        variable's domain of validity.

        Raises a ``ValueError`` when the condition arrangement
        would make the problem ill-posed.

        """

    @classmethod
    def parse_conds(cls, orders, coeffs, unknown, conditions, new_func):
        """
        Parses and sorts the conditions by variable, returning the
        conditions and domains via dispatch to ``check_conditions``.

        Raises ``ValueError`` if any variable receives too many conditions,
        or invalid conditions.

        """
        parsed = [_Cond.parse(lhs, S(val), unknown) for lhs, val in (conditions or {}).items()]
        conds = {var: tuple(c for c in parsed if c.var == var) for var in unknown.args}

        for var in unknown.args:
            if len(conds[var]) > orders[var]:
                raise ValueError(f"too many conditions in {var}: at most {orders[var]} allowed, received {[cond.eval(unknown) for cond in conds[var]]}")
            if any(cond.diff >= orders[var] for cond in conds[var]):
                raise ValueError(f"conditions in {var} may only fix derivatives of order below {orders[var]}, as higher ones are already determined by the PDE")

        return cls.check_conditions(conds, orders, coeffs, unknown, new_func)

    @staticmethod
    def fill_bcs(var_conds, var, other_var, new_func):
        """
        Fills in the missing conditions for this variable with boundary
        conditions (i.e. conditions at different points ``x0`` and ``x0 + L``).

        The new conditions take an arbitrary function of the other
        variable, hence they don't constrain the problem.

        """
        if len(var_conds) == 2:
            return var_conds

        L = Dummy("L", positive=True)  # arbitrary length

        if len(var_conds) == 1:
            x0 = var_conds[0].var_val
            return var_conds + (_Cond(var, x0 + L, new_func()(other_var)),)

        x0 = S.Zero
        return (
            _Cond(var, x0, new_func()(other_var)),
            _Cond(var, x0 + L, new_func()(other_var)),
        )

    @staticmethod
    def fill_ics(var_conds, var_order, var, other_var, new_func):
        """
        Fills in the missing conditions for this variable with
        initial conditions (i.e. conditions at the same point ``t0``).

        The new conditions take an arbitrary function of the other
        variable, hence they don't constrain the problem.

        """
        diffs = [cond.diff for cond in var_conds]
        t0 = var_conds[0].var_val if var_conds else S.Zero

        return var_conds + tuple(
            _Cond(var, t0, new_func()(other_var), k)
            for k in range(var_order)
            if k not in diffs
        )

    @staticmethod
    def can_be_spatial(var_conds):
        """
        Checks if an independent variable could be spatial;
        any variable with zero or one conditions passes since
        we can always add a second condition at another point.

        Only rejects variables that already have two conditions
        at the same point (i.e. initial conditions).

        """
        return len(var_conds) == len({cond.var_val for cond in var_conds})

    @staticmethod
    def parse_interval(var_conds, direction=S.Zero):
        """
        Determines the interval of validity for an independent variable by
        using its conditions as well as the optional ``direction``.
        The `direction` determines whether a single-point condition pair
        hold above or below that point. The default ``S.Zero`` means
        the conditions hold for all real numbers.

        Raises a ``ValueError`` if it fails to determine the interval.

        """
        fixed_points = {cond.var_val for cond in var_conds}
        if len(fixed_points) == 2:
            start, end = Min(*fixed_points), Max(*fixed_points)
            if isinstance(start, Min):
                raise ValueError(f"we can't order the points {fixed_points}")
            return Interval(start, end)

        (start,) = fixed_points
        if direction.is_zero:
            return Interval(-S.Infinity, S.Infinity)
        if direction.is_nonnegative:
            return Interval(start, S.Infinity)
        if direction.is_nonpositive:
            return Interval(-S.Infinity, start)
        raise ValueError(f"we can't tell the sign of {direction}, which decides whether the solution holds above or below {start}; declare the coefficients' signs")

class _EllipticBVP(_BVP):
    """
    A BVP whose PDE is elliptic: `B^2 < 4AC`, like
    the Laplace PDE.

    Well-posedness requires that both variables take
    boundary conditions.

    """
    @staticmethod
    def check_conditions(conds, orders, coeffs, unknown, new_func):
        """
        Fills in missing conditions appropriately, and returns
        the completed conditions as well as each variable's domain
        of validity.

        Raises a ``ValueError`` for ill-posed condition arrangements.

        """
        x, y = unknown.args
        domains = {}
        for var, other_var in ((x, y), (y, x)):
            if not _BVP.can_be_spatial(conds[var]):
                raise ValueError(f"elliptic PDEs cannot accept multiple conditions fixing {var} at a single point; received {[cond.eval(unknown) for cond in conds[var]]}")

            conds[var] = _BVP.fill_bcs(conds[var], var, other_var, new_func)
            domains[var] = _BVP.parse_interval(conds[var])

        if coeffs["u"].is_zero and all(cond.diff > 0 for var_conds in conds.values() for cond in var_conds):
            raise ValueError("every condition fixes a derivative and the PDE has no u term, so any constant can be added to a solution, and one exists only if the data's net flux is zero")
        return conds, domains


class _ParabolicBVP(_BVP):
    """
    A BVP whose PDE is parabolic: `B^2 = 4AC`, like
    the Heat PDE.

    Well-posedness requires that the second-order variable
    take boundary conditions.

    """
    @staticmethod
    def check_conditions(conds, orders, coeffs, unknown, new_func):
        """
        Fills in missing conditions appropriately, and returns
        the completed conditions as well as each variable's domain
        of validity.

        Raises a ``ValueError`` for ill-posed condition arrangements.
        Raises a ``NotImplementedError`` for a mixed derivative term.

        """
        if coeffs["u_xy"] != 0: # means that coeffs["u_yy"] != 0 too
            raise NotImplementedError("we can't handle parabolic PDEs with a mixed derivative yet")

        (space_var,) = [var for var in conds if orders[var] == 2]
        (time_var,) = [var for var in conds if orders[var] == 1]

        if not _BVP.can_be_spatial(conds[space_var]):
            raise ValueError(f"parabolic PDEs cannot accept multiple conditions fixing the spatial variable {space_var} at a single point")

        conds[space_var] = _BVP.fill_bcs(conds[space_var], space_var, time_var, new_func)
        conds[time_var] = _BVP.fill_ics(conds[time_var], orders[time_var], time_var, space_var, new_func,)

        x, y = unknown.args
        time_coeff, space_coeff = (
            (coeffs["u_y"], coeffs["u_xx"]) if space_var == x
            else (coeffs["u_x"], coeffs["u_yy"])
        )
        direction = re(simplify(-space_coeff / time_coeff))
        return conds, {space_var: _BVP.parse_interval(conds[space_var]), time_var: _BVP.parse_interval(conds[time_var], direction)}

class _HyperbolicBVP(_BVP):
    """
    A BVP whose PDE is hyperbolic: `B^2 > 4AC`, like
    the Wave PDE.

    Well-posedness depends on the sign of `AC`:
        `AC < 0`: the usual case, one variable takes
            boundary conditions, the other takes
            initial conditions, and the solution holds
            for all real t (time).

        `AC >= 0`: only possible with a nonzero mixed term `B`;
            both variables take initial conditions, and the
            solution holds for one quadrant.

    """
    @staticmethod
    def check_conditions(conds, orders, coeffs, unknown, new_func):
        """
        Fills in missing conditions appropriately, and returns
        the completed conditions as well as each variable's domain
        of validity.

        Raises a ``ValueError`` for ill-posed condition arrangements,
        including when either variable can be the spatial one and so
        we cannot distinguish between them.

        """
        x, y = unknown.args
        space_vars = [var for var in conds if len({c.var_val for c in conds[var]}) == 2]

        # both wave speeds share a sign, so x behaves like a second time variable
        if (coeffs["u_xx"] * coeffs["u_yy"]).is_nonnegative:
            if space_vars:
                raise ValueError(f"conditions at two points in {space_vars[0]} overlap: when both wave speeds have the same sign, each variable must behave like a time, taking both its conditions at a single point")

            for var, other_var in ((x, y), (y, x)):
                conds[var] = _BVP.fill_ics(conds[var], orders[var], var, other_var, new_func)
            return conds, {
                x: _BVP.parse_interval(conds[x], coeffs["u_xy"] * (coeffs["u_xx"] + coeffs["u_yy"])),
                y: _BVP.parse_interval(conds[y], S.One),  # convention: y >= y0; the mirrored quadrant is equally valid
            }

        if len(space_vars) == 2:
            raise ValueError(f"conditions at two points in both {x} and {y} can resonate, leaving no solutions or infinitely many")
        if not space_vars:
            space_vars = [var for var, var_conds in conds.items() if _BVP.can_be_spatial(var_conds)]
            if not space_vars:
                raise ValueError(f"conditions at a single point in both {x} and {y} overdetermine the problem")
            if len(space_vars) == 2:
                raise ValueError(f"we can't tell which variable is spatial; give two conditions in either {x} or {y}")

        (space_var,) = space_vars
        (time_var,) = (var for var in conds if var != space_var)

        conds[space_var] = _BVP.fill_bcs(conds[space_var], space_var, time_var, new_func)
        conds[time_var] = _BVP.fill_ics(conds[time_var], orders[time_var], time_var, space_var, new_func)

        return conds, {space_var: _BVP.parse_interval(conds[space_var]), time_var: _BVP.parse_interval(conds[time_var])}
