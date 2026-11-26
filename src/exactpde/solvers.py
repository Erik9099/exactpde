"""Solvers for parsed PDE problems."""
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace

from sympy.simplify import simplify  # type: ignore
from sympy.core import Add, S
from sympy.core.function import expand
from sympy.core.relational import Eq, Relational
from sympy.core.symbol import Dummy, symbols
from sympy.core.numbers import pi, I
from sympy.core.power import Pow
from sympy.functions import exp
from sympy.integrals.integrals import integrate
from sympy.utilities.iterables import sift
from sympy.concrete.summations import Sum
from sympy.core.exprtools import factor_terms
from sympy.core.mul import Mul
from sympy.functions.elementary.complexes import im, re
from sympy.functions.elementary.miscellaneous import Min, sqrt
from sympy.functions.elementary.piecewise import Piecewise
from sympy.functions.elementary.trigonometric import cos, sin
from sympy.functions.elementary.hyperbolic import cosh, sinh
from sympy.sets.conditionset import ConditionSet
from sympy.sets.fancysets import ImageSet
from sympy.sets.sets import FiniteSet, Interval, Union, Intersection
from sympy.solvers.solveset import linear_eq_to_matrix, solveset
from sympy.solvers.diophantine.diophantine import diophantine
from sympy.polys.polytools import Poly, cancel, factor
from sympy.polys.polyerrors import PolynomialError
from sympy.polys.domains import ZZ, QQ

from exactpde.parser import _BVP, _Cond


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


@dataclass
class _SeparationOfVariables(_BVPSolver):
    """
    Solves the PDE via separation of variables
    and eigenfunction expansion [1]_ [2]_.

    Solution Steps:
        normalize the variables' domains
        find the eigenpairs from the homogeneous boundary conditions
        for each eigenpair, solve the other variable's equation and
            assemble the solution for that eigenpair
        assemble the complete series solution out of the solutions
            for all eigenpairs

    References
    ==========

    .. [1] R. L. Herman, Introduction to Partial Differential Equations, 2015,
        Sections 2.4 and 4.3, pp. 42, 119.
    .. [2] https://en.wikipedia.org/wiki/Separation_of_variables

    """
    def _matches(self):
        """
        Checks if the BVP matches this solution's requirements:
            1. No mixed derivative term.
            2. No source term (inhomogeneous).
            3. A pair of homogeneous boundary conditions.

        If all three pass, the variable with the BCs is
        stored as ``space_var``, and the coefficients
        are swapped so that its come first.

        """
        if not self.bvp.coeffs["u_xy"].is_zero:
            return False
        if not self.bvp.coeffs["c"].is_zero:
            return False

        homogeneous_spatial = [
            var
            for var, var_conds in self.bvp.conds.items()
            if len(var_conds) == 2
            and _BVP.can_be_spatial(var_conds)
            and all(cond.unknown_val.is_zero for cond in var_conds)
        ]
        if not homogeneous_spatial:
            return False

        self.space_var = homogeneous_spatial[0]
        (self.other_var,) = [var for var in self.bvp.conds if var != self.space_var]
        assert (len(self.bvp.unknown.args) == 2), "This solution method expects an unknown with exactly two independent variables."
        if self.space_var == self.bvp.unknown.args[0]:
            self.coeffs = self.bvp.coeffs
        else:
            swap = str.maketrans("xy", "yx")
            self.coeffs = {name.translate(swap): coeff for name, coeff in self.bvp.coeffs.items()}
        return True

    def _solve(self):
        """
        Returns a complete solution to the BVP, wrapped in a
        piecewise giving the domain of validity for the two
        independent variables.

        """
        reverse_subs = self.normalize() # 0 <= x <= L and (0 <= y <= H or (t >= 0 or t <= 0 or -oo < t < oo))
        self.n = Dummy("n", integer=True, positive=True)

        terms = []
        for eigenvalue, eigenfunction in self.find_eigenpairs():
            if len({cond.var_val for cond in self.conds[self.y]}) == 2:
                self.check_resonance(eigenvalue)
            terms.append(self.sol_eigenpair(eigenvalue, eigenfunction))

        return Piecewise((Add(*terms).subs(reverse_subs), self.bvp.validity_domain()))

    def normalize(self):
        """
        Normalizes both variables such that their conditions,
        and therefore their domains of validity, start at zero.
        Stores the new data in ``self``, and returns
        ``reverse_subs``, which is used at the end of the
        solution process to reverse the normalization (eg. x -> x - x0).

        """
        self.x = Dummy(str(self.space_var), real=True)
        self.y = Dummy(str(self.other_var), real=True)

        shifts = {var: Min(*{cond.var_val for cond in var_conds}) for var, var_conds in self.bvp.conds.items()}
        dummies = {self.space_var: self.x, self.other_var: self.y}
        shifted = {var: dummies[var] + shifts[var] for var in dummies}

        self.conds = {
            dummies[var]: tuple(
                _Cond(dummies[var], cond.var_val - shifts[var], cond.unknown_val.subs(shifted), cond.diff)
                for cond in var_conds
            )
            for var, var_conds in self.bvp.conds.items()
        }

        self.domains = {
            dummies[var]: Interval(*(
                    p if p.is_infinite
                    else p - shifts[var]
                    for p in (interval.start, interval.end)
            ))
            for var, interval in self.bvp.domains.items()
        }

        reverse_subs = {dummies[var]: var - shifts[var] for var in dummies}
        return reverse_subs

    def find_eigenpairs(self):
        """
        Computes the eigenvalues and eigenfunctions using
        the boundary conditions and ODE for ``self.x``.

        Uses `lambda = c - b^2 / (4a) - a*mu^2`, where `lambda`
        is the eigenvalue and a,b,c are the coefficients of
        `u_xx`, `u_x`, and `u` respectively. Since `mu` ranges
        across the entire complex plane, this covers all
        possible eigenvalues.

        """
        eigenpairs = []
        a, b = self.coeffs["u_xx"], self.coeffs["u_x"]
        x = self.x

        C1, C2 = symbols("C1 C2", cls=Dummy)
        mu = Dummy("mu")
        lamda = self.coeffs["u"] - b**2 / (4 * a) - a * mu**2

        # Special case: mu = 0
        X_sol = exp(-b * x / (2 * a)) * (C1 + C2 * x)
        BC_matrix, rhs = linear_eq_to_matrix([cond.eval(X_sol) for cond in self.conds[x]], (C1, C2))
        assert (rhs.is_zero_matrix), f"Expected homogeneous boundary conditions, received{rhs}."
        det = expand(BC_matrix.det())
        if det.is_zero is None:
            det = simplify(det)
        if det.is_zero:
            eigenvalue = lamda.subs(mu, S.Zero)
            eigenfunction = self.find_eigenfunction(BC_matrix, X_sol, (C1, C2))
            eigenpairs.append((eigenvalue, eigenfunction))

        # Regular case: mu != 0
        X_sol = exp(-b * x / (2 * a)) * (C1 * cos(mu * x) + C2 * sin(mu * x))
        BC_matrix, _ = linear_eq_to_matrix([cond.eval(X_sol) for cond in self.conds[x]], (C1, C2))
        roots = solveset(Eq(self.strip_nonzero_factors(BC_matrix.det().rewrite(exp)), S.Zero), mu, S.Complexes)

        implicit_roots, explicit_roots = sift(sorted(Union.make_args(roots), key=str), lambda s: isinstance(s, ConditionSet), binary=True)
        if implicit_roots:
            raise NotImplementedError(f"implicit eigenvalue roots are not yet implemented; found {implicit_roots}")

        for mu_n in self.find_mu_values(Union(*explicit_roots)):
            eigenvalue = lamda.subs(mu, mu_n)
            eigenfunction = self.find_eigenfunction(expand(BC_matrix.subs(mu, mu_n)), X_sol.subs(mu, mu_n), (C1, C2))
            eigenpairs.append((eigenvalue, eigenfunction))
        return eigenpairs

    @staticmethod
    def find_eigenfunction(BC_matrix_n, X_n, X_consts):
        """
        Solves for the ``X_n`` constants by using
        the first row of ``BC_matrix_n``.

        """
        p, q = BC_matrix_n.row(0)
        return X_n.subs(dict(zip(X_consts, (q, -p))))

    @staticmethod
    def strip_nonzero_factors(expr):
        """
        Removes nonzero factors from ``expr``, including exponentials.

        """
        return Mul(*[
                factor
                for factor in Mul.make_args(factor_terms(expand(expr)))
                if not (factor.func == exp or (factor.is_number and factor.is_nonzero))
        ])

    def find_mu_values(self, roots):
        """
        Finds all the distinct values of `mu` in the
        finite or infinite set ``roots``.
        Negative values are discarded since `mu^2 = (-mu)^2`.

        """
        mu_values = []

        for s in sorted(Union.make_args(roots), key=str):
            if isinstance(s, FiniteSet):
                for mu_n in s:
                    # Deduplicate roots, since mu**2 = (-mu)**2
                    if (not re(mu_n).is_nonpositive or (re(mu_n).is_zero and not im(mu_n).is_nonpositive)) and -mu_n not in mu_values:
                        mu_values.append(mu_n)

            elif s == S.Integers or s == S.Naturals:
                mu_n = self.n
                mu_values.append(mu_n)

            elif isinstance(s, ImageSet):
                indexes = s.lamda.variables
                assert (len(indexes) == 1), f"Expected exactly one index for a family of eigenvalue roots, received {s}"

                (index,) = indexes
                mu_n = s.lamda.expr

                positive_re = solveset(re(mu_n) > 0, index, s.base_set)
                zero_re = solveset(Eq(re(mu_n), 0), index, s.base_set)
                positive_im = solveset(im(mu_n) > 0, index, s.base_set)
                index_range = Union(positive_re, Intersection(zero_re, positive_im))
                if index_range.is_empty:
                    continue

                if index_range.inf.is_finite:
                    mu_n = mu_n.subs(index, index_range.inf + self.n - 1)
                else:
                    mu_n = mu_n.subs(index, index_range.sup - self.n + 1)
                mu_values.append(mu_n)

            else:
                raise ValueError(f"received unexpected object {s} for an eigenvalue root; expected FiniteSet, ImageSet, or S.Integers")
        return mu_values

    def sol_eigenpair(self, lamda_n, X_n):
        """
        Returns a simplified sum of all `X*Y` terms for the
        given family of eigenvalues ``lamda_n``.

        Splits the infinite sum by unique values of ``n``,
        then calls ``range_sum`` to compute each bounded sum,
        before finally returning the combined result.

        """
        generic_term = self.sol_u(lamda_n, X_n)
        if not lamda_n.has(self.n): # isolated eigenvalue
            return generic_term

        a, b = self.coeffs["u_yy"], self.coeffs["u_y"]
        characteristic_discriminant = b**2 - 4*a*lamda_n
        special_indices = solveset(characteristic_discriminant, self.n, S.Naturals)
        if not isinstance(special_indices, FiniteSet):
            special_indices = S.EmptySet # can't list them (symbolic coefficients), so treat every n as generic

        relation_roots = [solveset(relation.lhs - relation.rhs, self.n, S.Naturals) for relation in generic_term.atoms(Relational)]
        exceptional_indices = Union(special_indices, *[roots for roots in relation_roots if isinstance(roots, FiniteSet)])
        exceptional_terms = [
            self.sol_u(lamda_n.subs(self.n, index), X_n.subs(self.n, index)) if index in special_indices
            else generic_term.subs(self.n, index)
            for index in exceptional_indices
        ]

        range_bounds = sorted(exceptional_indices + {0, S.Infinity})
        range_sums = [self.range_sum(generic_term, range_bounds[i] + 1, range_bounds[i + 1] - 1) for i in range(len(range_bounds) - 1)]
        return Add(*exceptional_terms, *range_sums)

    def range_sum(self, term, start, end):
        """
        Returns a simplified ``Sum`` of ``term`` from ``start`` to ``end``.
        Returns a regular sum if there are only a few (<= 2) terms.
        Then ``end`` can be ``S.Infinity``.

        Simplifies piecewise summands, negative square roots,
        and terms that reduce to zero.

        """
        j = Dummy("j", integer=True, nonnegative=True)
        shifts = [(start + j, self.n - start)]
        if end.is_finite:
            shifts.append((end - j, end - self.n))

        for shift, unshift in shifts:
            shifted_term = term.subs(self.n, shift)
            imaginary_sqrts = {root: (I*sqrt(-root.base))**(2*root.exp) for root in shifted_term.atoms(Pow) if root.exp.is_Rational and root.exp.q == 2 and root.base.is_negative}
            term = shifted_term.xreplace(imaginary_sqrts).subs(j, unshift)

        if term.is_zero:
            return S.Zero

        max_explicit_terms = 2
        if end - start + 1 <= max_explicit_terms:
            return Add(*[term.subs(self.n, index) for index in range(start, end + 1)])

        return Sum(term, (self.n, start, end))

    def sol_u(self, lamda_n, X_n):
        """
        Solves for `u(x, y) = X(x)*Y(y)` using the provided
        eigenfunction ``X_n`` and eigenvalue ``lamda_n``.

        Projects the Y conditions onto the eigenfunction X_n,
        thus obtaining their contribution for that specific n.
        Constructs the matrix equation `Mc = data`, so the
        Y constants are simply `c = M^-1 data`.

        Raises a value error if `|M| = 0` (resonance), since that means
        the equation `Mc = data` either has no solution or infinite ones.

        """
        Y_n, Y_consts = self.sol_Y(lamda_n)
        norm = self.weighted_inner_product(X_n, X_n)
        projected_conds = [replace(cond, unknown_val = factor(cancel(self.weighted_inner_product(cond.unknown_val, X_n) / norm))) for cond in self.conds[self.y]]
        M, data = linear_eq_to_matrix([cond.eval(Y_n) for cond in projected_conds], Y_consts)
        if M.det().is_zero:
            raise ValueError("the conditions are resonant, so there is no solution or infinitely many")
        Y_n = Y_n.subs(dict(zip(Y_consts, M.LUsolve(data))))
        return factor_terms(X_n * Y_n)

    def sol_Y(self, lam):
        """
        Returns a solution to `aY'' + bY' + lamY = 0`, as
        well as a tuple of arbitrary constants, eg. (C3, C4).

        The standard solution is `Y = C3*e^(yr1) + C4*e^(yr2)`,
        but SymPy fails to simplify this in many cases. Instead,
        we use an equivalent basis in ``Y1`` and ``Y2``, and
        construct a specialized solution such that each constant's
        y-function (basis) is zero at one of the two conditions.

        This greatly aids with simplification, and avoids
        ``dsolve`` bugs. A basis being zero at both conditions
        is covered by ``check_resonance``.

        """
        a, b = self.coeffs["u_yy"], self.coeffs["u_y"]
        y = self.y
        C3, C4 = symbols("C3 C4", cls=Dummy)

        if a.is_zero:
            return C3 * exp(-lam * y/b), (C3,)
        assert len(self.conds[y]) == 2, f"Expected 2 conditions in Y, received {self.conds[y]}"

        E = exp(-b*y / (2*a))
        d = b**2 - 4*a*lam
        k = sqrt(d) / (2*a)
        Y1 = E*y if d.is_zero else E*sinh(k*y) / k # Y1(0) = 0, Y1'(0) = 1
        Y2 = E*cosh(k*y) + (b/(2*a)) * Y1 # Y2(0) = 1, Y2'(0) = 0

        basis = []
        for cond in self.conds[y]:
            s = y - cond.var_val
            Y1_s, Y2_s = Y1.subs(y, s), Y2.subs(y, s)
            p, q = cond.eval(Y1_s).lhs, cond.eval(Y2_s).lhs
            B = q * Y1_s - p * Y2_s # cond.eval(B) = 0 at s = 0
            basis.append(B)

        return C3*basis[0] + C4*basis[1], (C3, C4)

    def weighted_inner_product(self, g, h):
        """
        The weighted bilinear inner product [1]_ [2]_ of ``g, h``,
        integrated over ``self.x``'s domain of validity.

        References
        ==========

        .. [1] R. L. Herman, Introduction to Partial Differential Equations,
               2015, Section 4.2, pp. 111.
        .. [2] https://en.wikipedia.org/wiki/Sturm%E2%80%93Liouville_theory

        """
        x = self.x
        limits = (x, self.domains[x].start, self.domains[x].end)
        weight = exp(self.coeffs["u_x"] * x / self.coeffs["u_xx"])
        return integrate(g * h * weight, limits)

    def check_resonance(self, lamda_n):
        """
        Identifies some instances of resonance in the Y-conditions
        of an Elliptic PDE.

        The hardcoded equations are derived from the condition matrix's
        determinant. The equation `Mc = b`, where `M` is the condition matrix,
        `c` is the coefficient vector, and `b` is the condition data, has a
        unique solution for `c` iff the determinant of `M` is nonzero.
        Otherwise, there are either infinite or zero solutions (resonance).

        Uses hardcoded equations in place of computing ``M.det()`` to
        help catch some edge cases where SymPy fails to detect a zero
        determinant. A check on ``M.det()`` already occurs in ``sol_u``.

        Only raises an error if it confirms resonance, undetermined
        cases pass. This includes symbolic coefficients.

        References
        ==========

        .. [1] R. L. Herman, Introduction to Partial Differential Equations,
               2015, Section 4.4, p. 122.
        .. [2] https://en.wikipedia.org/wiki/Fredholm_alternative

        """
        if not lamda_n.has(self.n):
            return

        a, b = self.coeffs["u_yy"], self.coeffs["u_y"]
        H = self.domains[self.y].end
        m = Dummy("m", integer=True, positive=True)
        cond_diffs = {cond.diff for cond in self.conds[self.y]}

        resonance_conditions = []
        if len(cond_diffs) == 1:
            resonance_conditions.append(lamda_n - (b**2 / (4*a) + a * (m*pi/H)**2))
        elif b.is_zero:
            resonance_conditions.append(lamda_n - a * ((m - S.Half)*pi/H)**2)
        else:
            return

        if cond_diffs == {1}: # all Neumann
            zero_root_indices = solveset(lamda_n, self.n, S.Naturals)
            if zero_root_indices != S.EmptySet and isinstance(zero_root_indices, FiniteSet):
                raise ValueError("the conditions are resonant, so there is no solution or infinitely many")

        if any(self.has_positive_integer_solutions(condition, self.n, m) for condition in resonance_conditions):
            raise ValueError("the conditions are resonant, so there is no solution or infinitely many")

    @staticmethod
    def has_positive_integer_solutions(expr, n, m):
        """
        Checks for integer solutions `n, m` to `expr = 0`.
        Returns ``True`` if it can find a solution, ``False`` if
        it can show that there's no valid solution, ``None`` otherwise.
        The integers `n, m` should be declared positive to filter
        out solutions with negative integer values.

        """
        try:
            poly = Poly(expand(expr), n, m)
        except PolynomialError:
            return None

        poly = Poly(expand(expr / poly.LC()), n, m)
        if poly.domain not in (ZZ, QQ):
            return None  # some coefficient is irrational or symbolic beyond a shared factor

        _, integer_poly = poly.clear_denoms()
        return bool(diophantine(integer_poly.as_expr(), syms=(n, m)))
