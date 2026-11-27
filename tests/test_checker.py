"""Tests for checkpdesol: correct solutions pass, broken ones fail."""
import time

import pytest
from sympy import Eq, Function, I, Limit, Piecewise, Sum, exp, oo, pi, sin, symbols
from sympy.solvers.pde import checkpdesol as sympy_checkpdesol

from exactpde import checkpdesol, pdsolve

x, y, t = symbols("x y t")
L, c = symbols("L c", positive=True)
u, f = symbols("u f", cls=Function)
heat = Eq(u(x, t).diff(t), c*u(x, t).diff(x, 2))
heat_conds = {u(0, t): 0, u(L, t): 0, u(x, 0): x*(L - x)}


def branch(solution):
    """The expression and region of a pdsolve solution's single Piecewise branch."""
    return solution.rhs.args[0]


def test_without_ics_matches_sympy():
    eq = 2*u(x, y).diff(x) + 3*u(x, y).diff(y) + u(x, y)
    for sol in (pdsolve(eq), Eq(u(x, y), exp(x))):
        assert checkpdesol(eq, sol) == sympy_checkpdesol(eq, sol)


def test_closed_form():
    conds = {u(0, t): 0, u(L, t): 0, u(x, 0): sin(pi*x/L)}
    assert checkpdesol(heat, pdsolve(heat, u(x, t), ics=conds), ics=conds) == (True, [0, 0, 0, 0])
    verdict, residuals = checkpdesol(heat, Eq(u(x, t), exp(-t)*sin(pi*x/L)), ics=conds)
    assert verdict is False and residuals[0] != 0 and residuals[1:] == [0, 0, 0]


def test_series():
    verdict, residuals = checkpdesol(heat, pdsolve(heat, u(x, t), ics=heat_conds), ics=heat_conds)
    assert verdict is True and residuals[:3] == [0, 0, 0] and 0 < residuals[3] < 1e-3


def test_series_with_several_sums():
    eq = u(x, y).diff(x, 2) - u(x, y).diff(y, 2) - 10*u(x, y).diff(y)
    conds = {u(0, y): 0, u(pi, y): 0, u(x, 0): x*(pi - x), u(x, y).diff(y).subs(y, 0): 0}
    sol = pdsolve(eq, u(x, y), ics=conds)
    assert checkpdesol(eq, sol, ics=conds)[0] is True
    expr, region = branch(sol)
    dropped = expr - [term for term in expr.args if isinstance(term, Sum)][0]
    assert checkpdesol(eq, Eq(u(x, y), Piecewise((dropped, region))), ics=conds)[0] is False


def test_unspecified_functions():
    eq = u(x, y).diff(y) - I*u(x, y).diff(x, 2)
    conds = {u(x, y).diff(x).subs(x, 0): 0, u(x, y).diff(x).subs(x, pi): 0}
    assert checkpdesol(eq, pdsolve(eq, u(x, y), ics=conds), ics=conds) == (True, [0, 0, 0])
    eq = Eq(u(x, t).diff(t), (1 + I)*(u(x, t).diff(x, 2) + 2*u(x, t).diff(x)))
    conds = {u(0, t): 0, u(pi, t): 0, u(x, 0): f(x)}
    assert checkpdesol(eq, pdsolve(eq, u(x, t), ics=conds), ics=conds)[0] is True


def test_wrong_series():
    expr, region = branch(pdsolve(heat, u(x, t), ics=heat_conds))
    flipped = Eq(u(x, t), Piecewise((-expr, region)))
    verdict, residuals = checkpdesol(heat, flipped, ics=heat_conds)
    assert verdict is False and residuals[3].has(Sum)
    (series,) = expr.atoms(Sum)
    index = series.limits[0][0]
    perturbed = expr.xreplace({series: Sum(series.function*(1 + 1/index**2), series.limits)})
    assert checkpdesol(heat, Eq(u(x, t), Piecewise((perturbed, region))), ics=heat_conds)[0] is False


def test_domain():
    expr, region = branch(pdsolve(heat, u(x, t), ics=heat_conds))
    # without a domain, the series is checked for t < 0, where it diverges, and outside 0 <= x <= L
    verdict, residuals = checkpdesol(heat, Eq(u(x, t), expr), ics=heat_conds)
    assert verdict is False and residuals[0] == oo
    backwards = Eq(u(x, t), Piecewise((expr, (x >= 0) & (x <= L) & (t <= 0))))
    assert checkpdesol(heat, backwards, ics=heat_conds)[1][0] == oo


def test_conditions_at_infinity():
    laplace = u(x, y).diff(x, 2) + u(x, y).diff(y, 2)
    sol = Eq(u(x, y), exp(-y)*sin(x))
    assert checkpdesol(laplace, sol, ics={u(0, y): 0, Limit(u(x, y), y, oo): 0})[0] is True
    assert checkpdesol(laplace, sol, ics={u(0, y): 0, u(x, oo): 0})[0] is True
    assert checkpdesol(laplace, sol, ics={u(0, y): 0, u(x, oo): 1})[0] is False


def test_undecided_without_time():
    sol = pdsolve(heat, u(x, t), ics=heat_conds)
    assert checkpdesol(heat, sol, ics=heat_conds, timelimit=1e-9) == (None, [None, None, None, None])


def test_timelimit_is_respected():
    eq = Eq(u(x, t).diff(t), (1 + I)*(u(x, t).diff(x, 2) + 2*u(x, t).diff(x)))
    conds = {u(0, t): 0, u(pi, t): 0, u(x, 0): f(x)}
    sol = pdsolve(eq, u(x, t), ics=conds)
    start = time.monotonic()
    checkpdesol(eq, sol, ics=conds, timelimit=0.1)
    assert time.monotonic() - start < 0.5


def test_nonlinear_inhomogeneous_and_variable_coefficients():
    burgers = u(x, t).diff(t) + u(x, t)*u(x, t).diff(x)
    sol = Eq(u(x, t), Piecewise((x/(1 + t), t > -1)))
    assert checkpdesol(burgers, sol, ics={u(x, 0): x}) == (True, [0, 0])
    assert checkpdesol(burgers, Eq(u(x, t), x/(1 + 2*t)), ics={u(x, 0): x})[0] is False

    poisson = u(x, y).diff(x, 2) + u(x, y).diff(y, 2) - 2
    assert checkpdesol(poisson, Eq(u(x, y), x**2), ics={u(0, y): 0}) == (True, [0, 0])

    transport = x*u(x, y).diff(x) - y*u(x, y).diff(y)
    assert checkpdesol(transport, Eq(u(x, y), x*y))[0] is True
    assert checkpdesol(transport, Eq(u(x, y), x + y))[0] is False

    # an inhomogeneous PDE can't be checked term by term, so its series is checked by truncation
    n = symbols("n", integer=True, positive=True)
    forced_heat = u(x, t).diff(t) - u(x, t).diff(x, 2) - sin(x)
    series = Sum(exp(-n**2*t)*sin(n*x)/n**3, (n, 1, oo))
    region = (x >= 0) & (x <= pi) & (t >= 0)
    conds = {u(0, t): 0, u(pi, t): 0}
    assert checkpdesol(forced_heat, Eq(u(x, t), Piecewise((sin(x) + series, region))), ics=conds)[0] is True
    assert checkpdesol(forced_heat, Eq(u(x, t), Piecewise((series, region))), ics=conds)[0] is False


def test_rejected_input():
    with pytest.raises(NotImplementedError):
        checkpdesol(heat, Eq(u(x, t)**2, x), ics=heat_conds, solve_for_func=False)
    with pytest.raises(ValueError):
        checkpdesol(heat, Eq(u(x, t), x), ics={f(0): 0})
