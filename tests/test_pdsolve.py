"""
Tests for ``pdsolve``. Each problem in ``PROBLEMS`` must be solved with a
solution that passes ``checkpdesol``; a few also record the domain their
solution must state. The other tests cover deferring to SymPy without
``ics``, and rejecting problems ``pdsolve`` can't or shouldn't solve.
"""
from dataclasses import dataclass

import pytest
from sympy import (And, Eq, Expr, Function, I, Limit, Piecewise, Rational, Subs, Symbol, cos, exp, oo, pi, sin,
                   symbols)
from sympy.solvers.pde import pdsolve as sympy_pdsolve
from sympy.testing.pytest import raises

from exactpde import checkpdesol, pdsolve

x, y, t = symbols("x y t")
a, b = symbols("a b")
L, H, k, c, r, U0, V0, T, M, beta, v = symbols("L H k c r U0 V0 T M beta v", positive=True)
m = Symbol("m", integer=True)
z = Symbol("z", real=False, complex=True)
u, f, g = symbols("u f g", cls=Function)


@dataclass
class Problem:
    name: str
    pde: Expr               # a PDE, as an expression equal to zero or an Eq
    unknown: Expr
    conditions: dict
    domain: object = None   # the solution's domain, when the test should check it


PROBLEMS = [
    # parabolic
    Problem("heat, Dirichlet, constant data", u(x, t).diff(t) - k*u(x, t).diff(x, 2), u(x, t),
            {u(0, t): 0, u(L, t): 0, u(x, 0): U0}, (x >= 0) & (x <= L) & (t >= 0)),
    Problem("heat, Dirichlet, polynomial data", u(x, t).diff(t) - k*u(x, t).diff(x, 2), u(x, t),
            {u(0, t): 0, u(L, t): 0, u(x, 0): x*(L - x)}),
    Problem("heat, Neumann, cubic data", u(x, t).diff(t) - k*u(x, t).diff(x, 2), u(x, t),
            {u(x, t).diff(x).subs(x, 0): 0, u(x, t).diff(x).subs(x, L): 0, u(x, 0): x**2*(3*L - 2*x)}),
    Problem("heat, Neumann, cos^2 data (finite sum)", u(x, t).diff(t) - k*u(x, t).diff(x, 2), u(x, t),
            {u(x, t).diff(x).subs(x, 0): 0, u(x, t).diff(x).subs(x, L): 0, u(x, 0): cos(pi*x/L)**2}),
    Problem("heat, mixed ends, linear data", u(x, t).diff(t) - k*u(x, t).diff(x, 2), u(x, t),
            {u(0, t): 0, u(x, t).diff(x).subs(x, L): 0, u(x, 0): x}),
    Problem("heat, mixed ends, quadratic data", u(x, t).diff(t) - k*u(x, t).diff(x, 2), u(x, t),
            {u(0, t): 0, u(x, t).diff(x).subs(x, L): 0, u(x, 0): x*(2*L - x)}),
    Problem("heat with decay", u(x, t).diff(t) - k*u(x, t).diff(x, 2) + r*u(x, t), u(x, t),
            {u(0, t): 0, u(L, t): 0, u(x, 0): x*(L - x)}),
    Problem("heat with growth, linear data", u(x, t).diff(t) - k*u(x, t).diff(x, 2) - r*u(x, t), u(x, t),
            {u(0, t): 0, u(L, t): 0, u(x, 0): x}),
    Problem("heat on [L, 2L], one eigenfunction (finite sum)", u(x, t).diff(t) - k*u(x, t).diff(x, 2), u(x, t),
            {u(L, t): 0, u(2*L, t): 0, u(x, 0): sin(pi*x/L)}),
    Problem("heat on [1, 3], polynomial data", u(x, t).diff(t) - k*u(x, t).diff(x, 2), u(x, t),
            {u(1, t): 0, u(3, t): 0, u(x, 0): (x - 1)*(3 - x)}),
    Problem("heat, exponential data", u(x, t).diff(t) - k*u(x, t).diff(x, 2), u(x, t),
            {u(0, t): 0, u(L, t): 0, u(x, 0): exp(x)}),
    Problem("heat, two eigenfunctions with symbolic length", u(x, t).diff(x, 2) - k*u(x, t).diff(t), u(x, t),
            {u(0, t): 0, u(L, t): 0, u(x, 0): sin(pi*x/L) - 2*sin(2*pi*x/L)}),
    Problem("backward heat, data x*sin(pi*x)", u(x, t).diff(x, 2) + k*u(x, t).diff(t), u(x, t),
            {u(0, t): 0, u(1, t): 0, u(x, 0): x*sin(pi*x)}),
    Problem("heat, two eigenfunctions (finite sum)", u(x, t).diff(t) - k*u(x, t).diff(x, 2), u(x, t),
            {u(0, t): 0, u(1, t): 0, u(x, 0): sin(pi*x) + 3*sin(2*pi*x)}),
    Problem("heat, third eigenfunction plus polynomial", u(x, t).diff(t) - k*u(x, t).diff(x, 2), u(x, t),
            {u(0, t): 0, u(1, t): 0, u(x, 0): sin(3*pi*x) + x*(1 - x)}),
    Problem("heat, tenth eigenfunction plus polynomial", u(x, t).diff(t) - k*u(x, t).diff(x, 2), u(x, t),
            {u(0, t): 0, u(1, t): 0, u(x, 0): sin(10*pi*x) + x*(1 - x)}),
    Problem("heat, data x*sin(pi*x)", u(x, t).diff(t) - k*u(x, t).diff(x, 2), u(x, t),
            {u(0, t): 0, u(1, t): 0, u(x, 0): x*sin(pi*x)}),
    Problem("heat, arbitrary data f(x)", u(x, t).diff(t) - k*u(x, t).diff(x, 2), u(x, t),
            {u(0, t): 0, u(L, t): 0, u(x, 0): f(x)}),
    Problem("advection-diffusion, numeric",
            u(x, t).diff(t) - Rational(1, 2)*u(x, t).diff(x, 2) - u(x, t).diff(x), u(x, t),
            {u(0, t): 0, u(1, t): 0, u(x, 0): x*(1 - x)}),
    Problem("advection-diffusion, symbolic, constant data",
            u(x, t).diff(t) - k*u(x, t).diff(x, 2) + v*u(x, t).diff(x), u(x, t),
            {u(0, t): 0, u(L, t): 0, u(x, 0): U0}),
    Problem("Schrodinger", I*u(x, t).diff(t) - u(x, t).diff(x, 2), u(x, t),
            {u(0, t): 0, u(L, t): 0, u(x, 0): x*(L - x)}),
    Problem("backward heat", u(x, t).diff(t) + k*u(x, t).diff(x, 2), u(x, t),
            {u(0, t): 0, u(L, t): 0, u(x, 0): x*(L - x)}, (x >= 0) & (x <= L) & (t <= 0)),
    Problem("parabolic, complex diffusivity and drift, arbitrary data",
            Eq(u(x, t).diff(t), (1 + I)*(u(x, t).diff(x, 2) + 2*u(x, t).diff(x))), u(x, t),
            {u(0, t): 0, u(pi, t): 0, u(x, 0): f(x)}, (x >= 0) & (x <= pi) & (t >= 0)),
    Problem("Schrodinger, missing initial condition", u(x, y).diff(y) - I*u(x, y).diff(x, 2), u(x, y),
            {u(x, y).diff(x).subs(x, 0): 0, u(x, y).diff(x).subs(x, pi): 0}),

    # hyperbolic
    Problem("wave, struck with constant velocity", u(x, t).diff(t, 2) - c**2*u(x, t).diff(x, 2), u(x, t),
            {u(0, t): 0, u(L, t): 0, u(x, 0): 0, u(x, t).diff(t).subs(t, 0): V0}, (x >= 0) & (x <= L)),
    Problem("wave, plucked and pushed", u(x, t).diff(t, 2) - c**2*u(x, t).diff(x, 2), u(x, t),
            {u(0, t): 0, u(L, t): 0, u(x, 0): x*(L - x), u(x, t).diff(t).subs(t, 0): sin(pi*x/L)}),
    Problem("wave, plucked at the midpoint (triangle)", u(x, t).diff(t, 2) - c**2*u(x, t).diff(x, 2), u(x, t),
            {u(0, t): 0, u(L, t): 0, u(x, 0): Piecewise((x, x <= L/2), (L - x, True)),
             u(x, t).diff(t).subs(t, 0): 0}),
    Problem("wave, conditions at t = T", u(x, t).diff(t, 2) - c**2*u(x, t).diff(x, 2), u(x, t),
            {u(0, t): 0, u(L, t): 0, u(x, T): x*(L - x), u(x, t).diff(t).subs(t, T): 0}),
    Problem("wave, mixed ends", u(x, t).diff(t, 2) - c**2*u(x, t).diff(x, 2), u(x, t),
            {u(0, t): 0, u(x, t).diff(x).subs(x, L): 0, u(x, 0): x*(2*L - x), u(x, t).diff(t).subs(t, 0): 0}),
    Problem("wave, mixed ends, missing initial conditions", Eq(u(x, t).diff(t, 2), c**2*u(x, t).diff(x, 2)), u(x, t),
            {u(0, t): 0, u(x, t).diff(x).subs(x, L): 0}),
    Problem("wave, arbitrary position f(x) and velocity g(x)", u(x, t).diff(t, 2) - c**2*u(x, t).diff(x, 2), u(x, t),
            {u(0, t): 0, u(L, t): 0, u(x, 0): f(x), u(x, t).diff(t).subs(t, 0): g(x)}),
    Problem("Klein-Gordon, symbolic, linear data", u(x, t).diff(t, 2) - c**2*u(x, t).diff(x, 2) + M**2*u(x, t), u(x, t),
            {u(0, t): 0, u(L, t): 0, u(x, 0): x, u(x, t).diff(t).subs(t, 0): 0}),
    Problem("Klein-Gordon, numeric", u(x, t).diff(t, 2) - 4*u(x, t).diff(x, 2) + 9*u(x, t), u(x, t),
            {u(0, t): 0, u(1, t): 0, u(x, 0): x*(1 - x), u(x, t).diff(t).subs(t, 0): sin(pi*x)}),
    Problem("damped wave, light damping", u(x, t).diff(t, 2) + u(x, t).diff(t) - u(x, t).diff(x, 2), u(x, t),
            {u(0, t): 0, u(pi, t): 0, u(x, 0): x*(pi - x), u(x, t).diff(t).subs(t, 0): 0}),
    Problem("damped wave, repeated root at n = 1", u(x, t).diff(t, 2) + 2*u(x, t).diff(t) - u(x, t).diff(x, 2), u(x, t),
            {u(0, t): 0, u(pi, t): 0, u(x, 0): x*(pi - x), u(x, t).diff(t).subs(t, 0): 0}),
    Problem("damped wave, repeated root at n = 1, data sin(x) (single term)",
            u(x, t).diff(t, 2) + 2*u(x, t).diff(t) - u(x, t).diff(x, 2), u(x, t),
            {u(0, t): 0, u(pi, t): 0, u(x, 0): sin(x), u(x, t).diff(t).subs(t, 0): 0}),
    Problem("damped wave, repeated root at n = 1, linear velocity",
            u(x, t).diff(t, 2) + 2*u(x, t).diff(t) - u(x, t).diff(x, 2), u(x, t),
            {u(0, t): 0, u(pi, t): 0, u(x, 0): 0, u(x, t).diff(t).subs(t, 0): x}),
    Problem("damped wave, repeated root at n = 5",
            u(x, t).diff(t, 2) + 10*u(x, t).diff(t) - u(x, t).diff(x, 2), u(x, t),
            {u(0, t): 0, u(pi, t): 0, u(x, 0): x*(pi - x), u(x, t).diff(t).subs(t, 0): 0}),
    Problem("damped wave, three ranges of n", u(x, y).diff(x, 2) - u(x, y).diff(y, 2) - 10*u(x, y).diff(y), u(x, y),
            {u(0, y): 0, u(pi, y): 0, u(x, 0): x*(pi - x), u(x, y).diff(y).subs(y, 0): 0}),
    Problem("damped wave, symbolic damping",
            u(x, t).diff(t, 2) + 2*beta*u(x, t).diff(t) - c**2*u(x, t).diff(x, 2), u(x, t),
            {u(0, t): 0, u(L, t): 0, u(x, 0): sin(3*pi*x/L), u(x, t).diff(t).subs(t, 0): 0}),
    Problem("damped wave, numeric, polynomial position and eigenfunction velocity",
            u(x, t).diff(t, 2) + 3*u(x, t).diff(t) - 4*u(x, t).diff(x, 2), u(x, t),
            {u(0, t): 0, u(1, t): 0, u(x, 0): x*(1 - x), u(x, t).diff(t).subs(t, 0): sin(pi*x)}),
    Problem("damped wave with complex drift",
            Eq(u(x, t).diff(t, 2) + 2*u(x, t).diff(t), u(x, t).diff(x, 2) + 2*I*u(x, t).diff(x)), u(x, t),
            {u(0, t): 0, u(pi, t): 0, u(x, 0): exp(-I*x)*sin(2*x), u(x, t).diff(t).subs(t, 0): 0},
            (x >= 0) & (x <= pi)),

    # elliptic
    Problem("Laplace, data on the bottom", u(x, y).diff(x, 2) + u(x, y).diff(y, 2), u(x, y),
            {u(0, y): 0, u(L, y): 0, u(x, 0): x*(L - x), u(x, H): 0},
            (x >= 0) & (x <= L) & (y >= 0) & (y <= H)),
    Problem("Laplace, data on the top and bottom", u(x, y).diff(x, 2) + u(x, y).diff(y, 2), u(x, y),
            {u(0, y): 0, u(L, y): 0, u(x, 0): x*(L - x), u(x, H): x**2*(L - x)}),
    Problem("Laplace, constant bottom and eigenfunction top", u(x, y).diff(x, 2) + u(x, y).diff(y, 2), u(x, y),
            {u(0, y): 0, u(L, y): 0, u(x, 0): U0, u(x, H): sin(pi*x/L)}),
    Problem("Laplace, insulated sides, data on the top", u(x, y).diff(x, 2) + u(x, y).diff(y, 2), u(x, y),
            {u(x, y).diff(x).subs(x, 0): 0, u(x, y).diff(x).subs(x, L): 0, u(x, 0): 0, u(x, H): x}),
    Problem("Laplace, insulated sides, data on the bottom", u(x, y).diff(x, 2) + u(x, y).diff(y, 2), u(x, y),
            {u(x, y).diff(x).subs(x, 0): 0, u(x, y).diff(x).subs(x, L): 0, u(x, 0): x**2*(3*L - 2*x), u(x, H): 0}),
    Problem("Laplace, insulated top", u(x, y).diff(x, 2) + u(x, y).diff(y, 2), u(x, y),
            {u(0, y): 0, u(L, y): 0, u(x, 0): U0, u(x, y).diff(y).subs(y, H): 0}),
    Problem("Laplace, flux through the top", u(x, y).diff(x, 2) + u(x, y).diff(y, 2), u(x, y),
            {u(0, y): 0, u(L, y): 0, u(x, 0): 0, u(x, y).diff(y).subs(y, H): x*(L - x)}),
    Problem("Laplace, shifted rectangle with symbolic corners", u(x, y).diff(x, 2) + u(x, y).diff(y, 2), u(x, y),
            {u(a, y): 0, u(a + L, y): 0, u(x, b): 1, u(x, y).diff(y).subs(y, b + H): 0},
            (x >= a) & (x <= a + L) & (y >= b) & (y <= b + H)),
    Problem("screened Laplace", u(x, y).diff(x, 2) + u(x, y).diff(y, 2) - k**2*u(x, y), u(x, y),
            {u(0, y): 0, u(L, y): 0, u(x, 0): x*(L - x), u(x, H): 0}),
    Problem("Helmholtz below resonance", u(x, y).diff(x, 2) + u(x, y).diff(y, 2) + pi**2/18*u(x, y), u(x, y),
            {u(0, y): 0, u(3, y): 0, u(x, 0): x*(3 - x), u(x, 3): 0}),
    Problem("Laplace on an interval of length pi", u(x, y).diff(x, 2) + u(x, y).diff(y, 2), u(x, y),
            {u(0, y): 0, u(pi, y): 0, u(x, 0): x*(pi - x), u(x, 1): 0}),
    Problem("elliptic with a first-order y term",
            u(x, y).diff(x, 2) + u(x, y).diff(y, 2) + 2*beta*u(x, y).diff(y), u(x, y),
            {u(0, y): 0, u(L, y): 0, u(x, 0): U0, u(x, H): 0}),
    Problem("Laplace, arbitrary data f(x) on the bottom", u(x, y).diff(x, 2) + u(x, y).diff(y, 2), u(x, y),
            {u(0, y): 0, u(L, y): 0, u(x, 0): f(x), u(x, H): 0}),
    Problem("elliptic, complex first-order term and a u term",
            u(x, y).diff(x, 2) + u(x, y).diff(y, 2) + 2*u(x, y).diff(x) + 2*I*u(x, y).diff(y) + 3*u(x, y), u(x, y),
            {u(0, y): 0, u(pi, y): 0, u(x, 0): exp(-x)*sin(x), u(x, 1): 0}),
]


@pytest.mark.parametrize("problem", PROBLEMS, ids=lambda problem: problem.name)
def test_round_trip(problem):
    solution = pdsolve(problem.pde, problem.unknown, ics=problem.conditions)
    verdict, residuals = checkpdesol(problem.pde, solution, ics=problem.conditions)
    assert verdict is True, f"residuals: {residuals}"
    if problem.domain is not None:
        canonical = lambda condition: {part.canonical for part in And.make_args(condition)}
        assert canonical(solution.rhs.args[0][1]) == canonical(problem.domain)


def test_without_ics_defers_to_sympy():
    assert pdsolve(2*f(x, y).diff(x) + 3*f(x, y).diff(y) + f(x, y)) == sympy_pdsolve(
        2*f(x, y).diff(x) + 3*f(x, y).diff(y) + f(x, y))


def test_pde_2nd_linear_constant_coeff_separable_value_errors():
    u_x, u_y = u(x, y).diff(x), u(x, y).diff(y)
    u_xx, u_yy, u_xy = u_x.diff(x), u_y.diff(y), u_x.diff(y)

    # confirm no errors
    pdsolve(u_xx - k*u_y, u(x, y), ics={u(0, y): 0, u(L, y): 0, u(x, 0): a})
    pdsolve(u_xx - k*u_yy, u(x, y), ics={u(0, y): 0, u(L, y): 0, u(x, 0): a, u_y.subs(y, 0): g(x)})
    pdsolve(u_xx + u_yy + u(x, y), u(x, y), ics={u(0, y): 0, u(L, y): 0, u(x, 0): a, u(x, H): g(x)})


    # Invalid Individual Condition
    two_fixed_vars = {u(0, y): 0, u(L, y): 0, u(0, 0): a}
    raises(ValueError, lambda: pdsolve(u_xx - k*u_y, u(x, y), ics=two_fixed_vars))

    two_fixed_vars_subs = {u(0, y): 0, u(L, y): 0, Subs(u(x, y), (x, y), (0, 0)): a}
    raises(ValueError, lambda: pdsolve(u_xx - k*u_y, u(x, y), ics=two_fixed_vars_subs))

    nonlinear = {u(0, y): 0, u(L, y): 0, Subs(u(x, y)**2, y, 0): a}
    raises(ValueError, lambda: pdsolve(u_xx - k*u_y, u(x, y), ics=nonlinear))

    wrong_diff = {u(0, y): 0, u(L, y): 0, u_x.subs(y, 0): a}
    raises(ValueError, lambda: pdsolve(u_xx - k*u_y, u(x, y), ics=wrong_diff))

    mixed_derivative_numeric = {u(0, y): 0, u(L, y): 0, u_xy.subs(y, 0): a}
    raises(ValueError, lambda: pdsolve(u_xx - k*u_y, u(x, y), ics=mixed_derivative_numeric))

    mixed_derivative_symbolic = {u(0, y): 0, u(L, y): 0, u_xy.subs(y, H): a}
    raises(ValueError, lambda: pdsolve(u_xx - k*u_y, u(x, y), ics=mixed_derivative_symbolic))

    different_function = {u(0, y): 0, u(L, y): 0, f(x, 0): a}
    raises(ValueError, lambda: pdsolve(u_xx - k*u_y, u(x, y), ics=different_function))

    fixed_variable_value = {u(0, y): 0, u(L, y): 0, u(x, 0): y}
    raises(ValueError, lambda: pdsolve(u_xx - k*u_y, u(x, y), ics=fixed_variable_value))


    # Invalid Variable/Coefficient
    discrete_variable = u(m, y).diff(m, 2) - k*u(m, y).diff(y)
    discrete_variable_conds = {u(0, y): 0, u(L, y): 0, u(m, 0): a}
    raises(ValueError, lambda: pdsolve(discrete_variable, u(m, y), ics=discrete_variable_conds))

    ode_in_disguise = u_xx + u(x, y)
    raises(ValueError, lambda: pdsolve(ode_in_disguise, u(x, y), ics={u(0, y): 0, u(L, y): 0, u(x, 0): a}))

    ambiguous_coeff_sign = u_xx - a*u_yy # `a` can be pos (wave) or neg (laplace)
    raises(ValueError, lambda: pdsolve(ambiguous_coeff_sign, u(x, y),
                                       ics={u(0, y): 0, u(L, y): 0, u(x, 0): a, u_y.subs(y, 0): g(x)}))


    # Invalid Condition Arrangement
    raises(ValueError, lambda: pdsolve(u_xx - k*u_y, u(x, y),
                                       ics={u(0, y): 0, u(L, y): 0, u(x, 0): a, u_y.subs(y, 0): g(x)}))

    order_too_high = {u(0, y): 0, u(L, y): 0, u_y.subs(y, 0): a}
    raises(ValueError, lambda: pdsolve(u_xx - k*u_y, u(x, y), ics=order_too_high))

    unorderable_points = {u(H, y): 0, u(L, y): 0, u(x, 0): a}
    raises(ValueError, lambda: pdsolve(u_xx - k*u_y, u(x, y), ics=unorderable_points))

    time_direction_unknown = u_xx - a*u_y
    raises(ValueError, lambda: pdsolve(time_direction_unknown, u(x, y), ics={u(0, y): 0, u(L, y): 0, u(x, 0): a}))


    # Invalid Arrangements by PDE Type
    raises(ValueError, lambda: pdsolve(u_xx - k*u_yy, u(x, y),
                                       ics={u(0, y): 0, u(L, y): 0, u(x, 0): a, u(x, H): g(x)}))
    raises(ValueError, lambda: pdsolve(u_xx + u_yy + u(x, y), u(x, y),
                                       ics={u(0, y): 0, u(L, y): 0, u(x, 0): a, u_y.subs(y, 0): g(x)}))

    laplace_all_neumann = {u_x.subs(x, 0): 0, u_x.subs(x, L): 0, u_y.subs(y, 0): 0, u_y.subs(y, H): g(x)}
    raises(ValueError, lambda: pdsolve(u_xx + u_yy, u(x, y), ics=laplace_all_neumann))

    timelike_heat = {u(0, y): 0, u_x.subs(x, 0): 0, u(x, 0): a}
    raises(ValueError, lambda: pdsolve(u_xx - k*u_y, u(x, y), ics=timelike_heat))

    hyperbolic_needing_two_timelike = u_xx + u_yy + 3*u_xy
    raises(ValueError, lambda: pdsolve(hyperbolic_needing_two_timelike, u(x, y),
                                       ics={u(0, y): 0, u(L, y): 0, u(x, 0): a, u_y.subs(y, 0): g(x)}))

    timelike_wave = {u(0, y): 0, u_x.subs(x, 0): 0, u(x, 0): a, u_y.subs(y, 0): g(x)}
    raises(ValueError, lambda: pdsolve(u_xx - k*u_yy, u(x, y), ics=timelike_wave))

    insufficient = {u(x, 0): x}
    raises(ValueError, lambda: pdsolve(u_xx - k*u_yy, u(x, y), ics=insufficient))


    # Resonance
    resonant_family = {u(0, y): 0, u(5*pi, y): 0, u(x, 0): a, u(x, 5*pi): 0}
    raises(ValueError, lambda: pdsolve(u_xx + u_yy + u(x, y), u(x, y), ics=resonant_family))

    resonant_neumann = {u(0, y): 0, u(pi, y): 0, u_y.subs(y, 0): sin(x), u_y.subs(y, 1): 0}
    raises(ValueError, lambda: pdsolve(u_xx + u_yy + u(x, y), u(x, y), ics=resonant_neumann))

    resonant_eigenvalue = {u_x.subs(x, 0): 0, u_x.subs(x, pi): 0, u(x, 0): a, u(x, pi): g(x)}
    raises(ValueError, lambda: pdsolve(u_xx + u_yy + u(x, y), u(x, y), ics=resonant_eigenvalue))

    # Should be NotImplementedError
    robin_cond = {u(0, y) + u_x.subs(x, 0): 0, u(L, y): 0, u(x, 0): 1}
    raises(ValueError, lambda: pdsolve(u_xx - k*u_y, u(x, y), ics=robin_cond))


def test_pde_2nd_linear_constant_coeff_separable_not_implemented_errors():
    u_x, u_y = u(x, y).diff(x), u(x, y).diff(y)
    u_xx, u_yy, u_xy = u_x.diff(x), u_y.diff(y), u_x.diff(y)

    periodic_cond = {u(0, y): 0, u(L, y): 0, u(x, 0): u(x, pi)}
    raises(NotImplementedError, lambda: pdsolve(u_xx - k*u_y, u(x, y), ics=periodic_cond))

    limit_cond = {u(0, y): 0, u(L, y): 0, Limit(u(x, y), y, oo): 0}
    raises(NotImplementedError, lambda: pdsolve(u_xx - k*u_y, u(x, y), ics=limit_cond))

    infty_point = {u(0, y): 0, u(L, y): 0, u(x, oo): 0}
    raises(NotImplementedError, lambda: pdsolve(u_xx - k*u_y, u(x, y), ics=infty_point))

    infty_value = {u(0, y): 0, u(L, y): 0, u(x, 0): oo}
    raises(NotImplementedError, lambda: pdsolve(u_xx - k*u_y, u(x, y), ics=infty_value))

    complex_heat = u(z, y).diff(z, 2) - k*u(z, y).diff(y)
    complex_cond = {u(0, y): 0, u(L, y): 0, u(z, 0): 0}
    raises(NotImplementedError, lambda: pdsolve(complex_heat, u(z, y), ics=complex_cond))

    nonlinear = u_xx*u_x + u_yy
    raises(NotImplementedError, lambda: pdsolve(nonlinear, u(x, y), ics={u(0, y): 0, u(L, y): 0}))

    variable_coeffs = u_xx - u_x*u_y
    raises(NotImplementedError, lambda: pdsolve(variable_coeffs, u(x, y), ics={u(0, y): 0, u(L, y): 0}))

    complex_higher_order = I*(u_xx - k*u_y) + (1 + I)*u_yy
    raises(NotImplementedError, lambda: pdsolve(complex_higher_order, u(x, y), ics={u(0, y): 0, u(L, y): 0}))

    first_order = u_xy + u(x, y)
    raises(NotImplementedError, lambda: pdsolve(first_order, u(x, y), ics={u(0, y): 0, u(L, y): 0}))

    parabolic_mixed_term = u_xx + 2*u_xy + u_yy
    raises(NotImplementedError, lambda: pdsolve(parabolic_mixed_term, u(x, y), ics={u(0, y): 0, u(L, y): 0}))

    implicit_eigen_pde = u_xx - k*u_y + u_x
    implicit_eigen_conds = {u(0, y): 0, u_x.subs(x, L): 0, u(x, 0): a}
    raises(NotImplementedError, lambda: pdsolve(implicit_eigen_pde, u(x, y), ics=implicit_eigen_conds))
