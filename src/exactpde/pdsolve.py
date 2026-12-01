"""The ``pdsolve`` entry point: SymPy's ``pdsolve``, extended with ``ics``."""
from __future__ import annotations

from sympy.core.function import Function, expand
from sympy.core.relational import Eq, Equality
from sympy.solvers.deutils import _preprocess, ode_order
from sympy.solvers.pde import pdsolve as _sympy_pdsolve

from exactpde.parser import _BVP
from exactpde.solvers.separation import _SeparationOfVariables

_ICS_HINTS = ("default", "2nd_linear_constant_coeff_separable")


def pdsolve(eq, func=None, hint="default", dict=False, solvefun=None, ics=None, **kwargs):
    r"""
    Solves a partial differential equation, optionally with conditions.

    Without ``ics``, this defers to SymPy's own ``pdsolve``, which accepts
    the same ``hint``, ``dict`` and ``solvefun`` arguments.

    With ``ics``, it solves a second order linear constant coefficient PDE
    with initial/boundary conditions, via separation of variables [1]_ [2]_.
    ``ics`` is a dictionary whose keys are the unknown, or one of its
    derivatives, with one variable fixed (e.g. ``u(x0, y)``,
    ``u(x, y).diff(y).subs(y, y0)``).

    Accepts PDEs of the form:

    .. math:: A \frac{\partial^2 u(x, y)}{\partial x^2}
              + C \frac{\partial^2 u(x, y)}{\partial y^2}
              + D \frac{\partial u(x, y)}{\partial x}
              + E \frac{\partial u(x, y)}{\partial y}
              + F u(x,y) = 0

    Subject to conditions on either variable of the form:

    .. math:: \frac{\partial u}{\partial x}(x0, y) = f(y)

    or

    .. math:: u(x0, y) = f(y)

    Requires a pair of homogeneous boundary conditions on
    at least one variable. Missing conditions are filled
    with arbitrary functions.

    Returns an equality relating the unknown to its solution, wrapped
    in a piecewise declaring the domain of validity. The solution is
    typically an infinite sum, but occasionally simplifies down to
    a few isolated terms.

    Raises ``ValueError`` for ill-posed problems [3]_ [4]_,
    including resonance [5]_ [6]_.
    Cannot detect resonance for symbolic coefficients, so the solution
    is correct for all but exceptional parameter values.

    Not yet implemented:

        - Robin, periodic, or infinite conditions
        - eigenvalues with no closed form

    Examples
    ========

    >>> from sympy import Eq, Function, symbols
    >>> from exactpde import pdsolve
    >>> x, t = symbols('x t')
    >>> L, c = symbols('L c', positive=True)
    >>> u = Function('u')
    >>> heat_pde = Eq(u(x, t).diff(t), c*u(x, t).diff(x, 2))
    >>> conditions = {u(0, t): 0, u(L, t): 0, u(x, 0): x*(L - x)}
    >>> pdsolve(heat_pde, u(x, t), ics=conditions)
    Eq(u(x, t), Piecewise((Sum(-4*L**2*((-1)**_n -
        1)*exp(-_n**2*pi**2*c*t/L**2)*sin(_n*pi*x/L)/(_n**3*pi**3),
        (_n, 1, oo)), (L >= x) & (t >= 0) & (x >= 0))))

    >>> from sympy import pi, sin
    >>> wave_pde = u(x, t).diff(t, 2) - c**2*u(x, t).diff(x, 2)
    >>> conditions = {u(0, t): 0, u(L, t): 0, u(x, 0): sin(pi*x/L),
    ...               u(x, t).diff(t).subs(t, 0): 0}
    >>> pdsolve(wave_pde, u(x, t), ics=conditions)
    Eq(u(x, t), Piecewise((sin(pi*x/L)*cos(pi*c*t/L), (L >= x) & (x >= 0))))

    References
    ==========

    .. [1] R. L. Herman, Introduction to Partial Differential Equations, 2015,
           Sections 2.4 and 4.3, pp. 42.

    .. [2] https://en.wikipedia.org/wiki/Separation_of_variables

    .. [3] V. Ivrii, Partial Differential Equations, University of Toronto,
           2026, Section 1.2.2, p. 9.

    .. [4] https://en.wikipedia.org/wiki/Well-posed_problem

    .. [5] R. L. Herman, Introduction to Partial Differential Equations, 2015,
           Section 4.4, p. 122.

    .. [6] https://en.wikipedia.org/wiki/Fredholm_alternative

    """
    if ics is None:
        return _sympy_pdsolve(eq, func, hint=hint, dict=dict, solvefun=solvefun, **kwargs)

    if hint not in _ICS_HINTS:
        raise NotImplementedError(f"we can't use hints together with ics yet; received hint={hint!r}")
    if solvefun is None:
        solvefun = Function("F")
    if isinstance(eq, Equality):
        eq = eq.lhs - eq.rhs
    eq, func = _preprocess(eq, func)
    if len(func.args) != 2:
        raise NotImplementedError(f"we can't yet handle ics unless the unknown has two variables; received {func}")
    order = ode_order(eq, func)
    if order != 2:
        raise NotImplementedError(f"we can't yet handle ics for PDEs of order {order}; received {eq} = 0")

    solver = _SeparationOfVariables(_BVP.from_input(expand(eq), func, ics, solvefun))
    if not solver.matches():
        raise NotImplementedError(f"we can't solve this problem yet; received {eq} = 0 with ics={ics}")
    return Eq(func, solver.solve())
