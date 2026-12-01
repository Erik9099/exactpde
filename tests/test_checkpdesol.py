"""
Tests for ``checkpdesol``. ``CASES`` lists PDE problems, each with a proposed
solution, its conditions, and the verdict ``checkpdesol`` must return; a
False case changes one thing in a True case above it. Most cases are checked
in Maple too; the rest, which Maple can't decide, each come with a source or
a short argument. Comments in ``CASES`` give the details.
"""
import time
from dataclasses import dataclass

import pytest
from sympy import (Eq, Expr, Function, I, Integral, Limit, Piecewise, Rational, S, Sum, atan, conjugate, cos,
                   erf, exp, factorial, hermite, log, oo, pi, sech, sin, sinh, sqrt, symbols)
from sympy.solvers.pde import checkpdesol as sympy_checkpdesol

from exactpde import checkpdesol, pdsolve

x, y, z, t, s = symbols("x y z t s")
k, c, L, H, a, b, C, K, mu = symbols("k c L H a b C K mu", positive=True)
n = symbols("n", integer=True, nonnegative=True)
m, j = symbols("m j", integer=True, positive=True)
u, f, g, h = symbols("u f g h", cls=Function)


@dataclass
class Case:
    name: str
    pde: Expr               # a PDE, as an expression equal to zero
    solution: Eq
    conditions: dict
    expected: bool | None
    numeric: int = 0        # for a True case, how many residuals checkpdesol may verify only numerically


CASES = [
    # Checked in Maple: tests/maple/checkpdesol_cases.mpl has a block for each of these cases, in this order.
    Case("KdV soliton", u(x, t).diff(t) + u(x, t).diff(x, 3) - 6*u(x, t)*u(x, t).diff(x),
         Eq(u(x, t), -c/2*sech(sqrt(c)/2*(x - c*t - a))**2),
         {Limit(u(x, t), x, oo): 0, Limit(u(x, t), x, -oo): 0}, True),
    Case("KdV soliton, missing factor c", u(x, t).diff(t) + u(x, t).diff(x, 3) - 6*u(x, t)*u(x, t).diff(x),
         Eq(u(x, t), -sech(sqrt(c)/2*(x - c*t - a))**2/2),
         {Limit(u(x, t), x, oo): 0, Limit(u(x, t), x, -oo): 0}, False),

    Case("heat kernel", u(x, t).diff(t) - k*u(x, t).diff(x, 2),
         Eq(u(x, t), Piecewise((exp(-x**2/(4*k*t))/(2*sqrt(pi*k*t)), t > 0))),
         {Limit(u(x, t), x, oo): 0, Limit(u(x, t), x, -oo): 0}, True, numeric=2),
    Case("heat kernel, wrong exponent", u(x, t).diff(t) - k*u(x, t).diff(x, 2),
         Eq(u(x, t), Piecewise((exp(-x**2/(2*k*t))/(2*sqrt(pi*k*t)), t > 0))),
         {Limit(u(x, t), x, oo): 0, Limit(u(x, t), x, -oo): 0}, False),

    Case("heat, error-function step", u(x, t).diff(t) - k*u(x, t).diff(x, 2),
         Eq(u(x, t), Piecewise((Rational(1, 2) + erf(x/sqrt(4*k*t))/2, t > 0))),
         {Limit(u(x, t), x, -oo): 0, Limit(u(x, t), x, oo): 1}, True, numeric=2),
    Case("heat, error-function step, wrong limit", u(x, t).diff(t) - k*u(x, t).diff(x, 2),
         Eq(u(x, t), Piecewise((Rational(1, 2) + erf(x/sqrt(4*k*t))/2, t > 0))),
         {Limit(u(x, t), x, -oo): 0, Limit(u(x, t), x, oo): 0}, False),

    Case("heat, error-function step, initial step", u(x, t).diff(t) - k*u(x, t).diff(x, 2),
         Eq(u(x, t), Piecewise((Rational(1, 2) + erf(x/sqrt(4*k*t))/2, t > 0))),
         {u(x, 0): Piecewise((0, x < 0), (1, True))}, True, numeric=1),
    Case("heat, error-function step, reversed initial step", u(x, t).diff(t) - k*u(x, t).diff(x, 2),
         Eq(u(x, t), Piecewise((Rational(1, 2) + erf(x/sqrt(4*k*t))/2, t > 0))),
         {u(x, 0): Piecewise((1, x < 0), (0, True))}, False),

    Case("Schrodinger fundamental solution", u(x, t).diff(t) - I*u(x, t).diff(x, 2),
         Eq(u(x, t), Piecewise((exp(I*x**2/(4*t))/sqrt(4*pi*I*t), t > 0))), {}, True),
    Case("Schrodinger fundamental solution, wrong phase", u(x, t).diff(t) - I*u(x, t).diff(x, 2),
         Eq(u(x, t), Piecewise((exp(I*x**2/(2*t))/sqrt(4*pi*I*t), t > 0))), {}, False),

    Case("viscous Burgers, self-similar", u(x, t).diff(t) + u(x, t)*u(x, t).diff(x) - u(x, t).diff(x, 2),
         Eq(u(x, t), Piecewise((-2*exp(-x**2/(4*t))/(sqrt(pi*t)*(erf(x/(2*sqrt(t))) + 2)), t > 0))), {}, True),
    Case("viscous Burgers, self-similar, missing factor -2",
         u(x, t).diff(t) + u(x, t)*u(x, t).diff(x) - u(x, t).diff(x, 2),
         Eq(u(x, t), Piecewise((exp(-x**2/(4*t))/(sqrt(pi*t)*(erf(x/(2*sqrt(t))) + 2)), t > 0))), {}, False),

    Case("inviscid Burgers, linear data", u(x, t).diff(t) + u(x, t)*u(x, t).diff(x),
         Eq(u(x, t), Piecewise((x/(1 + t), t > -1))), {u(x, 0): x}, True),
    Case("inviscid Burgers, linear data, wrong rate", u(x, t).diff(t) + u(x, t)*u(x, t).diff(x),
         Eq(u(x, t), Piecewise((x/(1 + 2*t), t > -1))), {u(x, 0): x}, False),

    Case("inviscid Burgers, rarefaction and shock", u(x, t).diff(t) + u(x, t)*u(x, t).diff(x),
         Eq(u(x, t), Piecewise((1, (x < -1) & (t > 0) & (t < 1)), (-1, (x < -t) & (t > 0) & (t < 1)),
                               (x/t, (x < t) & (t > 0) & (t < 1)), (1, (t > 0) & (t < 1)))), {}, True),
    Case("inviscid Burgers, rarefaction and shock, wrong fan", u(x, t).diff(t) + u(x, t)*u(x, t).diff(x),
         Eq(u(x, t), Piecewise((1, (x < -1) & (t > 0) & (t < 1)), (-1, (x < -t) & (t > 0) & (t < 1)),
                               (x/(2*t), (x < t) & (t > 0) & (t < 1)), (1, (t > 0) & (t < 1)))), {}, False),

    Case("d'Alembert's formula", u(x, t).diff(t, 2) - c**2*u(x, t).diff(x, 2),
         Eq(u(x, t), (g(x + c*t) + g(x - c*t))/2 + Integral(h(s), (s, x - c*t, x + c*t))/(2*c)),
         {u(x, 0): g(x), u(x, t).diff(t).subs(t, 0): h(x)}, True),
    Case("d'Alembert's formula, wrong sign", u(x, t).diff(t, 2) - c**2*u(x, t).diff(x, 2),
         Eq(u(x, t), (g(x + c*t) - g(x - c*t))/2 + Integral(h(s), (s, x - c*t, x + c*t))/(2*c)),
         {u(x, 0): g(x), u(x, t).diff(t).subs(t, 0): h(x)}, False),

    Case("Fisher-KPP travelling wave", u(x, t).diff(t) - u(x, t).diff(x, 2) - u(x, t)*(1 - u(x, t)),
         Eq(u(x, t), (1 + C*exp((x - 5*t/sqrt(6))/sqrt(6)))**-2),
         {Limit(u(x, t), x, -oo): 1, Limit(u(x, t), x, oo): 0}, True),
    Case("Fisher-KPP travelling wave, wrong speed", u(x, t).diff(t) - u(x, t).diff(x, 2) - u(x, t)*(1 - u(x, t)),
         Eq(u(x, t), (1 + C*exp((x - t)/sqrt(6)))**-2), {Limit(u(x, t), x, -oo): 1, Limit(u(x, t), x, oo): 0},
         False),

    Case("Liouville's equation, general solution", u(x, y).diff(x, y) - exp(u(x, y)),
         Eq(u(x, y), log(2*f(x).diff(x)*g(y).diff(y)/(f(x) + g(y))**2)), {}, True),
    Case("Liouville's equation, missing factor 2", u(x, y).diff(x, y) - exp(u(x, y)),
         Eq(u(x, y), log(f(x).diff(x)*g(y).diff(y)/(f(x) + g(y))**2)), {}, False),

    Case("sine-Gordon kink", u(x, t).diff(t, 2) - u(x, t).diff(x, 2) + sin(u(x, t)),
         Eq(u(x, t), 4*atan(exp((x - 3*t/5)/sqrt(1 - Rational(3, 5)**2)))),
         {Limit(u(x, t), x, -oo): 0, Limit(u(x, t), x, oo): 2*pi}, True),
    Case("sine-Gordon kink, no Lorentz factor", u(x, t).diff(t, 2) - u(x, t).diff(x, 2) + sin(u(x, t)),
         Eq(u(x, t), 4*atan(exp(x - 3*t/5))), {Limit(u(x, t), x, -oo): 0, Limit(u(x, t), x, oo): 2*pi}, False),

    Case("cubic NLS bright soliton", I*u(x, t).diff(t) + u(x, t).diff(x, 2) + 2*conjugate(u(x, t))*u(x, t)**2,
         Eq(u(x, t), a*sech(a*x)*exp(I*a**2*t)), {}, True, numeric=1),
    Case("cubic NLS bright soliton, wrong phase",
         I*u(x, t).diff(t) + u(x, t).diff(x, 2) + 2*conjugate(u(x, t))*u(x, t)**2,
         Eq(u(x, t), a*sech(a*x)*exp(-I*a**2*t)), {}, False),

    Case("Scherk's minimal surface",
         (1 + u(x, y).diff(y)**2)*u(x, y).diff(x, 2) - 2*u(x, y).diff(x)*u(x, y).diff(y)*u(x, y).diff(x, y)
         + (1 + u(x, y).diff(x)**2)*u(x, y).diff(y, 2),
         Eq(u(x, y), Piecewise((log(cos(y)/cos(x)), (x > -pi/2) & (x < pi/2) & (y > -pi/2) & (y < pi/2)))), {},
         True),
    Case("Scherk's minimal surface, product",
         (1 + u(x, y).diff(y)**2)*u(x, y).diff(x, 2) - 2*u(x, y).diff(x)*u(x, y).diff(y)*u(x, y).diff(x, y)
         + (1 + u(x, y).diff(x)**2)*u(x, y).diff(y, 2),
         Eq(u(x, y), Piecewise((log(cos(y)*cos(x)), (x > -pi/2) & (x < pi/2) & (y > -pi/2) & (y < pi/2)))), {},
         False),

    Case("Tricomi equation, polynomial solution", u(x, y).diff(x, 2) + x*u(x, y).diff(y, 2),
         Eq(u(x, y), y**2 - x**3/3), {}, True),
    Case("Tricomi equation, wrong sign", u(x, y).diff(x, 2) + x*u(x, y).diff(y, 2),
         Eq(u(x, y), y**2 + x**3/3), {}, False),

    Case("beam equation", u(x, t).diff(t, 2) + K*u(x, t).diff(x, 4),
         Eq(u(x, t), sin(c*x)*cos(sqrt(K)*c**2*t)), {}, True),
    Case("beam equation, wrong frequency", u(x, t).diff(t, 2) + K*u(x, t).diff(x, 4),
         Eq(u(x, t), sin(c*x)*cos(K*c**2*t)), {}, False),

    Case("heat in two dimensions", u(x, y, t).diff(t) - u(x, y, t).diff(x, 2) - u(x, y, t).diff(y, 2),
         Eq(u(x, y, t), exp(-2*t)*sin(x)*sin(y)), {u(0, y, t): 0, u(x, 0, t): 0}, True),
    Case("heat in two dimensions, wrong decay", u(x, y, t).diff(t) - u(x, y, t).diff(x, 2) - u(x, y, t).diff(y, 2),
         Eq(u(x, y, t), exp(-t)*sin(x)*sin(y)), {u(0, y, t): 0, u(x, 0, t): 0}, False),

    Case("heat, Robin condition", u(x, t).diff(t) - u(x, t).diff(x, 2),
         Eq(u(x, t), exp(-mu**2*t)*(mu*cos(mu*x) + sin(mu*x))), {u(x, t).diff(x).subs(x, 0) - u(0, t): 0}, True),
    Case("heat, Robin condition with the wrong sign", u(x, t).diff(t) - u(x, t).diff(x, 2),
         Eq(u(x, t), exp(-mu**2*t)*(mu*cos(mu*x) + sin(mu*x))), {u(x, t).diff(x).subs(x, 0) + u(0, t): 0}, False),

    Case("heat, periodic conditions", u(x, t).diff(t) - u(x, t).diff(x, 2), Eq(u(x, t), exp(-t)*cos(x)),
         {u(-pi, t) - u(pi, t): 0, u(x, t).diff(x).subs(x, -pi) - u(x, t).diff(x).subs(x, pi): 0}, True),
    Case("heat, periodic value but not slope", u(x, t).diff(t) - u(x, t).diff(x, 2), Eq(u(x, t), exp(-t/4)*cos(x/2)),
         {u(-pi, t) - u(pi, t): 0, u(x, t).diff(x).subs(x, -pi) - u(x, t).diff(x).subs(x, pi): 0}, False),

    Case("Laplace, decay at infinity", u(x, y).diff(x, 2) + u(x, y).diff(y, 2), Eq(u(x, y), exp(-y)*sin(x)),
         {u(0, y): 0, u(x, oo): 0}, True),
    Case("Laplace, wrong value at infinity", u(x, y).diff(x, 2) + u(x, y).diff(y, 2), Eq(u(x, y), exp(-y)*sin(x)),
         {u(0, y): 0, u(x, oo): 1}, False),

    Case("Poisson's equation", u(x, y).diff(x, 2) + u(x, y).diff(y, 2) - 2, Eq(u(x, y), x**2), {u(0, y): 0}, True),

    Case("transport with variable coefficients", x*u(x, y).diff(x) - y*u(x, y).diff(y), Eq(u(x, y), x*y), {}, True),
    Case("transport with variable coefficients, wrong solution", x*u(x, y).diff(x) - y*u(x, y).diff(y),
         Eq(u(x, y), x + y), {}, False),

    Case("Laplace in three dimensions, fundamental solution",
         u(x, y, z).diff(x, 2) + u(x, y, z).diff(y, 2) + u(x, y, z).diff(z, 2),
         Eq(u(x, y, z), Piecewise((-1/(4*pi*sqrt(x**2 + y**2 + z**2)), x**2 + y**2 + z**2 > 0))),
         {Limit(u(x, y, z), x, oo): 0, Limit(u(x, y, z), z, -oo): 0}, True),
    Case("Laplace in three dimensions, wrong power",
         u(x, y, z).diff(x, 2) + u(x, y, z).diff(y, 2) + u(x, y, z).diff(z, 2),
         Eq(u(x, y, z), Piecewise((-1/(4*pi*(x**2 + y**2 + z**2)), x**2 + y**2 + z**2 > 0))),
         {Limit(u(x, y, z), x, oo): 0, Limit(u(x, y, z), z, -oo): 0}, False),

    Case("heat kernel in three dimensions",
         u(x, y, z, t).diff(t) - k*(u(x, y, z, t).diff(x, 2) + u(x, y, z, t).diff(y, 2) + u(x, y, z, t).diff(z, 2)),
         Eq(u(x, y, z, t), Piecewise(((4*pi*k*t)**Rational(-3, 2)*exp(-(x**2 + y**2 + z**2)/(4*k*t)), t > 0))),
         {Limit(u(x, y, z, t), x, oo): 0, Limit(u(x, y, z, t), y, -oo): 0}, True, numeric=2),
    Case("heat kernel in three dimensions, one-dimensional power",
         u(x, y, z, t).diff(t) - k*(u(x, y, z, t).diff(x, 2) + u(x, y, z, t).diff(y, 2) + u(x, y, z, t).diff(z, 2)),
         Eq(u(x, y, z, t), Piecewise(((4*pi*k*t)**Rational(-1, 2)*exp(-(x**2 + y**2 + z**2)/(4*k*t)), t > 0))),
         {Limit(u(x, y, z, t), x, oo): 0, Limit(u(x, y, z, t), y, -oo): 0}, False),

    Case("spherical waves",
         u(x, y, z, t).diff(t, 2) - c**2*(u(x, y, z, t).diff(x, 2) + u(x, y, z, t).diff(y, 2)
                                         + u(x, y, z, t).diff(z, 2)),
         Eq(u(x, y, z, t), Piecewise(((f(sqrt(x**2 + y**2 + z**2) + c*t) + g(sqrt(x**2 + y**2 + z**2) - c*t))
                                      / sqrt(x**2 + y**2 + z**2), x**2 + y**2 + z**2 > 0))), {}, True),

    Case("spherical waves, wrong power",
         u(x, y, z, t).diff(t, 2) - c**2*(u(x, y, z, t).diff(x, 2) + u(x, y, z, t).diff(y, 2)
                                         + u(x, y, z, t).diff(z, 2)),
         Eq(u(x, y, z, t), Piecewise(((f(sqrt(x**2 + y**2 + z**2) + c*t) + g(sqrt(x**2 + y**2 + z**2) - c*t))
                                      / (x**2 + y**2 + z**2), x**2 + y**2 + z**2 > 0))), {}, False),

    Case("rectangular membrane, normal mode",
         u(x, y, t).diff(t, 2) - c**2*(u(x, y, t).diff(x, 2) + u(x, y, t).diff(y, 2)),
         Eq(u(x, y, t), (a*cos(c*sqrt((m*pi/L)**2 + (j*pi/H)**2)*t) + b*sin(c*sqrt((m*pi/L)**2 + (j*pi/H)**2)*t))
            * sin(m*pi*x/L)*sin(j*pi*y/H)),
         {u(0, y, t): 0, u(L, y, t): 0, u(x, 0, t): 0, u(x, H, t): 0}, True),
    Case("rectangular membrane, wrong frequency",
         u(x, y, t).diff(t, 2) - c**2*(u(x, y, t).diff(x, 2) + u(x, y, t).diff(y, 2)),
         Eq(u(x, y, t), (a*cos(c*(m*pi/L + j*pi/H)*t) + b*sin(c*(m*pi/L + j*pi/H)*t))*sin(m*pi*x/L)*sin(j*pi*y/H)),
         {u(0, y, t): 0, u(L, y, t): 0, u(x, 0, t): 0, u(x, H, t): 0}, False),

    Case("eikonal equation in three dimensions",
         u(x, y, z).diff(x)**2 + u(x, y, z).diff(y)**2 + u(x, y, z).diff(z)**2 - 1,
         Eq(u(x, y, z), Piecewise((sqrt(x**2 + y**2 + z**2), x**2 + y**2 + z**2 > 0))), {}, True),
    Case("eikonal equation in three dimensions, squared distance",
         u(x, y, z).diff(x)**2 + u(x, y, z).diff(y)**2 + u(x, y, z).diff(z)**2 - 1,
         Eq(u(x, y, z), Piecewise(((x**2 + y**2 + z**2)/2, x**2 + y**2 + z**2 > 0))), {}, False),

    Case("heat series, no conditions", u(x, t).diff(t) - k*u(x, t).diff(x, 2),
         Eq(u(x, t), Piecewise((Sum(2/L*Integral(f(s)*sin(n*pi*s/L), (s, 0, L))*exp(-k*n**2*pi**2*t/L**2)
                                    * sin(n*pi*x/L), (n, 1, oo)), (x >= 0) & (x <= L) & (t >= 0)))), {}, True),

    # Not checked in Maple, which can't decide these series; each comes with its source.
    # R. L. Herman, Introduction to Partial Differential Equations (2015), Section 3.5, pp. 93-94.
    Case("heat series, arbitrary data", u(x, t).diff(t) - k*u(x, t).diff(x, 2),
         Eq(u(x, t), Piecewise((Sum(2/L*Integral(f(s)*sin(n*pi*s/L), (s, 0, L))*exp(-k*n**2*pi**2*t/L**2)
                                    * sin(n*pi*x/L), (n, 1, oo)), (x >= 0) & (x <= L) & (t >= 0)))),
         {u(0, t): 0, u(L, t): 0, u(x, 0): f(x)}, True, numeric=1),

    # Negated, the series sums to -f(x) at t = 0.
    Case("heat series, flipped sign", u(x, t).diff(t) - k*u(x, t).diff(x, 2),
         Eq(u(x, t), Piecewise((-Sum(2/L*Integral(f(s)*sin(n*pi*s/L), (s, 0, L))*exp(-k*n**2*pi**2*t/L**2)
                                     * sin(n*pi*x/L), (n, 1, oo)), (x >= 0) & (x <= L) & (t >= 0)))),
         {u(0, t): 0, u(L, t): 0, u(x, 0): f(x)}, False),

    # The factor 1 + 1/n^2 changes every sine coefficient, and a function's sine coefficients are
    # unique, so at t = 0 the series no longer sums to f(x).
    Case("heat series, perturbed coefficients", u(x, t).diff(t) - k*u(x, t).diff(x, 2),
         Eq(u(x, t), Piecewise((Sum(2/L*Integral(f(s)*sin(n*pi*s/L), (s, 0, L))*exp(-k*n**2*pi**2*t/L**2)
                                    * sin(n*pi*x/L)*(1 + 1/n**2), (n, 1, oo)), (x >= 0) & (x <= L) & (t >= 0)))),
         {u(0, t): 0, u(L, t): 0, u(x, 0): f(x)}, False),

    # For t < 0, exp(-k n^2 pi^2 t/L^2) grows like exp(n^2), far faster than the sine coefficients of
    # typical data shrink, so the series diverges there.
    Case("heat series, no domain", u(x, t).diff(t) - k*u(x, t).diff(x, 2),
         Eq(u(x, t), Sum(2/L*Integral(f(s)*sin(n*pi*s/L), (s, 0, L))*exp(-k*n**2*pi**2*t/L**2)*sin(n*pi*x/L),
                         (n, 1, oo))),
         {u(0, t): 0, u(L, t): 0, u(x, 0): f(x)}, False),

    # Diverges for t < 0, as above.
    Case("heat series, no conditions or domain", u(x, t).diff(t) - k*u(x, t).diff(x, 2),
         Eq(u(x, t), Sum(2/L*Integral(f(s)*sin(n*pi*s/L), (s, 0, L))*exp(-k*n**2*pi**2*t/L**2)*sin(n*pi*x/L),
                         (n, 1, oo))), {}, False),

    # The Taylor series in t of the solution with u(x, 0) = exp(-x^2): u_t = u_xx turns each t-derivative
    # into two x-derivatives, and Rodrigues' formula gives d^(2n)/dx^(2n) exp(-x^2) = H_(2n)(x) exp(-x^2).
    Case("heat, Hermite power series", u(x, t).diff(t) - u(x, t).diff(x, 2),
         Eq(u(x, t), Piecewise((Sum(t**n/factorial(n)*hermite(2*n, x)*exp(-x**2), (n, 0, oo)),
                                (x >= -2) & (x <= 2) & (t >= 0) & (t <= Rational(1, 8))))), {}, True, numeric=1),

    # With w_n = 1 + 1/(n + 1)^2, the residual at t = 0 is (w_1 - w_0) H_2(x) exp(-x^2), not 0.
    Case("heat, Hermite power series, perturbed coefficients", u(x, t).diff(t) - u(x, t).diff(x, 2),
         Eq(u(x, t), Piecewise((Sum(t**n/factorial(n)*hermite(2*n, x)*exp(-x**2)*(1 + 1/(n + 1)**2), (n, 0, oo)),
                                (x >= -2) & (x <= 2) & (t >= 0) & (t <= Rational(1, 8))))), {}, False),

    # For t >= 1, each term is at most exp(-k n^2 pi^2/L^2) times the size of its coefficient, a summable bound,
    # so the limit can be taken term by term (Tannery's theorem): 0.
    Case("heat series, limit at infinite time", u(x, t).diff(t) - k*u(x, t).diff(x, 2),
         Eq(u(x, t), Piecewise((Sum(2/L*Integral(f(s)*sin(n*pi*s/L), (s, 0, L))*exp(-k*n**2*pi**2*t/L**2)
                                    * sin(n*pi*x/L), (n, 1, oo)), (x >= 0) & (x <= L) & (t >= 0)))),
         {Limit(u(x, t), t, oo): 0}, True, numeric=1),

    # W. E. Boyce, R. C. DiPrima and D. B. Meade, Elementary Differential Equations and Boundary Value Problems,
    # 11th ed. (2017), Section 10.8, Problem 8, p. 521, with a = pi. Separating variables as in that section gives
    # the modes exp(-n y) sin(n x); for y >= 1 each term is at most exp(-n) times the size of its coefficient, so
    # the limit as y -> oo can be taken term by term: 0.
    Case("Laplace on a half-strip, decay at infinity", u(x, y).diff(x, 2) + u(x, y).diff(y, 2),
         Eq(u(x, y), Piecewise((Sum(2/pi*Integral(f(s)*sin(n*s), (s, 0, pi))*exp(-n*y)*sin(n*x), (n, 1, oo)),
                                (x >= 0) & (x <= pi) & (y >= 0)))),
         {u(0, y): 0, u(pi, y): 0, u(x, 0): f(x), Limit(u(x, y), y, oo): 0}, True, numeric=2),

    # Adds sin(x) sinh(y), which solves the PDE and vanishes at x = 0, x = pi and y = 0, but grows without bound
    # as y -> oo.
    Case("Laplace on a half-strip, growing mode added", u(x, y).diff(x, 2) + u(x, y).diff(y, 2),
         Eq(u(x, y), Piecewise((Sum(2/pi*Integral(f(s)*sin(n*s), (s, 0, pi))*exp(-n*y)*sin(n*x), (n, 1, oo))
                                + sin(x)*sinh(y), (x >= 0) & (x <= pi) & (y >= 0)))),
         {u(0, y): 0, u(pi, y): 0, u(x, 0): f(x), Limit(u(x, y), y, oo): 0}, False),

    # Boyce, DiPrima and Meade, Section 10.6, (35), (37) and (38), pp. 499-500: with insulated ends, the
    # temperature tends to the mean of the initial temperature.
    Case("heat with insulated ends, limit at infinite time", u(x, t).diff(t) - k*u(x, t).diff(x, 2),
         Eq(u(x, t), Piecewise((Integral(f(s), (s, 0, L))/L
                                + Sum(2/L*Integral(f(s)*cos(n*pi*s/L), (s, 0, L))*exp(-k*n**2*pi**2*t/L**2)
                                      * cos(n*pi*x/L), (n, 1, oo)), (x >= 0) & (x <= L) & (t >= 0)))),
         {u(x, t).diff(x).subs(x, 0): 0, u(x, t).diff(x).subs(x, L): 0, u(x, 0): f(x),
          Limit(u(x, t), t, oo): Integral(f(s), (s, 0, L))/L}, True, numeric=2),

    # The limit is the mean of f, which isn't 0 for typical data.
    Case("heat with insulated ends, limit 0", u(x, t).diff(t) - k*u(x, t).diff(x, 2),
         Eq(u(x, t), Piecewise((Integral(f(s), (s, 0, L))/L
                                + Sum(2/L*Integral(f(s)*cos(n*pi*s/L), (s, 0, L))*exp(-k*n**2*pi**2*t/L**2)
                                      * cos(n*pi*x/L), (n, 1, oo)), (x >= 0) & (x <= L) & (t >= 0)))),
         {u(x, t).diff(x).subs(x, 0): 0, u(x, t).diff(x).subs(x, L): 0, u(x, 0): f(x),
          Limit(u(x, t), t, oo): 0}, False),

    # Cases checkpdesol can't decide, so it must answer None.

    # x/(1 + t) solves this PDE (see "inviscid Burgers, linear data"), and x/(1 + t) = x sum (-t)^n for |t| < 1.
    # The PDE multiplies the series by itself, and checkpdesol only sums series that appear linearly.
    Case("inviscid Burgers, geometric series in t", u(x, t).diff(t) + u(x, t)*u(x, t).diff(x),
         Eq(u(x, t), Piecewise((x*Sum((-t)**n, (n, 0, oo)), (t >= 0) & (t <= Rational(1, 2))))), {}, None),

    # Each term exp(-(m^2 + j^2) t) sin(m x) sin(j y) solves the PDE, and for t > 0 that exponential makes the
    # series converge along with its derivatives. checkpdesol only sums series over a single index.
    Case("heat in two dimensions, double series", u(x, y, t).diff(t) - u(x, y, t).diff(x, 2) - u(x, y, t).diff(y, 2),
         Eq(u(x, y, t), Piecewise((Sum(exp(-(m**2 + j**2)*t)*sin(m*x)*sin(j*y)/(m**2*j**2), (m, 1, oo), (j, 1, oo)),
                                   (x >= 0) & (x <= pi) & (y >= 0) & (y <= pi) & (t > 0)))), {}, None),

    # The series meets u(x, 0) = f(x) (see "heat series, arbitrary data"), so it meets the squared condition too,
    # but squaring the series isn't linear, and checkpdesol only sums series that appear linearly.
    Case("heat series, squared initial condition", u(x, t).diff(t) - k*u(x, t).diff(x, 2),
         Eq(u(x, t), Piecewise((Sum(2/L*Integral(f(s)*sin(n*pi*s/L), (s, 0, L))*exp(-k*n**2*pi**2*t/L**2)
                                    * sin(n*pi*x/L), (n, 1, oo)), (x >= 0) & (x <= L) & (t >= 0)))),
         {u(x, 0)**2: f(x)**2}, None),

    # The series tends to f(x) as t -> 0+ at each 0 < x < L where f is continuous, but near t = 0 its terms shrink
    # only as fast as f's sine coefficients, too slowly to settle within 64 terms.
    Case("heat series, initial value as a limit", u(x, t).diff(t) - k*u(x, t).diff(x, 2),
         Eq(u(x, t), Piecewise((Sum(2/L*Integral(f(s)*sin(n*pi*s/L), (s, 0, L))*exp(-k*n**2*pi**2*t/L**2)
                                    * sin(n*pi*x/L), (n, 1, oo)), (x >= 0) & (x <= L) & (t >= 0)))),
         {Limit(u(x, t), t, 0, "+"): f(x)}, None),

    # Each term solves the PDE, but the series is periodic in t, so it has no limit as t -> oo. Its terms shrink only
    # like 1/n^4, too slowly to settle within 64 terms, so checkpdesol can't tell.
    Case("wave series, limit at infinite time", u(x, t).diff(t, 2) - u(x, t).diff(x, 2),
         Eq(u(x, t), Piecewise((Sum(sin(n*x)*cos(n*t)/n**4, (n, 1, oo)), (x >= 0) & (x <= pi) & (t >= 0)))),
         {Limit(u(x, t), t, oo): 0}, None),
]


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_case(case):
    verdict, residuals = checkpdesol(case.pde, case.solution, ics=case.conditions or None, timelimit=60)
    assert verdict is case.expected, f"residuals: {residuals}"
    if verdict is True:
        residuals = residuals if isinstance(residuals, list) else [residuals]
        numeric = [residual for residual in residuals if residual is not S.Zero]
        assert len(numeric) <= case.numeric, f"verified only numerically: {numeric}"


def test_without_ics_matches_sympy():
    general = pdsolve(2*u(x, y).diff(x) + 3*u(x, y).diff(y) + u(x, y))
    for sol in (general, Eq(u(x, y), exp(x))):
        assert (checkpdesol(2*u(x, y).diff(x) + 3*u(x, y).diff(y) + u(x, y), sol)
                == sympy_checkpdesol(2*u(x, y).diff(x) + 3*u(x, y).diff(y) + u(x, y), sol))


def test_undecided_without_time():
    sol = pdsolve(Eq(u(x, t).diff(t), c*u(x, t).diff(x, 2)), u(x, t),
                  ics={u(0, t): 0, u(L, t): 0, u(x, 0): x*(L - x)})
    result = checkpdesol(Eq(u(x, t).diff(t), c*u(x, t).diff(x, 2)), sol,
                         ics={u(0, t): 0, u(L, t): 0, u(x, 0): x*(L - x)}, timelimit=1e-9)
    assert result == (None, [None, None, None, None])


def test_timelimit_is_respected():
    sol = pdsolve(Eq(u(x, t).diff(t), (1 + I)*(u(x, t).diff(x, 2) + 2*u(x, t).diff(x))), u(x, t),
                  ics={u(0, t): 0, u(pi, t): 0, u(x, 0): f(x)})
    start = time.monotonic()
    checkpdesol(Eq(u(x, t).diff(t), (1 + I)*(u(x, t).diff(x, 2) + 2*u(x, t).diff(x))), sol,
                ics={u(0, t): 0, u(pi, t): 0, u(x, 0): f(x)}, timelimit=0.1)
    assert time.monotonic() - start < 0.5


def test_rejected_input():
    with pytest.raises(NotImplementedError):
        checkpdesol(Eq(u(x, t).diff(t), c*u(x, t).diff(x, 2)), Eq(u(x, t)**2, x),
                    ics={u(0, t): 0, u(L, t): 0, u(x, 0): x*(L - x)}, solve_for_func=False)
    with pytest.raises(ValueError):
        checkpdesol(Eq(u(x, t).diff(t), c*u(x, t).diff(x, 2)), Eq(u(x, t), x), ics={f(0): 0})
    # inconsistent variables: a solution for u(x, y), and conditions u(0, y) and u(t, x), for the unknown u(x, t)
    with pytest.raises(ValueError):
        checkpdesol(Eq(u(x, t).diff(t), c*u(x, t).diff(x, 2)), Eq(u(x, y), x),
                    ics={u(0, t): 0, u(L, t): 0, u(x, 0): x*(L - x)})
    with pytest.raises(ValueError):
        checkpdesol(Eq(u(x, t).diff(t), c*u(x, t).diff(x, 2)), Eq(u(x, t), x), ics={u(0, y): 0})
    with pytest.raises(ValueError):
        checkpdesol(Eq(u(x, t).diff(t), c*u(x, t).diff(x, 2)), Eq(u(x, t), x), ics={u(t, x): 0})
