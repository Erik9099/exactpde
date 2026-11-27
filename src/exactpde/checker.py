"""Checking a proposed solution against a PDE and its conditions."""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field

import mpmath
from sympy import (Add, And, Derivative, Dummy, Eq, Expr, Float, Function, Integral, Lambda, Limit, Mul,
                   Piecewise, S, Subs, Sum, expand, lambdify, oo, simplify, solve, sympify)
from sympy.core.function import AppliedUndef
from sympy.core.relational import Equality, Relational
from sympy.functions.elementary.piecewise import piecewise_exclusive
from sympy.sets.sets import Interval
from sympy.solvers.deutils import _preprocess
from sympy.solvers.pde import checkpdesol as _sympy_checkpdesol
from sympy.utilities.iterables import is_sequence

from exactpde.utils import TimeLimit, TimeLimitExceeded, random_smooth_function, random_value, remaining_time


def checkpdesol(pde, sol, func=None, solve_for_func=True, ics=None, *, timelimit=5):
    r"""
    Checks whether ``sol`` solves the PDE ``pde`` and, optionally, the
    conditions ``ics`` (a dictionary, as for ``pdsolve``).

    A drop-in replacement for SymPy's ``checkpdesol``, returning
    ``(verdict, residual)``. ``verdict`` is True if every check passed,
    False if one failed, and None if some could not be decided. Without
    ``ics``, ``residual`` is the PDE's residual; with ``ics``, it is a list:
    the PDE's residual, then each condition's, in order. A residual is
    exactly 0 when proven symbolically, a small float when checked
    numerically, None when undecided, and otherwise the failing residual
    (``oo`` if the series diverges).

    Each equation is checked symbolically first: term by term for a series,
    when the equation is linear and homogeneous. Anything left is checked
    numerically, at random points, with random values for parameters and
    random smooth functions in place of unspecified ones; a condition with data
    on a series passes if the truncated series approaches the data. The
    random draws are fixed, so results are reproducible.

    ``timelimit`` is the total time in seconds (0 means no limit): half for
    the symbolic checks, the rest for the numeric ones.

    The solution's domain must be given as a ``Piecewise``, as ``pdsolve``'s
    solutions are; without one, the solution is checked everywhere. Each
    branch of a ``Piecewise`` is checked on its own region; continuity
    between branches is not checked.

    Examples
    ========

    >>> from sympy import Eq, Function, exp, pi, sin, symbols
    >>> from exactpde import checkpdesol, pdsolve
    >>> x, t = symbols('x t')
    >>> L, c = symbols('L c', positive=True)
    >>> u = Function('u')
    >>> heat = Eq(u(x, t).diff(t), c*u(x, t).diff(x, 2))
    >>> conditions = {u(0, t): 0, u(L, t): 0, u(x, 0): sin(pi*x/L)}
    >>> checkpdesol(heat, pdsolve(heat, u(x, t), ics=conditions), ics=conditions)
    (True, [0, 0, 0, 0])
    >>> checkpdesol(heat, Eq(u(x, t), exp(-t)*sin(pi*x/L)), ics=conditions)[0]
    False

    """
    seconds = timelimit or None
    enclosing = remaining_time()
    if enclosing is not None:
        # finish slightly before an enclosing time limit would interrupt us
        seconds = 0.9 * enclosing if seconds is None else min(seconds, 0.9 * enclosing)

    if not is_sequence(sol, set):
        return _check(pde, sol, func, solve_for_func, ics, seconds)
    end = None if seconds is None else time.monotonic() + seconds
    results = []
    for index, single in enumerate(sol):
        results.append(_check(pde, single, func, solve_for_func, ics, _time_share(end, len(sol) - index)))
    return type(sol)(results)


@dataclass
class _Item:
    """One equation the solution must satisfy: the PDE, or a condition."""
    expr: Expr                  # lhs - rhs, in terms of the unknown
    is_pde: bool
    linear_homogeneous: bool
    fixed: list = field(default_factory=list)       # per occurrence of the unknown: {variable: value} it fixes
    verdict: bool | None = None
    residual: object = None
    symbolic_residual: object = None                # nonzero output of the symbolic check, reported on failure
    pending: list = field(default_factory=list)     # branch indices still undecided
    probes: list = field(default_factory=list)      # branch indices whose series still needs a convergence check


@dataclass
class _Problem:
    """Data shared by all the checks of one solution."""
    func: Expr
    variables: tuple
    branches: list              # (expression, region) pairs
    draws: list                 # (parameter values, stand-ins for unspecified functions) pairs
    condition_points: list      # {variable: value} where conditions are imposed
    rng: random.Random
    cache: dict = field(default_factory=dict)       # (expression, n) -> numeric value


def _check(pde, sol, func, solve_for_func, ics, seconds):
    """``checkpdesol`` for a single solution, within ``seconds`` (None means no limit)."""
    start = time.monotonic()
    pde_expr = pde.lhs - pde.rhs if isinstance(pde, Equality) else sympify(pde)
    if func is None:
        func = _unknown(pde_expr, sol)
    solution = _explicit(sol, func, solve_for_func)
    if solution is None:
        if ics is None:
            return _sympy_checkpdesol(pde, sol, func, solve_for_func)
        raise NotImplementedError("we can only check conditions on solutions given explicitly, as u(x, y) = ...")

    items = [_Item(pde_expr, True, _is_linear_homogeneous(pde_expr, func))]
    for lhs, rhs in (ics or {}).items():
        if not (sympify(lhs).has(func.func) or sympify(rhs).has(func.func)):
            raise ValueError(f"the condition {lhs} = {rhs} doesn't involve {func.func}")
        expr = _limits_at_infinity(sympify(lhs) - sympify(rhs), func)
        items.append(_Item(expr, False, _is_linear_homogeneous(expr, func), _fixed_values(expr, func)))
    problem = _setup(pde_expr, solution, ics or {}, func, items)

    symbolic_end = None if seconds is None else start + seconds / 2
    for index, item in enumerate(items):
        _symbolic_phase(item, problem, _time_share(symbolic_end, len(items) - index))
    end = None if seconds is None else start + seconds
    unfinished = [item for item in items if item.pending or item.probes]
    for index, item in enumerate(unfinished):
        _numeric_phase(item, problem, _time_share(end, len(unfinished) - index))

    verdicts = [item.verdict for item in items]
    verdict = False if any(v is False for v in verdicts) else None if any(v is None for v in verdicts) else True
    if ics is None:
        return verdict, items[0].residual
    return verdict, [item.residual for item in items]


def _unknown(pde_expr, sol):
    """The unknown function, as ``SymPy``'s ``checkpdesol`` finds it."""
    try:
        return _preprocess(pde_expr)[1]
    except ValueError:
        lhs = sol.lhs if isinstance(sol, Equality) else None
        if isinstance(lhs, AppliedUndef):
            return lhs
        raise ValueError("we can't tell which function is the unknown; pass it as func")


def _explicit(sol, func, solve_for_func):
    """The solution's expression for ``func``, or None if we can't make it explicit."""
    if not isinstance(sol, Equality):
        sol = Eq(sol, 0)
    if sol.lhs == func and not sol.rhs.has(func):
        return sol.rhs
    if sol.rhs == func and not sol.lhs.has(func):
        return sol.lhs
    if solve_for_func:
        solutions = solve(sol, func)
        if len(solutions) == 1:
            return solutions[0]
    return None


def _setup(pde_expr, solution, ics, func, items):
    """Branches of the solution, and the random draws used by numeric checks."""
    variables = func.args
    everything = [pde_expr, solution, *ics.keys(), *ics.values()]
    parameters = sorted(set().union(*(sympify(e).free_symbols for e in everything)) - set(variables), key=str)
    arities = {call.func: len(call.args) for e in everything for call in sympify(e).atoms(AppliedUndef)}
    arities.pop(func.func, None)
    rng = random.Random(0)
    draws = []
    for _ in range(2):
        values = {p: random_value(p, rng) for p in parameters}
        functions = {f: random_smooth_function(arity, rng) for f, arity in sorted(arities.items(), key=str)}
        draws.append((values, functions))
    condition_points = [fixed for item in items for fixed in item.fixed
                        if all(v.is_finite is not False for v in fixed.values())]
    return _Problem(func, variables, _branches(solution), draws, condition_points, rng)


def _branches(expr):
    """(expression, region) pairs: one per branch of a top-level ``Piecewise``, else the whole of ``expr``."""
    if isinstance(expr, Piecewise):
        exclusive = piecewise_exclusive(expr, skip_nan=True)
        return [(e, c) for e, c in exclusive.args if c is not S.false and e is not S.NaN]
    return [(expr, S.true)]


def _fixed_values(expr, func):
    """For each occurrence of the unknown in a condition, the variable values it fixes, e.g. {t: 0} for u(x, 0)."""
    fixed = []
    for subs in expr.atoms(Subs):
        if subs.has(func.func):
            fixed.append(dict(zip(subs.variables, subs.point)))
    for limit in expr.atoms(Limit):
        if limit.has(func.func):
            fixed.append({limit.args[1]: limit.args[2]})
    for call in expr.atoms(AppliedUndef):
        if call.func == func.func and call.args != func.args:
            fixed.append({v: a for v, a in zip(func.args, call.args) if v != a})
    return fixed


def _limits_at_infinity(expr, func):
    """Rewrites the unknown at an infinite point, e.g. u(x, oo), as a ``Limit``."""
    def as_limit(call):
        infinite = [(v, a) for v, a in zip(func.args, call.args) if a.is_infinite]
        if call.func != func.func or len(infinite) != 1:
            return call
        ((variable, point),) = infinite
        return Limit(call.func(*(v if v == variable else a for v, a in zip(func.args, call.args))), variable, point)

    def subs_as_limit(subs):
        ((variable, point),) = [(v, p) for v, p in zip(subs.variables, subs.point) if p.is_infinite]
        return Limit(subs.expr, variable, point)

    expr = expr.replace(lambda e: isinstance(e, AppliedUndef), as_limit)
    return expr.replace(lambda e: isinstance(e, Subs) and e.has(func.func)
                        and sum(p.is_infinite is True for p in e.point) == 1, subs_as_limit)


def _substitute(expr, func, value):
    """``expr`` with the unknown replaced by ``value``, evaluating derivatives and substitutions, but not sums."""
    replaced = expr.replace(func.func, Lambda(func.args, value))
    return replaced.replace(lambda e: isinstance(e, (Derivative, Subs)), lambda e: e.doit(deep=False))


def _is_linear_homogeneous(expr, func):
    """Whether ``expr`` is linear in the unknown, with every term involving it."""
    probe = Function("_exactpde_probe")(*func.args)
    scale = Dummy("scale")
    if expand(_substitute(expr, func, S.Zero)) != 0:
        return False
    return expand(_substitute(expr, func, scale * probe) - scale * _substitute(expr, func, probe)) == 0


def _termwise_pieces(expression, variables):
    """
    Splits ``expression`` into the pieces that a linear homogeneous equation
    must satisfy one at a time: each term without a sum, and each sum's
    summand times its outer factors, all stripped of factors constant in
    ``variables``. Returns (piece, limits) pairs, where ``limits`` is the
    sum's (index, lower, upper), or None for a term without a sum. Returns
    None if a term combines sums in any other way.

    """
    pieces = []
    for term in Add.make_args(expression):
        if not term.has(Sum):
            pieces.append((term.as_independent(*variables, as_Add=False)[1], None))
            continue
        factors = Mul.make_args(term)
        sums = [f for f in factors if isinstance(f, Sum)]
        if len(sums) != 1 or len(sums[0].limits) != 1 or sums[0].function.has(Sum):
            return None
        (series,) = sums
        others = [f for f in factors if f is not series]
        if any(f.has(Sum) for f in others) or any(bound.has(*variables) for bound in series.limits[0][1:]):
            return None
        piece = (Mul(*others) * series.function).as_independent(*variables, as_Add=False)[1]
        pieces.append((piece, series.limits[0]))
    return pieces


def _simplified(expr):
    """``expr`` simplified, trying the cheap ``expand`` first."""
    expanded = expand(expr)
    if expanded == 0:
        return S.Zero
    return simplify(expanded)


def _relevant_branches(item, problem):
    """Indices of the branches whose region the item's equation applies to."""
    if item.is_pde or not item.fixed:
        return list(range(len(problem.branches)))
    relevant = []
    for index, (_, region) in enumerate(problem.branches):
        if And(*(region.subs(fixed) for fixed in item.fixed)) is not S.false:
            relevant.append(index)
    return relevant


def _symbolic_phase(item, problem, seconds):
    """Tries to prove the item symbolically on each relevant branch."""
    branches = _relevant_branches(item, problem)
    if not branches:
        item.verdict, item.residual = False, S.NaN
        return
    item.pending = list(branches)

    def attempt():
        for index in list(item.pending):
            residual = _symbolic_residual(item, problem.branches[index][0], problem)
            if residual == 0:
                item.pending.remove(index)
            elif residual is not None and item.symbolic_residual is None:
                item.symbolic_residual = residual

    _run_limited(seconds, attempt)
    if item.is_pde:
        item.probes = [index for index in branches if problem.branches[index][0].has(Sum)]
    if not item.pending:
        item.verdict, item.residual = True, S.Zero


def _symbolic_residual(item, expression, problem):
    """The item's residual, simplified when possible (0 if proven)."""
    func, variables = problem.func, problem.variables
    pieces = _termwise_pieces(expression, variables) if item.linear_homogeneous else None
    if pieces is not None:
        residuals = [_simplified(_substitute(item.expr, func, piece)) for piece, _ in pieces]
        nonzero = [r for r in residuals if r != 0]
        return Add(*nonzero) if nonzero else S.Zero
    residual = _substitute(item.expr, func, expression)
    if residual.has(Sum):
        return residual  # simplifying can't prove a series identity; kept to report if the item fails
    if residual.has(Limit):
        residual = residual.replace(lambda e: isinstance(e, Limit), lambda e: e.doit())
    return _simplified(residual)


def _numeric_phase(item, problem, seconds):
    """Checks the item's undecided branches numerically, and the convergence of its series."""
    outcomes = []

    def attempt():
        for index in item.pending:
            outcomes.append(_numeric_branch(item, index, problem))
        for index in item.probes:
            if _diverges(index, problem):
                outcomes.append((False, oo))

    finished = _run_limited(seconds, attempt)
    failures = [measure for verdict, measure in outcomes if verdict is False]
    if failures:
        divergent = any(measure is oo for measure in failures)
        item.verdict = False
        item.residual = oo if divergent else item.symbolic_residual if item.symbolic_residual is not None else failures[0]
    elif item.pending:
        if not finished or len(outcomes) < len(item.pending) or any(v is None for v, _ in outcomes):
            item.verdict, item.residual = None, None
        else:
            item.verdict = True
            item.residual = Float(max(float(measure) for _, measure in outcomes[:len(item.pending)]), 3)


def _numeric_branch(item, index, problem):
    """(verdict, measure) for the item on one branch, checked numerically."""
    expression, region = problem.branches[index]
    if item.expr.has(Limit):
        return _numeric_limit(item, expression, region, problem)
    pieces = _termwise_pieces(expression, problem.variables) if item.linear_homogeneous else None
    if pieces is not None:
        return _numeric_pieces(item, pieces, region, problem)
    if expression.has(Sum):
        return _numeric_series(item, expression, region, problem)
    return _numeric_whole(item, expression, region, problem)


def _numeric_pieces(item, pieces, region, problem):
    """Checks each termwise piece at random points (and random indices, for a sum's summand)."""
    worst = 0.0
    for values, functions in problem.draws:
        free, points = _item_points(item, region, values, problem)
        if not points:
            return None, None
        concrete_item = _concrete(item.expr, values, functions)
        for piece, limits in pieces:
            residual = _substitute(concrete_item, problem.func, _concrete(piece, values, functions))
            rows = [tuple(point[v] for v in free) for point in points]
            arguments = tuple(free)
            if limits is not None:
                arguments += (limits[0],)
                rows = [row + (n,) for row in rows for n in _index_values(limits, problem.rng)]
            relative = _pointwise(residual, arguments, rows)
            if relative is None:
                return None, None
            worst = max(worst, relative)
    return _pointwise_verdict(worst), worst


def _numeric_whole(item, expression, region, problem):
    """Checks the item on a closed-form branch at random points."""
    worst = 0.0
    for values, functions in problem.draws:
        free, points = _item_points(item, region, values, problem)
        if not points:
            return None, None
        residual = _substitute(_concrete(item.expr, values, functions), problem.func,
                               _concrete(expression, values, functions))
        relative = _pointwise(residual, tuple(free), [tuple(point[v] for v in free) for point in points])
        if relative is None:
            return None, None
        worst = max(worst, relative)
    return _pointwise_verdict(worst), worst


def _numeric_series(item, expression, region, problem):
    """
    Checks the item on a series branch by truncating the series after more
    and more terms: the residual must shrink toward zero. Over a bounded
    interval, the residual's size is measured by the integral of its square.

    """
    values, functions = problem.draws[0]
    residual = _substitute(_concrete(item.expr, values, functions), problem.func,
                           _concrete(expression, values, functions))
    free, points = _item_points(item, region, values, problem)
    series = _Series.split(residual)
    if series is None or not points:
        return None, None
    levels = (8, 16, 32, 64)
    condition = _item_condition(item, region, values, problem)
    intervals = _intervals(condition, free)
    if len(free) == 1 and intervals[free[0]].inf.is_finite and intervals[free[0]].sup.is_finite:
        interval = intervals[free[0]]
        errors = series.integral_errors(free[0], float(interval.inf), float(interval.sup), levels, problem.cache)
    else:
        errors = series.pointwise_errors(free, points, levels, problem.cache)
    if errors is None:
        return None, None
    return _trend_verdict(errors), errors[-1]


def _numeric_limit(item, expression, region, problem):
    """Checks a condition at infinity, or another limit, by approaching the limit point."""
    if expression.has(Sum):
        return None, None
    values, functions = problem.draws[0]
    residual = _substitute(_concrete(item.expr, values, functions), problem.func,
                           _concrete(expression, values, functions))
    limits = list(residual.atoms(Limit))
    free = [v for v in problem.variables if not any(v in fixed for fixed in item.fixed)]
    points = _sample_points(region.xreplace(values).xreplace({limit.args[1]: limit.args[2] for limit in limits}),
                            free, [], 6, problem.rng)
    if not points:
        return None, None
    sizes = []
    for step in range(3):
        approached = residual.xreplace({limit: limit.args[0].subs(limit.args[1], _approach(limit, step))
                                        for limit in limits})
        size = _largest(approached, tuple(free), [tuple(point[v] for v in free) for point in points])
        if size is None:
            return None, None
        sizes.append(size)
    if sizes[0] == 0:
        return True, 0.0
    errors = [size / sizes[0] for size in sizes]
    return _trend_verdict(errors), sizes[-1]


def _approach(limit, step):
    """The ``step``-th point (0, 1, 2) approaching the limit point of ``limit``."""
    _, _, point, direction = limit.args
    if point.is_infinite:
        return (-1 if point.is_extended_negative else 1) * 10 ** (step + 1)
    sign = -1 if str(direction) == "-" else 1
    return point + sign * Float(10) ** (-2 * (step + 1))


def _diverges(index, problem):
    """Whether the series in a branch clearly diverges somewhere in its region."""
    expression, region = problem.branches[index]
    values, functions = problem.draws[0]
    variables = list(problem.variables)
    series = _Series.split(_concrete(expression, values, functions))
    if series is None:
        return False
    points = _sample_points(region.xreplace(values), variables, [], 4, problem.rng)
    for point in points:
        result = series.partial_sums(variables, point, (8, 16, 32, 64), problem.cache)
        if result is None:
            continue
        sums, _ = result
        increments = [abs(later - earlier) for earlier, later in zip(sums, sums[1:])]
        if increments[-1] > 2 * increments[0] and increments[-1] > 1e-8 * (1 + abs(sums[0])):
            return True
    return False


def _pointwise_verdict(worst):
    """Verdict from the largest relative residual over the sampled points."""
    if worst < 1e-10:
        return True
    if worst > 1e-6:
        return False
    return None


def _trend_verdict(errors):
    """
    Verdict from errors at successive truncations (or approach steps): pass
    if they are still shrinking at the end, fail if they have stalled or are
    growing, else undecided. Comparing the last two steps, rather than the
    first and last, catches an error that shrinks at first and then levels
    off at a nonzero value, as it does when a series is wrong.

    """
    previous, last = errors[-2], errors[-1]
    if last < 1e-9 or (last < 0.2 and last < 0.85 * previous):
        return True
    if last > 1e-3 and last > 0.95 * previous:
        return False
    return None


def _largest(expr, arguments, rows):
    """Largest |expr| over ``rows`` (values for ``arguments``); None if no row could be evaluated."""
    evaluate = lambdify(arguments, expr, modules="mpmath")
    largest = None
    with mpmath.workdps(30):
        for row in rows:
            try:
                size = abs(evaluate(*row))
            except (ArithmeticError, TypeError, ValueError, NameError):
                continue
            if mpmath.isfinite(size):
                largest = float(size) if largest is None else max(largest, float(size))
    return largest


def _pointwise(residual, arguments, rows):
    """
    Largest relative residual over ``rows`` (values for ``arguments``): the
    size of the sum of the residual's terms over the sum of their sizes, so
    that 0 means the terms cancel exactly. None if no row could be evaluated.

    """
    terms = list(Add.make_args(expand(residual)))
    evaluate = lambdify(arguments, terms, modules="mpmath")
    worst = None
    with mpmath.workdps(30):
        for row in rows:
            try:
                term_values = evaluate(*row)
            except (ArithmeticError, TypeError, ValueError, NameError):
                continue
            size = mpmath.fsum(abs(v) for v in term_values)
            if not mpmath.isfinite(size):
                continue
            relative = 0.0 if size == 0 else float(abs(mpmath.fsum(term_values)) / size)
            worst = relative if worst is None else max(worst, relative)
    return worst


@dataclass
class _Series:
    """
    ``finite`` plus, for each (outer, summand, index, lower, upper) in
    ``sums``, ``outer`` times the sum of ``summand`` over ``index`` from
    ``lower`` to ``upper`` (None for infinity). Evaluated numerically, with
    each infinite sum cut off after a given number of terms.

    """
    finite: Expr
    sums: list

    @classmethod
    def split(cls, expr):
        """Splits ``expr`` into that form, or returns None if it doesn't have it."""
        finite, sums = [], []
        for term in _additive_terms(expr):
            if not term.has(Sum):
                finite.append(term)
                continue
            factors = Mul.make_args(term)
            inner = [f for f in factors if isinstance(f, Sum)]
            if len(inner) != 1 or len(inner[0].limits) != 1 or inner[0].function.has(Sum):
                return None
            (series,) = inner
            others = [f for f in factors if f is not series]
            index, lower, upper = series.limits[0]
            if any(f.has(Sum) for f in others) or not lower.is_integer or not (upper is oo or upper.is_integer):
                return None
            sums.append((Mul(*others), series.function, index, int(lower), None if upper is oo else int(upper)))
        return cls(_numeric_integrals(Add(*finite)), sums)

    def _terms(self, variables, cache):
        """Per sum: a function of n giving the factor constant in ``variables``, and the rest lambdified in (n, *variables)."""
        prepared = []
        for outer, summand, index, lower, upper in self.sums:
            constant, rest = (outer * summand).as_independent(*variables, as_Add=False)

            def constant_at(n, constant=constant, index=index):
                return _constant_value(cache, constant, index, n)

            prepared.append((constant_at, _numeric_function((index, *variables), rest), lower, upper))
        return prepared

    def integral_errors(self, variable, low, high, levels, cache):
        """
        For each number of terms N in ``levels``: the square root of the
        integral of |series|^2 over [low, high] (trapezoid rule), relative
        to the same measure of the sum of the absolute values of its parts,
        so that parts which cancel don't hide their size. None if evaluation
        fails.

        """
        count = 16 * levels[-1] + 1
        step = (high - low) / (count - 1)
        grid = [low + step * j for j in range(count)]
        weights = [step / 2 if j in (0, count - 1) else step for j in range(count)]
        finite = _numeric_function((variable,), self.finite)
        try:
            totals = [finite(z) for z in grid]
            sizes = [abs(v) for v in totals]
            errors = []
            done = 0
            terms = self._terms((variable,), cache)
            for level in levels:
                for constant_at, rest, lower, upper in terms:
                    for n in range(lower + done, lower + level):
                        if upper is not None and n > upper:
                            break
                        factor = constant_at(n)
                        if factor != 0:
                            for j, z in enumerate(grid):
                                term = factor * rest(n, z)
                                totals[j] += term
                                sizes[j] += abs(term)
                done = level
                errors.append(sum(w * abs(v) ** 2 for w, v in zip(weights, totals)) ** 0.5)
        except (ArithmeticError, TypeError, ValueError):
            return None
        scale = sum(w * size ** 2 for w, size in zip(weights, sizes)) ** 0.5
        return [0.0 if scale == 0 else error / scale for error in errors]

    def partial_sums(self, variables, point, levels, cache):
        """
        The series at ``point``, cut off after each number of terms in
        ``levels``, and the sum of the absolute values of its parts at the
        last cutoff (both in mpmath). None on failure.

        """
        finite = lambdify(variables, self.finite, modules="mpmath")
        arguments = [point[v] for v in variables]
        prepared = []
        for outer, summand, index, lower, upper in self.sums:
            constant, rest = (outer * summand).as_independent(*variables, as_Add=False)
            prepared.append((constant, index, lambdify((index, *variables), rest, modules="mpmath"), lower, upper))
        try:
            with mpmath.workdps(30):
                total = mpmath.mpc(finite(*arguments))
                size = abs(total)
                sums, done = [], 0
                for level in levels:
                    for constant, index, evaluate, lower, upper in prepared:
                        for n in range(lower + done, lower + level):
                            if upper is not None and n > upper:
                                break
                            term = _constant_value(cache, constant, index, n) * evaluate(n, *arguments)
                            total += term
                            size += abs(term)
                    done = level
                    sums.append(total)
                return sums, size
        except (ArithmeticError, TypeError, ValueError, NameError):
            return None

    def pointwise_errors(self, variables, points, levels, cache):
        """For each level, the largest |series| over ``points``, relative to the size of its parts; None on failure."""
        worst = [0.0] * len(levels)
        for point in points:
            result = self.partial_sums(variables, point, levels, cache)
            if result is None:
                return None
            sums, scale = result
            for k, total in enumerate(sums):
                worst[k] = max(worst[k], 0.0 if scale == 0 else float(abs(total) / scale))
        return worst


def _additive_terms(expr):
    """The terms of ``expr`` after distributing products over sums, without entering ``Sum`` or other functions."""
    if isinstance(expr, Add):
        return [term for arg in expr.args for term in _additive_terms(arg)]
    if isinstance(expr, Mul):
        for factor in expr.args:
            if isinstance(factor, Add):
                rest = Mul(*(f for f in expr.args if f is not factor))
                return [term for arg in factor.args for term in _additive_terms(rest * arg)]
    return [expr]


def _constant_value(cache, constant, index, n):
    """The numeric value of a sum's constant factor ``constant`` at ``index`` = n, remembered in ``cache``."""
    key = (constant, n)
    if key not in cache:
        cache[key] = complex(_numeric_integrals(constant.xreplace({index: n}), abs(n) + 2).evalf(15))
    return cache[key]


def _numeric_integrals(expr, pieces=2):
    """
    ``expr`` with each integral over numeric limits replaced by its value,
    computed by 8-point Gauss-Legendre quadrature on each of ``pieces`` - 1
    equal subintervals (more pieces suit oscillating integrands, such as
    sin(n x) for large n).

    """
    # 8-point Gauss-Legendre rule on [-1, 1]: nodes are +-node, with the matching weight
    nodes = (0.1834346424956498, 0.5255324099163290, 0.7966664774136267, 0.9602898564975363)
    weights = (0.3626837833783620, 0.3137066458778873, 0.2223810344533745, 0.1012285362903763)

    def quadrature(integral):
        if len(integral.limits) != 1 or integral.function.has(Integral):
            return integral
        variable, low, high = integral.limits[0]
        if not (low.is_number and high.is_number) or integral.function.free_symbols - {variable}:
            return integral
        integrand = _numeric_function((variable,), integral.function)
        count = min(pieces, 66) - 1
        width = (float(high) - float(low)) / count
        total = 0
        for piece in range(count):
            middle = float(low) + width * (piece + 0.5)
            for node, weight in zip(nodes, weights):
                total += weight * (integrand(middle - node * width / 2) + integrand(middle + node * width / 2))
        return sympify(total * width / 2)

    return expr.replace(lambda e: isinstance(e, Integral), quadrature)


def _numeric_function(arguments, expr):
    """A function of ``arguments`` computing ``expr`` as a complex number: with cmath, falling back to mpmath."""
    fast = lambdify(arguments, expr, modules="cmath")
    precise = lambdify(arguments, expr, modules="mpmath")

    def evaluate(*values):
        try:
            return complex(fast(*values))
        except (ArithmeticError, TypeError, ValueError, NameError):
            return complex(precise(*values))

    return evaluate


def _concrete(expr, values, functions):
    """``expr`` with parameters given ``values``, and each unspecified function replaced by its stand-in in ``functions``."""
    expr = expr.xreplace(values)
    for function, stand_in in functions.items():
        expr = expr.replace(function, stand_in)
    return expr


def _item_condition(item, region, values, problem):
    """Where the item's residual must vanish: the branch's region, at the item's fixed values."""
    region = region.xreplace(values)
    if item.is_pde:
        return region
    return And(*(region.xreplace({v: sympify(p).xreplace(values) for v, p in fixed.items()}) for fixed in item.fixed))


def _item_points(item, region, values, problem):
    """The item's free variables, and random points where its residual must vanish."""
    condition = _item_condition(item, region, values, problem)
    if item.is_pde:
        free = list(problem.variables)
        near = [{v: sympify(p).xreplace(values) for v, p in fixed.items()} for fixed in problem.condition_points]
    else:
        free = [v for v in problem.variables if not any(v in fixed for fixed in item.fixed)]
        near = []
    return free, _sample_points(condition, free, near, 8, problem.rng)


def _intervals(condition, variables):
    """Per variable, the interval implied by the parts of ``condition`` involving only that variable."""
    intervals = {v: Interval(-oo, oo) for v in variables}
    parts = condition.args if isinstance(condition, And) else (condition,)
    for part in parts:
        if not isinstance(part, Relational):
            continue
        involved = part.free_symbols & set(variables)
        if len(involved) != 1 or part.free_symbols - involved:
            continue
        (variable,) = involved
        try:
            intervals[variable] = intervals[variable].intersect(part.as_set())
        except (NotImplementedError, TypeError, ValueError):
            continue
    return intervals


def _sample_points(condition, variables, near, count, rng):
    """
    Up to ``count`` random points satisfying ``condition``, spread across it:
    uniform over bounded intervals, and over magnitudes from 0.01 to 1000
    along unbounded ones. Some points are placed just beside the points in
    ``near``.

    """
    if condition is S.false:
        return []
    intervals = _intervals(condition, variables)
    if any(interval is S.EmptySet for interval in intervals.values()):
        return []
    near = [p for p in near if all(value.is_number and value.is_real for value in p.values())]
    points = []
    for attempt in range(25 * count):
        if len(points) == count:
            break
        point = {v: _sample_value(intervals[v], rng) for v in variables}
        if near and attempt % 3 == 0:
            for variable, value in rng.choice(near).items():
                if variable in point:
                    point[variable] = Float(float(value) + rng.choice([-1, 1]) * 0.01 * max(1.0, abs(float(value))))
        if condition.xreplace(point) is S.true:
            points.append(point)
    return points


def _sample_value(interval, rng):
    """A random value in ``interval``, spread over magnitudes along unbounded directions."""
    low, high = interval.inf, interval.sup
    magnitude = 10 ** rng.uniform(-2, 3)
    if low.is_finite and high.is_finite:
        return Float(float(low) + (float(high) - float(low)) * rng.random())
    if low.is_finite:
        return Float(float(low) + magnitude)
    if high.is_finite:
        return Float(float(high) - magnitude)
    return Float(rng.choice([-1, 1]) * magnitude)


def _index_values(limits, rng):
    """A few values of a sum's index within its limits: the first two, and a larger random one."""
    _, lower, upper = limits
    low = int(lower)
    values = [low, low + 1, rng.randint(low + 2, low + 40)]
    if upper is not oo:
        values = [min(n, int(upper)) for n in values]
    return sorted(set(values))


def _time_share(end, remaining):
    """Seconds for the next of ``remaining`` tasks sharing the time left until ``end`` (None means no limit)."""
    if end is None:
        return None
    return (end - time.monotonic()) / remaining


def _run_limited(seconds, task):
    """
    Runs ``task()`` within ``seconds`` (None means no limit). Returns whether
    it finished: running out of time, or a SymPy failure, just ends it early.

    """
    if seconds is not None and seconds <= 0:
        return False
    limit = TimeLimit(seconds or 0)
    try:
        with limit:
            task()
        return True
    except TimeLimitExceeded as error:
        if error.limit is not limit:
            raise
        return False
    except (NotImplementedError, TypeError, ValueError, ArithmeticError, RecursionError):
        return False
