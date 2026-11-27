"""General helpers: time limits, and random values and functions for numeric checks."""
from __future__ import annotations

import signal
import threading
import time
import warnings

from sympy import Dummy, I, Integer, Lambda, Mul, Rational, exp, sqrt, symbols


class TimeLimitExceeded(TimeoutError):
    """Raised when a ``TimeLimit`` runs out; ``limit`` is the ``TimeLimit`` that expired."""

    def __init__(self, limit):
        super().__init__(f"we ran out of time after {limit.seconds} seconds")
        self.limit = limit


class TimeLimit:
    """
    Context manager that raises ``TimeLimitExceeded`` if its block runs
    longer than ``seconds``; ``seconds = 0`` means no limit.

    Limits can be nested: an inner limit never outlasts an enclosing one,
    and restores the enclosing one on exit.

    The limit is enforced by a timer signal, which only works on Unix and
    in the main thread. Elsewhere, the block runs without a limit, with a
    warning.

    """
    seconds: float
    # On entry: the enclosing limit's signal handler and deadline (None if there is no enclosing timer)
    _enclosing: tuple | None

    def __init__(self, seconds):
        self.seconds = seconds
        self._enclosing = None

    def __enter__(self):
        if not self.seconds:
            return self
        if not _timer_available():
            warnings.warn("we can't enforce time limits outside the main thread or on Windows, "
                          "so this runs without one", RuntimeWarning, stacklevel=2)
            return self

        now = time.monotonic()
        enclosing_handler = signal.getsignal(signal.SIGALRM)
        enclosing_left = signal.getitimer(signal.ITIMER_REAL)[0]
        enclosing_deadline = now + enclosing_left if enclosing_left > 0 else None
        self._enclosing = (enclosing_handler, enclosing_deadline)

        deadline = now + self.seconds
        enclosing_fires_first = enclosing_deadline is not None and enclosing_deadline <= deadline

        def on_timer(signum, frame):
            if enclosing_fires_first and callable(enclosing_handler):
                enclosing_handler(signum, frame)
            raise TimeLimitExceeded(self)

        signal.signal(signal.SIGALRM, on_timer)
        first_deadline = enclosing_deadline if enclosing_fires_first else deadline
        signal.setitimer(signal.ITIMER_REAL, max(first_deadline - now, 1e-4))
        return self

    def __exit__(self, *exc_info):
        if self._enclosing is None:
            return False
        signal.setitimer(signal.ITIMER_REAL, 0)
        enclosing_handler, enclosing_deadline = self._enclosing
        signal.signal(signal.SIGALRM, enclosing_handler)
        if enclosing_deadline is not None:
            signal.setitimer(signal.ITIMER_REAL, max(enclosing_deadline - time.monotonic(), 1e-4))
        self._enclosing = None
        return False


def timelimit(seconds, func, *args, **kwargs):
    """
    Returns ``func(*args, **kwargs)``, raising ``TimeLimitExceeded`` (a
    ``TimeoutError``) if it runs longer than ``seconds``; ``seconds = 0``
    means no limit.

    >>> from exactpde.utils import timelimit
    >>> timelimit(1, sum, [1, 2, 3])
    6

    """
    with TimeLimit(seconds):
        return func(*args, **kwargs)


def remaining_time():
    """Seconds until the earliest enclosing ``TimeLimit`` expires, or None if there is none."""
    if not _timer_available():
        return None
    left = signal.getitimer(signal.ITIMER_REAL)[0]
    return left if left > 0 else None


def _timer_available():
    """Whether ``TimeLimit`` can use the timer signal here."""
    return hasattr(signal, "setitimer") and threading.current_thread() is threading.main_thread()


def random_value(symbol, rng):
    """
    Returns a random exact number satisfying the assumptions on ``symbol``
    (positive, integer, ...), drawn from the ``random.Random`` instance ``rng``.

    Symbols without assumptions get real values, since they often appear
    in inequalities such as ``x <= L``.

    """
    facts = {fact: value for fact, value in symbol.assumptions0.items() if value is not None}
    for _ in range(200):
        candidate = _random_candidate(symbol, rng)
        if all(getattr(candidate, "is_" + fact) == value for fact, value in facts.items()):
            return candidate
    raise ValueError(f"we couldn't find a value satisfying the assumptions on {symbol}")


def _random_candidate(symbol, rng):
    """A random number of the right kind for ``symbol``, not yet checked against its assumptions."""
    if symbol.is_integer:
        real_part = Integer(rng.randint(-12, 12))
    elif symbol.is_irrational:
        real_part = Rational(rng.randint(-24, 24), rng.randint(1, 6)) * sqrt(2)
    else:
        real_part = Rational(rng.randint(-24, 24), rng.randint(1, 6))
    nonzero = Rational(rng.choice([-1, 1]) * rng.randint(1, 24), rng.randint(1, 6))
    if symbol.is_imaginary:
        return I * nonzero
    if symbol.is_extended_real is False:
        return real_part + I * nonzero
    return real_part


def random_smooth_function(arity, rng):
    """
    Returns a random ``Lambda`` of ``arity`` variables: in each variable,
    a cubic times an exponential, with random rational coefficients.

    Such a function has no symmetry, so it has a nonzero component along
    every mode of a series expansion.

    """
    variables = symbols(f"z0:{arity}", cls=Dummy)
    factors = []
    for variable in variables:
        coefficients = [Rational(rng.randint(-9, 9), rng.randint(1, 4)) for _ in range(3)]
        coefficients.append(Rational(rng.choice([-1, 1]) * rng.randint(1, 9), rng.randint(1, 4)))
        cubic = sum(c * variable**k for k, c in enumerate(coefficients))
        factors.append(cubic * exp(Rational(rng.randint(-4, 4), 4) * variable))
    return Lambda(variables, Mul(*factors))
