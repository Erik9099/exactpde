"""Tests for the time limits and the random values."""
import random
import time

import pytest
from sympy import Symbol

from exactpde.utils import TimeLimit, TimeLimitExceeded, random_smooth_function, random_value, remaining_time, timelimit


def busy(seconds):
    """Runs a pure-Python loop for ``seconds``."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        pass
    return "done"


def test_timelimit():
    assert timelimit(1, busy, 0.01) == "done"
    assert timelimit(0, busy, 0.01) == "done"
    with pytest.raises(TimeLimitExceeded):
        timelimit(0.05, busy, 1)


def test_nested_limits():
    before = remaining_time()  # a timer set outside the tests (e.g. by a shell's alarm) counts as enclosing
    outer, inner = TimeLimit(0.2), TimeLimit(5)
    with pytest.raises(TimeLimitExceeded) as caught:
        with outer:
            with inner:
                busy(1)
    assert caught.value.limit is outer

    outer = TimeLimit(0.3)
    with pytest.raises(TimeLimitExceeded) as caught:
        with outer:
            with TimeLimit(0.05):
                busy(0.01)
            assert 0 < remaining_time() <= 0.3
            busy(1)
    assert caught.value.limit is outer
    after = remaining_time()
    assert after is None if before is None else after < before


def test_random_values_respect_assumptions():
    rng = random.Random(1)
    cases = [dict(positive=True), dict(integer=True, negative=True), dict(even=True, nonzero=True),
             dict(imaginary=True), dict(complex=True, real=False), dict(irrational=True), dict()]
    for assumptions in cases:
        symbol = Symbol("s", **assumptions)
        for _ in range(10):
            value = random_value(symbol, rng)
            assert all(getattr(value, "is_" + fact) == truth for fact, truth in assumptions.items())
    assert random_value(Symbol("plain"), rng).is_real


def test_random_smooth_function():
    function = random_smooth_function(2, random.Random(0))
    assert len(function.variables) == 2 and function(1, 2).is_number
