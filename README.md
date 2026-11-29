# exactpde

Exact solutions of partial differential equations with initial and boundary conditions, built on [SymPy](https://www.sympy.org). Not affiliated with the SymPy project.

```python
from sympy import Eq, Function, symbols
from exactpde import checkpdesol, pdsolve

x, t = symbols("x t")
L, c = symbols("L c", positive=True)
u = Function("u")

heat = Eq(u(x, t).diff(t), c*u(x, t).diff(x, 2))
conditions = {u(0, t): 0, u(L, t): 0, u(x, 0): x*(L - x)}
solution = pdsolve(heat, u(x, t), ics=conditions)
```

Without `ics`, `pdsolve` behaves exactly like SymPy's.

`checkpdesol` checks a solution against the PDE and each condition, symbolically where it can and numerically otherwise, within a total time limit:

```python
checkpdesol(heat, solution, ics=conditions)  # (True, [0, 0, 0, 1.37e-10])
```

The solution's domain must be given as a `Piecewise` (as `pdsolve`'s solutions are); otherwise it's checked everywhere.

## Install

```bash
pip install git+https://github.com/Erik9099/exactpde
```

## Scope

Second-order linear PDEs with constant coefficients in two variables, with Dirichlet or Neumann conditions. The solver checks that the problem is well-posed, detects resonance, and states the domain on which the solution holds. See [ROADMAP.md](ROADMAP.md) for what's next.

The mathematics is described in the accompanying paper (preprint forthcoming).
