# exactpde

Exact solutions of partial differential equations with initial and boundary conditions, built on [SymPy](https://www.sympy.org). Not affiliated with the SymPy project.

```python
from sympy import Eq, Function, symbols
from exactpde import pdsolve

x, t = symbols("x t")
L, c = symbols("L c", positive=True)
u = Function("u")

heat = Eq(u(x, t).diff(t), c*u(x, t).diff(x, 2))
pdsolve(heat, u(x, t), ics={u(0, t): 0, u(L, t): 0, u(x, 0): x*(L - x)})
```

Without `ics`, `pdsolve` behaves exactly like SymPy's.

## Install

```bash
pip install git+https://github.com/Erik9099/exactpde
```

## Scope

Second-order linear PDEs with constant coefficients in two variables, with Dirichlet or Neumann conditions. The solver checks that the problem is well-posed, detects resonance, and states the domain on which the solution holds. See [ROADMAP.md](ROADMAP.md) for what's next.

The mathematics is described in the accompanying paper (preprint forthcoming).
