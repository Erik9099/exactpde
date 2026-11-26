# Roadmap

## Done
- Migrated from the closed SymPy PR (sympy/sympy#30739, fork commit 563c4b7) into a standalone package; `pdsolve` wraps SymPy's.

## Now
1. **Verifier**: check a solution against the PDE and each condition, reporting residuals.
2. **Bug**: internal names (`_Cond`) exposed in error messages.

## Next
- Exotic conditions: Robin, periodic, conditions at infinity.
- Implicit eigenvalues (no closed form, e.g. tan μL = 2Aμ/D).
- Inhomogeneous problems: source terms and inhomogeneous conditions.
- Additional resonance checks (detectable cases currently let through).
- Other solution methods beyond separation of variables (e.g. the Fokas method).

## Later (need a thorough look at the mathematics first)
- More independent variables.
- Higher-order PDEs.
- Variable coefficients.
- Rewriting the rest of SymPy's PDE module (first-order solvers, classification) inside the package.

## Open questions
- Drop the stability requirement, and return general solutions with arbitrary constants for problems with infinitely many solutions? If so, the elliptic/parabolic/hyperbolic classification loses its main purpose.
- Where resonance checking lives once there are several solvers.
