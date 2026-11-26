# Roadmap

*AI-generated and maintained (Claude).*

## Now
1. **Verifier**: check a solution against the PDE and each condition, reporting residuals.
2. **Bug**: internal names (`_Cond`) exposed in error messages.
3. **Stability and resonance changes** under Decided below.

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

## Decided
- Stability is no longer a hard error. Unstable problems are solved, with a warning when the series converges only for special data (with the condition on the data stated), and with the domain shrunk to where the series converges when the data are given explicitly.
- Resonance: compatible data return the general solution with arbitrary constants; incompatible data raise.
- `timelimit` argument on user-facing functions (0 = no limit).

## Open questions
- Where resonance checking lives once there are several solvers. A general check isn't possible (it needs the eigenvalues, which are method-specific), but the compatibility test after detection can be shared.
