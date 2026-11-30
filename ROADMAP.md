# Roadmap

*AI-generated and maintained (Claude).*

## Now
1. **Bug**: internal names (`_Cond`) exposed in error messages.
2. **Stability and resonance changes** under Decided below.
3. **Survey** how other systems check a PDE solution against its conditions: Maple's `pdetest`, the literature on random-point identity testing, and the checks used for numerical solvers.

## Short-Term
- Exotic conditions: Robin, periodic, conditions at infinity.
- Implicit eigenvalues (no closed form, e.g. tan μL = 2Aμ/D).
- Inhomogeneous problems: source terms and inhomogeneous conditions.
- Additional resonance checks (detectable cases currently let through).
- Other solution methods beyond separation of variables (e.g. the Fokas method).

## Long-Term
- More independent variables.
- Higher-order PDEs.
- Variable coefficients.
- Rewriting the rest of SymPy's PDE module (first-order solvers, classification) inside the package.
- `checkpdesol`: adaptive truncation of series, adding terms until they're negligible (as Chebfun does) instead of stopping at 64.

## Low Priority
- Time limits on Windows and outside the main thread (run in a separate process); currently they're skipped there, with a warning.
- `checkpdesol` speed: a coefficient integral that can't be factored out of the summand (e.g. inside Aₙ cos ωₙt + Bₙ sin ωₙt) is recomputed at every point; computing it once per n would fix that.
- `checkpdesol` option for how many series terms numeric checks use (now 64).
- `checkpdesol`: a quick numeric screen before the symbolic phase, which can only prove True, so that wrong solutions don't spend half the budget there.
- `checkpdesol`: check jumps between the branches of a piecewise solution through an integral (weak) form of the PDE, which the user would have to supply; now only the inside of each branch is checked.

## Decided
- Stability is no longer a hard error. Unstable problems are solved, with a warning when the series converges only for special data (with the condition on the data stated), and with the domain shrunk to where the series converges when the data are given explicitly.
- Resonance: compatible data return the general solution with arbitrary constants; incompatible data raise.

## Open questions
- Where resonance checking lives once there are several solvers. A general check isn't possible (it needs the eigenvalues, which are method-specific), but the compatibility test after detection can be shared.
