# Roadmap

*AI-generated and maintained (Claude).*

## Now
1. **Bug**: internal names (`_Cond`) exposed in error messages.
2. **Stability and resonance changes** under Decided below.
3. **Survey** how other systems check a PDE solution against its conditions, once Erik has verified the `checkpdesol` cases: mainly Maple's `pdetest` and the literature on random-point identity testing; a glance at Maxima's `pdefourier` and Sage.

## Next
- Exotic conditions: Robin, periodic, conditions at infinity.
- Implicit eigenvalues (no closed form, e.g. tan μL = 2Aμ/D).
- Inhomogeneous problems: source terms and inhomogeneous conditions.
- Additional resonance checks (detectable cases currently let through).
- Other solution methods beyond separation of variables (e.g. the Fokas method).
- `checkpdesol` speed: a series whose coefficient integrals can't be factored out of the summand (e.g. Aₙ cos ωₙt + Bₙ sin ωₙt) re-integrates them at every point; it times out on nonlinear PDEs, where the termwise shortcut doesn't apply.

## Later (need a thorough look at the mathematics first)
- More independent variables.
- Higher-order PDEs.
- Variable coefficients.
- Rewriting the rest of SymPy's PDE module (first-order solvers, classification) inside the package.
- Time limits on Windows and outside the main thread (run in a separate process); currently they're skipped there, with a warning.
- `checkpdesol` option for how many series terms numeric checks use (now 64).
- `checkpdesol`: a quick numeric screen before the symbolic phase, which can only prove True, so that wrong solutions don't spend half the budget there.

## Decided
- Stability is no longer a hard error. Unstable problems are solved, with a warning when the series converges only for special data (with the condition on the data stated), and with the domain shrunk to where the series converges when the data are given explicitly.
- Resonance: compatible data return the general solution with arbitrary constants; incompatible data raise.
- `timelimit`: a public wrapper for any function; built-in arguments only where a function splits its own budget (`checkpdesol` now, `pdsolve` once it has several methods). 0 = no limit.
- `checkpdesol` replaces SymPy's: returns (True/False/None, residuals); the domain comes only from a `Piecewise`; branch interfaces aren't checked.

## Open questions
- Where resonance checking lives once there are several solvers. A general check isn't possible (it needs the eigenvalues, which are method-specific), but the compatibility test after detection can be shared.
