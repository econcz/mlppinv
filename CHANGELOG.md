# Changelog

All notable changes to this project are documented in this file. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).


## [Unreleased]

### Fixed

- Documentation: the feasibility of the constraints is qualified by the numerical rank of `A` (new limitation "Numerical rank").
- Documentation: ρ = 0 refers to the system retained by the cutoff `rcond`; `fixed` is the final working set of Step 1 (a free variable can also end at a bound); an LP solver does not fail on an underdetermined problem: it optimizes `c` over the feasible set (an underdetermined LP can have a unique optimum, or none if the objective is unbounded on the feasible set), whereas LPPinv fits the constraint rows and uses its norm criterion to select a solution. Found in an external review.

## [1.0.0] – 2026-11-29

The first release: the MATLAB implementation of pylppinv 5.0.0 and rlppinv 3.0.0 for every α on mclsp 1.0.0 (Optimization Toolbox), after Stata's lppinv 2.0.0; the toolbox-free version at α = 1 is mlppinvl2 1.0.0 (Stata's lppinvl2). The preparation of version 1.0.0 — code, tests and documentation — was assisted by Claude (Anthropic), an AI assistant.

### Added

- `lppinv`: linear programs (A_ub·x ≤ b_ub, A_eq·x = b_eq, x ≥ 0 or other bounds) in the canonical form of CLSP with signed inequality slacks, rows with b_ub = Inf dropped, and `replace_value`; `alpha` and `solver` are passed to `clsp`; `A_ub`, `b_ub`, `A_eq` and `b_eq` must be real numeric arrays.
- Test suite `tests/test_mlppinv.m` (19 tests; references of pylppinv 5.0.0).
