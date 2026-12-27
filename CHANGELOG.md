# Changelog

All notable changes to this project are documented in this file. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).


## [1.1.4] – 2026-12-28

The code and the results are unchanged.

### Changed

- A new cover image with a symbol and the name of the package: `resources/mlppinv.png` for the README, the `.mltbx` and File Exchange and `doc/mlppinv.png` (small) for GNU Octave. It is now stored in the repository, and `resources/extensions.json` names it for the Add-On Manager of MATLAB.
- The version references in the help text, README and test headers name 1.1.4.


## [1.1.2] – 2026-12-07

The code and the results are unchanged.

### Changed

- The `.mltbx` of the GitHub release carries the File Exchange metadata: tags, a cover image and the Optimization Toolbox as a required product, which is needed only for a fit at α < 1.
- The version references in the help text, README and test headers name 1.1.2.
- The documentation and the package metadata name mclsp 1.1.2 as the dependency.


## [1.1.1] – 2026-12-07

The code and the results are unchanged.

### Added

- The MATLAB package definition `resources/mpackage.json`: name, version, identifier (that of the `.mltbx`), release compatibility (R2016b or later) and the dependency on mclsp 1.1.1 or later, for MATLAB Central File Exchange and the MATLAB Package Manager (`mpminstall`).
- A File Exchange badge and the installation from File Exchange, the `.mltbx` of the GitHub release and conda in the README.

### Changed

- The version references in the help text, README and test headers name 1.1.1.
- The documentation and the package metadata name mclsp 1.1.1 as the dependency.


## [1.1.0] – 2026-12-07

Version 1.0.0 republished under a new number for MATLAB Central File Exchange, which does not accept a version twice. The code and the results are unchanged.

### Changed

- The version references in the help text, README and test headers name 1.1.0.
- The documentation and the package metadata (MATLAB toolbox, conda) name mclsp 1.1.0 as the dependency.


## [1.0.0] – 2026-12-06

First MATLAB release of Linear Programming via Regularized Least Squares based on rlppinv 3.1.0 and pylppinv 5.1.0. The preparation of version 1.0.0 — code, tests and documentation — was assisted by Claude (Anthropic), an AI assistant.

### Added

- `lppinv` fits inequality and equality rows using mclsp 1.0.0. It enforces variable bounds and signed slacks, drops vacuous `+Inf` inequalities with their slacks and accepts `c` without optimizing it.
- Lasso, Elastic Net and Ridge selection with the mclsp solver, retries, verification and polish. Without Optimization Toolbox, Ridge can retry with dual Newton. If a requested correction cannot be solved, the model retains Step 1 and reports the fallback.
- Projectors, column scaling, rank and tolerance controls, explicit solver selection and a final `x` bound safeguard.
- MATLAB help and executable examples covering feasibility, inconsistent constraints, nonunique Lasso solutions and fit diagnostics.
- Regression tests using the rlppinv fixtures, analytic all-α solutions and toolbox-free fallback checks.

### Fixed

- The test suite no longer selects a field directly from a function result (e.g. `lp(...).z`), which requires R2019b; the 13 such selections call a local helper `field_` instead, so that each call is still evaluated in place and `&&` and `||` still short-circuit. No production function uses a feature newer than R2016b, but R2016b itself has not been run (found in the third independent review).
- The test suite uses `strfind` and `strncmp` instead of `contains` and `startsWith`, so that it also runs in GNU Octave 11.3 (116 checks pass there; the checks of string option names and of `categorical` and `datetime` inputs are skipped, since Octave has none of these classes). The string-name check uses `string('alpha')` instead of a double-quoted literal, which needs R2017a and kept the test file from parsing on R2016b (found in the second independent review).
- Filter unrestricted inequalities before allocating the dense slack block. An input with 50,000 inequalities and one finite right-hand side now needs one slack column.
- Compare returned variables with bounds using the validated double tolerance so an integer tolerance cannot narrow an infinite bound.
- Reject right-hand sides with more than two dimensions. Infer the missing column count when only `m` is given and preserve row order when checking matrix-shaped results.
