# mlppinv — Linear Programming via Regularized Least Squares for MATLAB

**Linear Programming via Regularized Least Squares (LPPinv)** is a two-step estimation method that reformulates linear programs as structured least-squares problems. Based on the [Convex Least Squares Programming (CLSP)](https://github.com/econcz/mclsp "Convex Least Squares Programming") framework (MATLAB package [mclsp](https://github.com/econcz/mclsp)), LPPinv solves linear inequality, equality and bound constraints by (1) constructing a canonical constraint system and computing a pseudoinverse projection, enforcing the bounds on the variables and the signs of the inequality slacks by bounded-variable least squares, followed by (2) a convex-programming correction stage that selects, among the equally well-fitting solutions, the one closest to the pseudoinverse estimate in a Lasso, Ridge or Elastic Net sense.
LPPinv is intended for **underdetermined**, **ill-posed** and **infeasible** linear problems. An LP solver optimizes the objective `c` over the feasible set (and returns no solution if the constraints are infeasible); LPPinv fits the constraint rows and uses its norm criterion to select a solution: if the constraints are feasible (within the numerical rank of `A`; see Limitations), LPPinv returns a feasible point (for the default α = 1, the one of minimum norm); if they are not, it returns the least-squares compromise between the constraint rows. Please note that the objective `'c'` is accepted for compatibility with the Python package (and `scipy.optimize.linprog`) but is **not optimized**: LPPinv is not an LP solver (see [Example 1](#1-lppinv-vs-an-lp-solver) and [Limitations](#limitations)).

Version 1.0.0 of mlppinv implements the methodology of version 5.0.0 of the Python package [pylppinv](https://github.com/econcz/pylppinv) and version 3.0.0 of the R package [rlppinv](https://cran.r-project.org/package=rlppinv) for every α on top of [mclsp](https://github.com/econcz/mclsp) 1.0.0 (Optimization Toolbox), like Stata's `lppinv`; the toolbox-free version at α = 1 is [mlppinvl2](https://github.com/econcz/mlppinvl2), like Stata's `lppinvl2`. The [MATLAB-specific differences](#matlab-specific-differences) are listed below. All calculations use double precision. Changes between versions are listed in [CHANGELOG.md](CHANGELOG.md).

## Contents

- [Installation](#installation)
- [How LPPinv Works](#how-lppinv-works): [The Canonical Form](#the-canonical-form), [Step 1](#step-1-bounded-least-squares), [Step 2](#step-2-convex-correction)
- [Quick Example](#quick-example)
- [Examples](#examples):
  [1. LPPinv vs. an LP Solver](#1-lppinv-vs-an-lp-solver),
  [2. Infeasible Constraints: Soft Rows](#2-infeasible-constraints-soft-rows),
  [3. Bounds and Slack Signs](#3-bounds-and-slack-signs),
  [4. Step 2 and α](#4-step-2-and-α),
  [5. Reading the Results](#5-reading-the-results)
- [User Reference](#user-reference)
- [Warnings and Troubleshooting](#warnings-and-troubleshooting)
- [Limitations](#limitations)
- [MATLAB-Specific Differences](#matlab-specific-differences)
- [What's New in 1.0.0](#whats-new-in-100)
- [Citing](#citing)
- [Acknowledgements](#acknowledgements) · [Bibliography](#bibliography) · [License](#license)

## Installation

```matlab
addpath('path/to/mclsp')
addpath('path/to/mlppinv')
```

mlppinv requires MATLAB R2016b or later, [mclsp](https://github.com/econcz/mclsp) and the Optimization Toolbox (without it, α = 1 is still solved by mclsp's dual Newton retry; use mlppinvl2 for a toolbox-free installation).

## How LPPinv Works

### The Canonical Form

`lppinv` accepts the constraints of a linear program: `A_ub`*x ≤ `b_ub`, `A_eq`*x = `b_eq` and `bounds` on x. Each inequality row receives a slack variable s ≥ 0, and the constraints are written as one linear system in the canonical form of CLSP:

```text
A z = b,      A = [ A_ub  I ]      z = [ x ]      b = [ b_ub ]
                  [ A_eq  0 ]          [ s ]          [ b_eq ]

lb ≤ x ≤ ub   (bounds, x ≥ 0 by default),      s ≥ 0   (slack_sign = true)
```

In the notation of mclsp, LPPinv solves a general problem (`'problem', ''`) with `C` = [`A_ub`; `A_eq`], `S` = [I; 0] (S_ii = +1 encodes "≤"), no model rows (`M`), `bounds` on x and `'slack_sign', true`. Rows with `b_ub` = `Inf` impose no restriction and are dropped together with their slacks; `b_ub` = `-Inf` (no x satisfies the row) and an infinite `b_eq` raise an `mlppinv:input` error. x is returned as `model.x` and s as `model.y`. The bounds and the signs of the slacks are passed to mclsp and enforced exactly in both steps (as in pylppinv 5.0.0; earlier versions of pylppinv and rlppinv appended the bounds as additional constraint rows and replaced out-of-bound values by `'replace_value'` afterwards).

Please note that the rows of `A` are fitted *in least squares*, as in mclsp: if the constraints are feasible within the numerical rank of `A`, they are met (up to the numerical tolerance); if they are infeasible, the misfit of the rows is traded off in least squares. An inequality row is free on its feasible side (its slack s ≥ 0 absorbs the difference) and a least-squares row on its infeasible side (s = 0); an equality row is a least-squares row. Only the bounds on x and the signs of the slacks are hard restrictions.

### Step 1: Bounded Least Squares

Step 1 of CLSP computes the unbounded estimate zhat0 = `A`_k⁺`b` (`model.zhat0`) from one SVD of `A` (`A`_k is `A` with the singular values below the cutoff `rcond` set to zero) and solves the bounded least-squares problem

```text
zhat ∈ argmin ‖b − A_k z‖₂   subject to   lb ≤ x ≤ ub,   s ≥ 0
```

by bounded-variable least squares (Lawson–Hanson, Stark–Parker), verified by the full KKT conditions, with a bounded least-squares fallback solved by `lsqlin` (`model.zhat`, `model.status.step1`). The smallest residual norm ρ = ‖`b` − `A`_k·zhat‖₂ (`model.rho`) is 0 if the constraints are feasible (within the numerical range of `A`) and positive otherwise, i.e. ρ measures the infeasibility of the constraint system. The variables in the final working set of Step 1, i.e. fixed at a bound by the active-set method, are reported in `model.fixed` (over z, i.e. x followed by s). See the [mclsp README](https://github.com/econcz/mclsp "Convex Least Squares Programming") for the details of the algorithm.

### Step 2: Convex Correction

If `'final', true` (the default), Step 2 of CLSP keeps the fitted vector w* = `A`_k·zhat fixed and selects

```text
z* = argmin (1 − α)‖z − zhat0‖₁ + α‖z − zhat0‖₂²   subject to   A_k z = w*,   lb ≤ x ≤ ub,   s ≥ 0
```

All α attain the same residual ρ; α only selects among the equally well-fitting solutions. For α = 1 (Ridge, the default), z* is the minimum-norm point (x, s), i.e. the point with the smallest ‖x‖² + ‖s‖² among all bounded least-squares solutions: for feasible constraints, the feasible point of minimum norm. For α = 0 (Lasso) and 0 < α < 1 (Elastic Net), z* minimizes the L1 or mixed distance to zhat0. The solution is verified (`model.status.final`); if the solver fails, z = zhat is returned with a warning.

## Quick Example

Each example below is self-contained; the output shown was produced by running it with mlppinv 1.0.0 and mclsp 1.0.0 (MATLAB R2026b with the Optimization Toolbox, macOS arm64). The Quick Example and Example 5 draw their random data with MATLAB's `rng`, so they differ from those of pylppinv, rlppinv and LPPinv.jl; Examples 1–4 use no random data and reproduce the output of the corresponding pylppinv examples up to rounding-level digits, except the Lasso solution (α = 0) of Example 4 (see there).

```matlab
% LPRLS/QPRLS, based on an underdetermined problem with x >= 0

rng(123456789);

% sample (dataset)
A_ub   = randn(50, 500);                            % underdetermined LP/QP matrix
A_eq   = randn(25, 500);                            % underdetermined LP/QP matrix
b_ub   = randn(50, 1);                              % may be inconsistent with A_ub
b_eq   = randn(25, 1);                              % may be inconsistent with A_eq
model  = lppinv( ...
             'A_ub', A_ub, 'A_eq', A_eq, 'b_ub', b_ub, 'b_eq', b_eq, ...
             'non_negative', true, ...              % x >= 0 (default)
             'r', 1, ...                            % a solution without refinement
             'alpha', 1);                           % unique, minimum-norm (alpha = 1)

% results
x      = model.x(:);
s      = model.y;                                   % slacks of the A_ub rows
fprintf('status: %s / %s\n', model.status.step1, model.status.final);
fprintf('x hat: min = %.4f  max = %.4f  zeros = %d of %d\n', min(x), max(x), nnz(x == 0), numel(x));
fprintf('slacks: min = %.4f\n', min(s));
fprintf('rho = %.1e  residual = %.1e\n', model.rho, model.residual);
fprintf('max(A_ub*x - b_ub) = %.1e\n', max(A_ub * x - b_ub));
fprintf('max|A_eq*x - b_eq| = %.1e\n', max(abs(A_eq * x - b_eq)));

clsp_summary(model)
```

Output:

```text
status: converged / optimal
x hat: min = 0.0000  max = 0.1086  zeros = 233 of 500
slacks: min = 0.0000
rho = 1.5e-14  residual = 1.7e-14
max(A_ub*x - b_ub) = 4.4e-15
max|A_eq*x - b_eq| = 3.1e-15
Estimator Configuration:
  Generalized inverse:    Moore-Penrose
  Iterations (r):                    1
  Tolerance:                 1.490e-08
  Final correction:               true
  Regularization (alpha):            1
  Bounds (x):                 [0, Inf]
  Slack sign (S >= 0):            true
  Column scaling:                false
  Fixed variables:                 301

Numerical Stability:
  kappaC:                       2.1251
  kappaB:                       1.0000
  kappaA:                       2.1251
  rank:                             75

Goodness of Fit:
  r2_partial:                      NaN
  nrmse:                     1.977e-15
  nrmse_partial:                   NaN
  z_lower:        min=         0  max=    0.1086  mean=    0.0145  sd=    0.0210
  z_upper:        min=         0  max=    0.1086  mean=    0.0145  sd=    0.0210
  x_lower:        min=         0  max=    0.1086  mean=    0.0158  sd=    0.0216
  x_upper:        min=         0  max=    0.1086  mean=    0.0158  sd=    0.0216
  y_lower:        min=         0  max=    0.0074  mean=    0.0020  sd=    0.0025
  y_upper:        min=         0  max=    0.0074  mean=    0.0020  sd=    0.0025
```

The constraints are feasible (ρ ≈ 0): the estimate satisfies `A_ub`*x ≤ `b_ub` and `A_eq`*x = `b_eq` up to rounding, with x ≥ 0 and s ≥ 0 enforced exactly. Among the feasible points, Step 2 (α = 1) returns the one with the smallest ‖x‖² + ‖s‖². *Fixed variables* counts the components of z = (x, s) at a bound at the end of Step 1, which need not coincide with the zeros of the final x. The goodness-of-fit statistics of `clsp_summary` refer to the constraint rows (there are no model rows, so `r2_partial` and `nrmse_partial` are `NaN`).

## Examples

### 1. LPPinv vs. an LP Solver

```matlab
% LP: maximize x1 + 2 x2 subject to x1 + x2 <= 4, x1 - x2 <= 1, x1 + 3 x2 <= 9, x >= 0

c      = [-1; -2];                                  % linprog minimizes c'*x
A_ub   = [1  1;
          1 -1;
          1  3];
b_ub   = [4; 1; 9];
x_lp   = linprog(c, A_ub, b_ub, [], [], [0; 0], [], ...
                 optimoptions('linprog', 'Display', 'off'));  % the LP optimum (a vertex)
model  = lppinv('c', c, 'A_ub', A_ub, 'b_ub', b_ub);       % c is accepted, but not used

% results
fprintf('linprog: x = %s  c''*x = %.4f\n', mat2str(round(x_lp' * 1e4) / 1e4), c' * x_lp);
fprintf('lppinv:  x = %s  c''*x = %.4f\n', mat2str(round(model.x' * 1e4) / 1e4), c' * model.x);
fprintf('slacks s = b_ub - A_ub*x: %s\n', mat2str(round(model.y' * 1e4) / 1e4));
fprintf('rho = %.1e  status: %s\n', model.rho, model.status.final);
```

Output:

```text
linprog: x = [1.5 2.5]  c'*x = -6.5000
lppinv:  x = [2 2]  c'*x = -6.0000
slacks s = b_ub - A_ub*x: [0 1 1]
rho = 4.0e-15  status: optimal
```

`linprog` returns the optimal vertex of the LP. `lppinv` ignores `c` and returns the feasible point with the smallest ‖x‖² + ‖s‖², which lies on the first constraint (s₁ = 0) but is not a vertex: a feasible, but not an optimal, solution of the LP. LPPinv is no substitute for an LP solver when the objective matters.

### 2. Infeasible Constraints: Soft Rows

```matlab
% Infeasible constraints: x1 + x2 <= 1 and x1 + x2 = 3, x >= 0

A_ub   = [1 1];
b_ub   = 1;
A_eq   = [1 1];
b_eq   = 3;
for weight = [1, 1e3]                               % weight of the equality row
    model = lppinv('A_ub', A_ub, 'b_ub', b_ub, ...
                   'A_eq', weight * A_eq, 'b_eq', weight * b_eq);
    x     = model.x;
    fprintf('weight = %g: x = %s, x1 + x2 = %.4f, s = %.4f\n', ...
            weight, mat2str(round(x' * 1e4) / 1e4), sum(x), model.y(1));
    fprintf('  rho = %.4f, residual = %.4f, step1 = %s, final = %s, kappaA = %.1f\n', ...
            model.rho, model.residual, model.status.step1, model.status.final, model.kappaA);
end
```

Output:

```text
weight = 1: x = [1 1], x1 + x2 = 2.0000, s = 0.0000
  rho = 1.4142, residual = 1.4142, step1 = converged, final = optimal, kappaA = 3.2
weight = 1000: x = [1.5 1.5], x1 + x2 = 3.0000, s = 0.0000
  rho = 2.0000, residual = 2.0000, step1 = converged, final = optimal, kappaA = 1414.2
```

No x satisfies both rows. With equal weights, both rows are least-squares rows on their violated sides (s = 0), and the estimate is the compromise x1 + x2 = 2 with ρ = √2. A large weight of a row (and its right-hand side) makes it nearly binding, at the cost of a larger κ(`A`); ρ then refers to the weighted system.

### 3. Bounds and Slack Signs

```matlab
% Bounds and slack signs: x1 + x2 + x3 <= 2, x1 - x3 = 0.5, x2 = 2.5 (infeasible for x >= 0)

A_ub   = [1 1 1];
b_ub   = 2;
A_eq   = [1 0 -1;
          0 1  0];
b_eq   = [0.5; 2.5];
cases  = {'x >= 0 (default)      ', {};
          'x2 <= 2, x3 = 0.25    ', {'bounds', [0 Inf; 0 2; 0.25 0.25]};
          'x >= 0, free slack    ', {'slack_sign', false};
          'x unbounded, s >= 0   ', {'non_negative', false}};
for k = 1:size(cases, 1)
    model = lppinv('A_ub', A_ub, 'b_ub', b_ub, 'A_eq', A_eq, 'b_eq', b_eq, cases{k, 2}{:});
    x     = model.x;
    fprintf('%s: x = %s, s = %7.4f, rho = %.4f\n', cases{k, 1}, ...
            mat2str(round(x' * 1e4) / 1e4), model.y(1), model.rho);
    fprintf('%24sA_ub*x = %.4f, A_eq*x = %s\n', '', A_ub * x, mat2str(round((A_eq * x)' * 1e4) / 1e4));
end
```

Output:

```text
x >= 0 (default)      : x = [0.1667 2.1667 0], s =  0.0000, rho = 0.5774
                        A_ub*x = 2.3333, A_eq*x = [0.1667 2.1667]
x2 <= 2, x3 = 0.25    : x = [0.25 2 0.25], s =  0.0000, rho = 0.8660
                        A_ub*x = 2.5000, A_eq*x = [0 2]
x >= 0, free slack    : x = [0.5 2.5 0], s = -1.0000, rho = 0.0000
                        A_ub*x = 3.0000, A_eq*x = [0.5 2.5]
x unbounded, s >= 0   : x = [0 2.5 -0.5], s =  0.0000, rho = 0.0000
                        A_ub*x = 2.0000, A_eq*x = [0.5 2.5]
```

With x ≥ 0, the three rows cannot all be met (ρ > 0); the bounds are always met exactly, and x2 ≤ 2 with the fixed x3 = 0.25 (lo = hi) increase ρ. With `'slack_sign'`, `false`, the inequality slack is free (s < 0), so the row imposes no restriction and the equalities are met exactly; with `'non_negative'`, `false`, the constraints are feasible with x3 < 0.

### 4. Step 2 and α

```matlab
% Step 2: alpha selects among the equally well-fitting solutions (x >= 0, inconsistent rows)
% x = X(:) row by row, X 3 x 3: row sums [1 10 10] and column sums [1 10 11] (21 vs 22),
% trace(X) <= 5

A_eq   = [kron(eye(3), ones(1, 3));                 % row sums
          kron(ones(1, 3), eye(3))];                % column sums
b_eq   = [1; 10; 10; 1; 10; 11];
A_ub   = reshape(eye(3), 1, []);                    % trace
b_ub   = 5;
for alpha = [0, 0.5, 1]                             % Lasso, Elastic Net, Ridge
    model = lppinv('A_ub', A_ub, 'b_ub', b_ub, 'A_eq', A_eq, 'b_eq', b_eq, 'alpha', alpha);
    fprintf('alpha = %.1f: rho = %.4f, residual = %.4f, solver = %s, final = %s\n', ...
            alpha, model.rho, model.residual, model.status.solver, model.status.final);
    disp(round(reshape(model.x, 3, 3)' * 1e4) / 1e4)
end
fprintf('trace slack s = %.4f\n', model.y(1));
try
    lppinv('A_ub', A_ub, 'b_ub', b_ub, 'A_eq', A_eq, 'b_eq', b_eq, 'alpha', [0 1]);
catch err
    fprintf('%s: %s\n', err.identifier, err.message);
end
```

Output:

```text
alpha = 0.0: rho = 0.4082, residual = 0.4082, solver = LINPROG, final = optimal
         0    1.1667         0
    0.8333    1.7500    7.5833
         0    6.9167    3.2500

alpha = 0.5: rho = 0.4082, residual = 0.4082, solver = QUADPROG, final = optimal
         0    0.4167    0.7500
    0.4167    2.3333    7.4167
    0.4167    7.0833    2.6667

alpha = 1.0: rho = 0.4082, residual = 0.4082, solver = QUADPROG, final = optimal
         0    0.4167    0.7500
    0.4167    2.3333    7.4167
    0.4167    7.0833    2.6667

trace slack s = 0.0000
mclsp:input: alpha must be a single value in [0, 1]; selection by NRMSE was removed in 5.0.0 - use clsp_cv_alpha.
```

The row and column sums are inconsistent, so the smallest achievable residual under x ≥ 0 and trace(X) ≤ 5 is ρ = 0.4082, attained for every α. α only selects among these solutions by their L1 and/or L2 distance to the anchor `zhat0`; for α = 0 (Lasso), several minimizers may exist, and `linprog` returns another one than pylppinv's CLARABEL. α must be a single value in [0, 1].

### 5. Reading the Results

```matlab
% Reading the results: status, Step 1 vs Step 2, summary, and a bootstrap t-test

rng(123456789);
A_ub   = abs(randn(10, 40));                        % A_ub*x >= 0 for x >= 0
b_ub   = 1 + rand(10, 1);                           % U(1, 2)
A_eq   = randn(5, 40);
b_eq   = A_eq * rand(40, 1);                        % consistent with x >= 0
b_ub(1) = -1;                                       % infeasible first row
model  = lppinv('A_ub', A_ub, 'b_ub', b_ub, 'A_eq', A_eq, 'b_eq', b_eq);

% results
f      = fieldnames(model.status);
for k = 1:numel(f)
    v = model.status.(f{k});
    if isempty(v), s = '[]'; elseif ischar(v), s = v;
    elseif islogical(v), s = mat2str(v); else, s = num2str(v, 6); end
    fprintf('%-12s: %s\n', f{k}, s);
end
fprintf('rho = %.6f  residual = %.6f\n', model.rho, model.residual);
fprintf('||zhat|| (Step 1) = %.6f  ||z|| (Step 2) = %.6f\n', norm(model.zhat), norm(model.z));
fprintf('violation of the first row: %.6f\n', A_ub(1, :) * model.x - b_ub(1));

clsp_summary(model)

disp('  Bootstrap t-test:');
res    = clsp_ttest(model, 'sample_size', 30, 'seed', 123456789);
for key = {'p_one_left', 'p_one_right', 'p_two_sided'}
    fprintf('    %s: %.6f\n', key{1}, res.(key{1}));
end
```

Output:

```text
step1       : converged
rho         : bvls
final       : optimal
solver      : QUADPROG
retry       : []
polish      : true
tol_v       : 0.000125155
kkt_error   : 1.23867e-14
bound_error : 0
eq_error    : 2.37663e-15
scale       : false
rho = 2.942375  residual = 2.942375
||zhat|| (Step 1) = 1.643457  ||z|| (Step 2) = 1.643457
violation of the first row: 1.930359
Estimator Configuration:
  Generalized inverse:    Moore-Penrose
  Iterations (r):                    1
  Tolerance:                 1.490e-08
  Final correction:               true
  Regularization (alpha):            1
  Bounds (x):                 [0, Inf]
  Slack sign (S >= 0):            true
  Column scaling:                false
  Fixed variables:                  41

Numerical Stability:
  kappaC:                       8.8219
  kappaB:                       1.0000
  kappaA:                       8.8219
  rank:                             15

Goodness of Fit:
  r2_partial:                      NaN
  nrmse:                        0.4612
  nrmse_partial:                   NaN
  z_lower:        min=   -2.1876  max=         0  mean=   -0.1933  sd=    0.4613
  z_upper:        min=         0  max=    4.2381  mean=    0.3745  sd=    0.8937
  x_lower:        min=   -2.1876  max=         0  mean=   -0.1507  sd=    0.4450
  x_upper:        min=         0  max=    4.2381  mean=    0.2920  sd=    0.8621
  y_lower:        min=   -1.2368  max=         0  mean=   -0.3636  sd=    0.5102
  y_upper:        min=         0  max=    2.3961  mean=    0.7043  sd=    0.9884
  Bootstrap t-test:
    p_one_left: 0.997819
    p_one_right: 0.002181
    p_two_sided: 0.004362
```

The first inequality row cannot be met for x ≥ 0 (`A_ub` ≥ 0 elementwise and b_ub(1) = −1), so ρ > 0 and the estimate violates it. `status` reports a converged bounded Step 1 and a verified Step 2; ‖zhat‖ = ‖z‖, since the Step 1 estimate already is the minimum-norm point of the solution set. `clsp_summary` and `clsp_ttest` are those of mclsp.

## User Reference

For comprehensive information on the estimator's capabilities, advanced configuration options, and implementation details, please refer to the [mclsp package](https://github.com/econcz/mclsp "Convex Least Squares Programming"), on which LPPinv is based, and to `help lppinv`.

To ensure cross-platform reproducibility, all CLSP implementations use a modified condition number function based on singular values, with a relative cutoff equal to `cond_tolerance * the largest singular value`.

```matlab
model = lppinv('c', [], 'A_ub', [], 'b_ub', [], 'A_eq', [], 'b_eq', [], ...
               'non_negative', true, 'bounds', [], 'replace_value', NaN, ...
               'tolerance', sqrt(eps), 'cond_tolerance', [], 'slack_sign', true, ...)
```

**LPPinv Options:**

`'c'` : *numeric vector* of length *p*, optional<br>
Objective function coefficients. Accepted for API parity with pylppinv (and `scipy.optimize.linprog`); not used by CLSP (the objective is not optimized).

`'A_ub'` : *numeric matrix* of size *i* × *p*, optional<br>
Matrix for inequality constraints `A_ub`*x ≤ `b_ub`. Each row receives a slack variable s_i (S_ii = +1). A vector is read as a single row.

`'b_ub'` : *numeric vector* of length *i*, optional<br>
Right-hand side vector for inequality constraints. Rows with `Inf` impose no restriction and are dropped; `-Inf` raises an `mlppinv:input` error (no x satisfies `A_ub`[i, :]*x ≤ −Inf); `NaN` raises an `mclsp:input` error.

`'A_eq'` : *numeric matrix* of size *j* × *p*, optional<br>
Matrix for equality constraints `A_eq`*x = `b_eq`. A vector is read as a single row.

`'b_eq'` : *numeric vector* of length *j*, optional<br>
Right-hand side vector for equality constraints. ±`Inf` raises an `mlppinv:input` error; `NaN` raises an `mclsp:input` error.

`'non_negative'` : *logical*, default = `true`<br>
If `true`, a missing lower bound is replaced by 0, and negative bounds raise an `mlppinv:input` error. If `false`, no default nonnegativity is applied.

`'bounds'` : `[]`, `[low high]` or a *p* × 2 *matrix*, optional<br>
Bounds on variables, passed to `clsp` as `'bounds'` and enforced exactly in both steps (bounded-variable least squares in Step 1, constraints in Step 2). A single pair `[low high]` is applied to all variables; a *p* × 2 matrix gives one pair per variable. `NaN` denotes a missing side (a missing lower bound becomes 0 if `'non_negative'` is `true`, a missing upper bound is unbounded) and ±`Inf` an unbounded side; a `-Inf` lower bound (or any negative bound) requires `'non_negative', false`; low = high fixes a variable; low ≤ high is required. If `[]`, defaults to `[0 Inf]` for each variable (non-negativity) or, with `'non_negative', false`, to no bounds.

`'replace_value'` : *numeric*, `NaN` or `[]`, default = `NaN`<br>
Final replacement value for any component of the returned x that violates the specified bounds by more than the given tolerance. Since the bounds are enforced exactly by CLSP, this is only a safeguard (`model.status.bound_error` reports the largest bound violation, 0 in practice). If `[]`, no component is replaced.

`'tolerance'` : *numeric*, default = `sqrt(eps)`<br>
Tolerance of CLSP (passed as `tolerance`: the bound and KKT tolerances of the bounded first step and the bound tolerance of the second-step verification, tol_v = sqrt(`tolerance`) · s_u, where s_u = ‖zhat‖_∞ (else ‖zhat0‖_∞) is the scale of the unknowns) and of the bounds in `replace_value`.

`'cond_tolerance'` : *numeric* or `[]`, default = `[]`<br>
Singular-value cutoff for the custom condition number function. If `[]`, the implementation uses an internal relative cutoff of `1e-14`.

`'slack_sign'` : *logical*, default = `true`<br>
If `true`, the slacks of the inequality rows must be ≥ 0 (mclsp's `slack_sign`), so that each row `A_ub`[i, :]*x ≤ `b_ub`[i] is free on its feasible side and a least-squares row on its infeasible side. If `false`, the slacks are free and the inequality rows impose no restriction (Example 3).

Please note that either `A_ub` and `b_ub` or `A_eq` and `b_eq` must be provided.

**CLSP Options** (passed to `clsp` of [mclsp](https://github.com/econcz/mclsp)):<br>
`'r'` : *integer*, default = `1`<br>
Number of refinement iterations. Since LPPinv has no model rows (`M`), the refinement has no effect (`model.r` = 1).

`'rcond'` : *numeric* or *logical*, default = `[]` (`false`)<br>
Relative cutoff on the singular values of `A`, which defines `A`_k (used in both steps). `false`: sqrt(max(size(`A`))·eps); `true`: `tolerance`; a number: the given cutoff. A discarded singular value is treated as an exact zero.

`'iteration_limit'` : *integer*, default = `[]` (*50*)<br>
Maximum number of passes of the bounded first step, after which the `lsqlin` fallback is used.

`'final'` : *logical*, default = `[]` (`true`)<br>
If `true`, the second step is solved: z minimizes a weighted L1/L2 norm around the unbounded first-step estimate `zhat0` subject to `A`_k`z` = w* and to the bounds and slack signs, where w* = `A`_k`zhat` is the fitted vector of the bounded least-squares problem of the first step. If `false`, `z` = `zhat`.

`'alpha'` : *numeric* or `[]`, default = `[]`<br>
    Regularization parameter (weight) in the final convex program, a single value in [0, 1]:<br>
    - `α = 0`: Lasso (L1 norm)<br>
    - `α = 1`: Tikhonov Regularization/Ridge (L2 norm)<br>
    - `0 < α < 1`: Elastic Net, whose effect depends on the units of x (see the limitations of mclsp)<br>
    If `[]`, α = 1: the solution is then unique and, for `Z` = I, the minimum-norm point (x, s) among the bounded least-squares solutions. A vector, `NaN`, `Inf`, non-numeric and out-of-range values raise an `mclsp:input` error (the selection by NRMSE was removed in pylppinv 5.0.0, since all α attain the same residual).

`'solver'` : *char* or `[]`, default = `[]`<br>
Solver of the second step (*'quadprog'*, *'linprog'* for α = 0 or *'dual newton'* for α = 1; default: `linprog` for α = 0, `quadprog` for α > 0, retried with the dual Newton method at α = 1).

The options `'problem'`, `'C'`, `'S'`, `'M'`, `'b'`, `'Z'` and `'scale'` of `clsp` are not passed: LPPinv builds the canonical form itself (unknown options raise an `mlppinv:input` error).

**Value:**
The fitted CLSP model (*struct*; see the mclsp README for all fields). Selected fields:

`model.x` : *numeric vector*<br>
the *p* variables x.

`model.y` : *numeric vector*<br>
the slacks s of the inequality rows (s = `b_ub` − `A_ub`*x up to the misfit of the rows; empty without `A_ub`).

`model.z`, `model.zhat`, `model.zhat0` : *numeric vector*<br>
final solution z = (x, s), first-step (bounded least-squares) estimate, and unbounded first-step estimate `A`_k⁺`b` (the anchor of the second step).

`model.A`, `model.b` : *numeric matrix*, *numeric vector*<br>
canonical matrix [`A_ub` | I; `A_eq` | 0] and right-hand side [`b_ub`; `b_eq`] (without the dropped rows).

`model.x_lb`, `model.x_ub`, `model.bounds`, `model.slack_sign`<br>
bounds on x as applied (−`Inf`/`Inf` if unbounded), as passed to CLSP (one pair per variable), and the sign restriction of the slacks.

`model.rho`, `model.residual`<br>
smallest residual norm ‖`b` − w*‖₂ under the bounds (0 if the constraints are feasible within the numerical rank of `A`, i.e. on the system retained by the cutoff `rcond`; the original constraints can be feasible with ρ > 0, see Limitations; `NaN` if `final` is `false`) and residual norm ‖`b` − `A``z`‖₂ of the returned z.

`model.status` : *struct*<br>
statuses of the last solve: `step1`, `rho`, `final`, `solver`, `retry`, `polish`, `tol_v`, `kkt_error`, `scale`, `bound_error`, `eq_error` (Example 5).

`model.fixed`, `model.fixed_at`, `model.rank`, `model.sv_discarded`<br>
components of z in the final working set of the first step (fixed at a bound; a free component can also end at a bound: with `A_eq` = I₂, `b_eq` = (2, 1) and bounds (0, 2), x = (2, 1) with no component fixed) and the pass of fixing, effective rank of `A`·`Z`, and discarded singular values.

`model.kappaC`, `model.kappaB`, `model.kappaA`<br>
spectral κ() for the constraint rows, for *B* = `A`*C_canon*⁺ and for `A` (without model rows, `A` consists of the constraint rows only).

`model.nrmse`, `model.z_lower`, `model.z_upper`, `model.x_lower`, `model.x_upper`, `model.y_lower`, `model.y_upper`<br>
NRMSE of the constraint rows and heuristic condition-weighted sensitivity bands (`nrmse_partial` and `r2_partial` are `NaN` without model rows).

`clsp_summary`, `clsp_corr` (row-deletion diagnostics of the constraint rows) and `clsp_ttest` of mclsp apply to the model. `clsp_cv_alpha` is not informative for LPPinv, since it holds out model rows, which LPPinv does not have; it returns α = 1 with a warning.

**Errors:**<br>
An error with the identifier `mlppinv:input` (the counterpart of `LPPinvInputError` in pylppinv and `lppinvError` in rlppinv) is raised if no complete constraint set (`'A_ub'`, `'b_ub'`) or (`'A_eq'`, `'b_eq'`) is given; if a matrix and its right-hand side have different numbers of rows, or `A_ub` and `A_eq` different numbers of columns; if the number of bounds is neither 1 nor the number of variables, or a bound is not a (low, high) pair; for negative bounds with `'non_negative', true`; for `b_ub` = `-Inf` or an infinite `b_eq`; if no row with a finite right-hand side remains; for unknown options; and for complex or non-numeric data. Errors detected by mclsp (e.g. low > high, `NaN` in `b_ub` or an invalid `'alpha'`) have the identifier `mclsp:input`.

```matlab
try
    lppinv('A_ub', eye(2), 'b_ub', [1 -Inf]);
catch err
    disp(err.message)       % err.identifier is 'mlppinv:input'
end
% b_ub must not contain -Inf (no x satisfies A_ub*x <= -Inf).
```

| Message | Cause |
|---|---|
| At least one complete constraint set (A_ub, b_ub) or (A_eq, b_eq) must be provided. | Neither pair is given, or a matrix without its right-hand side (or vice versa). |
| A_ub and b_ub must have the same number of rows: …. / A_eq and b_eq must have the same number of rows: …. | Non-conformable right-hand side. |
| A_ub and A_eq must have the same number of columns: …. | Different numbers of variables. |
| b_ub must not contain -Inf (no x satisfies A_ub*x <= -Inf). / b_eq must not contain Inf or -Inf. | An impossible constraint; it is not dropped, since that would hide the infeasibility. |
| At least one constraint with a finite right-hand side must be provided. | All rows have `b_ub` = `Inf`. |
| Bounds length … does not match number of variables …. / Each bounds element must be a (low, high) pair. | Malformed `'bounds'`. |
| Negative lower or upper bounds are not allowed in linear programs. | A negative bound (including `-Inf`) with `'non_negative', true`; use `'non_negative', false`. |
| … must be true or false. / replace_value must be empty, NaN or a number. | Invalid `'non_negative'`, `'slack_sign'` or `'replace_value'`. |
| A_eq must be a real numeric array. (likewise `A_ub`, `b_ub`, `b_eq`) | Complex or non-numeric data (e.g. `char`, `cell`). |
| lppinv: options must be name-value pairs. / lppinv: unknown option '…'. | Malformed name-value arguments. |

## Warnings and Troubleshooting

mlppinv issues no warnings of its own: the warnings of a fit come from mclsp (identifier `mclsp:warn`), i.e. from a bounded first step that did not converge (the `lsqlin` fallback is then used, `status.step1` = *'bvls fallback'*, or the last feasible point is kept) or from a second step that fell back to `zhat` (`status.final` = *'fallback: \<reason\>'*). See the section *Warnings and Troubleshooting* of the [mclsp README](https://github.com/econcz/mclsp "Convex Least Squares Programming") for their meaning and remedies (`'scale'` is not passed by LPPinv; use another `'solver'`, a larger `'iteration_limit'` or `'rcond'`). The reliable way to check a fit programmatically is `model.status` (Example 5); `warning('off', 'mclsp:warn')` silences the warnings and `warning('error', 'mclsp:warn')` turns them into errors.

## Limitations

- **The objective is not optimized.** `'c'` is accepted for API parity with pylppinv but is not used: for constraints feasible within the numerical rank of `A`, LPPinv returns the minimum-norm feasible point (α = 1) or the feasible point closest to the anchor `zhat0` in the L1/L2 sense (α < 1), not an optimal vertex of the LP (Example 1). For the LP optimum, use an LP solver.
- **Soft constraint rows.** The inequality and equality rows are least-squares rows: for infeasible constraints, they are traded off against each other and are not met exactly (Example 2); a hard-constraint mode is not implemented in mclsp. Only the bounds on x and the signs of the slacks are enforced exactly. A large row weight approximates a hard row at the cost of a larger κ(`A`).
- **Numerical rank.** A direction of `A` discarded by the cutoff `rcond` is treated as an exact zero, so that a feasible but ill-conditioned system can be returned with ρ > 0: with `A_eq` = diag(1, 10⁻⁹) and `b_eq` = (1, 2), the default fit is x = (1, 0) with ρ = 2 and the status *'optimal'*, although x = (1, 2·10⁹) is feasible (here, `'rcond', 0` or `'scale', true` recovers it, with other implications for other data). Check the residuals of the original rows: of the equalities, and the positive parts of the violations of the inequalities.
- **The norm includes the slacks.** The minimum-norm selection of Step 2 (α = 1) minimizes ‖x‖² + ‖s‖², not ‖x‖² alone, so the result depends on how the inequality rows are scaled (LPPinv does not pass `'scale'`).
- **Numerical range.** All steps use `A`_k, so a singular value below the cutoff `rcond` is treated as an exact zero, and ρ is the smallest residual only within the numerical range of `A`.
- **Accuracy of Step 2.** The second step is verified to the tolerance tol_v = sqrt(`tolerance`) · s_u (feasibility, not optimality); values near an active bound may differ from the exact minimizer of Step 2 by a small multiple of the solver tolerance.
- **No model rows.** LPPinv has no model rows, so `r` > 1, `nrmse_partial`, `r2_partial`, `clsp_ttest(model, 'partial', true)` and `clsp_cv_alpha` have no effect or are not informative.
- **Dense linear algebra.** All matrices are dense, every solve computes an SVD of the (i + j) × (p + i) canonical matrix and passes it to `quadprog` or `linprog`, so time and memory grow quickly with the number of variables (see the mclsp README).

## MATLAB-Specific Differences

mlppinv 1.0.0 follows pylppinv 5.0.0 in its canonical form, defaults, results, statuses and errors. The differences are those of [mclsp](https://github.com/econcz/mclsp#matlab-specific-differences) (`quadprog` and `linprog` of the Optimization Toolbox, the dual Newton retry at α = 1, value semantics, 1-based indices) and the following:

- **Inputs.** `[]` and `NaN` replace *None* and *nan*; `'bounds'` are given as `[lo hi]` or a *p* × 2 matrix with `NaN` or ±`Inf` for an unbounded side; `'A_ub'`, `'b_ub'`, `'A_eq'` and `'b_eq'` must be real numeric arrays (a vector as a matrix is one row).
- **Options.** The CLSP options `'r'`, `'final'`, `'alpha'`, `'iteration_limit'`, `'rcond'` and `'solver'` are passed to `clsp`; `'Z'` and `'scale'` are not (an unknown option is an error).
- **Errors.** Errors have the identifier `mlppinv:input` (pylppinv: `LPPinvInputError`, rlppinv: `lppinvError`) or `mclsp:input`, with the messages of pylppinv (`@` written as `*`).

`tests/test_mlppinv.m` (19 tests) checks the estimator against pylppinv 5.0.0 (mclsp is found as a sibling folder). On 40 random LP-type problems (inequality and equality rows, bounds, free variables; α ∈ {0, 0.5, 1}), mlppinv (MATLAB R2026b) and pylppinv 5.0.0 gave the same statuses and z (for α = 0, the Lasso objective) within 1.7·10⁻⁷. In GNU Octave 11.3 (without the toolbox, α = 1 only), all 19 tests pass and the 14 problems at α = 1 agree within 1.2·10⁻¹⁴.

```matlab
addpath('path/to/mlppinv/tests'); test_mlppinv
```

## What's New in 1.0.0

Version 1.0.0 is the first release: the MATLAB implementation of pylppinv 5.0.0 and rlppinv 3.0.0 for every α on mclsp 1.0.0 (Optimization Toolbox), after Stata's lppinv 2.0.0; the full list is in [CHANGELOG.md](CHANGELOG.md).

- `lppinv`: linear programs (`A_ub`*x ≤ `b_ub`, `A_eq`*x = `b_eq`, x ≥ 0 or other bounds) in the canonical form of CLSP with signed inequality slacks, rows with `b_ub` = `Inf` dropped, and `'replace_value'`; `'alpha'` and `'solver'` are passed to `clsp`; `A_ub`, `b_ub`, `A_eq` and `b_eq` must be real numeric arrays.
- Errors with the identifier `mlppinv:input` and the messages of pylppinv.
- Test suite `tests/test_mlppinv.m` (19 tests; references of pylppinv 5.0.0).

## Citing

If you use LPPinv in your work, please cite the method:

Bolotov, I. (2025). CLSP: Linear Algebra Foundations of a Modular Two-Step Convex Optimization-Based Estimator for Ill-Posed Problems. *Mathematics*, *13*(21), 3476. [https://doi.org/10.3390/math13213476](https://doi.org/10.3390/math13213476)

and the version of the package you used:

mlppinv, version 1.0.0: Linear Programming via Regularized Least Squares [MATLAB package]. [https://github.com/econcz/mlppinv](https://github.com/econcz/mlppinv)

```bibtex
@article{bolotov2025clsp,
  author  = {Bolotov, I.},
  title   = {{CLSP}: Linear Algebra Foundations of a Modular Two-Step Convex
             Optimization-Based Estimator for Ill-Posed Problems},
  journal = {Mathematics},
  year    = {2025},
  volume  = {13},
  number  = {21},
  pages   = {3476},
  doi     = {10.3390/math13213476}
}

@manual{mlppinv,
  title   = {{mlppinv}: Linear Programming via Regularized Least Squares},
  note    = {MATLAB package version 1.0.0},
  url     = {https://github.com/econcz/mlppinv}
}
```

## Acknowledgements

The preparation of version 1.0.0 — code, tests and documentation — was assisted by Claude (Anthropic), an AI assistant.

## Bibliography
Bolotov, I. (2025). CLSP: Linear Algebra Foundations of a Modular Two-Step Convex Optimization-Based Estimator for Ill-Posed Problems. *Mathematics*, *13*(21), 3476. [https://doi.org/10.3390/math13213476](https://doi.org/10.3390/math13213476)

## License
MIT License — see the [LICENSE](LICENSE) file.
