# mlppinv — Linear Programming via Regularized Least Squares for MATLAB

[![View mlppinv on File Exchange](https://www.mathworks.com/matlabcentral/images/matlab-file-exchange.svg)](https://www.mathworks.com/matlabcentral/fileexchange/185408-mlppinv)

![mlppinv: linear programs as least-squares problems](resources/mlppinv.png)

**Linear Programming via Regularized Least Squares (LPPinv)** is a two-step estimation method that reformulates linear programs as structured least-squares problems.

Based on the [Convex Least Squares Programming (CLSP)](https://github.com/econcz/mclsp "Convex Least Squares Programming") framework (MATLAB package [mclsp](https://github.com/econcz/mclsp)), LPPinv solves linear inequality, equality and bound constraints by (1) constructing a canonical constraint system and computing a pseudoinverse projection, enforcing the bounds on the variables and the signs of the inequality slacks by bounded-variable least squares, followed by (2) a convex-programming correction stage that selects, among the equally well-fitting solutions, the one closest to the pseudoinverse estimate in a Lasso, Ridge or Elastic Net sense.

LPPinv is intended for **underdetermined**, **ill-posed** and **infeasible** linear problems. An LP solver optimizes the objective `c` over the feasible set (and returns no solution if the constraints are infeasible); LPPinv fits the constraint rows and uses its norm criterion to select a solution: if the constraints are feasible (within the numerical rank of `A`; see Limitations), LPPinv returns a feasible point (for the default α = 1, the one of minimum norm); if they are not, it returns the least-squares compromise between the constraint rows.

The objective `'c'` is accepted for compatibility with the Python package (and `scipy.optimize.linprog`) but is **not optimized**: LPPinv is not an LP solver (see [Example 1](#1-lppinv-vs-an-lp-solver) and [Limitations](#limitations)).

Version 1.1.4 implements [rlppinv 3.1.0](https://cran.r-project.org/package=rlppinv) and [pylppinv 5.1.0](https://github.com/econcz/pylppinv) for every α using [mclsp 1.1.2](https://github.com/econcz/mclsp).

The dedicated Ridge implementation is [mlppinvl2](https://github.com/econcz/mlppinvl2). See [Installation](#installation) for the toolbox-free paths in the full estimator and [MATLAB-Specific Differences](#matlab-specific-differences) for parity results. All calculations use double precision. See [CHANGELOG.md](CHANGELOG.md) for the release notes.

## Contents

- [Installation](#installation)
- [How LPPinv Works](#how-lppinv-works): [The Canonical Form](#the-canonical-form), [The Estimator](#the-estimator)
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
- [What's New in 1.1.4](#whats-new-in-114)
- [Citing](#citing)
- [Acknowledgments](#acknowledgments) · [Bibliography](#bibliography) · [License](#license)

## Installation

In MATLAB, install mlppinv from [File Exchange](https://www.mathworks.com/matlabcentral/fileexchange/185408-mlppinv) (Add-Ons › Get Add-Ons) or by opening `mlppinv.mltbx` from the [latest release](https://github.com/econcz/mlppinv/releases/latest); either way, mclsp is installed as well. The conda channel ilyabolotov has the package `matlab-mlppinv` (`conda install -c ilyabolotov matlab-mlppinv`), with its dependencies.

To use a copy of the source instead, add the folders to the path:

```matlab
addpath('path/to/mclsp')
addpath('path/to/mlppinv')
```

Use MATLAB R2016b or later with [mclsp 1.1.2](https://github.com/econcz/mclsp); the release was tested on MATLAB R2026b (with the Optimization Toolbox) and R2025b (without it) and on GNU Octave 11.3, not on R2016b itself. With Optimization Toolbox, `linprog` and `quadprog` solve Step 2 and `lsqlin` is available if Step 1 reaches its pass limit. Without the toolbox, a feasible anchor is optimal for every α and the default Ridge solve can retry with dual Newton. If Lasso or Elastic Net needs a solver, the fit retains `zhat`, warns and records `fallback: ...` in `model.status.final`. This preserves the Step 1 fit; it does not certify the requested penalty optimum.

## How LPPinv Works

### The Canonical Form

`lppinv` accepts the constraints of a linear program: `A_ub`*x ≤ `b_ub`, `A_eq`*x = `b_eq` and `bounds` on x. Each inequality row receives a slack variable s ≥ 0, and the constraints are written as one linear system in the canonical form of CLSP:

```text
A z = b,      A = [ A_ub  I ]      z = [ x ]      b = [ b_ub ]
                  [ A_eq  0 ]          [ s ]          [ b_eq ]

lb ≤ x ≤ ub   (bounds, x ≥ 0 by default),   s ≥ 0   (slack_sign = true)
```

In the notation of mclsp, LPPinv solves a general problem with `C` = [`A_ub`; `A_eq`], `S` = [I; 0] (S_ii = +1 encodes "≤"), no model rows (`M`), `bounds` on x and `'slack_sign', true` (the defaults).

- **Infinite right-hand sides.** Rows with `b_ub` = `Inf` impose no restriction and are dropped together with their slacks; `b_ub` = `-Inf` (no x satisfies the row) and an infinite `b_eq` raise an `mlppinv:input` error.
- **Results.** x is returned as `model.x` and s as `model.y`.
- **Bounds.** Both steps enforce the variable bounds and signed slacks. `replace_value` is a final safeguard on the returned `x`.

### The Estimator

LPPinv solves the canonical system by [Convex Least Squares Programming (CLSP)](https://github.com/econcz/mclsp "Convex Least Squares Programming") in two steps. The expressions below use the default identity projector and no column scaling.

1. **Step 1** finds the best least-squares fit of the constraint rows under the bounds and slack signs: from the unbounded estimate zhat0 = `A`_k⁺`b` (`model.zhat0`; `A`_k is `A` with the singular values below the cutoff `rcond` set to zero), bounded-variable least squares (Lawson–Hanson, Stark–Parker), verified by the full KKT conditions and with an `lsqlin` fallback, computes

   ```text
   zhat ∈ argmin ‖b − A_k z‖₂   subject to   lb ≤ x ≤ ub,   s ≥ 0
   ```

   (`model.zhat`, `model.status.step1`).
2. **Step 2** (`'final', true`, the default) keeps the fitted vector w* = `A`_k·zhat and selects, among all solutions that attain it, the one closest to zhat0 in a Lasso, Ridge or Elastic Net sense (α):

   ```text
   z* = argmin (1 − α)‖z − zhat0‖₁ + α‖z − zhat0‖₂²
        subject to   A_k z = w*,   lb ≤ x ≤ ub,   s ≥ 0
   ```

   The solution is verified (`model.status.final`); if the solver fails, z = zhat is returned with a warning.

The properties that matter most in practice:

- **Soft rows, exact bounds.** The rows of `A` are fitted *in least squares*, as in mclsp: if the constraints are feasible within the numerical rank of `A`, they are met (up to the numerical tolerance); if they are infeasible, the misfit of the rows is traded off in least squares. An inequality row is free on its feasible side (its slack s ≥ 0 absorbs the difference) and a least-squares row on its infeasible side (s = 0); an equality row is a least-squares row. Only the bounds on x and the signs of the slacks are hard restrictions; there is no hard-constraint mode, although an individual row can still be met exactly.
- **The objective `c` is not optimized.** An LP solver optimizes `c` over the feasible set; LPPinv ignores `c` and selects by its norm criterion. For feasible constraints and α = 1, the minimum-norm feasible point need not be optimal for the LP ([Example 1](#1-lppinv-vs-an-lp-solver)).
- **ρ and `residual`.** ρ = ‖`b` − `A`_k·zhat‖₂ (`model.rho`) is the smallest residual norm of the *retained* system `A`_k under the bounds: 0 if the constraints are feasible within the numerical rank of `A` (feasibility within this rank, not that every row holds exactly) and positive otherwise, i.e. ρ measures the infeasibility of the constraint system. `model.residual` is the residual of the returned z on the original `A`; it equals ρ up to solver accuracy unless singular values were discarded.
- **α.** All α attain the same residual ρ and only select among the equally well-fitting solutions. For α = 1 (Ridge, the default), z* is the minimum-norm point (x, s), i.e. the point with the smallest ‖x‖² + ‖s‖² among all bounded least-squares solutions: for feasible constraints, the feasible point of minimum norm. For α = 0 (Lasso) and 0 < α < 1 (Elastic Net), z* minimizes the L1 or mixed distance to zhat0.
- **Working set.** `model.fixed` (over z, i.e. x followed by s) reports the final working set of Step 1, i.e. the variables that the active-set method fixed at a bound; it is not the set of binding bounds.

The default cutoff is sqrt(max(size(`A`))·eps); the condition numbers use `cond_tolerance`, not `rcond`. See the [mclsp README](https://github.com/econcz/mclsp "Convex Least Squares Programming") for the details of the algorithm, the solvers and the verification.

## Quick Example

The output below is from MATLAB R2026b with Optimization Toolbox. The examples also run on R2025b without it; solver names, retries and the lower-α results in Example 4 depend on availability. The Quick Example and Example 5 use MATLAB's random generator; the same seed in R or Python gives different data.

```matlab
% LPRLS/QPRLS, based on an underdetermined problem with x >= 0

rng(123456789);

% sample (dataset)
% underdetermined LP/QP matrix
A_ub   = randn(50, 500);
% underdetermined LP/QP matrix
A_eq   = randn(25, 500);
% may be inconsistent with A_ub
b_ub   = randn(50, 1);
% may be inconsistent with A_eq
b_eq   = randn(25, 1);
% a solution without refinement (r = 1)
% unique, minimum-norm (alpha = 1)
model  = lppinv( ...
             'A_ub', A_ub, 'A_eq', A_eq, 'b_ub', b_ub, 'b_eq', b_eq, ...
             'non_negative', true, ...              % x >= 0 (default)
             'r', 1, ...
             'alpha', 1);

% results
x      = model.x(:);
s      = model.y;                                   % slacks of the A_ub rows
fprintf('status: %s / %s\n', model.status.step1, model.status.final);
fprintf('x hat: min = %.4f  max = %.4f  zeros = %d of %d\n', ...
        min(x), max(x), nnz(x == 0), numel(x));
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
rho = 1.9e-15  residual = 2.6e-15
max(A_ub*x - b_ub) = 6.7e-16
max|A_eq*x - b_eq| = 4.4e-16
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
  nrmse:                     3.031e-16
  nrmse_partial:                   NaN
  z_lower:        min=         0  max=    0.1086  mean=    0.0145  sd=    0.0210
  z_upper:        min=         0  max=    0.1086  mean=    0.0145  sd=    0.0210
  x_lower:        min=         0  max=    0.1086  mean=    0.0158  sd=    0.0216
  x_upper:        min=         0  max=    0.1086  mean=    0.0158  sd=    0.0216
  y_lower:        min=         0  max=    0.0074  mean=    0.0020  sd=    0.0025
  y_upper:        min=         0  max=    0.0074  mean=    0.0020  sd=    0.0025
```

The constraints are feasible (ρ ≈ 0): the estimate satisfies `A_ub`*x ≤ `b_ub` and `A_eq`*x = `b_eq` up to rounding, with x ≥ 0 and s ≥ 0 enforced exactly. Among the feasible points, Step 2 (α = 1) returns the one with the smallest ‖x‖² + ‖s‖². *Fixed variables* counts the components of z = (x, s) in the final Step 1 working set. That count need not coincide with the zeros of the final x. The goodness-of-fit statistics of `clsp_summary` refer to the constraint rows (there are no model rows, so `r2_partial` and `nrmse_partial` are `NaN`).

## Examples

### 1. LPPinv vs. an LP Solver

```matlab
% LP: maximize x1 + 2 x2 subject to x1 + x2 <= 4, x1 - x2 <= 1,
% x1 + 3 x2 <= 9, x >= 0

c      = [-1; -2];                                  % linprog minimizes c'*x
A_ub   = [1  1;
          1 -1;
          1  3];
b_ub   = [4; 1; 9];
% the LP optimum: the intersection of rows 1 and 3
x_lp   = A_ub([1 3], :) \ b_ub([1 3]);
% c is accepted, but not used
model  = lppinv('c', c, 'A_ub', A_ub, 'b_ub', b_ub);

% results
fprintf('LP:      x = %s  c''*x = %.4f\n', ...
        mat2str(round(x_lp' * 1e4) / 1e4), c' * x_lp);
fprintf('lppinv:  x = %s  c''*x = %.4f\n', ...
        mat2str(round(model.x' * 1e4) / 1e4), c' * model.x);
fprintf('slacks s = b_ub - A_ub*x: %s\n', mat2str(round(model.y' * 1e4) / 1e4));
fprintf('rho = %.1e  status: %s\n', model.rho, model.status.final);
```

Output:

```text
LP:      x = [1.5 2.5]  c'*x = -6.5000
lppinv:  x = [2 2]  c'*x = -6.0000
slacks s = b_ub - A_ub*x: [0 1 1]
rho = 1.1e-16  status: optimal
```

The LP maximum is 6.5: adding inequalities 1 and 3 gives 2x₁ + 4x₂ ≤ 13 and their intersection attains equality. `lppinv` ignores `c`. Its minimum-norm feasible point (2, 2) gives 6 instead.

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
    fprintf(['  rho = %.4f, residual = %.4f, step1 = %s, final = %s, ', ...
             'kappaA = %.1f\n'], ...
            model.rho, model.residual, model.status.step1, ...
            model.status.final, model.kappaA);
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
% Bounds and slack signs: x1 + x2 + x3 <= 2, x1 - x3 = 0.5, x2 = 2.5
% (infeasible for x >= 0)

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
    model = lppinv('A_ub', A_ub, 'b_ub', b_ub, 'A_eq', A_eq, 'b_eq', b_eq, ...
                   cases{k, 2}{:});
    x     = model.x;
    fprintf('%s: x = %s, s = %7.4f, rho = %.4f\n', cases{k, 1}, ...
            mat2str(round(x' * 1e4) / 1e4), model.y(1), model.rho);
    fprintf('%24sA_ub*x = %.4f, A_eq*x = %s\n', '', A_ub * x, ...
            mat2str(round((A_eq * x)' * 1e4) / 1e4));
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
% Step 2: alpha selects among the equally well-fitting solutions (x >= 0,
% inconsistent rows)
% x = X(:) row by row, X 3 x 3: row sums [1 10 10] and column sums [1 10 11]
% (21 vs 22), trace(X) <= 5

A_eq   = [kron(eye(3), ones(1, 3));                 % row sums
          kron(ones(1, 3), eye(3))];                % column sums
b_eq   = [1; 10; 10; 1; 10; 11];
A_ub   = reshape(eye(3), 1, []);                    % trace
b_ub   = 5;
for alpha = [0, 0.5, 1]                             % Lasso, Elastic Net, Ridge
    model = lppinv('A_ub', A_ub, 'b_ub', b_ub, 'A_eq', A_eq, 'b_eq', b_eq, ...
                   'alpha', alpha);
    fprintf(['alpha = %.1f: rho = %.4f, residual = %.4f, solver = %s, ', ...
             'final = %s\n'], ...
            alpha, model.rho, model.residual, model.status.solver, ...
            model.status.final);
    disp(round(reshape(model.x, 3, 3)' * 1e4) / 1e4)
    d = model.z - model.zhat0;
    fprintf('penalty = %.6f  fitted-row error = %.1e  bound error = %.1e\n', ...
            (1-alpha)*norm(d,1) + alpha*norm(d)^2, ...
            norm(model.A*(model.z-model.zhat), Inf), model.status.bound_error);
end
fprintf('trace slack s = %.4f\n', model.y(1));
try
    lppinv('A_ub', A_ub, 'b_ub', b_ub, 'A_eq', A_eq, 'b_eq', b_eq, ...
           'alpha', [0 1]);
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

penalty = 15.388889  fitted-row error = 2.8e-16  bound error = 0.0e+00
alpha = 0.5: rho = 0.4082, residual = 0.4082, solver = QUADPROG, final = optimal
         0    0.4167    0.7500
    0.4167    2.3333    7.4167
    0.4167    7.0833    2.6667

penalty = 21.530093  fitted-row error = 8.3e-16  bound error = 0.0e+00
alpha = 1.0: rho = 0.4082, residual = 0.4082, solver = QUADPROG, final = optimal
         0    0.4167    0.7500
    0.4167    2.3333    7.4167
    0.4167    7.0833    2.6667

penalty = 27.671296  fitted-row error = 1.2e-15  bound error = 0.0e+00
trace slack s = 0.0000
mlppinv:input: alpha must be a single value in [0, 1]; selection by NRMSE was removed in 5.0.0.
```

The row and column sums are inconsistent. Each penalty selects a point with the same least-squares fitted rows and ρ ≈ 0.4082. The Lasso solution is nonunique: `linprog` and R's CLARABEL return different tables with L1 distance 277/18 to `zhat0`. Without the toolbox the two lower-α fits in this example return Step 1; their printed penalties describe that fallback, not an optimized Lasso or Elastic Net fit.

### 5. Reading the Results

```matlab
% Reading the results: status, Step 1 vs Step 2, summary and a bootstrap t-test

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
fprintf('||zhat|| (Step 1) = %.6f  ||z|| (Step 2) = %.6f\n', ...
        norm(model.zhat), norm(model.z));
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
kkt_error   : 9.83331e-15
scale       : false
bound_error : 0
eq_error    : 7.55033e-16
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

Call `lppinv` with case-sensitive name-value pairs. Supply at least one complete pair (`A_ub`, `b_ub`) or (`A_eq`, `b_eq`). Supply both to mix inequalities and equalities. `help lppinv` gives the MATLAB manual; `help clsp` describes the underlying estimator.

| Option | Default | Meaning |
|---|---|---|
| `c` | `[]` | Optional LP objective coefficients. Accepted for compatibility and ignored. |
| `A_ub`, `b_ub` | `[]` | Inequality matrix and right-hand side. A row vector is one row; a column matrix describes one variable. Each retained inequality contributes one slack. |
| `A_eq`, `b_eq` | `[]` | Equality matrix and right-hand side. Both constraint matrices must have the same number of columns. Right-hand sides are read in column order; arrays with more than two dimensions are invalid. |
| `non_negative` | `true` | Default missing lower bounds to zero and reject negative endpoints. Set to `false` for signed variables. |
| `bounds` | `[]` | One `[low high]` pair for every variable or one row per variable. `NaN` means missing: a lower bound becomes 0 or −`Inf` according to `non_negative`; a missing upper bound becomes `Inf`. Equal finite endpoints fix a variable. |
| `slack_sign` | `true` | Enforce nonnegative inequality slacks. With `false`, the free slacks absorb either sign of inequality misfit. |
| `replace_value` | `NaN` | Replace a returned `x` outside its bounds by more than `tolerance`. `[]` disables replacement. This safeguard affects only `x`. |
| `tolerance` | `sqrt(eps)` | Positive finite numerical tolerance for CLSP and the bound check. `[]` also selects the default. |
| `cond_tolerance` | `[]` | Relative singular-value cutoff for the condition numbers. The internal default is `1e-14`. |
| `alpha` | `[]` (1) | One value in [0, 1]: Lasso at 0, Ridge at 1 or Elastic Net between them. |
| `solver` | `[]` | Default `linprog` for α = 0 or `quadprog` for α > 0. `quadprog` supports all α; `'dual newton'` requires α = 1. Naming a solver disables retries with other solvers. |
| `final` | `[]` (`true`) | With `false`, return the bounded Step 1 estimate and skip Step 2. |
| `Z` | `[]` (identity) | Symmetric idempotent projector on the variables and **retained** slacks. Bounds, signed slacks and column scaling require a diagonal 0/1 projector. |
| `rcond` | `[]` (`false`) | Relative cutoff for the effective rank. `false` uses `sqrt(max(size(A))*eps)` on the nonzero rows of the working matrix; `true` uses `tolerance`; a numeric value in [0, 1) is used directly. |
| `scale` | `[]` (`false`) | Equilibrate columns of `A*Z`. The penalty is measured in scaled coordinates. |
| `iteration_limit` | `[]` (50) | Maximum active-set passes in Step 1 before mclsp attempts `lsqlin`. |
| `r` | 1 | Requested refinement passes. LPPinv has no model rows so the fit uses one pass. |
| `m`, `p` | `[]` | Optional CLSP dimensions to display `x` as a matrix filled row by row. Supply one dimension to infer the other. The columns of `A_ub` and `A_eq` still refer to the variables in that order. |

`lppinv` builds `problem`, `C`, `S`, `M` and `b` itself and ignores supplied values for those names. The CLSP AP options `i`, `j` and `zero_diagonal` do not add rows to a general problem. Unrecognized option names raise an error.

**Return value.** The result is a fitted mclsp struct. The most useful fields are:

| Fields | Interpretation |
|---|---|
| `x`, `y`, `z` | Variables, inequality slacks and the combined column vector. `y` is empty without inequalities. |
| `A`, `b`, `x_lb`, `x_ub` | Canonical matrix, right-hand side and applied variable bounds. |
| `zhat0`, `zhat` | Unbounded anchor and bounded Step 1 estimate. |
| `rho`, `residual` | Residual norm on the retained Step 1 system (`NaN` when Step 2 is skipped) and residual norm on the original rows at `z`. |
| `status` | Read `step1` and `final` first. `solver`, `retry` and `polish` describe the Step 2 path. `bound_error` and `eq_error` measure feasibility; `eq_error` checks the Step 1 fitted vector, not the original right-hand side. |
| `fixed`, `fixed_at`, `rank`, `sv_discarded` | Final Step 1 working set, fixing pass, effective rank and discarded singular values. A free variable can end at a bound. |
| `kappaC`, `kappaB`, `kappaA`, `nrmse` | Condition numbers and normalized fit error. The `*_lower` and `*_upper` fields give heuristic sensitivity bands. |

`clsp_summary`, `clsp_corr` (constraint-row deletion) and `clsp_ttest` accept the returned struct. Partial statistics and `clsp_cv_alpha` need model rows, which LPPinv does not have.

**Errors.** `mlppinv:input` identifies malformed name-value pairs, incomplete or incompatible constraint blocks, impossible infinite right-hand sides, negative bounds under nonnegativity, malformed bounds, invalid flags or replacement values and candidate arrays of α. `mclsp:input` identifies errors found by CLSP such as reversed bounds, `NaN` on a retained row, an invalid scalar α or an incompatible solver/α pair. The MATLAB help describes the inputs and their R and Python counterparts.

```matlab
try
    lppinv('A_ub', eye(2), 'b_ub', [1 -Inf]);
catch err
    if ~strcmp(err.identifier, 'mlppinv:input'), rethrow(err); end
    disp(err.message)  % b_ub must not contain -Inf (no x satisfies A_ub*x <= -Inf).
end
```

## Warnings and Troubleshooting

`lppinv` passes through `mclsp:warn`. Inspect the status even if MATLAB warnings are disabled.

- **Step 1:** `bvls fallback` means `lsqlin` produced a verified bounded least-squares fit. `not converged: ...` means the last feasible iterate was retained; its residual need not be minimal. A larger `iteration_limit` can help when the active set reaches its pass limit.
- **Step 2:** `fallback: ...` means `z = zhat`. `status.retry` records the failed attempt when another solver or tolerance was tried. At α = 1 the default can retry with dual Newton without Optimization Toolbox. At α < 1 an unavailable solver can leave the fitted rows intact while changing the penalty value.
- **Row scales:** mclsp warns when the row scales within a connected block differ by more than 10¹². Small rows may be accurate only to the rounding of large ones even when `status.final` is `optimal`. Check the original row errors and consider using comparable units.

## Limitations

- **Objective and feasibility.** `c` does not choose the solution. Only bounds and slack signs are hard; infeasible constraint rows trade off and an individual row may still hold exactly. Weighting a row and its right-hand side can improve that row's fit at the cost of conditioning.
- **Units.** The penalty includes slacks. Rescaling inequalities can change the selected variables. With `scale = true`, it measures differences in equilibrated coordinates. Elastic Net mixes linear and quadratic penalties and depends on the units of the unknowns.
- **Rank.** The retained system can lose feasible directions. For `A_eq = diag([1 1e-9])` and `b_eq = [1;2]`, the default gives `x = [1;0]` and ρ = 2. Here `rcond = 0` or `scale = true` recovers the feasible `[1;2e9]`.
- **Accuracy.** Each row is verified on its own scale. The normwise tolerance is `sqrt(tolerance)` times the scale of the unknowns. This checks feasibility, not exact optimality. mclsp also attempts an exact polish with a diagonal `Z` for every α.
- **Size.** Matrices are dense. Step 1 factors the canonical matrix and the L1 part of Step 2 introduces auxiliary variables. Both time and memory grow with problem size.

## MATLAB-Specific Differences

- Use MATLAB numeric or logical arrays, including sparse and integer arrays. Inputs are converted to real dense doubles. Cells, categorical data, dates, durations and complex constraint values are rejected. Use `[]` for default bounds and `NaN` for a missing bound endpoint (R `NA`, Python `None`). A shaped empty bounds matrix such as `zeros(0,2)` is invalid. MATLAB and R read `1e400` as `Inf`; Python rejects an arbitrary-size integer such as `10**400` that cannot be converted to a float.
- MATLAB uses `mclsp` structs and 1-based indices. `mlppinv:input` corresponds to `lppinvError` in R and `LPPinvInputError` in Python. `mclsp:input` identifies the underlying CLSP input errors.
- R uses CVXR and Python uses CVXPY. Solver names, retries, intermediate estimates and polish flags can differ even when the solution is the same. For Lasso, solvers can also select different points on the same optimal face.

**Verification.** Both releases passed all 119 tests and ran the six README examples and the MATLAB help examples. The suite also passes in GNU Octave 11.3 (116 checks; the string, `categorical` and `datetime` checks are skipped), which runs α = 1 without the toolbox. `tests/private/lp_cases.m` contains the reference problems from rlppinv 3.1.0, including the SciPy BVLS and CLARABEL reference fits from pylppinv. Run the tests with the package and mclsp installed as sibling directories:

```matlab
addpath('path/to/mlppinv/tests'); test_mlppinv
```

The 333 common parity inputs contain 220 valid Ridge cases, 52 Elastic Net cases at α = 0.5, 51 Lasso cases and 10 expected input errors. Both MATLAB releases agreed with R and Python on the error layer in all 10 cases.

| Release | Comparison with rlppinv 3.1.0 |
|---|---|
| R2026b with Optimization Toolbox | All 309 requested corrections returned `optimal`; 14 fits intentionally skipped Step 2. Maximum absolute coefficient differences were 1.1 × 10⁻¹¹ for Ridge and 1.3 × 10⁻¹² for Elastic Net. Three Lasso fits selected different minimizers. Across Lasso fits, relative objective differences were below 1.4 × 10⁻¹², retained fitted-row differences below 5.8 × 10⁻¹² and bound violations zero. |
| R2025b without Optimization Toolbox | Ridge matched within 1.1 × 10⁻¹¹ except on four deliberately one-pass Step 1 cases: `lsqlin` was unavailable and the last feasible iterate was kept. Of 103 lower-α cases, 12 returned a feasible anchor, four skipped Step 2 and 87 returned `zhat` with a solver-unavailable warning. These fallbacks are not classified as penalty optima. |

Objectives are compared in solver coordinates, including column scaling, with denominator `max(1,abs(reference objective))`. Against pylppinv 5.1.0 on R2026b, maximum coefficient differences were below 4.6 × 10⁻¹³ for both positive α values. The saved Ridge results from mlppinvl2 agreed within 3.8 × 10⁻¹³ on both releases except for the four one-pass R2025b cases. mlppinvl2 continues the active set without `lsqlin`.

The three nonunique Lasso cases were 244, 245 and 307 (Example 4). R2026b agreed with R on all Step 1 working sets and final statuses. Solver names and retries differed by backend; one Lasso polish flag differed. Both implementations warned on the two connected-row scale cases and the four one-pass cases. R2025b also produced MATLAB near-singular-matrix warnings on some toolbox-free solves. On the four one-pass cases (312–315) its residual differed from R by up to 2.90.

## What's New in 1.1.4

Version 1.1.4 has a new cover image, which is now stored in the repository (`resources/mlppinv.png`, with a small copy for GNU Octave in `doc/mlppinv.png`); the code and the results are unchanged. The notes of versions 1.1.2, 1.1.1, 1.1.0 and 1.0.0 follow.

Version 1.1.2 republishes version 1.1.1 with the File Exchange metadata in the `.mltbx`: tags, a cover image and the Optimization Toolbox as a required product, which is needed only for a fit at α < 1; the code and the results are unchanged. The notes of versions 1.1.1, 1.1.0 and 1.0.0 follow.

Version 1.1.1 adds the MATLAB package definition `resources/mpackage.json` (version, identifier, release compatibility and dependencies) for MATLAB Central File Exchange and the MATLAB Package Manager (`mpminstall`), a File Exchange badge and the installation from File Exchange, the GitHub release and conda; the code and the results are unchanged. The notes of versions 1.1.0 and 1.0.0 follow.

Version 1.1.0 republishes version 1.0.0 (2026-12-06) under a new number for MATLAB Central File Exchange, which does not accept a version twice; the code and the results are unchanged, and the version references in the documentation are updated. Its dependencies are mclsp 1.1.0. The notes of version 1.0.0 follow.

The first release implements the all-α estimator from rlppinv 3.1.0 and pylppinv 5.1.0. See [CHANGELOG.md](CHANGELOG.md) for the release notes.

## Citing

If you use LPPinv in your work, please cite the method:

Bolotov, I. (2025). CLSP: Linear Algebra Foundations of a Modular Two-Step Convex Optimization-Based Estimator for Ill-Posed Problems. *Mathematics*, *13*(21), 3476. [https://doi.org/10.3390/math13213476](https://doi.org/10.3390/math13213476)

and the version of the package you used:

mlppinv, version 1.1.4: Linear Programming via Regularized Least Squares [MATLAB package]. [https://github.com/econcz/mlppinv](https://github.com/econcz/mlppinv)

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
  note    = {MATLAB package version 1.1.4},
  url     = {https://github.com/econcz/mlppinv}
}
```

## Acknowledgments

The preparation of version 1.0.0 — code, tests and documentation — was assisted by Claude (Anthropic), an AI assistant.

## Bibliography
Bolotov, I. (2025). CLSP: Linear Algebra Foundations of a Modular Two-Step Convex Optimization-Based Estimator for Ill-Posed Problems. *Mathematics*, *13*(21), 3476. [https://doi.org/10.3390/math13213476](https://doi.org/10.3390/math13213476)

## License
MIT License — see the [LICENSE](LICENSE) file.
