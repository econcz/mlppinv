function model = lppinv(varargin)
%LPPINV Linear Programming via Regularized Least Squares (LPPinv).
%     model = lppinv('c', [], 'A_ub', [], 'b_ub', [], 'A_eq', [], 'b_eq', [], ...
%                    'non_negative', true, 'bounds', [], 'replace_value', NaN, ...
%                    'tolerance', sqrt(eps), 'cond_tolerance', [], 'slack_sign', true, ...)
%
%   LPPinv Options:
%
%     'c' : numeric vector of length p, optional
%       Objective function coefficients. Accepted for API parity with
%       pylppinv (and scipy.optimize.linprog); not used by CLSP (the
%       objective is not optimized).
%
%     'A_ub' : numeric matrix of size i x p, optional
%       Matrix for inequality constraints A_ub*x <= b_ub. Each row receives
%       a slack variable s_i (S_ii = +1). A vector is read as a single row.
%
%     'b_ub' : numeric vector of length i, optional
%       Right-hand side vector for inequality constraints. Rows with Inf
%       impose no restriction and are dropped; -Inf raises an mlppinv:input
%       error (no x satisfies A_ub[i, :]*x <= -Inf); NaN raises an
%       mclsp:input error.
%
%     'A_eq' : numeric matrix of size j x p, optional
%       Matrix for equality constraints A_eq*x = b_eq. A vector is read as a
%       single row.
%
%     'b_eq' : numeric vector of length j, optional
%       Right-hand side vector for equality constraints. +-Inf raises an
%       mlppinv:input error; NaN raises an mclsp:input error.
%
%     'non_negative' : logical, default = true
%       If true, a missing lower bound is replaced by 0, and negative bounds
%       raise an mlppinv:input error. If false, no default nonnegativity is
%       applied.
%
%     'bounds' : [], [low high] or a p x 2 matrix, optional
%       Bounds on variables, passed to clsp as 'bounds' and enforced exactly
%       in both steps (bounded-variable least squares in Step 1, constraints
%       in Step 2). A single pair [low high] is applied to all variables; a
%       p x 2 matrix gives one pair per variable. NaN denotes a missing side
%       (a missing lower bound becomes 0 if 'non_negative' is true, a
%       missing upper bound is unbounded) and +-Inf an unbounded side; a
%       -Inf lower bound (or any negative bound) requires 'non_negative',
%       false; low = high fixes a variable; low <= high is required. If [],
%       defaults to [0 Inf] for each variable (non-negativity) or, with
%       'non_negative', false, to no bounds.
%
%     'replace_value' : numeric, NaN or [], default = NaN
%       Final replacement value for any component of the returned x that
%       violates the specified bounds by more than the given tolerance.
%       Since the bounds are enforced exactly by CLSP, this is only a
%       safeguard (model.status.bound_error reports the largest bound
%       violation, 0 in practice). If [], no component is replaced.
%
%     'tolerance' : numeric, default = sqrt(eps)
%       Tolerance of CLSP (passed as tolerance: the bound and KKT tolerances
%       of the bounded first step and the bound tolerance of the second-step
%       verification, tol_v = sqrt(tolerance) * s_u, where s_u =
%       ||zhat||_Inf (else ||zhat0||_Inf) is the scale of the unknowns) and
%       of the bounds in replace_value.
%
%     'cond_tolerance' : numeric or [], default = []
%       Singular-value cutoff for the custom condition number function. If
%       [], the implementation uses an internal relative cutoff of 1e-14.
%
%     'slack_sign' : logical, default = true
%       If true, the slacks of the inequality rows must be >= 0 (mclsp's
%       slack_sign), so that each row A_ub[i, :]*x <= b_ub[i] is free on its
%       feasible side and a least-squares row on its infeasible side. If
%       false, the slacks are free and the inequality rows impose no
%       restriction (Example 3).
%
%   Please note that either A_ub and b_ub or A_eq and b_eq must be provided.
%
%   CLSP Options:
%
%   (passed to clsp of mclsp (https://github.com/econcz/mclsp)):
%   'r' : integer, default = 1
%   Number of refinement iterations. Since LPPinv has no model rows (M), the
%   refinement has no effect (model.r = 1).
%
%     'rcond' : numeric or logical, default = [] (false)
%       Relative cutoff on the singular values of A, which defines A_k (used
%       in both steps). false: sqrt(max(size(A))*eps); true: tolerance; a
%       number: the given cutoff. A discarded singular value is treated as
%       an exact zero.
%
%     'iteration_limit' : integer, default = [] (50)
%       Maximum number of passes of the bounded first step, after which the
%       lsqlin fallback is used.
%
%     'final' : logical, default = [] (true)
%       If true, the second step is solved: z minimizes a weighted L1/L2
%       norm around the unbounded first-step estimate zhat0 subject to A_k*z
%       = w* and to the bounds and slack signs, where w* = A_k*zhat is the
%       fitted vector of the bounded least-squares problem of the first
%       step. If false, z = zhat.
%
%     'alpha' : numeric or [], default = []
%       Regularization parameter (weight) in the final convex program, a
%       single value in [0, 1]:
%       - alpha = 0: Lasso (L1 norm)
%       - alpha = 1: Tikhonov Regularization/Ridge (L2 norm)
%       - 0 < alpha < 1: Elastic Net, whose effect depends on the units of x
%         (see the limitations of mclsp)
%       If [], alpha = 1: the solution is then unique and, for Z = I, the
%       minimum-norm point (x, s) among the bounded least-squares solutions.
%       A vector, NaN, Inf, non-numeric and out-of-range values raise an
%       mclsp:input error (the selection by NRMSE was removed in pylppinv
%       5.0.0, since all alpha attain the same residual).
%
%     'solver' : char or [], default = []
%       Solver of the second step ('quadprog', 'linprog' for alpha = 0 or
%       'dual newton' for alpha = 1; default: linprog for alpha = 0,
%       quadprog for alpha > 0, retried with the dual Newton method at alpha
%       = 1).
%
%   The options 'problem', 'C', 'S', 'M', 'b', 'Z' and 'scale' of clsp are
%   not passed: LPPinv builds the canonical form itself (unknown options
%   raise an mlppinv:input error).
%
%   Value:
%
%   The fitted CLSP model (struct; see the mclsp README for all fields).
%   Selected fields:
%
%     model.x : numeric vector
%       the p variables x.
%
%     model.y : numeric vector
%       the slacks s of the inequality rows (s = b_ub - A_ub*x up to the
%       misfit of the rows; empty without A_ub).
%
%     model.z, model.zhat, model.zhat0 : numeric vector
%       final solution z = (x, s), first-step (bounded least-squares)
%       estimate, and unbounded first-step estimate A_k^+b (the anchor of
%       the second step).
%
%     model.A, model.b : numeric matrix, numeric vector
%       canonical matrix [A_ub | I; A_eq | 0] and right-hand side [b_ub;
%       b_eq] (without the dropped rows).
%
%   model.x_lb, model.x_ub, model.bounds, model.slack_sign
%   bounds on x as applied (-Inf/Inf if unbounded), as passed to CLSP (one
%   pair per variable), and the sign restriction of the slacks.
%
%   model.rho, model.residual
%   smallest residual norm ||b - w*||_2 under the bounds (0 for feasible
%   constraints; NaN if final is false) and residual norm ||b - A*z||_2 of
%   the returned z.
%
%     model.status : struct
%       statuses of the last solve: step1, rho, final, solver, retry,
%       polish, tol_v, kkt_error, scale, bound_error, eq_error (Example 5).
%
%   model.fixed, model.fixed_at, model.rank, model.sv_discarded
%   components of z at a bound at the end of the first step and the pass of
%   fixing, effective rank of A*Z, and discarded singular values.
%
%   model.kappaC, model.kappaB, model.kappaA
%   spectral kappa() for the constraint rows, for B = A*C_canon*^+ and for A
%   (without model rows, A consists of the constraint rows only).
%
%   model.nrmse, model.z_lower, model.z_upper, model.x_lower, model.x_upper,
%   model.y_lower, model.y_upper
%   NRMSE of the constraint rows and heuristic condition-weighted
%   sensitivity bands (nrmse_partial and r2_partial are NaN without model
%   rows).
%
%   clsp_summary, clsp_corr (row-deletion diagnostics of the constraint
%   rows) and clsp_ttest of mclsp apply to the model. clsp_cv_alpha is not
%   informative for LPPinv, since it holds out model rows, which LPPinv does
%   not have; it returns alpha = 1 with a warning.
%
%   Errors:
%
%   An error with the identifier mlppinv:input (the counterpart of
%   LPPinvInputError in pylppinv and lppinvError in rlppinv) is raised if no
%   complete constraint set ('A_ub', 'b_ub') or ('A_eq', 'b_eq') is given;
%   if a matrix and its right-hand side have different numbers of rows, or
%   A_ub and A_eq different numbers of columns; if the number of bounds is
%   neither 1 nor the number of variables, or a bound is not a (low, high)
%   pair; for negative bounds with 'non_negative', true; for b_ub = -Inf or
%   an infinite b_eq; if no row with a finite right-hand side remains; for
%   unknown options; and for complex or non-numeric data. Errors detected by
%   mclsp (e.g. low > high, NaN in b_ub or an invalid 'alpha') have the
%   identifier mclsp:input.
%
%     try
%         lppinv('A_ub', eye(2), 'b_ub', [1 -Inf]);
%     catch err
%         disp(err.message)       % err.identifier is 'mlppinv:input'
%     end
%     % b_ub must not contain -Inf (no x satisfies A_ub*x <= -Inf).
%
%     At least one complete constraint set (A_ub, b_ub) or (A_eq, b_eq) must
%       be provided. - Neither pair is given, or a matrix without its
%       right-hand side (or vice versa).
%     A_ub and b_ub must have the same number of rows: .... / A_eq and b_eq
%       must have the same number of rows: .... - Non-conformable right-hand
%       side.
%     A_ub and A_eq must have the same number of columns: .... - Different
%       numbers of variables.
%     b_ub must not contain -Inf (no x satisfies A_ub*x <= -Inf). / b_eq
%       must not contain Inf or -Inf. - An impossible constraint; it is not
%       dropped, since that would hide the infeasibility.
%     At least one constraint with a finite right-hand side must be
%       provided. - All rows have b_ub = Inf.
%     Bounds length ... does not match number of variables .... / Each
%       bounds element must be a (low, high) pair. - Malformed 'bounds'.
%     Negative lower or upper bounds are not allowed in linear programs. - A
%       negative bound (including -Inf) with 'non_negative', true; use
%       'non_negative', false.
%     ... must be true or false. / replace_value must be empty, NaN or a
%       number. - Invalid 'non_negative', 'slack_sign' or 'replace_value'.
%     A_eq must be a real numeric array. (likewise A_ub, b_ub, b_eq) -
%       Complex or non-numeric data (e.g. char, cell).
%     lppinv: options must be name-value pairs. / lppinv: unknown option
%       '...'. - Malformed name-value arguments.
%
%   Example:
%     % x1 + x2 <= 4, x1 - x2 <= 1, x1 + 3 x2 <= 9, x >= 0
%     m = lppinv('A_ub', [1 1; 1 -1; 1 3], 'b_ub', [4 1 9]);
%     m.x
%
%   See also CLSP, LPPINVL2.
d = struct('c', [], 'A_ub', [], 'b_ub', [], 'A_eq', [], 'b_eq', [], ...
           'non_negative', true, 'bounds', [], 'replace_value', NaN, ...
           'tolerance', sqrt(eps), 'cond_tolerance', [], ...
           'slack_sign', true, 'r', 1, 'final', [], 'alpha', [], ...
           'iteration_limit', [], 'rcond', [], 'solver', []);
o = d;
if mod(numel(varargin), 2) ~= 0
    error('mlppinv:input', 'lppinv: options must be name-value pairs.');
end
names = fieldnames(d);
for k = 1:2:numel(varargin)
    hit = find(strcmp(names, varargin{k}), 1);
    if isempty(hit)
        error('mlppinv:input', 'lppinv: unknown option ''%s''.', varargin{k});
    end
    o.(names{hit}) = varargin{k + 1};
end
if isempty(o.tolerance), o.tolerance = sqrt(eps); end
for f = {'non_negative', 'slack_sign'}
    v = o.(f{1});
    if ~(isscalar(v) && (islogical(v) || (isnumeric(v) && isreal(v) && ...
            (v == 0 || v == 1))))
        error('mlppinv:input', '%s must be true or false.', f{1});
    end
end
for f = {'A_ub', 'b_ub', 'A_eq', 'b_eq'}
    v = o.(f{1});
    if ~isempty(v) && ~((isnumeric(v) || islogical(v)) && isreal(v) && ...
            ismatrix(v))
        error('mlppinv:input', '%s must be a real numeric array.', f{1});
    end
end
if ~isempty(o.replace_value) && ~(isnumeric(o.replace_value) && ...
        isscalar(o.replace_value))
    error('mlppinv:input', 'replace_value must be empty, NaN or a number.');
end
has_ub = ~isempty(o.A_ub) || ~isempty(o.b_ub);
has_eq = ~isempty(o.A_eq) || ~isempty(o.b_eq);
if ~((~isempty(o.A_ub) && ~isempty(o.b_ub)) || ...
        (~isempty(o.A_eq) && ~isempty(o.b_eq))) || ...
        (has_ub && (isempty(o.A_ub) || isempty(o.b_ub))) || ...
        (has_eq && (isempty(o.A_eq) || isempty(o.b_eq)))
    error('mlppinv:input', ['At least one complete constraint set (A_ub, ' ...
          'b_ub) or (A_eq, b_eq) must be provided.']);
end
C = zeros(0, 0); S = zeros(0, 0); b = zeros(0, 1);
if has_ub
    A_ub = full(double(o.A_ub)); b_ub = full(double(o.b_ub(:)));
    if any(b_ub == -Inf)
        error('mlppinv:input', ['b_ub must not contain -Inf (no x ' ...
              'satisfies A_ub*x <= -Inf).']);
    end
    if size(A_ub, 1) ~= numel(b_ub)
        error('mlppinv:input', ['A_ub and b_ub must have the same number ' ...
              'of rows: %d vs %d.'], size(A_ub, 1), numel(b_ub));
    end
    C = A_ub; S = eye(size(A_ub, 1)); b = b_ub;
    n_vars = size(A_ub, 2);
end
if has_eq
    A_eq = full(double(o.A_eq)); b_eq = full(double(o.b_eq(:)));
    if any(isinf(b_eq))
        error('mlppinv:input', 'b_eq must not contain Inf or -Inf.');
    end
    if size(A_eq, 1) ~= numel(b_eq)
        error('mlppinv:input', ['A_eq and b_eq must have the same number ' ...
              'of rows: %d vs %d.'], size(A_eq, 1), numel(b_eq));
    end
    if has_ub && size(A_ub, 2) ~= size(A_eq, 2)
        error('mlppinv:input', ['A_ub and A_eq must have the same number ' ...
              'of columns: %d vs %d.'], size(A_ub, 2), size(A_eq, 2));
    end
    n_vars = size(A_eq, 2);
    if has_ub
        C = [C; A_eq]; S = [S; zeros(size(A_eq, 1), size(S, 2))];
    else
        C = A_eq; S = zeros(size(A_eq, 1), 0);
    end
    b = [b; b_eq];
end
% (bounds) Normalize the bounds (x >= 0 by default)
nn = logical(o.non_negative);
bounds = o.bounds;
if isempty(bounds)
    if nn, bounds = [0 Inf]; else, bounds = [-Inf Inf]; end
end
if ~(isnumeric(bounds) && size(bounds, 2) == 2)
    error('mlppinv:input', 'Each bounds element must be a (low, high) pair.');
end
if size(bounds, 1) ~= 1 && size(bounds, 1) ~= n_vars
    error('mlppinv:input', ['Bounds length %d does not match number of ' ...
          'variables %d.'], size(bounds, 1), n_vars);
end
bounds = repmat(double(bounds), n_vars / size(bounds, 1), 1);
if nn && any(bounds(~isnan(bounds)) < 0)
    error('mlppinv:input', ['Negative lower or upper bounds are not ' ...
          'allowed in linear programs.']);
end
lo = bounds(:, 1); hi = bounds(:, 2);
if nn, lo(isnan(lo) | lo == -Inf) = 0; else, lo(isnan(lo)) = -Inf; end
hi(isnan(hi)) = Inf;
% (result) Perform the estimation (rows with b_ub = Inf are dropped)
fin = b ~= Inf;
if ~any(fin)
    error('mlppinv:input', ['At least one constraint with a finite ' ...
          'right-hand side must be provided.']);
end
Sf = S(fin, :);
Sf = Sf(:, any(Sf ~= 0, 1));
model = clsp('problem', 'general', 'C', C(fin, :), 'S', Sf, 'b', b(fin), ...
             'bounds', [lo hi], 'slack_sign', logical(o.slack_sign), ...
             'tolerance', o.tolerance, 'cond_tolerance', o.cond_tolerance, ...
             'r', o.r, 'final', o.final, 'alpha', o.alpha, ...
             'iteration_limit', o.iteration_limit, 'rcond', o.rcond, ...
             'solver', o.solver);
% (result) Replace out-of-bound values with replace_value
if ~isempty(o.replace_value)
    out = (model.x(:) < model.x_lb - o.tolerance) | ...
          (model.x(:) > model.x_ub + o.tolerance);
    model.x(out) = o.replace_value;
end
end
