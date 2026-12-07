function model = lppinv(varargin)
%LPPINV Fit linear inequality and equality constraints by regularized least squares.
%   MODEL = LPPINV('A_ub', A_ub, 'b_ub', b_ub, 'A_eq', A_eq, 'b_eq', b_eq)
%   fits A_ub*x <= b_ub and A_eq*x = b_eq with x >= 0. Supply at least
%   one complete pair. Add name-value pairs to set bounds, choose a
%   regularization penalty or control the underlying CLSP estimator.
%
%   The linear objective c is not optimized. With the defaults, LPPINV
%   returns the feasible point (x,s) of minimum Euclidean norm if the
%   rows are feasible within the numerical rank. Otherwise it returns the
%   minimum-norm least-squares compromise. This distinction matters for
%   underdetermined, ill-conditioned and inconsistent problems.
%
%   mlppinv 1.1.1 implements rlppinv 3.1.0 and pylppinv 5.1.0 using the
%   MATLAB package mclsp 1.1.1. Names are case-sensitive. All calculations
%   use double precision. Use help clsp for the underlying solver details.
%
%   Constraint and bound options
%     'c'             Optional objective coefficients, accepted for LP API
%                     compatibility. Changing c does not change the fit.
%     'A_ub', 'b_ub'  Inequality matrix (i x p) and right-hand side of
%                     length i. Each retained row receives one slack. A
%                     +Inf right-hand side drops both the row and its slack;
%                     -Inf is an error. At least one row must remain.
%     'A_eq', 'b_eq'  Equality matrix (j x p) and right-hand side of length
%                     j. Infinite equality right-hand sides are errors.
%                     Row vectors are single rows; a column matrix has one
%                     variable. Right-hand sides are read in column order;
%                     arrays with more than two dimensions are rejected.
%                     Numeric and logical arrays (including sparse and
%                     integer arrays) are converted to real dense doubles.
%     'non_negative'  Logical scalar (default true). A missing lower bound
%                     becomes 0. Negative endpoints, including -Inf, are
%                     rejected unless non_negative is false.
%     'bounds'        [low high] for all variables or p x 2 pairs. NaN is a
%                     missing side (lower: 0 if non_negative, else -Inf;
%                     upper: Inf). Use -Inf/Inf for explicitly unbounded
%                     sides and low = high for a fixed variable. Require
%                     low <= high. [] gives the defaults; other empty
%                     shapes, e.g. zeros(0,2), are invalid. MATLAB reads
%                     1e400 as Inf; Python rejects an integer too large
%                     for conversion to float. Bounds hold in both steps.
%     'slack_sign'    Logical scalar (default true). Signed slacks are
%                     nonnegative: each inequality is free on its feasible
%                     side. With false its slack is free and the row puts
%                     no restriction on x in the least-squares fit.
%     'replace_value' Real numeric scalar (default NaN). After fitting,
%                     replace elements of x outside their bounds by more
%                     than tolerance. [] disables this safeguard. Other
%                     fields, including z and the diagnostics, are untouched.
%     'tolerance'     Positive finite scalar (default sqrt(eps), also for
%                     []). Used for the Step 1 bound and KKT conditions,
%                     Step 2 verification and the replace_value check.
%     'cond_tolerance' Relative singular-value cutoff in [0,1) for the
%                     condition numbers only. [] uses 1e-14.
%
%   CLSP options
%     'alpha'         Single number in [0,1]: 0 for Lasso (L1), 1 for Ridge
%                     (squared L2) or an intermediate value for Elastic
%                     Net. [] means 1. Alpha changes the selection among
%                     equally good fits. A vector of candidates or a cell
%                     array is an input error; there is no NRMSE selection.
%     'final'         Default true. With false, return Step 1 (z = zhat)
%                     and skip the convex correction; rho is then NaN.
%     'solver'        Case-insensitive Step 2 solver name or [] (default).
%                     linprog solves Lasso; quadprog supports every alpha;
%                     'dual newton' solves Ridge without a toolbox. The
%                     default tries linprog then quadprog at 0, quadprog
%                     then dual Newton at 1 and quadprog with a tolerance
%                     retry between them. Naming a solver disables retries
%                     with other solvers. linprog and quadprog require
%                     Optimization Toolbox. A feasible anchor needs neither.
%                     If no solver succeeds, mclsp warns and returns zhat:
%                     check status.final before claiming a Step 2 optimum.
%     'r'             Integer >= 1 (default 1). Refinement needs model rows;
%                     LPPINV has none and performs one Step 1 fit.
%     'Z'             Symmetric idempotent projector on (x,s) after rows
%                     with infinite b_ub have been dropped (default I).
%                     With bounds or signed slacks it must be diagonal
%                     with entries 0 or 1. Excluded coordinates are zero.
%     'rcond'         Relative singular-value cutoff used by both steps.
%                     [] or false: sqrt(max(size(A))*eps) on nonzero rows;
%                     true: tolerance; numeric: the given cutoff in [0,1).
%     'scale'         Default false. With true and diagonal Z, equilibrate
%                     columns of A*Z. The penalty then uses scaled units.
%     'iteration_limit' Positive integer (default 50). Maximum active-set
%                     passes before mclsp tries lsqlin in Step 1.
%     'm', 'p'        Optional CLSP dimensions to return x as a matrix,
%                     filled row by row. Supply one dimension to infer
%                     the other. 'i', 'j' and 'zero_diagonal' are
%                     AP options and do not add rows to this general fit.
%   'problem', 'C', 'S', 'M' and 'b' are ignored: LPPINV constructs them.
%   MATLAB solver options are those of mclsp, rather than CVXR or CVXPY.
%
%   Method
%     In the default coordinates, the canonical system is
%       A = [A_ub I; A_eq 0],   z = [x; s],   b = [b_ub; b_eq].
%     Step 1 uses the retained singular directions A_k to find a bounded
%     least-squares estimate zhat. The unbounded estimate zhat0 = A_k^+*b
%     anchors Step 2. Holding w = A_k*zhat fixed, Step 2 minimizes
%       (1-alpha)*norm(z-zhat0,1) + alpha*norm(z-zhat0,2)^2
%     subject to A_k*z = w, the bounds and the slack signs. With scaling
%     use the equilibrated coordinates for both differences. Every alpha
%     attains the same fitted w. The minimizer is unique for alpha > 0.
%     Lasso can have multiple minimizers: compare the objective, fitted
%     rows and bounds before comparing coefficients.
%
%   Returned model (struct; see help clsp for all fields)
%     x, y             Variables (a column by default) and inequality slacks
%                      (empty without inequalities). y = b_ub - A_ub*x
%                      up to the misfit of the inequality rows.
%     z, zhat, zhat0   Final vector [x; s] in variable order, bounded Step 1
%                      estimate and unbounded anchor, respectively.
%     A, b             Canonical matrix and right-hand side after filtering.
%     bounds, x_lb, x_ub, slack_sign   Applied bounds and slack restriction.
%     rho, residual    norm(b-w) on the retained system and norm(b-A*z) on
%                      the original rows. They can differ after truncation.
%     status           step1, rho, final, solver, retry and polish record the
%                      solve path; tol_v, kkt_error, bound_error, eq_error
%                      and scale describe the verification. 'optimal'
%                      refers to Step 2, not to c or feasibility of every row.
%     fixed, fixed_at  Step 1 working set and pass of fixing. A free variable
%                      can also end at a bound.
%     rank, sv_discarded   Effective rank and discarded singular values.
%     kappaC, kappaB, kappaA   Condition numbers for the constraint rows,
%                      A*C_canon^+ and A, respectively.
%     nrmse, z_lower, z_upper, x_lower, x_upper, y_lower, y_upper
%                      Constraint-row NRMSE and heuristic sensitivity bands.
%     clsp_summary, clsp_corr (row deletion) and clsp_ttest apply. Partial
%     diagnostics and clsp_cv_alpha need model rows and are uninformative.
%
%   Errors, warnings and limitations
%     mlppinv:input identifies incomplete or mismatched constraints,
%     impossible infinite right-hand sides, all rows dropped, malformed or
%     negative bounds under nonnegativity, invalid flags or replacement,
%     candidate arrays of alpha and malformed or unknown option names.
%     Constraint inputs must be data: complex values, categorical arrays,
%     dates, durations and cell arrays raise an error instead of being
%     silently reinterpreted. A table must first be converted to numbers.
%     mclsp:input identifies CLSP errors such as low > high, NaN in retained
%     rows, an invalid scalar alpha or Z or an incompatible solver/alpha.
%     MATLAB exceptions have an identifier and a message; catch selectively
%     with strcmp(err.identifier,'mlppinv:input') in a catch block.
%
%     Representative messages:
%       "At least one complete constraint set ... must be provided."
%         A matrix or its right-hand side is missing.
%       "A_ub and b_ub must have the same number of rows: ... vs ..."
%         The number of right-hand sides differs from the number of rows.
%       "A_ub and A_eq must have the same number of columns: ... vs ..."
%         The constraint blocks describe different numbers of variables.
%       "At least one constraint with a finite right-hand side ..."
%         Filtering b_ub = +Inf removed every row.
%       "Each bounds element must be a (low, high) pair."
%         Use a real numeric matrix with two columns. "Bounds length ..."
%         means the number of pairs is neither 1 nor the variable count.
%       "Negative lower or upper bounds are not allowed in linear programs."
%         Use 'non_negative',false to opt into signed endpoints.
%       "alpha must be a single value in [0, 1]; selection by NRMSE was
%         removed in 5.0.0." Evaluate a separate fit for each candidate.
%         The version in the message refers to the Python package.
%
%     Warnings from mclsp use mclsp:warn. Inspect status.step1: a verified
%     lsqlin fallback reports 'bvls fallback'. If unavailable or rejected,
%     the last feasible estimate is kept ('not converged: ...') and rho
%     need not be minimal. A Step 2 warning with 'fallback: ...' returns
%     zhat. Increasing iteration_limit may resolve a Step 1 pass limit.
%     Row scales differing by more than 1e12 in a connected block trigger
%     a warning: small rows can lose accuracy even with an optimal status.
%     Check A_eq*x-b_eq and max(A_ub*x-b_ub,0) in their original units.
%
%     Only bounds and slack signs are hard. Infeasible rows trade off and
%     an individual row may still hold exactly. Weighting a row and its
%     right-hand side changes the compromise and can increase kappaA.
%     The norm includes slack variables; rescaling an inequality can
%     change x. Elastic Net also depends on the units of the unknowns.
%     A feasible but ill-conditioned problem can give rho > 0 if the
%     required direction is discarded. For diag([1 1e-9])*x = [1;2],
%     the default gives x = [1;0]; 'rcond',0 or 'scale',true recovers
%     [1;2e9]. Status verifies feasibility within numerical tolerances,
%     not a certificate of exact optimality. mclsp checks each row on
%     its own scale and tries to polish the solution with a diagonal Z.
%     The dense SVD and auxiliary LP/QP variables limit problem size.
%
%   Examples
%     % Compare the LP optimum [1.5;2.5] with the minimum-norm fit.
%     m = lppinv('c',[-1 -2], 'A_ub',[1 1;1 -1;1 3], 'b_ub',[4 1 9]);
%     disp(m.x.')                 % [2 2]
%     disp(m.y.')                 % [0 1 1] up to rounding
%
%     % Infeasible rows: the sum of x is 2 and rho is sqrt(2).
%     m = lppinv('A_ub',[1 1], 'b_ub',1, 'A_eq',[1 1], 'b_eq',3);
%     disp([m.x.' m.rho]); disp(m.status)
%
%     % Different penalties with x1 fixed at 3. With Optimization Toolbox
%     % the three solutions are [3 1 1], [3 0.8 1.1] and [3 0.6 1.2].
%     for a = [0 0.5 1]
%         m = lppinv('A_eq',[1 1 2], 'b_eq',6, ...
%                    'bounds',[3 3;0 Inf;0 Inf], 'alpha',a);
%         disp(m.status.final); disp(m.x.')
%     end
%
%     % Free the inequality slack: the equality now holds and s = -2.
%     m = lppinv('A_ub',[1 1], 'b_ub',1, 'A_eq',[1 1], 'b_eq',3, ...
%                'slack_sign',false);
%     disp([sum(m.x) m.y m.rho])
%
%     % Fit an underdetermined problem and inspect the original rows.
%     rng(123456789); U = randn(50,500); E = randn(25,500);
%     b = randn(50,1); h = randn(25,1);
%     m = lppinv('A_ub',U, 'b_ub',b, 'A_eq',E, 'b_eq',h);
%     disp([m.rho max(U*m.x-b) norm(E*m.x-h,Inf)]); clsp_summary(m)
%
%     % Catch an impossible right-hand side without hiding CLSP errors.
%     try
%         lppinv('A_ub',eye(2), 'b_ub',[1 -Inf]);
%     catch err
%         if ~strcmp(err.identifier,'mlppinv:input'), rethrow(err); end
%         disp(err.message)
%     end
%     % The README also shows row weighting and a bootstrap t-test.
%
%   Reference
%     Bolotov, I. (2025). CLSP: Linear Algebra Foundations of a Modular
%     Two-Step Convex Optimization-Based Estimator for Ill-Posed Problems.
%     Mathematics, 13(21), 3476. https://doi.org/10.3390/math13213476
%
%   See also CLSP, CLSP_SUMMARY, CLSP_CORR, CLSP_TTEST, LPPINVL2.

% (options) Parse the name-value pairs (names matched exactly); problem, C,
% S, M and b are ignored, since LPPinv builds the canonical form itself
o = struct('c', [], 'A_ub', [], 'b_ub', [], 'A_eq', [], 'b_eq', [], ...
           'non_negative', true, 'bounds', [], 'replace_value', NaN, ...
           'tolerance', sqrt(eps), 'cond_tolerance', [], ...
           'slack_sign', true, 'r', 1, 'Z', [], 'rcond', [], ...
           'iteration_limit', [], 'final', [], 'alpha', [], 'scale', [], ...
           'solver', [], 'm', [], 'p', [], 'i', 1, 'j', 1, ...
           'zero_diagonal', false);
if mod(numel(varargin), 2) ~= 0
    error('mlppinv:input', 'lppinv: options must be name-value pairs.');
end
for k = 1:2:numel(varargin)
    name = varargin{k};
    if isstring(name) && isscalar(name), name = char(name); end
    if ~(ischar(name) && (isrow(name) || isempty(name)))
        error('mlppinv:input', 'lppinv: option names must be strings.');
    end
    if any(strcmp(name, {'problem', 'C', 'S', 'M', 'b'})), continue; end
    if ~isfield(o, name)
        error('mlppinv:input', 'lppinv: unknown option ''%s''.', name);
    end
    o.(name) = varargin{k + 1};
end
% [] is the default, also for the bound check of replace_value
if isempty(o.tolerance), o.tolerance = sqrt(eps); end
% (options) Scalar options, validated before any use
for f = {'non_negative', 'slack_sign'}
    v = o.(f{1});
    if ~(isscalar(v) && (islogical(v) || (isnumeric(v) && isreal(v) && ...
            (v == 0 || v == 1))))
        error('mlppinv:input', '%s must be true or false.', f{1});
    end
end
v = o.replace_value;
if ~isempty(v) && ~(isnumeric(v) && isreal(v) && isscalar(v))
    error('mlppinv:input', 'replace_value must be empty, NaN or a number.');
end
% (data) At least one complete constraint set (A_ub, b_ub) or (A_eq, b_eq),
% and no matrix without its right-hand side (or vice versa)
has_ub = ~isempty(o.A_ub) || ~isempty(o.b_ub);
has_eq = ~isempty(o.A_eq) || ~isempty(o.b_eq);
if ~(has_ub || has_eq) || xor(isempty(o.A_ub), isempty(o.b_ub)) || ...
        xor(isempty(o.A_eq), isempty(o.b_eq))
    error('mlppinv:input', ['At least one complete constraint set (A_ub, ' ...
          'b_ub) or (A_eq, b_eq) must be provided.']);
end
if has_ub
    A_ub = as_data_(o.A_ub, 'A_ub', true);
    b_ub = as_data_(o.b_ub, 'b_ub', false);
    if any(b_ub == -Inf)                               % A_ub*x <= -Inf
        error('mlppinv:input', ['b_ub must not contain -Inf (no x ' ...
              'satisfies A_ub*x <= -Inf).']);
    end
    if size(A_ub, 1) ~= numel(b_ub)
        error('mlppinv:input', ['A_ub and b_ub must have the same number ' ...
              'of rows: %d vs %d.'], size(A_ub, 1), numel(b_ub));
    end
    n_vars = size(A_ub, 2);                            % number of variables
end
if has_eq
    A_eq = as_data_(o.A_eq, 'A_eq', true);
    b_eq = as_data_(o.b_eq, 'b_eq', false);
    if any(isinf(b_eq))                                % A_eq*x = +-Inf
        error('mlppinv:input', 'b_eq must not contain Inf or -Inf.');
    end
    if size(A_eq, 1) ~= numel(b_eq)
        error('mlppinv:input', ['A_eq and b_eq must have the same number ' ...
              'of rows: %d vs %d.'], size(A_eq, 1), numel(b_eq));
    end
    n_vars = size(A_eq, 2);
end
% (bounds) Normalize the bounds (x >= 0 by default)
[lo, hi] = bounds_(o.bounds, n_vars, logical(o.non_negative));
% (C), (S), (b) Constraint rows [A_ub; A_eq], slack block [I; 0]
if has_ub && has_eq && size(A_ub, 2) ~= size(A_eq, 2)
    error('mlppinv:input', ['A_ub and A_eq must have the same number of ' ...
          'columns: %d vs %d.'], size(A_ub, 2), size(A_eq, 2));
end
C = zeros(0, n_vars); b = zeros(0, 1);
if has_ub
    keep = b_ub ~= Inf;
    C = A_ub(keep, :);
    b = b_ub(keep);
end
n_slack = numel(b);
if has_eq
    C = [C; A_eq];
    b = [b; b_eq];
end
% (alpha) A single value: candidates were evaluated by NRMSE before 5.0.0
a = o.alpha;
if iscell(a) || ((isnumeric(a) || islogical(a)) && numel(a) > 1)
    error('mlppinv:input', ['alpha must be a single value in [0, 1]; ' ...
          'selection by NRMSE was removed in 5.0.0.']);
end
% Construct the dense slack block only for retained inequalities.
if isempty(b)
    error('mlppinv:input', ['At least one constraint with a finite ' ...
          'right-hand side must be provided.']);
end
S = [eye(n_slack); zeros(numel(b) - n_slack, n_slack)];
% Without p, CLSP defaults to one output column. Infer it when the
% caller supplies m alone and let CLSP validate the resulting shape.
if isempty(o.p) && isnumeric(o.m) && isscalar(o.m) && isreal(o.m) && o.m > 0
    o.p = n_vars / double(o.m);
end
model = clsp('problem', 'general', 'C', C, 'S', S, 'b', b, ...
             'bounds', [lo hi], 'slack_sign', logical(o.slack_sign), ...
             'tolerance', o.tolerance, 'cond_tolerance', o.cond_tolerance, ...
             'r', o.r, 'Z', o.Z, 'rcond', o.rcond, ...
             'iteration_limit', o.iteration_limit, 'final', o.final, ...
             'alpha', o.alpha, 'scale', o.scale, 'solver', o.solver, ...
             'm', o.m, 'p', o.p, 'i', o.i, 'j', o.j, ...
             'zero_diagonal', o.zero_diagonal);
% (result) Replace out-of-bound values with replace_value ([]: none; x only)
if ~isempty(o.replace_value)
    % CLSP numbers the variables of a matrix-shaped x row by row.
    x = model.x.';
    out = (x(:) < model.x_lb - model.tolerance) | ...
          (x(:) > model.x_ub + model.tolerance);
    x(out) = o.replace_value;
    model.x = x.';
end
end

function v = as_data_(v, name, is_matrix)
% AS_DATA_ A real numeric matrix (one row for a row vector) or a column
% vector as a dense double; other data raise an mlppinv:input error
if isa(v, 'categorical')                % would become its category codes
    error('mlppinv:input', '%s must be numeric, not categorical.', name);
end
if isa(v, 'datetime') || isa(v, 'duration') || isa(v, 'calendarDuration')
    error('mlppinv:input', ['%s must be numeric, not a date or time ' ...
          '(convert it to numbers explicitly).'], name);
end
if (isnumeric(v) || islogical(v)) && ~isreal(v)
    error('mlppinv:input', '%s must be real, not complex.', name);
end
if is_matrix
    if ~((isnumeric(v) || islogical(v)) && ismatrix(v))
        error('mlppinv:input', '%s must be a numeric matrix.', name);
    end
    v = full(double(v));
else
    if ~((isnumeric(v) || islogical(v)) && ismatrix(v))
        error('mlppinv:input', '%s must be a numeric vector.', name);
    end
    v = full(double(v(:)));
end
end

function [lo, hi] = bounds_(bounds, n_vars, nn)
% BOUNDS_ Bounds as columns lo and hi of length n_vars: NaN is a missing
% side (lower: 0 if nn, else -Inf; upper: Inf), [] the default
msg = 'Each bounds element must be a (low, high) pair.';
if isnumeric(bounds) && isequal(size(bounds), [0 0])
    bounds = [NaN NaN];                                % x >= 0 if nn
end
if ~((isnumeric(bounds) || islogical(bounds)) && ismatrix(bounds) && ...
        size(bounds, 2) == 2)
    error('mlppinv:input', msg);
end
if ~isreal(bounds)
    error('mlppinv:input', 'bounds must be real, not complex.');
end
if size(bounds, 1) ~= 1 && size(bounds, 1) ~= n_vars
    error('mlppinv:input', ['Bounds length %d does not match number of ' ...
          'variables %d.'], size(bounds, 1), n_vars);
end
bounds = repmat(full(double(bounds)), n_vars / size(bounds, 1), 1);
if nn && any(bounds(~isnan(bounds)) < 0)
    error('mlppinv:input', ['Negative lower or upper bounds are not ' ...
          'allowed in linear programs.']);
end
lo = bounds(:, 1); hi = bounds(:, 2);
if nn, lo(isnan(lo)) = 0; else, lo(isnan(lo)) = -Inf; end
hi(isnan(hi)) = Inf;
end
