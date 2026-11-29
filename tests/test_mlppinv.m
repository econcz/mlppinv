function test_mlppinv()
%TEST_MLPPINV Tests of mlppinv (MATLAB and GNU Octave): references of
%   pylppinv 5.0.0 at alpha = 1 (feasible, infeasible and equality-only
%   programs, bounds) and the input errors. Requires mclsp (a sibling folder
%   is added automatically).
here = fileparts(fileparts(mfilename('fullpath')));
addpath(here); addpath(fullfile(fileparts(here), 'mclsp'));
warning('off', 'mclsp:warn');
n = 0; fails = {};
    function check(cond, name)
        n = n + 1;
        if ~cond, fails{end + 1} = name; end
    end
    function ok = throws(f)
        ok = false;
        try, f(); catch err, ok = strncmp(err.identifier, 'mlppinv:', 8); end
    end
m = lppinv('A_ub', [1 1; 1 -1; 1 3], 'b_ub', [4 1 9]);
check(max(abs(m.x(:) - [2; 2])) < 1e-9, 'LP x');
check(max(abs(m.z - [2; 2; 0; 1; 1])) < 1e-9 && all(m.y >= -1e-12), 'LP z and slacks');
f = lppinv('A_ub', [1 1], 'b_ub', 1, 'A_eq', [1 1], 'b_eq', 3);
check(max(abs(f.x(:) - [1; 1])) < 1e-9 && abs(f.rho - sqrt(2)) < 1e-9, 'infeasible program');
e = lppinv('A_eq', [1 2 3], 'b_eq', 6, 'non_negative', false);
check(abs([1 2 3] * e.x(:) - 6) < 1e-9, 'equality-only program');
i = lppinv('A_ub', [1 1; 1 0], 'b_ub', [2 Inf]);
check(size(i.A, 1) == 1, 'b_ub = Inf dropped');
b = lppinv('A_ub', [1 1 1], 'b_ub', 2, 'A_eq', [1 0 -1; 0 1 0], 'b_eq', [0.5 2.5], 'bounds', [0 2]);
check(all(b.x(:) >= -1e-9 & b.x(:) <= 2 + 1e-9), 'bounds');
check(throws(@() lppinv('A_ub', [1 1])), 'incomplete set');
check(throws(@() lppinv('A_ub', [1 1], 'b_ub', [1 2])), 'rows');
check(throws(@() lppinv('A_ub', [1 1], 'b_ub', -Inf)), '-Inf');
check(throws(@() lppinv('A_eq', [1 1], 'b_eq', Inf)), 'Inf');
check(throws(@() lppinv('A_ub', [1 1], 'b_ub', 1, 'bounds', [-1 1])), 'negative bounds');
check(throws(@() lppinv('A_ub', [1 1], 'b_ub', Inf)), 'no finite row');
check(throws(@() lppinv('A_eq', 'bad', 'b_eq', 5)), 'M2 text A_eq');
check(throws(@() lppinv('A_eq', [1 2], 'b_eq', 5, 'non_negative', struct())), 'M3 non_negative');
C7 = [1 1 0; 2^-27 0 1];                               % genuine small sv
q = lppinv('A_eq', C7, 'b_eq', [1 1], 'bounds', [-Inf Inf; -Inf Inf; 0 0], 'non_negative', false);
check(norm(C7 * q.z - [1; 1]) < 1e-6, 'M7 free-set direction kept');
q = lppinv('A_eq', [1; 2], 'b_eq', [-1 -1]);
check(abs(q.z) < 1e-12, 'M8 single variable at its bound');
q = lppinv('A_eq', sparse(eye(2)), 'b_eq', [1 1]);
check(max(abs(q.z - [1; 1])) < 1e-12, 'M10 sparse A_eq');
q = lppinv('A_eq', [1 0], 'b_eq', -1);
check(all(abs(q.x) < 1e-12), 'M12 zero free column');
un = 1e-12; C13 = un * [1 1 0; 1e-9 0 1];             % tiny units
q = lppinv('A_eq', C13, 'b_eq', un * [1 1], 'bounds', [-Inf Inf; -Inf Inf; 0 0], 'non_negative', false, 'final', false);
check(norm(C13 * q.zhat(1:3) - un * [1; 1]) / un < 1e-6, 'M13 Step 1 in tiny units');
if isempty(fails)
    fprintf('mlppinv: all %d tests passed\n', n);
else
    fprintf('mlppinv: %d of %d tests failed:\n', numel(fails), n);
    fprintf('  %s\n', fails{:});
    error('mlppinv:test', 'tests failed');
end
end
