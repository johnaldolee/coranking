function test_coranking()
%TEST_CORANKING Tests for coranking_matrix and coranking_quality.
%   Runs under Matlab and Octave.
    addpath(fileparts(fileparts(mfilename('fullpath'))));   % matlab/ folder
    rand('seed', 42); randn('seed', 42);
    N = 80;
    X = randn(N, 5);
    Y = X(:, 1:2) + 0.1 * randn(N, 2);
    Q = coranking_matrix(X, Y);

    % 1. comparison with a naive implementation
    assert(isequal(Q, naive_coranking(X, Y)), 'differs from the naive version');

    % 2. marginals
    assert(isequal(size(Q), [N-1, N-1]));
    assert(all(sum(Q, 1) == N) && all(sum(Q, 2) == N), 'incorrect marginals');

    % 3. isometry + scaling => diagonal Q, RNX = 1
    [V, ~] = qr(randn(5));
    Q2 = coranking_matrix(X, 3 * X * V + 7);
    assert(isequal(Q2, diag(diag(Q2))), 'Q not diagonal');
    c2 = coranking_quality(Q2);
    assert(max(abs(c2.RNX - 1)) < 1e-12 && max(abs(c2.BNX)) < 1e-12);
    assert(abs(c2.AUC - 1) < 1e-12);

    % 4. random embedding => RNX ~ 0
    Xr = randn(400, 5); Yr = randn(400, 2);
    cr = coranking_quality(coranking_matrix(Xr, Yr));
    assert(abs(cr.AUC) < 0.02, 'random AUC too large');

    % 5. QNX = mean overlap of K-neighborhoods (brute force)
    c = coranking_quality(Q);
    DX = sqd(X); DY = sqd(Y);
    for K = [1 5 20 N-2]
        ov = 0;
        for i = 1:N
            [~, ox] = sort(DX(i, :)); ox(ox == i) = [];
            [~, oy] = sort(DY(i, :)); oy(oy == i) = [];
            ov = ov + numel(intersect(ox(1:K), oy(1:K)));
        end
        assert(abs(c.QNX(K) - ov / (K * N)) < 1e-12, 'incorrect QNX');
    end

    % 6. precomputed distance matrices
    assert(isequal(coranking_matrix(sqrt(DX), DY, true), Q));

    fprintf('test_coranking: all tests passed.\n');
end

function Q = naive_coranking(X, Y)
    N = size(X, 1);
    DX = sqd(X); DY = sqd(Y);
    Q = zeros(N-1);
    for i = 1:N
        [~, ox] = sort(DX(i, :)); ox(ox == i) = [];
        [~, oy] = sort(DY(i, :)); oy(oy == i) = [];
        rx = zeros(1, N); ry = zeros(1, N);
        rx(ox) = 1:N-1; ry(oy) = 1:N-1;
        for j = [1:i-1, i+1:N]
            Q(rx(j), ry(j)) = Q(rx(j), ry(j)) + 1;
        end
    end
end

function D = sqd(X)
    s = sum(X.^2, 2);
    D = max(bsxfun(@plus, s, s') - 2 * (X * X'), 0);
end
