function test_backends()
%TEST_BACKENDS Compare the rnx_monte_carlo backends ('sort', 'mex', 'gpu').
%   Also tests partition_mex and overlap_mex. Backends that are not compiled
%   are skipped.
    mdir = fileparts(fileparts(mfilename('fullpath')));   % matlab/ folder
    root = fileparts(mdir);                               % repository root
    addpath(mdir, fullfile(root, 'mex'), fullfile(root, 'gpu'));
    rand('seed', 3); randn('seed', 3);

    % partition_mex vs sort
    if exist('partition_mex', 'file') == 3
        D = randn(3000, 9); K = [1 2 2 17 1500 2999 3000];
        S = sort(D);
        assert(isequal(partition_mex(D, K), S(K, :)), 'partition_mex ~= sort');
        D = randi(4, [800 5]);                         % many ties
        S = sort(D);
        assert(isequal(partition_mex(D, [1 400 800]), S([1 400 800], :)));
        fprintf('partition_mex: OK\n');
    else
        fprintf('partition_mex not found: skipped\n');
    end

    % overlap_mex vs direct computation (thresholds via sort, vectorized count)
    if exist('overlap_mex', 'file') == 3
        for trial = 1:2
            if trial == 1, DX = randn(2000, 7); DY = randn(2000, 7);
            else, DX = randi(6, [2000 7]); DY = randi(4, [2000 7]); end   % ties
            K = [1 2 5 40 700 1999];
            O = overlap_mex(DX, DY, K);
            SX = sort(DX); SY = sort(DY);
            Oref = zeros(7, numel(K));
            for b = 1:numel(K)
                Oref(:, b) = sum(bsxfun(@le, DX, SX(K(b), :)) & bsxfun(@le, DY, SY(K(b), :)), 1)';
            end
            assert(isequal(O, Oref), 'overlap_mex ~= direct computation');
        end
        fprintf('overlap_mex: OK\n');
    else
        fprintf('overlap_mex not found: skipped\n');
    end

    N = 1500;
    X = randn(N, 6); Y = tanh(X(:, 1:2));
    rows = randperm(N, 300);
    rs = rnx_monte_carlo(X, Y, [], [], rows, 'sort');
    ex = coranking_quality(coranking_matrix(X, Y));

    if exist('partition_mex', 'file') == 3
        rm = rnx_monte_carlo(X, Y, [], [], rows, 'mex');
        assert(isequal(rm.q, rs.q), 'mex ~= sort');
        ra = rnx_monte_carlo(X, Y, [], N, [], 'mex');
        % 1e-9: rounding of the sums (amplified by (N-1)/(N-1-K)); a single
        % miscounted neighbor would give an error > 4e-7
        assert(max(abs(ra.RNX - ex.RNX(ra.K))) < 1e-9, 'mex: not exact with all rows');
        fprintf('backend mex: OK (identical to sort, exact with all rows)\n');
    end

    if exist('rnx_overlap_gpu_mex', 'file') == 3
        fprintf('GPU: %s\n', rnx_overlap_gpu_mex());
        rg = rnx_monte_carlo(X, Y, [], N, [], 'gpu');   % float32 distances
        assert(max(abs(rg.RNX - ex.RNX(rg.K))) < 2e-3, 'gpu too far from exact');
        rc = rnx_monte_carlo(X, Y, [], N, [], 'sort');   % same grid, float64
        assert(abs(rg.AUC - rc.AUC) < 1e-4, 'AUC gpu ~= AUC cpu (same grid)');
        fprintf('backend gpu: OK (max |R_NX error| = %.1e vs float64)\n', max(abs(rg.RNX - ex.RNX(rg.K))));
    else
        fprintf('rnx_overlap_gpu_mex not found: skipped\n');
    end
    fprintf('test_backends: all tests passed.\n');
end
