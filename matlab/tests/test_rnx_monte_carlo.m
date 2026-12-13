function test_rnx_monte_carlo()
%TEST_RNX_MONTE_CARLO Tests for rnx_monte_carlo (Matlab and Octave).
    addpath(fileparts(fileparts(mfilename('fullpath'))));   % matlab/ folder
    rand('seed', 0); randn('seed', 0);
    N = 300;
    X = randn(N, 6);
    Y = tanh(X(:, 1:2)) + 0.05 * randn(N, 2);
    ex = coranking_quality(coranking_matrix(X, Y));

    % 1. all rows => exact at the grid K's, se = 0
    r = rnx_monte_carlo(X, Y, [], N);
    assert(max(abs(r.RNX - ex.RNX(r.K))) < 1e-12, 'RNX not exact');
    assert(max(abs(r.se_RNX)) < 1e-12);

    % 2. full grid => exact AUC
    r = rnx_monte_carlo(X, Y, 1:N-2, N);
    assert(abs(r.AUC - ex.AUC) < 1e-12, 'AUC not exact');

    % 3. log grid => close AUC (interpolation error, decreases with B)
    Kg = unique(round(logspace(0, log10(N - 2), 30)));
    r = rnx_monte_carlo(X, Y, Kg, N);
    assert(abs(r.AUC - ex.AUC) < 5e-3, 'AUC with log grid (30) too far');
    Kg = unique(round(logspace(0, log10(N - 2), 100)));
    r = rnx_monte_carlo(X, Y, Kg, N);
    assert(abs(r.AUC - ex.AUC) < 1e-3, 'AUC with log grid (100) too far');

    % 4. unbiasedness and standard-error calibration
    Ks = [1 5 20 80 200]; R = 400;
    est = zeros(R, 5); se = zeros(R, 5);
    for s = 1:R
        r = rnx_monte_carlo(X, Y, Ks, 30);
        est(s, :) = r.RNX'; se(s, :) = r.se_RNX';
    end
    z = (mean(est) - ex.RNX(Ks)') ./ (std(est) / sqrt(R));
    assert(all(abs(z) < 4), 'bias detected');
    % se^2 (not se) is unbiased for the variance: use the quadratic mean
    ratio = std(est) ./ sqrt(mean(se.^2));
    assert(all(ratio > 0.8 & ratio < 1.25), 'standard error poorly calibrated');

    fprintf('test_rnx_monte_carlo: all tests passed.\n');
end
