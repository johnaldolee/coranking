function out = rnx_monte_carlo(X, Y, Ks, nRows, rows, backend)
%RNX_MONTE_CARLO Scalable estimate of R_NX(K) for large N.
%   out = RNX_MONTE_CARLO(X, Y); out = RNX_MONTE_CARLO(X, Y, Ks, nRows, rows, backend)
%   X (N x D), Y (N x d); Ks: grid of K values in [1, N-2] (default: ~100
%   log-spaced values); nRows: number of rows drawn without replacement
%   (default 1000, all rows if nRows >= N); rows: explicit row indices
%   (optional).
%
%   Unbiased Monte-Carlo estimator of Q_NX(K) (mean of q_i(K) over the
%   sampled rows), then R_NX(K) (affine in Q_NX). For each row, ranks are
%   mapped to grid bins and |N_K^X cap N_K^Y| = #{j : max(bX,bY) <= b} is
%   obtained by histogram + cumulative sum; values are exact at the grid K's.
%
%   backend:
%     'auto' (default): 'mex' if partition_mex is compiled, else 'sort'
%     'sort': sort each row, O(N log N) per row
%     'mex' : C++ multiselection, O(N log B) per row: overlap_mex (thresholds,
%             bins and histogram in C++) or, if unavailable, partition_mex + histc
%     'gpu' : everything on the GPU (Metal or CUDA) via rnx_overlap_gpu_mex,
%             float32 distances
%
%   Output fields: K, QNX, RNX, se_QNX, se_RNX, AUC, se_AUC, rows, q (M x B).

    root = fileparts(fileparts(mfilename('fullpath')));   % repository root
    for sub = {'mex', 'gpu'}
        dd = fullfile(root, sub{1});
        if exist(dd, 'dir') && isempty(strfind(path, dd)), addpath(dd); end
    end
    N = size(X, 1);
    if size(Y, 1) ~= N, error('rnx_monte_carlo:size', 'X and Y must have the same N'); end
    if nargin < 3 || isempty(Ks)
        Ks = unique(round(logspace(0, log10(N - 2), 100)));
    end
    Ks = unique(Ks(:))';
    if Ks(1) < 1 || Ks(end) > N - 2, error('rnx_monte_carlo:K', 'K must lie in [1, N-2]'); end
    if nargin < 4 || isempty(nRows), nRows = 1000; end
    if nargin < 5 || isempty(rows)
        if nRows >= N, rows = 1:N; else, rows = randperm(N, nRows); end
    end
    if nargin < 6 || isempty(backend), backend = 'auto'; end
    if strcmp(backend, 'auto')
        if exist('partition_mex', 'file') == 3, backend = 'mex'; else, backend = 'sort'; end
    end
    rows = rows(:)';
    M = numel(rows); B = numel(Ks);

    switch backend
        case 'gpu'
            overlap = rnx_overlap_gpu_mex(single(X'), single(Y'), double(rows), double(Ks));
        case 'mex'
            overlap = overlap_partition(X, Y, rows, Ks, N);
        case 'sort'
            overlap = overlap_sort(X, Y, rows, Ks, N);
        otherwise
            error('rnx_monte_carlo:backend', 'unknown backend: %s', backend);
    end

    q = bsxfun(@rdivide, overlap, Ks);
    fpc = 1 - M / N;
    scale = (N - 1) ./ (N - 1 - Ks);
    off = Ks ./ (N - 1 - Ks);
    out.K = Ks';
    out.QNX = mean(q, 1)';
    out.RNX = (scale .* out.QNX' - off)';
    Ri = bsxfun(@minus, bsxfun(@times, q, scale), off);
    auc_i = Ri * auc_weights(Ks, N);
    out.AUC = mean(auc_i);
    if M > 1
        out.se_QNX = sqrt(fpc * var(q, 0, 1) / M)';
        out.se_AUC = sqrt(fpc * var(auc_i) / M);
    else
        out.se_QNX = nan(B, 1); out.se_AUC = NaN;
    end
    out.se_RNX = scale' .* out.se_QNX;
    out.rows = rows';
    out.q = q;
end

function w = auc_weights(Ks, N)
% Weights w: AUC = sum_b w_b R_NX(K_b), with R_NX linearly interpolated in K.
    Kall = 1:N-2; inv = 1 ./ Kall; B = numel(Ks);
    w = zeros(B, 1);
    w(1) = w(1) + sum(inv(Kall <= Ks(1)));
    w(B) = w(B) + sum(inv(Kall > Ks(B)));
    if B > 1
        in = Kall > Ks(1) & Kall <= Ks(B);
        Kin = Kall(in);
        c = zeros(1, N - 1);
        c(Ks + 1) = 1;
        cnt = cumsum(c);                          % cnt(K) = #{b : K_b < K}
        seg = cnt(Kin);                           % Ks(seg) < K <= Ks(seg+1)
        lam = (Kin - Ks(seg)) ./ (Ks(seg + 1) - Ks(seg));
        w = w + accumarray(seg', ((1 - lam) .* inv(in))', [B, 1]) ...
              + accumarray(seg' + 1, (lam .* inv(in))', [B, 1]);
    end
    w = w / sum(inv);
end

function overlap = overlap_sort(X, Y, rows, Ks, N)
% Sort each row: rank (1..N) -> grid bin.
    M = numel(rows); B = numel(Ks);
    c = zeros(1, N);
    c(Ks(1:end-1) + 1) = 1;
    rank2bin = 1 + cumsum(c);
    rank2bin(Ks(end)+1:end) = B + 1;   % point i, set to Inf, has rank N
    sX = sum(X.^2, 2)'; sY = sum(Y.^2, 2)';
    overlap = zeros(M, B);
    bx = zeros(1, N); by = zeros(1, N);
    for a = 1:M
        i = rows(a);
        dx = max(sX(i) + sX - 2 * (X(i, :) * X'), 0); dx(i) = Inf;
        dy = max(sY(i) + sY - 2 * (Y(i, :) * Y'), 0); dy(i) = Inf;
        [~, ox] = sort(dx); [~, oy] = sort(dy);
        bx(ox) = rank2bin; by(oy) = rank2bin;
        h = accumarray(max(bx, by)', 1, [B + 1, 1]);
        overlap(a, :) = cumsum(h(1:B))';
    end
end

function overlap = overlap_partition(X, Y, rows, Ks, N)
% Batches of rows: overlap_mex (thresholds, bins and histogram in C++) if
% compiled, otherwise thresholds via partition_mex then bins via histc in Matlab.
    M = numel(rows); B = numel(Ks);
    use_overlap_mex = exist('overlap_mex', 'file') == 3;
    sX = sum(X.^2, 2); sY = sum(Y.^2, 2);
    G = max(1, min(512, floor(2e7 / N)));        % rows per batch
    overlap = zeros(M, B);
    for a0 = 1:G:M
        idx = rows(a0:min(M, a0 + G - 1)); g = numel(idx);
        self = sub2ind([N g], idx, 1:g);
        DX = max(bsxfun(@plus, sX, sX(idx)') - 2 * (X * X(idx, :)'), 0); DX(self) = Inf;
        DY = max(bsxfun(@plus, sY, sY(idx)') - 2 * (Y * Y(idx, :)'), 0); DY(self) = Inf;
        if use_overlap_mex
            overlap(a0:a0 + g - 1, :) = overlap_mex(DX, DY, Ks);   % all in C++
            continue
        end
        TX = partition_mex(DX, Ks); TY = partition_mex(DY, Ks);
        for c = 1:g
            m = max(bin_index(DX(:, c), TX(:, c)), bin_index(DY(:, c), TY(:, c)));
            h = accumarray(m, 1, [B + 1, 1]);
            overlap(a0 + c - 1, :) = cumsum(h(1:B))';
        end
    end
end

function b = bin_index(d, t)
% Smallest b such that d <= t(b); B+1 if none. Binary search (histc) on -d
% with edges [-t(B) ... -t(1), Inf]: intervals are right-closed in d.
    B = numel(t);
    [~, k] = histc(-d, [-t(end:-1:1); Inf]);
    b = B - k + 1;
    b(k == 0) = B + 1;
end
