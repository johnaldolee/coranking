function c = coranking_quality(Q)
%CORANKING_QUALITY Quality criteria derived from the coranking matrix, K = 1..N-2.
%   c = CORANKING_QUALITY(Q) returns a struct with fields
%   c.K, c.QNX, c.RNX, c.LCMC, c.BNX (column vectors) and c.AUC (scalar).
%   QNX(K) = (1/KN) sum_{k,l<=K} Q(k,l)
%   RNX(K) = ((N-1) QNX(K) - K) / (N-1-K)
%   LCMC(K) = QNX(K) - K/(N-1)
%   BNX(K) = (intrusions - extrusions)/(KN) in the K x K block (intrusion: l < k)
%   AUC = sum RNX(K)/K / sum 1/K

    Q = double(Q);
    N = size(Q, 1) + 1;
    K = (1:N-2)';
    blk = @(M) diag_of_cumsum(M, K);
    S = blk(Q);
    c.K = K;
    c.QNX = S ./ (K * N);
    c.RNX = ((N - 1) * c.QNX - K) ./ (N - 1 - K);
    c.LCMC = c.QNX - K / (N - 1);
    c.BNX = (blk(tril(Q, -1)) - blk(triu(Q, 1))) ./ (K * N);
    c.AUC = sum(c.RNX ./ K) / sum(1 ./ K);
end

function s = diag_of_cumsum(M, K)
    C = cumsum(cumsum(M, 1), 2);
    s = C(sub2ind(size(C), K, K));
end
