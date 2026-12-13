function Q = coranking_matrix(X, Y, precomputed)
%CORANKING_MATRIX Coranking matrix (Lee & Verleysen, 2009).
%   Q = CORANKING_MATRIX(X, Y) with X (N x D) the data and Y (N x d) the
%   embedding (Euclidean distances).
%   Q = CORANKING_MATRIX(DX, DY, true) with N x N distance matrices.
%
%   Q(k,l) = #{(i,j) : rho_ij = k and r_ij = l}, Q is (N-1) x (N-1),
%   rows = high-dimensional ranks, columns = low-dimensional ranks.
%   Ties are broken by index (stable sort).

    if nargin < 3, precomputed = false; end
    if precomputed
        DX = X; DY = Y;
    else
        DX = sqdist(X); DY = sqdist(Y);
    end
    N = size(DX, 1);
    if size(DY, 1) ~= N || size(DX, 2) ~= N || size(DY, 2) ~= N
        error('coranking_matrix:size', 'DX and DY must be N x N');
    end
    RX = rank_matrix(DX);
    RY = rank_matrix(DY);
    mask = ~eye(N);
    Q = accumarray([RX(mask), RY(mask)], 1, [N-1, N-1]);
end

function R = rank_matrix(D)
% R(i,j) = rank of j among the neighbors of i, R(i,i) = 0.
    N = size(D, 1);
    D(1:N+1:end) = -Inf;              % the point itself comes first
    [~, order] = sort(D, 2);          % sort is stable in Matlab/Octave
    R = zeros(N);
    R(sub2ind([N N], repmat((1:N)', 1, N), order)) = repmat(0:N-1, N, 1);
end

function D = sqdist(X)
    if isvector(X) && size(X, 1) == 1, X = X'; end
    s = sum(X.^2, 2);
    D = max(bsxfun(@plus, s, s') - 2 * (X * X'), 0);
end
