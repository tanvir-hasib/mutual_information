function mi = mutual_info(x, y)
    nbins = 63;

    % Normalize the signals to 0–1
    x = (x - min(x)) / (max(x) - min(x) + eps);
    y = (y - min(y)) / (max(y) - min(y) + eps);

    % Define uniform bin edges for both variables
    edges = linspace(0, 1, nbins + 1);

    % Compute joint histogram
    pxy = histcounts2(x, y, edges, edges, 'Normalization', 'probability');

    % Compute marginal probabilities
    px = sum(pxy, 2);
    py = sum(pxy, 1);

    % Entropies with small constant to avoid log(0)
    Hx = -nansum(px .* log2(px + eps));
    Hy = -nansum(py .* log2(py + eps));
    Hxy = -nansum(pxy(:) .* log2(pxy(:) + eps));

    % Mutual information
    mi = Hx + Hy - Hxy;
end