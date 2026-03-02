from scipy.stats import beta as beta_dist

def sample_beta(n_samples, k, alpha, beta, b_low, b_high):
    x = beta_dist.rvs(alpha, beta, size=(n_samples, k))
    return b_low + (b_high - b_low) * x