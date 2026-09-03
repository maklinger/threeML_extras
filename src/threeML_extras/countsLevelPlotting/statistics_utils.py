import numpy as np
from scipy.special import gammaincinv, ndtr


def poisson_uncertainty(n_obs, nsigma=1):
    """
    Compute asymmetric Poisson confidence intervals using the
    gamma/incomplete-gamma approach.

    Parameters
    ----------
    n_obs : array-like
        Observed counts (Poisson).
    nsigma : float
        Number of Gaussian sigmas.

    Returns
    -------
    n_low, n_up : np.ndarray
        Lower and upper bounds on counts.
    """
    cdf_inv = gammaincinv
    gaussian_cdf_inv = ndtr
    n_low = cdf_inv(n_obs, gaussian_cdf_inv(-nsigma))
    # if n_obs = 0 -> set lower limit to 0
    n_low = np.nan_to_num(n_low) * np.greater(n_obs, 0)
    n_up = cdf_inv(n_obs + 1, gaussian_cdf_inv(nsigma))
    # if n_obs = 0 -> upper limit containing entire alpha
    alpha = gaussian_cdf_inv(nsigma) - gaussian_cdf_inv(-nsigma)
    n_up = (
        n_up * np.greater(n_obs, 0) +
        cdf_inv(n_obs + 1, alpha) * np.less_equal(n_obs, 0)
    )
    return n_low, n_up