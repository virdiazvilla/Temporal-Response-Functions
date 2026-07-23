"""
Gaussian Mixture Model outlier filter for NDVI series.

Shared by 01_ndvi_filtering.py (standalone tool) and
03_cross_spectral_analysis.py (applied on the fly per pixel).

Reference: Mouret et al. 2022, Computers and Electronics in Agriculture 198,
106983.
"""

from math import pi

import numpy as np
from scipy.optimize import minimize
from sklearn.mixture import GaussianMixture


# Initial values and bounds for the joint fit.
INITIAL_PARAMS = [0.1, 1.0, 0.0, 0.5, -0.5, -0.1, 0.01, 0.2]
PARAM_BOUNDS = [
    (0.0, 0.5),    # amplitude
    (0.8, 1.2),    # frequency (cycles per year, expected near 1)
    (0.0, 1.1),    # phase
    (0.0, 1.1),    # offset
    (-10.0, 0.0),  # mean_error (outlier cluster mean)
    (-1.0, 1.0),   # slope (linear trend)
    (-1.0, 1.0),   # sl2 (quadratic trend)
    (-0.2, 2.0),   # difm (valid cluster mean init)
]


def sinusoidal_mean(t, amplitude, frequency, phase, offset, slope, sl2):
    """Sinusoidal signal with linear and quadratic trend."""
    return (
        amplitude * np.sin(2 * pi * frequency * t + phase)
        + offset + t * slope + sl2 * t ** 2
    )


def gmm_objective(params, values, t):
    """Negative log-likelihood of a two-component GMM on trend residuals."""
    amplitude, frequency, phase, offset, mean_error, slope, sl2, difm = params
    mean_signal = sinusoidal_mean(t, amplitude, frequency, phase, offset,
                                  slope, sl2)
    residuals = (values - mean_signal).reshape(-1, 1)
    gmm = GaussianMixture(
        n_components=2,
        means_init=[[difm], [mean_error]],
        random_state=0,
    )
    gmm.fit(residuals)
    return -gmm.score(residuals)


def gmm_labels(params, values, t):
    """Return GMM labels (0 = valid, 1 = outlier) for given fitted parameters."""
    amplitude, frequency, phase, offset, mean_error, slope, sl2, difm = params
    mean_signal = sinusoidal_mean(t, amplitude, frequency, phase, offset,
                                  slope, sl2)
    residuals = (values - mean_signal).reshape(-1, 1)
    gmm = GaussianMixture(
        n_components=2,
        means_init=[[difm], [mean_error]],
        random_state=0,
    )
    gmm.fit(residuals)
    return gmm.predict(residuals)


def filter_series(t_years, values):
    """Filter one NDVI series. Returns a boolean mask (True = keep)."""
    result = minimize(
        gmm_objective,
        INITIAL_PARAMS,
        args=(values, t_years),
        method="L-BFGS-B",
        bounds=PARAM_BOUNDS,
    )
    labels = gmm_labels(result.x, values, t_years)
    return labels == 0
