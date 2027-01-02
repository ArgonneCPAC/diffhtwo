import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm

COLOR_ANCHORS = [
    "#7C93D6",
    "#8DC8D3",
    "#A3DBB4",
    "#BCDC9F",
    "#DAD9AB",
    "#EACFA2",
    "#E9C19D",
    "#D99B9B",
]


def get_n_colors(n):
    cmap = LinearSegmentedColormap.from_list("colors", COLOR_ANCHORS)
    return [cmap(x) for x in np.linspace(0, 1, n)]


def make_thresholded_reduce_C_function(weights, threshold=1e-5, vol_mpc3=None):
    """Fraction of the total weight per bin, or n [cMpc^-3] if vol_mpc3 is given.
    NaN for bins with a fraction below threshold."""
    total = np.nansum(weights)
    norm = total if vol_mpc3 is None else vol_mpc3

    def _reduce(C_bin):
        n = np.nansum(C_bin)
        return n / norm if n / total >= threshold else np.nan

    return _reduce


def percentile_norm(all_c, lo=0.01, hi=98):
    concat = np.concatenate([np.asarray(c).ravel() for c in all_c])
    pos = concat[concat > 0]
    return LogNorm(vmin=np.percentile(pos, lo), vmax=np.percentile(pos, hi))
