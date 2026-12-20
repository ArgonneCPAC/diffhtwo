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


def make_thresholded_reduce_C_function(weights, threshold=1e-5):
    total = np.nansum(weights)

    def _reduce(C_bin):
        frac = np.nansum(C_bin) / total
        return frac if frac >= threshold else np.nan

    return _reduce


def percentile_norm(all_c, lo=0.01, hi=98):
    concat = np.concatenate([np.asarray(c).ravel() for c in all_c])
    pos = concat[concat > 0]
    return LogNorm(vmin=np.percentile(pos, lo), vmax=np.percentile(pos, hi))
