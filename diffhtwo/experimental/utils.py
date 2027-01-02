from difflib import get_close_matches

import jax.numpy as jnp
import numpy as np
from astropy.table import Table, vstack
from jax import jit as jjit
from jax.tree_util import tree_flatten_with_path


def weighted_percentiles(values, weights, percentiles=(16, 50, 84)):
    sorter = np.argsort(values)
    values, weights = values[sorter], weights[sorter]
    cum_weights = np.cumsum(weights)
    cutoffs = np.array(percentiles) / 100.0 * cum_weights[-1]
    return values[np.searchsorted(cum_weights, cutoffs)]


def weighted_mean_and_scatter(values, weights):
    """Weighted mean and standard deviation"""
    mean = np.average(values, weights=weights)
    variance = np.average((values - mean) ** 2, weights=weights)
    return mean, np.sqrt(variance)


def get_logY_weighted_median(logX_bins, logX, logY, weight):
    logY_weighted_l16 = []
    logY_weighted_median = []
    logY_weighted_u84 = []
    logY_weighted_scatter = []
    for b in range(0, len(logX_bins) - 1):
        in_bin = (logX > logX_bins[b]) & (logX <= logX_bins[b + 1])

        if weight[in_bin].sum() > 20:
            l16, median, u84 = weighted_percentiles(logY[in_bin], weight[in_bin])

            logY_weighted_l16.append(l16)
            logY_weighted_median.append(median)
            logY_weighted_u84.append(u84)

            scatter = (u84 - l16) / 2
            logY_weighted_scatter.append(scatter)

        else:
            logY_weighted_l16.append(np.nan)
            logY_weighted_median.append(np.nan)
            logY_weighted_u84.append(np.nan)

            logY_weighted_scatter.append(np.nan)

    logY_weighted_l16 = np.array(logY_weighted_l16)
    logY_weighted_median = np.array(logY_weighted_median)
    logY_weighted_u84 = np.array(logY_weighted_u84)

    logY_weighted_scatter = np.array(logY_weighted_scatter)

    return (
        logY_weighted_l16,
        logY_weighted_median,
        logY_weighted_u84,
        logY_weighted_scatter,
    )


@jjit
def lupton_log10(t, log10_clip, t0=0.0, M0=0.0, alpha=1 / jnp.log(10.0)):
    """Clipped base-10 log function taken from
    https://github.com/ArgonneCPAC/shamnet/blob/d47c842bfc5ad751ad63d0b21100db709de52e58/shamnet/utils.py#L217C5-L217C17

    Parameters
    ----------
    t : ndarray of shape (n, )

    log10_clip : float
        Returned values of t larger than log10_clip will agree with log10(t).
        Values smaller than log10(t) will converge to 10**log10_clip.

    Returns
    -------
    lup : ndarray of shape (n, )

    """
    k = 10.0**log10_clip
    return M0 + alpha * (jnp.arcsinh((t - t0) / (2 * k)) + jnp.log(k))


@jjit
def safe_log10(x, EPS=1e-12):
    return jnp.log(jnp.clip(x, EPS, jnp.inf)) / jnp.log(10.0)


def load_feniks_tcurve(tcurve_filename):
    tcurve = np.loadtxt(tcurve_filename)
    wave = tcurve[:, 0]
    transmission = tcurve[:, 1]

    return wave, transmission


def get_tcurve(get_filter_number, filter_info_filename, tcurves_filename):
    with open(filter_info_filename) as INFO:
        info = INFO.readlines()
    with open(tcurves_filename) as TCURVES:
        tcurves = TCURVES.readlines()

    f_idx = get_filter_number - 1
    t_idx = tcurves.index(get_close_matches(info[f_idx], tcurves)[0])

    i = 0
    wave_aa = []
    trans = []
    while (len(tcurves[t_idx + 1 :][i].split()) <= 3) & (
        (t_idx + 2 + i) < len(tcurves)
    ):
        wave_aa.append(float(tcurves[t_idx + 1 :][i].split()[-2]))
        trans.append(float(tcurves[t_idx + 1 :][i].split()[-1]))
        i += 1

    return jnp.array(wave_aa), jnp.array(trans)


def get_feniks_filter_number_from_translate_file(translate_file, filter_name):
    idx = translate_file["col1"] == "fcol_" + filter_name
    filter_number = int(translate_file[idx]["col2"].data[0][1:])
    return filter_number


def get_param_names(params):
    paths, leaves = tree_flatten_with_path(params)
    names = [p[0][0].name for p in paths]  # each p is (GetAttrKey(...),)
    return names


def add_random_rows(tab, N):
    new_rows = {}
    for col in tab.colnames:
        data = tab[col]
        dtype = data.dtype

        if dtype.kind in ("f", "i") and data.ndim == 1:
            valid = data[(data != -99) & np.isfinite(data)]
            if len(valid) > 0:
                lo, hi = valid.min(), valid.max()
                new_rows[col] = np.random.uniform(lo, hi, N)
                if dtype.kind == "i":
                    new_rows[col] = new_rows[col].astype(dtype)
            else:
                new_rows[col] = np.full(N, -99, dtype=dtype)
        elif dtype.kind == "f" and data.ndim == 2:
            ncols = data.shape[1]
            new_col = np.empty((N, ncols), dtype=dtype)
            for j in range(ncols):
                sub = data[:, j]
                valid = sub[(sub != -99) & np.isfinite(sub)]
                if len(valid) > 0:
                    lo, hi = valid.min(), valid.max()
                    new_col[:, j] = np.random.uniform(lo, hi, N)
                else:
                    new_col[:, j] = -99
            new_rows[col] = new_col
        else:
            new_rows[col] = data[:N]  # fallback for non-numeric columns

    new_tab = Table(new_rows)
    return vstack([tab, new_tab])
