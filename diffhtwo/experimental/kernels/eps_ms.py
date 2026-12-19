from collections import namedtuple

import numpy as np
from diffstar.kernels.main_sequence_kernels import _sfr_eff_plaw

from ..diagnostics.sfr_har import get_dmhdt_obs
from ..utils import weighted_mean_and_scatter, weighted_percentiles
from .lc_phot_kern import multiband_lc_phot_kern

EpsMS = namedtuple(
    "EpsMS",
    [
        "lgmh_bins",
        "eps_l16",
        "eps_med",
        "eps_u84",
        "lgeps_mean",
        "lgeps_scatter",
        "lgeps_scatter_perc",
        "lgmh",
        "eps",
        "weight",
    ],
)
EpsMS.__doc__ = """Main-sequence efficiency eps_ms vs halo mass.

Binned in halo mass:
    lgmh_bins : bin centers in log10 halo mass
    eps_l16, eps_med, eps_u84 : weighted 16th/50th/84th percentiles of eps_ms
        per bin (NaN where a bin is empty)
    lgeps_mean, lgeps_scatter : weighted mean and standard deviation of
        log10(eps_ms) per bin, scatter in dex (NaN where a bin is empty)
    lgeps_scatter_perc : half the 16th-84th percentile range of log10(eps_ms),
        in dex (None unless return_scatter_perc=True)

Per halo, after the dmhdt > 0 and p_merge < 0.5 cuts:
    lgmh : log10 halo mass
    eps : eps_ms
    weight : halo weight
"""


def get_eps_ms(
    ran_key,
    param_collection,
    z_min,
    z_max,
    ssp_data,
    tcurves,
    lgmp_min=10.0,
    lgmp_max=12.0,
    num_halos=10000,
    mc_merge=1,
    d_mh=0.1,
):
    (
        lc_data,
        phot_data,
        gal_weight,
        phot_randoms,
        merging_randoms,
    ) = multiband_lc_phot_kern(
        ran_key,
        param_collection,
        z_min,
        z_max,
        num_halos,
        ssp_data,
        tcurves,
        lgmp_min=lgmp_min,
        lgmp_max=lgmp_max,
        mc_merge=mc_merge,
    )

    dmhdt = np.asarray(get_dmhdt_obs(lc_data))
    lgmh = np.asarray(lc_data.logmp_obs)
    lgeff = np.asarray(
        _sfr_eff_plaw(
            lgmh,
            phot_data.lgmcrit,
            phot_data.lgy_at_mcrit,
            phot_data.indx_lo,
            phot_data.indx_hi,
        )
    )

    p_merge = np.asarray(phot_data.p_merge)
    halo_weight = np.asarray(lc_data.halo_weight)

    sel = (dmhdt > 0) & (p_merge < 0.5)

    lgmh = lgmh[sel]
    weight = halo_weight[sel]
    eps = 10 ** (lgeff[sel] + lgmh) / dmhdt[sel]

    # include lgmp_max as the upper edge of the last bin
    bins = np.arange(lgmp_min, lgmp_max + 0.5 * d_mh, d_mh)
    bin_centers = 0.5 * (bins[1:] + bins[:-1])

    n_bins = len(bins) - 1
    eps_l16 = np.full(n_bins, np.nan)
    eps_med = np.full(n_bins, np.nan)
    eps_u84 = np.full(n_bins, np.nan)
    lgeps_mean = np.full(n_bins, np.nan)
    lgeps_scatter = np.full(n_bins, np.nan)
    for b in range(n_bins):
        in_bin = (lgmh > bins[b]) & (lgmh <= bins[b + 1])
        if not np.any(in_bin) or weight[in_bin].sum() <= 0:
            continue
        eps_l16[b], eps_med[b], eps_u84[b] = weighted_percentiles(
            eps[in_bin], weight[in_bin], percentiles=(16, 50, 84)
        )
        lgeps_mean[b], lgeps_scatter[b] = weighted_mean_and_scatter(
            np.log10(eps[in_bin]), weight[in_bin]
        )

    lgeps_scatter_perc = 0.5 * (np.log10(eps_u84) - np.log10(eps_l16))

    return EpsMS(
        lgmh_bins=bin_centers,
        eps_l16=eps_l16,
        eps_med=eps_med,
        eps_u84=eps_u84,
        lgeps_mean=lgeps_mean,
        lgeps_scatter=lgeps_scatter,
        lgeps_scatter_perc=lgeps_scatter_perc,
        lgmh=lgmh,
        eps=eps,
        weight=weight,
    )
