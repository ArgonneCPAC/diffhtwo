from collections import namedtuple

import numpy as np
from diffstar.kernels.main_sequence_kernels import _sfr_eff_plaw

from ..diagnostics.sfr_har import get_dmhdt_obs
from ..utils import weighted_mean_and_scatter, weighted_percentiles
from .lc_photline_kern import lc_photline_kern
from .line_kern import get_mc_is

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
        "sel",
        "mc_is_q",
        "mc_is_ms",
        "mc_is_bursty",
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

Per halo, no cuts (apply sel to reproduce the binned sample):
    lgmh : log10 halo mass
    eps : eps_ms (inf or negative where dmhdt <= 0)
    weight : halo weight
    sel : boolean mask, dmhdt > 0 and p_merge < 0.5
    mc_is_q, mc_is_ms, mc_is_bursty : boolean masks from the Monte Carlo draw of
        quenched, smooth main-sequence and bursty galaxies. Each halo is in
        exactly one. No cuts, so combine with sel. eps excludes bursts and
        quenching, so it is not the actual efficiency of bursty galaxies, or of
        mc_is_q galaxies that have already quenched by t_obs.
"""


def get_eps_ms(
    ran_key,
    param_collection,
    z_min,
    z_max,
    ssp_data,
    tcurves,
    line_wave_table,
    lgmp_min=10.0,
    lgmp_max=12.0,
    num_halos=10000,
    mc_merge=1,
    d_mh=0.1,
):
    phot_data, phot_randoms, photline_data, lc_data = lc_photline_kern(
        ran_key,
        param_collection,
        z_min,
        z_max,
        num_halos,
        ssp_data,
        tcurves,
        line_wave_table,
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

    mc_is_q, mc_is_ms, mc_is_bursty = get_mc_is(
        param_collection, phot_randoms, phot_data
    )

    p_merge = np.asarray(phot_data.p_merge)
    halo_weight = np.asarray(lc_data.halo_weight)

    sel = (dmhdt > 0) & (p_merge < 0.5)

    with np.errstate(divide="ignore", invalid="ignore"):
        eps_all = 10 ** (lgeff + lgmh) / dmhdt

    lgmh_sel = lgmh[sel]
    weight = halo_weight[sel]
    eps = eps_all[sel]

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
        in_bin = (lgmh_sel > bins[b]) & (lgmh_sel <= bins[b + 1])
        if not np.any(in_bin) or weight[in_bin].sum() <= 0:
            continue
        eps_l16[b], eps_med[b], eps_u84[b] = weighted_percentiles(
            eps[in_bin], weight[in_bin], percentiles=(16, 50, 84)
        )
        lgeps_mean[b], lgeps_scatter[b] = weighted_mean_and_scatter(
            np.log10(eps[in_bin]), weight[in_bin]
        )

    lgeps_scatter_perc = 0.5 * (np.log10(eps_u84) - np.log10(eps_l16))

    return (
        EpsMS(
            lgmh_bins=bin_centers,
            eps_l16=eps_l16,
            eps_med=eps_med,
            eps_u84=eps_u84,
            lgeps_mean=lgeps_mean,
            lgeps_scatter=lgeps_scatter,
            lgeps_scatter_perc=lgeps_scatter_perc,
            lgmh=lgmh,
            eps=eps_all,
            weight=halo_weight,
            sel=sel,
            mc_is_q=np.asarray(mc_is_q),
            mc_is_ms=np.asarray(mc_is_ms),
            mc_is_bursty=np.asarray(mc_is_bursty),
        ),
        lc_data,
        photline_data,
    )
