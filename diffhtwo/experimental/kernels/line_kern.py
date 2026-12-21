import jax.numpy as jnp
import numpy as np
from diffsky import diffndhist_lomem
from diffsky.sed_models.ou26.burstpop import freqburst_mono

from ..utils import weighted_percentiles
from .gehrels_err import N_0, N_FLOOR
from .lc_photline_kern import lc_photline_kern
from .line_dustfree import linelum_gal_dustfree


def get_halpha_LF_q_ms_burst(
    ran_key,
    param_collection,
    halpha_wave_aa,
    lg_halpha_Lbin_edges,
    halpha_LF_z,
    halpha_LF_delta_z,
    ssp_data,
    tcurves,
    lgmp_min=10.5,
    lgmp_max=15.0,
    num_halos=100,
    sky_area_degsq=10000,
    n_z_phot_table=15,
    mc_merge=1,
    return_dustfree=False,
):
    z_min = halpha_LF_z - (halpha_LF_delta_z / 2)
    z_max = halpha_LF_z + (halpha_LF_delta_z / 2)

    line_wave_table = jnp.array([halpha_wave_aa])

    _res = lc_photline_kern(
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
    phot_data, phot_randoms, photline_data, lc_data = _res
    gal_weight = lc_data.cen_weight * lc_data.sat_weight

    linelum_gal = photline_data.linelum_gal
    linelum_gal_in_situ = photline_data.linelum_gal_in_situ

    # get mc_is for q, ms, and burst
    mc_is_q, mc_is_ms, mc_is_burst = get_mc_is(
        param_collection, phot_randoms, phot_data
    )

    # in-situ
    lg_halpha_LF_in_situ = get_lf_from_linelum(
        linelum_gal_in_situ, gal_weight, lg_halpha_Lbin_edges, lc_data
    )

    # in+ex-situ
    unmerged = phot_data.p_merge < 0.5
    lg_halpha_LF = get_lf_from_linelum(
        linelum_gal[unmerged], gal_weight[unmerged], lg_halpha_Lbin_edges, lc_data
    )

    # q
    lg_halpha_LF_q = get_lf_from_linelum(
        linelum_gal[mc_is_q & unmerged],
        gal_weight[mc_is_q & unmerged],
        lg_halpha_Lbin_edges,
        lc_data,
    )

    # ms
    lg_halpha_LF_ms = get_lf_from_linelum(
        linelum_gal[mc_is_ms & unmerged],
        gal_weight[mc_is_ms & unmerged],
        lg_halpha_Lbin_edges,
        lc_data,
    )

    # burst
    lg_halpha_LF_burst = get_lf_from_linelum(
        linelum_gal[mc_is_burst & unmerged],
        gal_weight[mc_is_burst & unmerged],
        lg_halpha_Lbin_edges,
        lc_data,
    )

    lgL_bin_lo, lgL_bin_hi = lg_halpha_Lbin_edges
    lgL_bin_centers = 0.5 * (lgL_bin_lo + lgL_bin_hi)

    res = (
        lgL_bin_centers,
        lg_halpha_LF,
        lg_halpha_LF_q,
        lg_halpha_LF_ms,
        lg_halpha_LF_burst,
        lg_halpha_LF_in_situ,
        phot_data,
        photline_data,
        lg_halpha_Lbin_edges,
        lc_data,
    )
    if not return_dustfree:
        return res

    # dust-free: same ran_key and lc_data, so same galaxies as above
    linelum_gal_nodust, _ = linelum_gal_dustfree(
        ran_key,
        lc_data,
        ssp_data,
        line_wave_table,
        *param_collection,
        mc_merge=mc_merge,
    )
    lg_halpha_LF_dustfree = get_lf_from_linelum(
        linelum_gal_nodust[unmerged],
        gal_weight[unmerged],
        lg_halpha_Lbin_edges,
        lc_data,
    )
    A_halpha_med = get_A_line_median(
        linelum_gal[unmerged],
        linelum_gal_nodust[unmerged],
        gal_weight[unmerged],
        lg_halpha_Lbin_edges,
    )

    return *res, lg_halpha_LF_dustfree, A_halpha_med


def get_A_line_median(linelum_gal, linelum_gal_nodust, gal_weight, lg_Lbin_edges):
    """Weighted median line attenuation [mag] in bins of dust-attenuated
    line luminosity. NaN where a bin is empty"""
    linelum_gal = np.asarray(linelum_gal).reshape(-1)
    linelum_gal_nodust = np.asarray(linelum_gal_nodust).reshape(-1)
    gal_weight = np.asarray(gal_weight).reshape(-1)

    valid = (linelum_gal > 0) & (linelum_gal_nodust > 0)
    lgL = np.log10(linelum_gal[valid])
    A_line = -2.5 * (lgL - np.log10(linelum_gal_nodust[valid]))
    weight = gal_weight[valid]

    lo, hi = np.asarray(lg_Lbin_edges)
    A_line_med = np.full(len(lo), np.nan)
    for b in range(len(lo)):
        in_bin = (lgL > lo[b]) & (lgL <= hi[b])
        if weight[in_bin].sum() > 0:
            (A_line_med[b],) = weighted_percentiles(
                A_line[in_bin], weight[in_bin], percentiles=(50,)
            )
    return A_line_med


def get_lf_from_linelum(linelum_gal, gal_weight, lg_emline_Lbin_edges, lc_data):
    lo, hi = lg_emline_Lbin_edges
    dlgL = hi - lo

    linelum_gal = linelum_gal.reshape(-1)
    valid = jnp.isfinite(linelum_gal) & (linelum_gal > 0)
    lgL = jnp.log10(jnp.where(valid, linelum_gal, 10.0))
    weight = jnp.where(valid, gal_weight.reshape(-1), 0.0)

    emline_N = diffndhist_lomem.tw_ndhist_weighted(
        lgL.reshape(-1, 1),
        dlgL.reshape(-1, 1) / 2,
        weight,
        lo.reshape(-1, 1),
        hi.reshape(-1, 1),
    )
    # take care of bins with low/zero number counts in a similar way
    # to n_mag.get_n_data_err(), using same N_floor and N_0:
    emline_N = jnp.where(emline_N > N_FLOOR, emline_N, N_0)
    lg_emline_LF = jnp.log10(emline_N / lc_data.lc_tot_vol_mpc3 / dlgL)

    return lg_emline_LF


def get_mc_is(param_collection, phot_randoms, phot_kern_results):
    p_burst = freqburst_mono.get_freqburst_from_freqburst_params(
        param_collection.spspop_params.burstpop_params.freqburst_params,
        phot_kern_results.logsm_obs,
        phot_kern_results.logssfr_obs,
    )

    mc_is_q = phot_randoms.mc_is_q
    mc_is_ms = ~mc_is_q

    mc_is_burst = phot_randoms.uran_pburst < p_burst
    mc_is_burst = (mc_is_ms) & (mc_is_burst)
    mc_is_ms = (mc_is_ms) & (~mc_is_burst)

    return mc_is_q, mc_is_ms, mc_is_burst
