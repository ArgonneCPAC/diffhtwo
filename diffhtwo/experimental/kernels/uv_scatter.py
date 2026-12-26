from collections import namedtuple

import jax.numpy as jnp
import numpy as np
from diffsky.sed_models.ou26.kernels import ssp_weight_kernels as sspwk
from diffsky.sed_models.ou26.merging import compute_x_tot_from_x_in_situ
from diffstar.defaults import FB
from diffstar.kernels.main_sequence_kernels import _sfr_eff_plaw

from .lc_photline_kern import lc_photline_kern
from .line_kern import get_mc_is
from .uv_luminosity import compute_M_UV_from_L_UV

TERMS = ("smooth", "burst", "dust_typical", "dust_random")
SMOOTH_TERMS = ("efficiency", "remainder")

UVTerms = namedtuple(
    "UVTerms",
    [
        "M_uv",
        *TERMS,
        *SMOOTH_TERMS,
        "lgmh",
        "z_obs",
        "weight",
        "unmerged",
        "is_central",
        "mc_is_q",
        "mc_is_ms",
        "mc_is_bursty",
    ],
)
UVTerms.__doc__ = """Per-galaxy terms that add up to the total M_UV.

    M_uv = smooth + burst + dust_typical + dust_random
    smooth = efficiency + remainder

M_uv includes bursts, dust and the light of merged satellites:
    smooth : M_UV of the smooth SFH without dust
    burst : change in M_UV from adding bursts, without dust
    dust_typical : change from adding dust with no galaxy-to-galaxy noise, i.e.
        the dust set by stellar mass, sSFR and redshift
    dust_random : change from adding the random dust draws
    efficiency : -2.5 * log10(SFR_ms), the main-sequence SFR before quenching
    remainder : smooth - efficiency (SFH shape, quenching, metallicity, SSP errors)

Per halo, no cuts:
    lgmh : log10 halo mass, peak subhalo mass for satellites
    unmerged : boolean mask, p_merge < 0.5
"""

UVScatter = namedtuple(
    "UVScatter",
    [
        "lgmh_bins",
        "sigma",
        "sigma_terms",
        "share",
        "share_err",
        "sigma_without",
        "f_pass",
        "n_eff",
    ],
)
UVScatter.__doc__ = """Contribution of each term to the M_UV scatter vs halo mass.

    sigma : standard deviation of M_UV at fixed halo mass
    sigma_terms : dict of the standard deviation of each term on its own. These do
        not add up to sigma, even in quadrature, because the terms are correlated
    share : dict of Cov(term, M_UV) / Var(M_UV). TERMS add up to 1, and
        SMOOTH_TERMS add up to the smooth share. Negative if a term offsets others
    share_err : dict of bootstrap errors on share
    sigma_without : dict of the scatter in M_UV after removing each term
    f_pass : weighted fraction of galaxies brighter than M_uv_max
    n_eff : effective number of galaxies used

NaN in bins with n_eff < n_eff_min, except for f_pass and n_eff.
"""


def get_M_uv(ftrans, ssp_weights, phot_data, photline_data, lc_data, ssp_data_uv):
    """Total M_UV, including merged satellites, for given dust and SSP weights"""
    L_uv_in_situ = sspwk._compute_linelum_from_weights(
        phot_data.logsm_obs_in_situ,
        ftrans,
        photline_data.frac_ssp_errors_lines,
        ssp_data_uv,
        ssp_weights,
    )
    L_uv = compute_x_tot_from_x_in_situ(
        L_uv_in_situ,
        phot_data.p_merge[:, jnp.newaxis],
        lc_data.sat_weight[:, jnp.newaxis],
        lc_data.halo_indx,
    )
    return np.asarray(compute_M_UV_from_L_UV(L_uv[:, 0]))


def get_uv_terms(
    ran_key,
    param_collection,
    z_min,
    z_max,
    ssp_data_uv,
    tcurves,
    lgmp_min=10.0,
    lgmp_max=13.0,
    num_halos=10000,
    mc_merge=1,
):
    """UV must be the first line in ssp_data_uv"""
    assert ssp_data_uv.ssp_emline_wave._fields == ("UV",)
    phot_data, phot_randoms, photline_data, lc_data = lc_photline_kern(
        ran_key,
        param_collection,
        z_min,
        z_max,
        num_halos,
        ssp_data_uv,
        tcurves,
        lgmp_min=lgmp_min,
        lgmp_max=lgmp_max,
        mc_merge=mc_merge,
    )
    mc_is_q, mc_is_ms, mc_is_bursty = get_mc_is(
        param_collection, phot_randoms, phot_data
    )

    # bursty galaxies are the only ones with a burst to remove
    ssp_weights = phot_data.ssp_weights
    ssp_weights_smooth = jnp.where(
        (phot_data.mc_sfh_type == 2)[:, jnp.newaxis, jnp.newaxis],
        phot_data.burstiness_info_ms.ssp_weights_smooth,
        ssp_weights,
    )

    # random draws of 0.5 give the dust parameters without noise
    no_noise = jnp.full(lc_data.z_obs.size, 0.5)
    ftrans_typical, __ = sspwk.compute_dust_attenuation_lines(
        no_noise,
        no_noise,
        no_noise,
        phot_data.logsm_obs_in_situ,
        phot_data.logssfr_obs,
        ssp_data_uv,
        lc_data.z_obs,
        jnp.array(ssp_data_uv.ssp_emline_wave),
        param_collection.spspop_params.dustpop_params,
        param_collection.scatter_params,
    )
    ftrans_dustfree = jnp.ones_like(ftrans_typical)

    args = (phot_data, photline_data, lc_data, ssp_data_uv)
    M_smooth = get_M_uv(ftrans_dustfree, ssp_weights_smooth, *args)
    M_burst = get_M_uv(ftrans_dustfree, ssp_weights, *args)
    M_typical = get_M_uv(ftrans_typical, ssp_weights, *args)
    M_uv = np.asarray(compute_M_UV_from_L_UV(photline_data.linelum_gal[:, 0]))

    lgmh = np.asarray(lc_data.logmp_obs)
    lgeff = _sfr_eff_plaw(
        lgmh,
        phot_data.lgmcrit,
        phot_data.lgy_at_mcrit,
        phot_data.indx_lo,
        phot_data.indx_hi,
    )
    efficiency = -2.5 * (np.log10(FB) + lgmh + np.asarray(lgeff))

    return UVTerms(
        M_uv=M_uv,
        smooth=M_smooth,
        burst=M_burst - M_smooth,
        dust_typical=M_typical - M_burst,
        dust_random=M_uv - M_typical,
        efficiency=efficiency,
        remainder=M_smooth - efficiency,
        lgmh=lgmh,
        z_obs=np.asarray(lc_data.z_obs),
        weight=np.asarray(lc_data.halo_weight),
        unmerged=np.asarray(phot_data.p_merge) < 0.5,
        is_central=np.asarray(lc_data.is_central) == 1,
        mc_is_q=np.asarray(mc_is_q),
        mc_is_ms=np.asarray(mc_is_ms),
        mc_is_bursty=np.asarray(mc_is_bursty),
    )


def _remove_trend(terms, lgmh, z_obs, weight):
    """Subtract a weighted fit in halo mass and redshift from each term.

    The fit is linear in the terms, so sums of terms are preserved."""
    x = lgmh - lgmh.mean()
    design = np.stack([np.ones_like(x), x, x**2, z_obs - z_obs.mean()], axis=1)
    w = np.sqrt(weight)[:, np.newaxis]
    coeffs = np.linalg.lstsq(design * w, terms.T * w, rcond=None)[0]
    return terms - (design @ coeffs).T


def _scatter_shares(terms, M_uv, weight):
    """terms has shape (n_terms, n_gals)"""
    weight = weight / weight.sum()
    terms = terms - (terms @ weight)[:, np.newaxis]
    M_uv = M_uv - M_uv @ weight
    var = M_uv**2 @ weight
    share = (terms * M_uv) @ weight / var

    without = M_uv - terms
    without = without - (without @ weight)[:, np.newaxis]
    sigma_without = np.sqrt(without**2 @ weight)
    return np.sqrt(var), share, sigma_without


def _term_scatter(terms, weight):
    """Weighted standard deviation of each term, with shape (n_terms, n_gals)"""
    weight = weight / weight.sum()
    terms = terms - (terms @ weight)[:, np.newaxis]
    return np.sqrt(terms**2 @ weight)


def get_uv_scatter(
    uv_terms,
    lgmh_edges,
    M_uv_max=None,
    sel=None,
    n_boot=200,
    n_eff_min=30,
    seed=0,
):
    """Split the M_UV scatter at fixed halo mass into its terms.

    M_uv_max keeps galaxies brighter than this limit. Trends with halo mass and
    redshift are always fit before the cut, so the cut does not change them.
    sel is an optional extra mask, e.g. uv_terms.is_central, applied before the fit.
    """
    names = TERMS + SMOOTH_TERMS
    n_bins = len(lgmh_edges) - 1
    n_terms = len(names)
    sigma, f_pass, n_eff = np.full((3, n_bins), np.nan)
    share, share_err, sigma_without = np.full((3, n_terms, n_bins), np.nan)
    sigma_terms = np.full((n_terms, n_bins), np.nan)

    all_terms = np.array([getattr(uv_terms, name) for name in names])
    keep = uv_terms.unmerged if sel is None else uv_terms.unmerged & sel
    rng = np.random.default_rng(seed)

    for b in range(n_bins):
        in_bin = keep & (uv_terms.lgmh > lgmh_edges[b])
        in_bin = in_bin & (uv_terms.lgmh <= lgmh_edges[b + 1])
        weight = uv_terms.weight[in_bin]
        if weight.sum() <= 0:
            continue

        M_uv = uv_terms.M_uv[in_bin]
        passes = np.ones(M_uv.size, dtype=bool)
        if M_uv_max is not None:
            passes = M_uv < M_uv_max
        f_pass[b] = weight[passes].sum() / weight.sum()
        if f_pass[b] <= 0:
            n_eff[b] = 0.0
            continue
        n_eff[b] = weight[passes].sum() ** 2 / (weight[passes] ** 2).sum()
        if n_eff[b] < n_eff_min:
            continue

        values = np.vstack([all_terms[:, in_bin], M_uv])
        values = _remove_trend(
            values, uv_terms.lgmh[in_bin], uv_terms.z_obs[in_bin], weight
        )
        terms, M_uv, weight = values[:-1, passes], values[-1, passes], weight[passes]

        sigma[b], share[:, b], sigma_without[:, b] = _scatter_shares(
            terms, M_uv, weight
        )
        sigma_terms[:, b] = _term_scatter(terms, weight)
        boot = []
        for __ in range(n_boot):
            i = rng.integers(0, weight.size, weight.size)
            boot.append(_scatter_shares(terms[:, i], M_uv[i], weight[i])[1])
        share_err[:, b] = np.std(boot, axis=0)

    lgmh_edges = np.asarray(lgmh_edges)
    return UVScatter(
        lgmh_bins=0.5 * (lgmh_edges[1:] + lgmh_edges[:-1]),
        sigma=sigma,
        sigma_terms=dict(zip(names, sigma_terms)),
        share=dict(zip(names, share)),
        share_err=dict(zip(names, share_err)),
        sigma_without=dict(zip(names, sigma_without)),
        f_pass=f_pass,
        n_eff=n_eff,
    )
