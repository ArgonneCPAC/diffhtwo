import numpy as np
from diffsky.sed_models.ou26.merging.merging_kernels import (
    get_in_plus_ex_situ_ssp_weights,
)
from dsps.imf.surviving_mstar import KROUPA_PARAMS, surviving_mstar
from jax import jit as jjit
from jax import numpy as jnp
from jax import vmap

from ..utils import safe_log10

vmap_interp = jjit(vmap(jnp.interp, in_axes=(None, None, 0)))


@jjit
def frac_stellar_mass_tau(ssp_weights, lg_age_gyr, tau_gyr):
    age_gyr = 10**lg_age_gyr

    age_weights = jnp.sum(ssp_weights, axis=1)
    cdf = jnp.cumsum(age_weights, axis=1)
    cum_weight_tau = vmap_interp(tau_gyr, age_gyr, cdf)
    return cum_weight_tau


@jjit
def compute_logsfr_tau(ssp_weights, lg_age_gyr, logsm_obs, tau_gyr=0.1):
    """
    Input:
        ssp_weights:
            SSP age-metallicity weights
            array of shape (n_gal, n_met, n_age)
        lg_age_gyr:
            SSP stellar age
            array of shape (n_age,)
        logsm_obs:
            stellar mass formed at the time of observation
            array of shape (n_gal,)
        tau_gyr: Timescale to compute SFR. Default: 100 Myr
    Returns:
        log(SFR) in a given timescale tau
            array of shape (n_gal,)
    """
    frac_sm_obs = frac_stellar_mass_tau(ssp_weights, lg_age_gyr, tau_gyr)

    sm_obs = 10**logsm_obs
    tau_yr = tau_gyr * 1e9
    sfr = (frac_sm_obs * sm_obs) / tau_yr
    return safe_log10(sfr)


def get_logsfr_tau(phot_data, lc_data, ssp_data, tau_gyr=0.1):
    """
    Notes:
        0.1 Gyr = 100 Myr
        0.01 Gyr = 10 Myr
    """
    mstar_in_situ = 10**phot_data.logsm_obs_in_situ
    ssp_weights_in_situ = phot_data.ssp_weights

    ssp_weights_in_plus_ex_situ = get_in_plus_ex_situ_ssp_weights(
        mstar_in_situ,
        ssp_weights_in_situ,
        phot_data.p_merge,
        lc_data.sat_weight,
        lc_data.halo_indx,
    )
    logsm_obs = phot_data.logsm_obs

    logsfr_100Myr = compute_logsfr_tau(
        ssp_weights_in_plus_ex_situ,
        ssp_data.ssp_lg_age_gyr,
        logsm_obs,
        tau_gyr=tau_gyr,
    )
    return logsfr_100Myr


def get_logsm_surv(phot_data, lc_data, ssp_data):
    """
    Notes:
        Surviving stellar mass including bursts and mergers.
        KROUPA_PARAMS to match the IMF of the SSPs
    """
    ssp_weights_in_plus_ex_situ = get_in_plus_ex_situ_ssp_weights(
        10**phot_data.logsm_obs_in_situ,
        phot_data.ssp_weights,
        phot_data.p_merge,
        lc_data.sat_weight,
        lc_data.halo_indx,
    )
    age_weights = jnp.sum(ssp_weights_in_plus_ex_situ, axis=1)
    frac_surv = surviving_mstar(ssp_data.ssp_lg_age_gyr + 9.0, **KROUPA_PARAMS)
    return phot_data.logsm_obs + jnp.log10(jnp.sum(age_weights * frac_surv, axis=1))


def burst_ratio(
    phot_data,
    lc_data,
    ssp_data,
    short_tau_myr=10,
    long_tau_myr=50,
):
    short_tau_gyr = short_tau_myr / 1e3
    long_tau_gyr = long_tau_myr / 1e3

    logsfr_short = get_logsfr_tau(phot_data, lc_data, ssp_data, tau_gyr=short_tau_gyr)
    logsfr_long = get_logsfr_tau(phot_data, lc_data, ssp_data, tau_gyr=long_tau_gyr)

    sfr_short = 10**logsfr_short
    sfr_long = 10**logsfr_long
    sfr_short_long = (long_tau_myr * sfr_long - short_tau_myr * sfr_short) / (
        long_tau_myr - short_tau_myr
    )
    logsfr_short_long = np.log10(sfr_short_long)

    burst_ratio_short_long = logsfr_short - logsfr_short_long

    return burst_ratio_short_long
