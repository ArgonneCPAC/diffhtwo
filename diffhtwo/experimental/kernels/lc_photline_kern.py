from collections import namedtuple

import jax.numpy as jnp
from diffsky.sed_models.ou26.kernels import photline_kernels as plk
from diffstar.defaults import FB
from dsps.cosmology import DEFAULT_COSMOLOGY
from jax import jit as jjit

from ..lightcone_generators import generate_lc_data
from .sfh_utils import get_logsm_surv


def lc_photline_kern(
    ran_key,
    param_collection,
    z_min,
    z_max,
    num_halos,
    ssp_data,
    tcurves,
    line_wave_table,
    lgmp_min=10.5,
    lgmp_max=15.0,
    lc_sky_area_degsq=1000,
    n_z_phot_table=15,
    mc_merge=0,
):
    z_phot_table = 10 ** jnp.linspace(
        jnp.log10(z_min), jnp.log10(z_max), n_z_phot_table
    )

    lc_args = (
        ran_key,
        num_halos,
        z_min,
        z_max,
        lgmp_min,
        lgmp_max,
        lc_sky_area_degsq,
        ssp_data,
        tcurves,
        z_phot_table,
    )
    lc_data = generate_lc_data(*lc_args)

    _res = mc_photline_kern_merging_wrapper(
        ran_key,
        param_collection,
        lc_data,
        line_wave_table,
        mc_merge=mc_merge,
    )
    (phot_data, phot_randoms, photline_data) = _res

    logsm_surv = get_logsm_surv(phot_data, lc_data, ssp_data)
    PhotKernResults = namedtuple("PhotKernResults", [*phot_data._fields, "logsm_surv"])
    phot_data = PhotKernResults(*phot_data, logsm_surv)

    return phot_data, phot_randoms, photline_data, lc_data


@jjit
def mc_photline_kern_merging_wrapper(
    ran_key,
    param_collection,
    lc_data,
    line_wave_table,
    cosmo_params=DEFAULT_COSMOLOGY,
    fb=FB,
    mc_merge=0,
):
    _res = plk._mc_photline_kern_merging(
        ran_key,
        lc_data.z_obs,
        lc_data.t_obs,
        lc_data.mah_params,
        lc_data.ssp_data,
        lc_data.precomputed_ssp_mag_table,
        lc_data.z_phot_table,
        lc_data.wave_eff_table,
        line_wave_table,
        *param_collection,
        cosmo_params,
        fb,
        lc_data.logmp_infall,
        lc_data.logmhost_infall,
        lc_data.t_infall,
        lc_data.is_central,
        lc_data.sat_weight,
        lc_data.halo_indx,
        mc_merge,
    )

    (phot_data, phot_randoms, photline_data) = _res

    return phot_data, phot_randoms, photline_data
