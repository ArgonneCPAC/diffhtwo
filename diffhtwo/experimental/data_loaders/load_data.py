from dsps.data_loaders import load_emline_info as lemi
from jax import random as jran

from . import (
    load_feniks,
    load_hizels,
    load_minerva,
    load_sdss,
    load_uv,
)


def load_fitting_data(
    halo_seed,
    sdss_drn,
    feniks_drn,
    minerva_drn,
    hizels_drn,
    uv_drn,
    ssp_data,
    num_halos,
    lgmp_min,
    lgmp_max,
    logHa_flux_limit,
    logLHa_halo_limit,
):
    (
        sdss_lc_key,
        feniks_lc_key,
        minerva_lc_key,
        hizels_lc_key,
        uv_lc_key,
    ) = jran.split(jran.key(halo_seed), 5)

    ssp_data_ha = lemi.get_subset_emline_data(ssp_data, ["Ba_alpha_6563"])
    ssp_data_uv = lemi.get_subset_emline_data(ssp_data, ["UV"])

    # load sdss data
    sdss_fitting_data = load_sdss.get_sdss_fitting_data(
        sdss_drn,
        sdss_lc_key,
        ssp_data,
        num_halos=num_halos,
        lgmp_min=lgmp_min,
        lgmp_max=lgmp_max,
    )

    # load feniks data
    feniks_fitting_data = load_feniks.get_feniks_fitting_data(
        feniks_drn,
        feniks_lc_key,
        ssp_data,
        num_halos=num_halos,
        lgmp_min=lgmp_min,
        lgmp_max=lgmp_max,
    )

    # load minerva data
    minerva_fitting_data = load_minerva.get_minerva_phot_fitting_data(
        minerva_drn,
        minerva_lc_key,
        ssp_data,
        num_halos=num_halos,
        lgmp_min=lgmp_min,
        lgmp_max=lgmp_max,
        apply_igm=True,
    )

    # load hizels data
    hizels_fitting_data = load_hizels.get_hizels_data(
        hizels_drn,
        hizels_lc_key,
        ssp_data_ha,
        feniks_fitting_data.filter_info.tcurves,
        logflux_limit=logHa_flux_limit,
        logLHa_halo_limit=logLHa_halo_limit,
        num_halos=num_halos,
        lgmp_min=lgmp_min,
        lgmp_max=lgmp_max,
    )

    # load uv data
    uv_fitting_data = load_uv.get_uv_data(
        uv_drn,
        uv_lc_key,
        ssp_data_uv,
        feniks_fitting_data.filter_info.tcurves,
        num_halos=num_halos,
        lgmp_min=lgmp_min,
        lgmp_max=lgmp_max,
        schechter=True,
    )

    return (
        sdss_fitting_data,
        feniks_fitting_data,
        minerva_fitting_data,
        hizels_fitting_data,
        uv_fitting_data,
    )
