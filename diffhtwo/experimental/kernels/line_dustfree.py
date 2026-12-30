import jax.numpy as jnp
from diffsky.sed_models.ou26.kernels import (
    mc_randoms,
    phot_kernels,
    phot_kernels_in_situ,
)
from diffsky.sed_models.ou26.kernels import ssp_weight_kernels as sspwk
from diffsky.sed_models.ou26.merging import compute_x_tot_from_x_in_situ, merging_model
from diffsky.sed_models.ou26.ssp_err_model import ssp_err_model
from diffstar.defaults import FB
from dsps.cosmology import DEFAULT_COSMOLOGY
from jax import jit as jjit


@jjit
def linelum_gal_dustfree(
    ran_key,
    lc_data,
    ssp_data,
    diffstarpop_params,
    mzr_params,
    spspop_params,
    scatter_params,
    ssperr_params,
    merging_params,
    cosmo_params=DEFAULT_COSMOLOGY,
    fb=FB,
    mc_merge=1,
):
    """Line luminosities without dust attenuation.

    dustfree_linelum_gal has the Monte Carlo type of each galaxy. linelum_q,
    linelum_ms and linelum_bursty are the luminosities that each galaxy has as
    quenched, smooth and bursty. These go with weights_q, weights_ms and
    weights_bursty of phot_kern_results.
    """
    line_wave_table = jnp.array(ssp_data.ssp_emline_wave)
    upid = jnp.where(lc_data.is_central == 1, -1, lc_data.halo_indx)
    lgmu_infall = lc_data.logmp_infall - lc_data.logmhost_infall
    gyr_since_infall = lc_data.t_obs - lc_data.t_infall

    (
        phot_randoms,
        diffstarpop_results,
        merging_randoms,
    ) = mc_randoms.get_phot_merge_randoms(
        ran_key,
        diffstarpop_params,
        lc_data.mah_params,
        upid,
        lgmu_infall,
        lc_data.logmhost_infall,
        gyr_since_infall,
        cosmo_params,
    )
    t_infall = lc_data.t_obs - gyr_since_infall

    p_merge_smooth = merging_model.get_p_merge_from_merging_params(
        merging_params,
        lc_data.logmp_infall,
        lc_data.logmhost_infall,
        lc_data.t_obs,
        t_infall,
        upid,
    )
    phot_kern_results = phot_kernels_in_situ._phot_kern(
        phot_randoms,
        diffstarpop_results,
        lc_data.z_obs,
        lc_data.t_obs,
        lc_data.mah_params,
        p_merge_smooth,
        ssp_data,
        lc_data.precomputed_ssp_mag_table,
        lc_data.z_phot_table,
        lc_data.wave_eff_table,
        mzr_params,
        spspop_params,
        scatter_params,
        ssperr_params,
        cosmo_params,
        fb,
    )

    n_gal = phot_kern_results.logsm_obs.size
    n_line = line_wave_table.size
    n_age = ssp_data.ssp_lg_age_gyr.size

    # no dust attenuation, all ones
    dust_ftrans_lines = jnp.ones((n_gal, n_line, n_age))

    # same SSP error as the dusty line luminosity in diffsky, so that the ratio
    # of the two isolates dust attenuation
    line_wave_galpop = jnp.broadcast_to(line_wave_table, (n_gal, n_line))
    frac_ssp_errors_nonoise = ssp_err_model.frac_ssp_err_multline_galpop(
        ssperr_params, phot_kern_results.logsm_obs, lc_data.z_obs, line_wave_galpop
    )
    frac_ssp_errors = ssp_err_model.get_noisy_frac_ssp_errors(
        line_wave_galpop, frac_ssp_errors_nonoise, phot_randoms.delta_mag_ssp_scatter
    )

    dustfree_linelum_gal_in_situ = sspwk._compute_linelum_from_weights(
        phot_kern_results.logsm_obs,
        dust_ftrans_lines,
        frac_ssp_errors,
        ssp_data,
        phot_kern_results.ssp_weights,
    )

    # update quantities with merging
    _res = phot_kernels._get_phot_kern_merging_quantities(
        phot_kern_results,
        merging_randoms,
        p_merge_smooth,
        lc_data.sat_weight,
        lc_data.halo_indx,
        mc_merge,
    )
    (
        mstar_in_situ,
        mstar_obs,
        flux_in_situ,
        flux_obs,
        flux_obs_ms,
        flux_obs_q,
        flux_obs_bursty,
        p_merge,
    ) = _res

    phot_kern_results = phot_kernels._update_phot_kern_results_with_merging(
        phot_kern_results,
        mstar_in_situ,
        mstar_obs,
        flux_in_situ,
        flux_obs,
        flux_obs_ms,
        flux_obs_q,
        flux_obs_bursty,
        p_merge,
        merging_randoms.uran_pmerge,
    )

    dustfree_linelum_gal = compute_x_tot_from_x_in_situ(
        dustfree_linelum_gal_in_situ,
        phot_kern_results.p_merge[:, jnp.newaxis],
        lc_data.sat_weight[:, jnp.newaxis],
        lc_data.halo_indx,
    )

    logsm_q = phot_kern_results.diffstar_info_q.logsm_obs
    logsm_ms = phot_kern_results.diffstar_info_ms.logsm_obs
    burstiness_q = phot_kern_results.burstiness_info_q
    burstiness_ms = phot_kern_results.burstiness_info_ms

    # in the order of quenched, smooth and bursty
    logsm_types = [logsm_q, logsm_ms, logsm_ms]
    ssp_weights_types = [
        burstiness_q.ssp_weights_smooth,
        burstiness_ms.ssp_weights_smooth,
        burstiness_ms.ssp_weights_bursty,
    ]

    # same steps as above for each type
    linelum_types = []
    for i in range(3):
        frac_ssp_errors_nonoise = ssp_err_model.frac_ssp_err_multline_galpop(
            ssperr_params, logsm_types[i], lc_data.z_obs, line_wave_galpop
        )
        frac_ssp_errors = ssp_err_model.get_noisy_frac_ssp_errors(
            line_wave_galpop,
            frac_ssp_errors_nonoise,
            phot_randoms.delta_mag_ssp_scatter,
        )
        linelum_in_situ = sspwk._compute_linelum_from_weights(
            logsm_types[i],
            dust_ftrans_lines,
            frac_ssp_errors,
            ssp_data,
            ssp_weights_types[i],
        )
        linelum = compute_x_tot_from_x_in_situ(
            linelum_in_situ,
            phot_kern_results.p_merge[:, jnp.newaxis],
            lc_data.sat_weight[:, jnp.newaxis],
            lc_data.halo_indx,
        )
        linelum_types.append(linelum)

    linelum_q, linelum_ms, linelum_bursty = linelum_types
    return (
        dustfree_linelum_gal,
        phot_kern_results,
        linelum_q,
        linelum_ms,
        linelum_bursty,
    )
