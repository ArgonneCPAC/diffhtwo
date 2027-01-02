import matplotlib.pyplot as plt
import numpy as np
from diffsky.lc_generators.lc_data_phot import mc_lc_data_phot
from diffsky.sed_models.ou26.lc_phot import mc_lc_photline
from dsps.cosmology.defaults import DEFAULT_COSMOLOGY
from jax import random as jran

from ..kernels.sfh_utils import get_logsfr_tau
from ..kernels.uv_luminosity import compute_M_UV_from_L_UV
from .plot_mag_redshift import _get_mc_is

plt.rc("font", family="serif", serif=["Times New Roman"])


def plot_burst(
    ran_key,
    param_collection,
    z_min,
    z_max,
    num_halos,
    ssp_data_ha_uv,
    tcurves,
    run_label,
    savedir,
    sky_areas_degsq=0.1,
    lgmp_min=10.0,
    lgmp_sub_min=10.0,
    lgmp_max=15.0,
    n_z_phot_table=30,
    mc_merge=1,
    cosmo_params=DEFAULT_COSMOLOGY,
    plt_show=True,
):
    ran_key, lc_halo_key, sed_key = jran.split(ran_key, 3)
    z_phot_table = np.linspace(z_min, z_max, n_z_phot_table)

    args = (
        lc_halo_key,
        z_min,
        z_max,
        lgmp_min,
        lgmp_sub_min,
        sky_areas_degsq,
        ssp_data_ha_uv,
        tcurves,
        z_phot_table,
    )
    lc_data = mc_lc_data_phot(*args, lgmp_max=lgmp_max, cosmo_params=cosmo_params)
    z_obs = lc_data.z_obs

    photline_data, phot_randoms = mc_lc_photline(
        sed_key, lc_data, mc_merge, param_collection=param_collection
    )

    lg_L_ha = np.log10(photline_data.Ba_alpha_6563)
    M_UV = compute_M_UV_from_L_UV(photline_data.UV)

    lgmp_obs = lc_data.logmp_obs
    lgsm_obs = photline_data.logsm_obs
    lgsfr10 = get_logsfr_tau(photline_data, lc_data, ssp_data_ha_uv, tau_gyr=0.01)
    lgssfr10 = lgsfr10 - lgsm_obs
    mc_is_q, mc_is_ms, mc_is_bursty = _get_mc_is(
        param_collection,
        phot_randoms,
        lgsm_obs,
        lgssfr10,
    )
    unmerged = photline_data.p_merge < 0.5

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.1, 3.5),
        constrained_layout=True,
        sharex=True,
        sharey=False,
    )
    ax = axes.ravel()
    fontsize = 10
    labelsize = 10
    alpha = 0.75

    color_kws = dict(
        vmin=lg_L_ha[unmerged].min(),
        vmax=lg_L_ha[unmerged].max(),
        alpha=alpha,
        cmap="coolwarm_r",
    )
    star_kws = dict(marker="*", s=150, edgecolors="k", linewidths=0.7)

    ax[0].scatter(
        z_obs[unmerged & mc_is_q],
        lgmp_obs[unmerged & mc_is_q],
        c=lg_L_ha[unmerged & mc_is_q],
        **color_kws,
    )
    ax[0].scatter(
        z_obs[unmerged & mc_is_ms],
        lgmp_obs[unmerged & mc_is_ms],
        c=lg_L_ha[unmerged & mc_is_ms],
        **color_kws,
    )
    ax[0].scatter(
        z_obs[unmerged & mc_is_bursty],
        lgmp_obs[unmerged & mc_is_bursty],
        c=lg_L_ha[unmerged & mc_is_bursty],
        **color_kws,
        **star_kws,
    )

    ax[1].scatter(
        z_obs[unmerged & mc_is_q],
        lgsm_obs[unmerged & mc_is_q],
        c=lg_L_ha[unmerged & mc_is_q],
        **color_kws,
    )
    ax[1].scatter(
        z_obs[unmerged & mc_is_ms],
        lgsm_obs[unmerged & mc_is_ms],
        c=lg_L_ha[unmerged & mc_is_ms],
        **color_kws,
    )
    sc = ax[1].scatter(
        z_obs[unmerged & mc_is_bursty],
        lgsm_obs[unmerged & mc_is_bursty],
        c=lg_L_ha[unmerged & mc_is_bursty],
        **color_kws,
        **star_kws,
    )

    for i in range(2):
        ax[i].minorticks_on()
        ax[i].tick_params(
            which="major",
            direction="in",
            top=True,
            right=True,
            length=6,
            width=1,
            labelsize=labelsize,
        )
        ax[i].tick_params(
            which="minor",
            direction="in",
            top=True,
            right=True,
            length=3,
            width=0.8,
            labelsize=labelsize,
        )

    ax[0].set_ylim(lgmp_min, lgmp_max)
    ax[1].set_ylim(7, 12)
    ax[0].set_ylabel(r"log$_{10}$ (M$_{h}$ [M$_{\odot}$])", fontsize=fontsize)
    ax[1].set_ylabel(r"log$_{10}$ (M$_{*}$ [M$_{\odot}$])", fontsize=fontsize)

    ax[0].set_xlabel("redshift", fontsize=fontsize)
    ax[1].set_xlabel("redshift", fontsize=fontsize)

    cb = fig.colorbar(sc, ax=axes)
    cb.set_label(
        r"log$_{10}$ (L$_{\mathrm{H}\alpha}$ [erg s$^{-1}$])", fontsize=fontsize
    )
    cb.ax.tick_params(labelsize=labelsize)

    fig.savefig(savedir + "/" + run_label + "_burst_mstar_mhalo_z.png", dpi=600)

    if plt_show:
        plt.show()
    plt.close()
