import cmocean
import matplotlib.pyplot as plt
import numpy as np
from diffsky.lc_generators.lc_data_phot import mc_lc_data_phot
from diffsky.sed_models.ou26.lc_phot import mc_lc_photline
from dsps.cosmology.defaults import DEFAULT_COSMOLOGY
from jax import random as jran
from matplotlib.lines import Line2D

from ..kernels.lc_photline_kern import lc_photline_kern
from ..kernels.line_dustfree import linelum_gal_dustfree
from ..kernels.sfr_tau import burst_ratio, get_logsfr_tau
from ..kernels.uv_luminosity import compute_M_UV_from_L_UV
from .plot_mag_redshift import _get_mc_is
from .plot_phot import minerva_colors
from .plot_utils import make_thresholded_reduce_C_function

plt.rc("font", family="serif", serif=["Times New Roman"])


def plot_uv_mstar(
    ran_key,
    param_collection,
    zbins,
    ssp_data_uv,
    tcurves,
    line_wave_table_uv,
    num_halos,
    run_label,
    savedir,
    lgmp_min=10.5,
    lgmp_max=15.0,
    n_z_phot_table=2,
    mc_merge=1,
    xlim=(8, 12),
    ylim=(-17, -22),
    gridsize=(70, 50),
    vmin=-12,
    vmax=-8,
    plt_show=True,
    nrows=2,
    ncols=4,
):
    n_z_bins = len(zbins)
    assert n_z_bins <= nrows * ncols

    phot_data, phot_randoms, photline_data, lc_data = lc_photline_kern(
        ran_key,
        param_collection,
        zbins[0][0],
        zbins[-1][-1],
        num_halos,
        ssp_data_uv,
        tcurves,
        line_wave_table_uv,
        lgmp_min=lgmp_min,
        lgmp_max=lgmp_max,
        n_z_phot_table=n_z_phot_table,
        mc_merge=mc_merge,
    )
    gal_weight = lc_data.cen_weight * lc_data.sat_weight
    M_uv = compute_M_UV_from_L_UV(photline_data.linelum_gal[:, 0])

    lgsm_obs = phot_data.logsm_obs

    lgsfr = get_logsfr_tau(phot_data, lc_data, ssp_data_uv)
    lgssfr = lgsfr - lgsm_obs

    unmerged = phot_data.p_merge < 0.5

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(7.1, 3.6),
        constrained_layout=True,
        sharex=True,
        sharey=True,
    )
    ax = axes.ravel()
    labelsize = 9
    fontsize = 10

    for z in range(n_z_bins):
        z_min, z_max = zbins[z]
        z_label = np.median(zbins[z])

        z_sel = (lc_data.z_obs > z_min) & (lc_data.z_obs < z_max)

        M_uv_selected = M_uv[unmerged & z_sel]
        lgsm_obs_selected = lgsm_obs[unmerged & z_sel]
        lgssfr_selected = lgssfr[unmerged & z_sel]
        gal_weight_selected = gal_weight[unmerged & z_sel]

        idx = np.arange(len(lgssfr_selected))

        def reduce_C_function(i):
            i = np.asarray(i, dtype=int)
            return np.log10(
                np.average(10 ** lgssfr_selected[i], weights=gal_weight_selected[i])
            )

        hb = ax[z].hexbin(
            lgsm_obs_selected,
            M_uv_selected,
            C=idx,
            reduce_C_function=reduce_C_function,
            cmap="coolwarm_r",
            gridsize=gridsize,
            extent=(xlim[0], xlim[1], ylim[1], ylim[0]),
            vmin=vmin,
            vmax=vmax,
        )
        ax[z].set_title(f"z={z_label}", fontsize=labelsize)

        ax[z].set_xlim(xlim)
        ax[z].set_ylim(ylim)

        ax[z].minorticks_on()
        ax[z].tick_params(
            which="major",
            direction="in",
            top=True,
            right=True,
            length=6,
            width=1,
            labelsize=labelsize,
        )
        ax[z].tick_params(
            which="minor",
            direction="in",
            top=True,
            right=True,
            length=3,
            width=0.8,
            labelsize=labelsize,
        )

    for a in ax[n_z_bins:]:
        a.set_visible(False)

    fig.supxlabel(r"log$_{10}$ (M$_{*}$ [M$_{\odot}$])", fontsize=fontsize)
    fig.supylabel(r"M$_{UV, 1600\AA}$ [AB]", fontsize=fontsize)
    fig.colorbar(
        hb, ax=axes, label=r"log$_{10}$ (sSFR$_{100\,\mathrm{Myr}}$ [yr$^{-1}$])"
    )

    fig.savefig(savedir + "/" + run_label + "_uv_mstar.png", dpi=600)

    if plt_show:
        plt.show()
    plt.close()


def plot_uv_mstar_density(
    ran_key,
    param_collection,
    zbins,
    ssp_data_uv,
    tcurves,
    line_wave_table_uv,
    num_halos,
    run_label,
    savedir,
    lgmp_min=10.5,
    lgmp_max=15.0,
    n_z_phot_table=2,
    mc_merge=1,
    xlim=(8, 12),
    ylim=(-17, -22),
    gridsize=(70, 50),
    threshold=1e-6,
    plt_show=True,
    nrows=2,
    ncols=4,
):
    n_z_bins = len(zbins)
    assert n_z_bins <= nrows * ncols

    phot_data, phot_randoms, photline_data, lc_data = lc_photline_kern(
        ran_key,
        param_collection,
        zbins[0][0],
        zbins[-1][-1],
        num_halos,
        ssp_data_uv,
        tcurves,
        line_wave_table_uv,
        lgmp_min=lgmp_min,
        lgmp_max=lgmp_max,
        n_z_phot_table=n_z_phot_table,
        mc_merge=mc_merge,
    )
    gal_weight = lc_data.cen_weight * lc_data.sat_weight
    M_uv = compute_M_UV_from_L_UV(photline_data.linelum_gal[:, 0])
    lgsm_obs = phot_data.logsm_obs
    unmerged = phot_data.p_merge < 0.5

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(7.1, 3.6),
        constrained_layout=True,
        sharex=True,
        sharey=True,
    )
    ax = axes.ravel()
    labelsize = 9
    fontsize = 10

    for z in range(n_z_bins):
        z_min, z_max = zbins[z]
        z_label = np.median(zbins[z])

        sel = unmerged & (lc_data.z_obs > z_min) & (lc_data.z_obs < z_max)

        hb = ax[z].hexbin(
            lgsm_obs[sel],
            M_uv[sel],
            C=gal_weight[sel],
            reduce_C_function=make_thresholded_reduce_C_function(
                gal_weight[sel], threshold
            ),
            bins="log",
            cmap="viridis",
            gridsize=gridsize,
            extent=(xlim[0], xlim[1], ylim[1], ylim[0]),
        )
        ax[z].set_title(f"z={z_label}", fontsize=labelsize)

        ax[z].set_xlim(xlim)
        ax[z].set_ylim(ylim)

        ax[z].minorticks_on()
        ax[z].tick_params(
            which="major",
            direction="in",
            top=True,
            right=True,
            length=6,
            width=1,
            labelsize=labelsize,
        )
        ax[z].tick_params(
            which="minor",
            direction="in",
            top=True,
            right=True,
            length=3,
            width=0.8,
            labelsize=labelsize,
        )

    for a in ax[n_z_bins:]:
        a.set_visible(False)

    fig.supxlabel(r"log$_{10}$ (M$_{*}$ [M$_{\odot}$])", fontsize=fontsize)
    fig.supylabel(r"M$_{UV, 1600\AA}$ [AB]", fontsize=fontsize)
    fig.colorbar(hb, ax=axes, label=r"f")

    fig.savefig(savedir + "/" + run_label + "_uv_mstar_density.png", dpi=600)

    if plt_show:
        plt.show()
    plt.close()


def plot_uv_mhalo_density(
    ran_key,
    param_collection,
    zbins,
    ssp_data_uv,
    tcurves,
    line_wave_table_uv,
    num_halos,
    run_label,
    savedir,
    lgmp_min=10.5,
    lgmp_max=15.0,
    n_z_phot_table=2,
    mc_merge=1,
    xlim=(10, 13),
    ylim=(-16, -22),
    gridsize=(50, 30),
    threshold=1e-6,
    plt_show=True,
    nrows=2,
    ncols=4,
):
    n_z_bins = len(zbins)
    assert n_z_bins <= nrows * ncols

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(7.1, 3.6),
        constrained_layout=True,
        sharex=True,
        sharey=True,
    )
    ax = axes.ravel()
    labelsize = 9
    fontsize = 10

    for z in range(n_z_bins):
        z_min, z_max = zbins[z]
        z_label = np.median(zbins[z])

        phot_data, phot_randoms, photline_data, lc_data = lc_photline_kern(
            ran_key,
            param_collection,
            z_min,
            z_max,
            num_halos,
            ssp_data_uv,
            tcurves,
            line_wave_table_uv,
            lgmp_min=lgmp_min,
            lgmp_max=lgmp_max,
            n_z_phot_table=n_z_phot_table,
            mc_merge=mc_merge,
        )
        lgmp_obs = lc_data.logmp_obs
        gal_weight = lc_data.cen_weight * lc_data.sat_weight
        M_uv = compute_M_UV_from_L_UV(photline_data.linelum_gal[:, 0])
        unmerged = phot_data.p_merge < 0.5

        hb = ax[z].hexbin(
            lgmp_obs[unmerged],
            M_uv[unmerged],
            C=gal_weight[unmerged],
            reduce_C_function=make_thresholded_reduce_C_function(
                gal_weight[unmerged], threshold
            ),
            bins="log",
            cmap="viridis",
            gridsize=gridsize,
            extent=(xlim[0], xlim[1], ylim[1], ylim[0]),
        )
        ax[z].set_title(f"z={z_label}", fontsize=labelsize)

        ax[z].set_xlim(xlim)
        ax[z].set_ylim(ylim)

        ax[z].minorticks_on()
        ax[z].tick_params(
            which="major",
            direction="in",
            top=True,
            right=True,
            length=6,
            width=1,
            labelsize=labelsize,
        )
        ax[z].tick_params(
            which="minor",
            direction="in",
            top=True,
            right=True,
            length=3,
            width=0.8,
            labelsize=labelsize,
        )

    for a in ax[n_z_bins:]:
        a.set_visible(False)

    fig.supxlabel(r"log$_{10}$ (M$_{h}$ [M$_{\odot}$])", fontsize=fontsize)
    fig.supylabel(r"M$_{UV, 1600\AA}$ [AB]", fontsize=fontsize)
    fig.colorbar(hb, ax=axes, label=r"f")

    fig.savefig(savedir + "/" + run_label + "_uv_mhalo_density.png", dpi=600)

    if plt_show:
        plt.show()
    plt.close()


def _plot_scatter(
    ax,
    x,
    y,
    xlim,
    ylim,
    z_label,
    c=None,
    cmin=None,
    cmax=None,
    cmap="coolwarm_r",
    labelsize=9,
    fontsize=10,
    alpha=0.5,
):
    scatter_kw = (
        dict(s=0.1, alpha=alpha)
        if c is None or isinstance(c, str)
        else dict(s=1, vmin=cmin, vmax=cmax, cmap=cmap)
    )
    sc = ax.scatter(x, y, c=c, **scatter_kw)

    ax.set_title(f"z={z_label}", fontsize=labelsize)

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)

    ax.minorticks_on()
    ax.tick_params(
        which="major",
        direction="in",
        top=True,
        right=True,
        length=6,
        width=1,
        labelsize=labelsize,
    )
    ax.tick_params(
        which="minor",
        direction="in",
        top=True,
        right=True,
        length=3,
        width=0.8,
        labelsize=labelsize,
    )

    return sc


def plot_uv_mhalo_mc(
    ran_key,
    param_collection,
    tcurves,
    ssp_data_ha_uv,
    line_wave_table_ha_uv,
    run_label,
    savedir,
    short_tau_myr=10,
    long_tau_myr=100,
    lgmp_min=10.5,
    lgmp_sub_min=10.5,
    lgmp_max=15.0,
    area_scale_factor=1,
    n_z_phot_table=2,
    mc_merge=1,
    ylim=(-16, -22),
    plt_show=True,
    nrows=2,
    ncols=4,
    n_sfh_table=10000,
    cosmo_params=DEFAULT_COSMOLOGY,
):
    xlim = (lgmp_min, lgmp_max)
    zbins = [
        (0.3, 0.5),
        (0.7, 0.9),
        (1.3, 1.7),
        (2.0, 2.5),
        (2.5, 3.5),
        (3.5, 4.5),
        (4.5, 5.5),
        (5.5, 6.5),
    ]
    n_z_bins = len(zbins)
    assert n_z_bins <= nrows * ncols

    sky_areas_degsq = np.array([1.0, 0.40, 0.12, 0.087, 0.045, 0.048, 0.054, 0.060])
    sky_areas_degsq = sky_areas_degsq * area_scale_factor

    fig_ssfr, axes_ssfr = plt.subplots(
        nrows,
        ncols,
        figsize=(7.1, 3.6),
        constrained_layout=True,
        sharex=True,
        sharey=True,
    )
    ax_ssfr = axes_ssfr.ravel()

    fig_burst_ratio, axes_burst_ratio = plt.subplots(
        nrows,
        ncols,
        figsize=(7.1, 3.6),
        constrained_layout=True,
        sharex=True,
        sharey=True,
    )
    ax_burst_ratio = axes_burst_ratio.ravel()

    fig_ha_uv, axes_ha_uv = plt.subplots(
        nrows,
        ncols,
        figsize=(7.1, 3.6),
        constrained_layout=True,
        sharex=True,
        sharey=True,
    )
    ax_ha_uv = axes_ha_uv.ravel()

    fig_dust, axes_dust = plt.subplots(
        nrows,
        ncols,
        figsize=(7.1, 3.6),
        constrained_layout=True,
        sharex=True,
        sharey=True,
    )
    ax_dust = axes_dust.ravel()

    fig_q_ms_bursty, axes_q_ms_bursty = plt.subplots(
        nrows,
        ncols,
        figsize=(7.1, 3.8),
        constrained_layout=True,
        sharex=True,
        sharey=True,
    )
    ax_q_ms_bursty = axes_q_ms_bursty.ravel()

    fontsize = 10

    for z in range(n_z_bins):
        z_min, z_max = zbins[z]
        z_label = np.median(zbins[z])

        ran_key, lc_halo_key = jran.split(ran_key, 2)
        z_phot_table = np.linspace(z_min, z_max, n_z_phot_table)

        args = (
            lc_halo_key,
            z_min,
            z_max,
            lgmp_min,
            lgmp_sub_min,
            sky_areas_degsq[z],
            ssp_data_ha_uv,
            tcurves,
            z_phot_table,
        )
        lc_data = mc_lc_data_phot(
            *args, lgmp_max=lgmp_max, cosmo_params=cosmo_params, n_sfh_table=n_sfh_table
        )
        # print(f"{np.diff(lc_data.t_table)[0] * 1e3} Myr")

        ran_key, sed_key = jran.split(ran_key, 2)
        photline_data, phot_randoms = mc_lc_photline(
            sed_key, lc_data, mc_merge, param_collection=param_collection
        )

        dustfree_linelum_gal, phot_data = linelum_gal_dustfree(
            sed_key,
            lc_data,
            ssp_data_ha_uv,
            line_wave_table_ha_uv,
            *param_collection,
        )
        log_halpha_uv = np.log10(
            dustfree_linelum_gal[:, 0] / dustfree_linelum_gal[:, 1]
        )

        lgmp_obs = lc_data.logmp_obs
        lgsm_obs = photline_data.logsm_obs

        M_uv = compute_M_UV_from_L_UV(photline_data.UV)

        A_uv = -2.5 * np.log10(photline_data.UV / dustfree_linelum_gal[:, 1])

        lgsfr100 = get_logsfr_tau(photline_data, lc_data, ssp_data_ha_uv)
        lgssfr100 = lgsfr100 - lgsm_obs

        unmerged = photline_data.p_merge < 0.5

        sc_ssfr = _plot_scatter(
            ax_ssfr[z],
            lgmp_obs[unmerged],
            M_uv[unmerged],
            xlim,
            ylim,
            z_label,
            c=lgssfr100[unmerged],
            cmin=-11,
            cmax=-8,
        )

        b_short_long = burst_ratio(
            photline_data,
            lc_data,
            ssp_data_ha_uv,
            short_tau_myr=short_tau_myr,
            long_tau_myr=long_tau_myr,
        )

        sc_burst_ratio = _plot_scatter(
            ax_burst_ratio[z],
            lgmp_obs[unmerged],
            M_uv[unmerged],
            xlim,
            ylim,
            z_label,
            c=b_short_long[unmerged],
            cmin=-1,
            cmax=1.25,
        )

        sc_ha_uv = _plot_scatter(
            ax_ha_uv[z],
            lgmp_obs[unmerged],
            M_uv[unmerged],
            xlim,
            ylim,
            z_label,
            c=log_halpha_uv[unmerged],
            cmin=-2.5,
            cmax=-1.0,
        )

        sc_dust = _plot_scatter(
            ax_dust[z],
            lgmp_obs[unmerged],
            M_uv[unmerged],
            xlim,
            ylim,
            z_label,
            c=A_uv[unmerged],
            cmin=0.0,
            cmax=3.0,
            cmap=cmocean.cm.turbid,
        )

        lgsfr10 = get_logsfr_tau(photline_data, lc_data, ssp_data_ha_uv, tau_gyr=0.01)
        lgssfr10 = lgsfr10 - lgsm_obs
        mc_is_q, mc_is_ms, mc_is_bursty = _get_mc_is(
            param_collection,
            phot_randoms,
            lgsm_obs,
            lgssfr10,
        )
        _ = _plot_scatter(
            ax_q_ms_bursty[z],
            lgmp_obs[unmerged & mc_is_q],
            M_uv[unmerged & mc_is_q],
            xlim,
            ylim,
            z_label,
            c="darkred",
        )
        _ = _plot_scatter(
            ax_q_ms_bursty[z],
            lgmp_obs[unmerged & mc_is_ms],
            M_uv[unmerged & mc_is_ms],
            xlim,
            ylim,
            z_label,
            c="deepskyblue",
        )
        _ = _plot_scatter(
            ax_q_ms_bursty[z],
            lgmp_obs[unmerged & mc_is_bursty],
            M_uv[unmerged & mc_is_bursty],
            xlim,
            ylim,
            z_label,
            c="tab:orange",
        )

    fig_ssfr.colorbar(
        sc_ssfr,
        ax=axes_ssfr,
        extend="both",
        label=r"log$_{10}$ (sSFR$_{100}$ [yr$^{-1}$])",
    )
    fig_ssfr.supxlabel(r"log$_{10}$ (M$_{h}$ [M$_{\odot}$])", fontsize=fontsize)
    fig_ssfr.supylabel(r"M$_{UV, 1600\AA}$ [AB]", fontsize=fontsize)
    fig_ssfr.savefig(
        f"{savedir}/{run_label}_uv_mhalo_density_mc_ssfr_SFH{n_sfh_table}.png", dpi=600
    )

    fig_burst_ratio.colorbar(
        sc_burst_ratio,
        ax=axes_burst_ratio,
        extend="both",
        label=rf"$b_{{{short_tau_myr}-{long_tau_myr}}} \equiv \log_{{10}}\left(\mathrm{{SFR}}_{{{short_tau_myr}}}/\mathrm{{SFR}}_{{{short_tau_myr}-{long_tau_myr}}}\right)$",
    )
    fig_burst_ratio.supxlabel(r"log$_{10}$ (M$_{h}$ [M$_{\odot}$])", fontsize=fontsize)
    fig_burst_ratio.supylabel(r"M$_{UV, 1600\AA}$ [AB]", fontsize=fontsize)
    fig_burst_ratio.savefig(
        f"{savedir}/{run_label}_uv_mhalo_density_mc_burst_ratio_{short_tau_myr}-{long_tau_myr}_SFH{n_sfh_table}.png",
        dpi=600,
    )

    fig_ha_uv.colorbar(
        sc_ha_uv,
        ax=axes_ha_uv,
        extend="both",
        label=r"log$_{10}$ (L$_{H\alpha}$ / L$_{UV}$)",
    )
    fig_ha_uv.supxlabel(r"log$_{10}$ (M$_{h}$ [M$_{\odot}$])", fontsize=fontsize)
    fig_ha_uv.supylabel(r"M$_{UV, 1600\AA}$ [AB]", fontsize=fontsize)
    fig_ha_uv.savefig(
        f"{savedir}/{run_label}_uv_mhalo_density_mc_ha_uv_SFH{n_sfh_table}.png", dpi=600
    )

    fig_dust.colorbar(
        sc_dust,
        ax=axes_dust,
        extend="both",
        label=r"A$_{UV}$ [mag]",
    )
    fig_dust.supxlabel(r"log$_{10}$ (M$_{h}$ [M$_{\odot}$])", fontsize=fontsize)
    fig_dust.supylabel(r"M$_{UV, 1600\AA}$ [AB]", fontsize=fontsize)
    fig_dust.savefig(
        f"{savedir}/{run_label}_uv_mhalo_density_mc_dust_SFH{n_sfh_table}.png", dpi=600
    )

    handles = [
        Line2D([], [], ls="", marker="o", ms=4, color=c, label=lbl)
        for c, lbl in [
            ("darkred", "Q"),
            ("deepskyblue", "MS"),
            ("tab:orange", "Bursty"),
        ]
    ]
    fig_q_ms_bursty.legend(
        handles=handles,
        loc="outside upper center",
        ncol=3,
        fontsize=fontsize,
        frameon=False,
    )
    fig_q_ms_bursty.supxlabel(r"log$_{10}$ (M$_{h}$ [M$_{\odot}$])", fontsize=fontsize)
    fig_q_ms_bursty.supylabel(r"M$_{UV, 1600\AA}$ [AB]", fontsize=fontsize)
    fig_q_ms_bursty.savefig(
        f"{savedir}/{run_label}_uv_mhalo_density_mc_q_ms_bursty_SFH{n_sfh_table}.png",
        dpi=600,
    )

    if plt_show:
        plt.show()
    plt.close()


def plot_uv_scatter_mhalo(
    ran_key,
    param_collection,
    zbins,
    ssp_data_uv,
    tcurves,
    line_wave_table_uv,
    num_halos,
    run_label,
    savedir,
    lgmp_min=10.0,
    lgmp_max=11.0,
    n_z_phot_table=2,
    mc_merge=1,
    plt_show=True,
    nrows=2,
    ncols=4,
):
    n_z_bins = len(zbins)
    assert n_z_bins <= nrows * ncols

    labelsize = 9
    fontsize = 10
    legendsize = 7

    m_uv_bin_edges = np.arange(-23, -16, 0.5)
    m_uv_bin_centers = 0.5 * (m_uv_bin_edges[1:] + m_uv_bin_edges[:-1])

    lgmp_bin_edges = np.arange(lgmp_min, lgmp_max, 0.5)
    lgmp_centers = 0.5 * (lgmp_bin_edges[1:] + lgmp_bin_edges[:-1])
    n_bins = len(lgmp_bin_edges) - 1
    colors = minerva_colors(n_bins)

    components = ("total", "smooth", "bursty")
    figs, axs = {}, {}
    for c in components:
        figs[c], axes = plt.subplots(
            nrows,
            ncols,
            figsize=(7.1, 4.1),
            constrained_layout=True,
            sharex=True,
            sharey=True,
        )
        axs[c] = axes.ravel()

    for z in range(n_z_bins):
        z_min, z_max = zbins[z]
        z_label = np.median(zbins[z])

        phot_data, phot_randoms, photline_data, lc_data = lc_photline_kern(
            ran_key,
            param_collection,
            z_min,
            z_max,
            num_halos,
            ssp_data_uv,
            tcurves,
            line_wave_table_uv,
            lgmp_min=lgmp_min,
            lgmp_max=lgmp_max,
            n_z_phot_table=n_z_phot_table,
            mc_merge=mc_merge,
        )
        gal_weight = lc_data.cen_weight * lc_data.sat_weight
        M_uv = compute_M_UV_from_L_UV(photline_data.linelum_gal[:, 0])
        unmerged = phot_data.p_merge < 0.5

        lgsfr10 = get_logsfr_tau(phot_data, lc_data, ssp_data_uv, tau_gyr=0.01)
        lgsm_obs = phot_data.logsm_obs
        lgssfr10 = lgsfr10 - lgsm_obs
        mc_is_q, mc_is_ms, mc_is_bursty = _get_mc_is(
            param_collection,
            phot_randoms,
            lgsm_obs,
            lgssfr10,
        )

        masks = {
            "total": unmerged,
            "smooth": unmerged & (mc_is_q | mc_is_ms),
            "bursty": unmerged & mc_is_bursty,
        }

        for i in range(n_bins):
            in_bin = (lc_data.logmp_obs > lgmp_bin_edges[i]) & (
                lc_data.logmp_obs < lgmp_bin_edges[i + 1]
            )

            for c in components:
                sel = masks[c] & in_bin
                w = gal_weight[sel]
                if w.sum() == 0:
                    continue
                muv = M_uv[sel]
                mean = np.average(muv, weights=w)
                sigma = np.sqrt(np.average((muv - mean) ** 2, weights=w))
                pdf, _ = np.histogram(muv, weights=w, bins=m_uv_bin_edges, density=True)

                ax = axs[c][z]
                ax.plot(m_uv_bin_centers, pdf, color=colors[i], lw=1.5)
                ax.fill_between(m_uv_bin_centers, pdf, color=colors[i], alpha=0.1)
                ax.text(
                    0.93,
                    0.95 - 0.08 * (i + 1),
                    f"{sigma:.2f}",
                    color=colors[i],
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=legendsize,
                )

        for c in components:
            ax = axs[c][z]
            ax.text(
                0.93,
                0.95,
                r"$\sigma_{M_\mathrm{UV}}$",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=legendsize,
            )
            ax.set_title(f"z={z_label}", fontsize=labelsize)
            ax.minorticks_on()
            ax.tick_params(
                which="major",
                direction="in",
                top=True,
                right=True,
                length=6,
                width=1,
                labelsize=labelsize,
            )
            ax.tick_params(
                which="minor",
                direction="in",
                top=True,
                right=True,
                length=3,
                width=0.8,
                labelsize=labelsize,
            )
            ax.set_ylim(top=0.4)

    handles = [
        Line2D(
            [], [], color=colors[i], lw=1.5, label=rf"log M$_h$={lgmp_centers[i]:.2f}"
        )
        for i in range(n_bins)
    ]

    for c in components:
        fig = figs[c]
        for a in axs[c][n_z_bins:]:
            a.set_visible(False)
        fig.legend(
            handles=handles,
            loc="outside upper center",
            ncols=5,
            fontsize=legendsize,
            frameon=False,
        )
        fig.supxlabel(r"M$_{UV, 1600\AA}$ [AB]", fontsize=fontsize)
        fig.supylabel(f"PDF ({c})", fontsize=fontsize)
        fig.savefig(
            f"{savedir}/{run_label}_uv_scatter_mhalo_{c}_{lgmp_min}-{lgmp_max}.png",
            dpi=600,
        )

    if plt_show:
        plt.show()
    for fig in figs.values():
        plt.close(fig)


def plot_uv_pdf_burst_baselines(
    ran_key,
    param_collection,
    zbins,
    ssp_data_uv,
    tcurves,
    line_wave_table_uv,
    num_halos,
    run_label,
    savedir,
    short_tau_myr=10,
    baselines_myr=(1000, 300, 100, 30),
    b_max=0.2,
    lgsm_min=8.0,
    lgmp_min=10.0,
    lgmp_max=12.0,
    n_z_phot_table=2,
    mc_merge=1,
    plt_show=True,
    nrows=2,
    ncols=4,
):
    n_z_bins = len(zbins)
    assert n_z_bins <= nrows * ncols

    labelsize = 9
    fontsize = 10
    legendsize = 7

    m_uv_bin_edges = np.arange(-23, -14, 0.5)
    m_uv_bin_centers = 0.5 * (m_uv_bin_edges[1:] + m_uv_bin_edges[:-1])

    lgmp_bin_edges = np.arange(lgmp_min, lgmp_max + 0.25, 0.5)
    n_mh_bins = len(lgmp_bin_edges) - 1

    labels = ["total"] + [
        rf"$|b_{{{short_tau_myr}-{t}}}|<{b_max}$" for t in baselines_myr
    ]
    colors = minerva_colors(len(labels))

    figs, axs = [], []
    for i in range(n_mh_bins):
        fig, axes = plt.subplots(
            nrows,
            ncols,
            figsize=(7.1, 4.1),
            constrained_layout=True,
            sharex=True,
            sharey=True,
        )
        figs.append(fig)
        axs.append(axes.ravel())

    for z in range(n_z_bins):
        z_min, z_max = zbins[z]
        z_label = np.median(zbins[z])

        phot_data, phot_randoms, photline_data, lc_data = lc_photline_kern(
            ran_key,
            param_collection,
            z_min,
            z_max,
            num_halos,
            ssp_data_uv,
            tcurves,
            line_wave_table_uv,
            lgmp_min=lgmp_min,
            lgmp_max=lgmp_max,
            n_z_phot_table=n_z_phot_table,
            mc_merge=mc_merge,
        )
        gal_weight = lc_data.cen_weight * lc_data.sat_weight
        M_uv = compute_M_UV_from_L_UV(photline_data.linelum_gal[:, 0])
        base = (phot_data.p_merge < 0.5) & (phot_data.logsm_obs > lgsm_min)

        masks = [base]
        for t in baselines_myr:
            b = burst_ratio(
                phot_data,
                lc_data,
                ssp_data_uv,
                short_tau_myr=short_tau_myr,
                long_tau_myr=t,
            )
            masks.append(masks[-1] & (np.abs(b) < b_max))

        for i in range(n_mh_bins):
            in_bin = (lc_data.logmp_obs > lgmp_bin_edges[i]) & (
                lc_data.logmp_obs < lgmp_bin_edges[i + 1]
            )
            ax = axs[i][z]

            for k, mask in enumerate(masks):
                sel = mask & in_bin
                w = gal_weight[sel]
                if w.sum() == 0:
                    continue
                muv = M_uv[sel]
                mean = np.average(muv, weights=w)
                sigma = np.sqrt(np.average((muv - mean) ** 2, weights=w))
                pdf, _ = np.histogram(muv, weights=w, bins=m_uv_bin_edges, density=True)

                ax.plot(m_uv_bin_centers, pdf, color=colors[k], lw=1.5)
                ax.fill_between(m_uv_bin_centers, pdf, color=colors[k], alpha=0.1)
                ax.text(
                    0.93,
                    0.95 - 0.08 * (k + 1),
                    f"{sigma:.2f}",
                    color=colors[k],
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=legendsize,
                )

            ax.text(
                0.93,
                0.95,
                r"$\sigma_{M_\mathrm{UV}}$",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=legendsize,
            )
            ax.set_title(f"z={z_label}", fontsize=labelsize)
            ax.minorticks_on()
            ax.tick_params(
                which="major",
                direction="in",
                top=True,
                right=True,
                length=6,
                width=1,
                labelsize=labelsize,
            )
            ax.tick_params(
                which="minor",
                direction="in",
                top=True,
                right=True,
                length=3,
                width=0.8,
                labelsize=labelsize,
            )

    handles = [
        Line2D([], [], color=colors[k], lw=1.5, label=labels[k])
        for k in range(len(labels))
    ]

    for i, fig in enumerate(figs):
        for a in axs[i][n_z_bins:]:
            a.set_visible(False)
        lo, hi = lgmp_bin_edges[i], lgmp_bin_edges[i + 1]
        fig.legend(
            handles=handles,
            loc="outside upper center",
            ncols=len(labels),
            fontsize=legendsize,
            frameon=False,
            title=rf"{lo:.1f} < log M$_h$ < {hi:.1f},  log M$_*$ > {lgsm_min}",
            title_fontsize=legendsize,
        )
        fig.supxlabel(r"M$_{UV, 1600\AA}$ [AB]", fontsize=fontsize)
        fig.supylabel("PDF", fontsize=fontsize)
        fig.savefig(
            f"{savedir}/{run_label}_uv_pdf_burst_baselines_lgmh{lo:.1f}-{hi:.1f}.png",
            dpi=600,
        )

    if plt_show:
        plt.show()
    for fig in figs:
        plt.close(fig)
