import cmocean
import matplotlib.pyplot as plt
import numpy as np
from diffsky.lc_generators.lc_data_phot import mc_lc_data_phot
from diffsky.sed_models.ou26.lc_phot import mc_lc_photline
from dsps.cosmology.defaults import DEFAULT_COSMOLOGY
from jax import random as jran
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

from ..kernels.lc_photline_kern import lc_photline_kern
from ..kernels.line_dustfree import linelum_gal_dustfree
from ..kernels.sfh_utils import burst_ratio, get_logsfr_tau
from ..kernels.uv_luminosity import compute_M_UV_from_L_UV
from ..utils import weighted_percentiles
from .plot_mag_redshift import _get_mc_is
from .plot_uv_mass import _plot_scatter

plt.rc("font", family="serif", serif=["Times New Roman"])


def plot_ha_uv_mstar(
    ran_key,
    param_collection,
    ssp_data_ha_uv,
    tcurves,
    num_halos,
    run_label,
    savedir,
    lgmp_min=10.5,
    lgmp_max=15.0,
    n_z_phot_table=2,
    mc_merge=1,
    xlim=(8, 12),
    ylim_ha=(38, 45),
    ylim_uv=(-10, -26),
    gridsize=(56, 40),
    vmin=-12,
    vmax=-8,
    n_vmin=1e-7,
    n_vmax=1e-3,
    burst_taus_myr=((10, 30), (30, 100), (100, 300)),
    b_vmin=-0.5,
    b_vmax=0.5,
    plt_show=True,
):
    assert ssp_data_ha_uv.ssp_emline_wave._fields == ("Ba_alpha_6563", "UV")

    zbins = [
        (0.01, 0.2),
        (0.4, 0.6),
        (0.8, 1.2),
        (1.8, 2.2),
        (2.8, 3.2),
        (3.8, 4.2),
        (4.8, 5.2),
        (5.8, 6.2),
    ]
    labelsize = 9
    fontsize = 10

    # hexbin needs limits in increasing order, M_UV axis is inverted
    extent_ha = (xlim[0], xlim[1], ylim_ha[0], ylim_ha[1])
    extent_uv = (xlim[0], xlim[1], ylim_uv[1], ylim_uv[0])

    fig_ha_n, axes_ha_n = plt.subplots(
        2, 4, figsize=(7.1, 3.9), constrained_layout=True
    )
    axes_ha_n = axes_ha_n.ravel()
    fig_uv_n, axes_uv_n = plt.subplots(
        2, 4, figsize=(7.1, 3.9), constrained_layout=True
    )
    axes_uv_n = axes_uv_n.ravel()
    fig_ha_ssfr, axes_ha_ssfr = plt.subplots(
        2, 4, figsize=(7.1, 3.9), constrained_layout=True
    )
    axes_ha_ssfr = axes_ha_ssfr.ravel()
    fig_uv_ssfr, axes_uv_ssfr = plt.subplots(
        2, 4, figsize=(7.1, 3.9), constrained_layout=True
    )
    axes_uv_ssfr = axes_uv_ssfr.ravel()

    # one figure per burst ratio
    figs_ha_b = []
    figs_uv_b = []
    for __ in burst_taus_myr:
        fig_ha_b, __ = plt.subplots(
            2, 4, figsize=(7.1, 3.9), constrained_layout=True
        )
        fig_uv_b, __ = plt.subplots(
            2, 4, figsize=(7.1, 3.9), constrained_layout=True
        )
        figs_ha_b.append(fig_ha_b)
        figs_uv_b.append(fig_uv_b)

    for z, (z_min, z_max) in enumerate(zbins):
        phot_data, phot_randoms, photline_data, lc_data = lc_photline_kern(
            ran_key,
            param_collection,
            z_min,
            z_max,
            num_halos,
            ssp_data_ha_uv,
            tcurves,
            lgmp_min=lgmp_min,
            lgmp_max=lgmp_max,
            n_z_phot_table=n_z_phot_table,
            mc_merge=mc_merge,
        )
        unmerged = np.asarray(phot_data.p_merge) < 0.5

        logsm = np.asarray(phot_data.logsm_surv)[unmerged]
        gal_weight = np.asarray(lc_data.cen_weight * lc_data.sat_weight)[unmerged]
        n = gal_weight / float(lc_data.lc_tot_vol_mpc3)

        L_halpha, L_uv = np.asarray(photline_data.linelum_gal)[unmerged].T
        lg_L_halpha = np.log10(L_halpha)
        M_uv = np.asarray(compute_M_UV_from_L_UV(L_uv))

        lgsfr10 = get_logsfr_tau(phot_data, lc_data, ssp_data_ha_uv, tau_gyr=0.01)
        lgsfr100 = get_logsfr_tau(phot_data, lc_data, ssp_data_ha_uv, tau_gyr=0.1)
        lgssfr10 = np.asarray(lgsfr10)[unmerged] - logsm
        lgssfr100 = np.asarray(lgsfr100)[unmerged] - logsm

        # number density: sum of n in each hexagon
        hb_ha_n = axes_ha_n[z].hexbin(
            logsm,
            lg_L_halpha,
            C=n,
            reduce_C_function=np.sum,
            cmap="Greys",
            norm=LogNorm(n_vmin, n_vmax),
            gridsize=gridsize,
            extent=extent_ha,
        )
        hb_uv_n = axes_uv_n[z].hexbin(
            logsm,
            M_uv,
            C=n,
            reduce_C_function=np.sum,
            cmap="Greys",
            norm=LogNorm(n_vmin, n_vmax),
            gridsize=gridsize,
            extent=extent_uv,
        )

        # hexagons that are too rare to show in the sSFR and burst ratio figures
        rare_ha = hb_ha_n.get_array() < n_vmin
        rare_uv = hb_uv_n.get_array() < n_vmin

        # sSFR: weighted median in each hexagon
        galaxies = np.arange(len(n))
        hb_ha_ssfr = axes_ha_ssfr[z].hexbin(
            logsm,
            lg_L_halpha,
            C=galaxies,
            reduce_C_function=lambda i: weighted_percentiles(lgssfr10[i], n[i], 50),
            cmap="coolwarm_r",
            vmin=vmin,
            vmax=vmax,
            gridsize=gridsize,
            extent=extent_ha,
        )
        hb_uv_ssfr = axes_uv_ssfr[z].hexbin(
            logsm,
            M_uv,
            C=galaxies,
            reduce_C_function=lambda i: weighted_percentiles(lgssfr100[i], n[i], 50),
            cmap="coolwarm_r",
            vmin=vmin,
            vmax=vmax,
            gridsize=gridsize,
            extent=extent_uv,
        )
        hb_ha_ssfr.set_array(np.where(rare_ha, np.nan, hb_ha_ssfr.get_array()))
        hb_uv_ssfr.set_array(np.where(rare_uv, np.nan, hb_uv_ssfr.get_array()))

        # burst ratios: weighted median in each hexagon
        for b, (short, long) in enumerate(burst_taus_myr):
            b_ratio = burst_ratio(phot_data, lc_data, ssp_data_ha_uv, short, long)
            b_ratio = np.asarray(b_ratio)[unmerged]

            hb_ha_b = figs_ha_b[b].axes[z].hexbin(
                logsm,
                lg_L_halpha,
                C=galaxies,
                reduce_C_function=lambda i: weighted_percentiles(b_ratio[i], n[i], 50),
                cmap="coolwarm_r",
                vmin=b_vmin,
                vmax=b_vmax,
                gridsize=gridsize,
                extent=extent_ha,
            )
            hb_uv_b = figs_uv_b[b].axes[z].hexbin(
                logsm,
                M_uv,
                C=galaxies,
                reduce_C_function=lambda i: weighted_percentiles(b_ratio[i], n[i], 50),
                cmap="coolwarm_r",
                vmin=b_vmin,
                vmax=b_vmax,
                gridsize=gridsize,
                extent=extent_uv,
            )
            hb_ha_b.set_array(np.where(rare_ha, np.nan, hb_ha_b.get_array()))
            hb_uv_b.set_array(np.where(rare_uv, np.nan, hb_uv_b.get_array()))

    # y-axis
    figs_ha = [fig_ha_n, fig_ha_ssfr] + figs_ha_b
    for fig in figs_ha:
        fig.supylabel("log$_{10}$ (L$_{H\u03b1}$ [erg/s])", fontsize=fontsize)
        for ax in fig.axes:
            ax.set_ylim(ylim_ha)
            ax.yaxis.set_major_locator(MultipleLocator(1))

    figs_uv = [fig_uv_n, fig_uv_ssfr] + figs_uv_b
    for fig in figs_uv:
        fig.supylabel(r"M$_{UV, 1600\AA}$ [AB]", fontsize=fontsize)
        for ax in fig.axes:
            ax.set_ylim(ylim_uv)
            ax.yaxis.set_major_locator(MultipleLocator(2))

    # x-axis, titles and ticks
    for fig in figs_ha + figs_uv:
        fig.supxlabel(r"log$_{10}$ (M$_{*}$ [M$_{\odot}$])", fontsize=fontsize)
        for z, ax in enumerate(fig.axes):
            ax.set_title(f"z={np.median(zbins[z]):.1f}")
            ax.set_xlim(xlim)
            ax.xaxis.set_major_locator(MultipleLocator(1))
            ax.minorticks_on()
            ax.tick_params(which="both", direction="in", top=True, right=True)
            ax.tick_params(which="both", labelsize=labelsize)
            ax.tick_params(which="major", length=6, width=1)
            ax.tick_params(which="minor", length=3, width=0.8)

    # colorbars
    n_label = r"n [cMpc$^{-3}$]"
    fig_ha_n.colorbar(hb_ha_n, ax=axes_ha_n, pad=0.01, extend="both", label=n_label)
    fig_uv_n.colorbar(hb_uv_n, ax=axes_uv_n, pad=0.01, extend="both", label=n_label)

    fig_ha_ssfr.colorbar(
        hb_ha_ssfr,
        ax=axes_ha_ssfr,
        pad=0.01,
        extend="both",
        label=r"log$_{10}$ (sSFR$_{10\,\mathrm{Myr}}$ [yr$^{-1}$])",
    )
    fig_uv_ssfr.colorbar(
        hb_uv_ssfr,
        ax=axes_uv_ssfr,
        pad=0.01,
        extend="both",
        label=r"log$_{10}$ (sSFR$_{100\,\mathrm{Myr}}$ [yr$^{-1}$])",
    )

    # save
    fig_ha_n.savefig(f"{savedir}/{run_label}_halpha_mstar_n.png", dpi=600)
    fig_uv_n.savefig(f"{savedir}/{run_label}_uv_mstar_n.png", dpi=600)
    fig_ha_ssfr.savefig(f"{savedir}/{run_label}_halpha_mstar.png", dpi=600)
    fig_uv_ssfr.savefig(f"{savedir}/{run_label}_uv_mstar.png", dpi=600)

    # colorbar and save for each burst ratio
    for b, (short, long) in enumerate(burst_taus_myr):
        b_label = (
            rf"$b_{{{short}-{long}}} \equiv \log_{{10}}\left(\mathrm{{SFR}}_{{{short}}}"
            rf"/\mathrm{{SFR}}_{{{short}-{long}}}\right)$"
        )
        for fig, y_name in ((figs_ha_b[b], "halpha"), (figs_uv_b[b], "uv")):
            hb = fig.axes[0].collections[0]
            fig.colorbar(hb, ax=fig.axes, pad=0.01, extend="both", label=b_label)
            fig.savefig(
                f"{savedir}/{run_label}_{y_name}_mstar_b{short}-{long}.png", dpi=600
            )

    if plt_show:
        plt.show()
    for fig in figs_ha + figs_uv:
        plt.close(fig)


def plot_ha_mhalo_mc(
    ran_key,
    param_collection,
    tcurves,
    ssp_data_ha_uv,
    run_label,
    savedir,
    short_tau_myr=100,
    long_tau_myr=300,
    lgmp_min=10.5,
    lgmp_sub_min=10.5,
    lgmp_max=15.0,
    area_scale_factor=1,
    n_z_phot_table=2,
    mc_merge=1,
    ylim=(38, 44),
    plt_show=True,
    nrows=2,
    ncols=4,
    cosmo_params=DEFAULT_COSMOLOGY,
):
    assert ssp_data_ha_uv.ssp_emline_wave._fields == ("Ba_alpha_6563", "UV")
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
        lc_data = mc_lc_data_phot(*args, lgmp_max=lgmp_max, cosmo_params=cosmo_params)
        # print(f"{np.diff(lc_data.t_table)[0] * 1e3} Myr")

        ran_key, sed_key = jran.split(ran_key, 2)
        photline_data, phot_randoms = mc_lc_photline(
            sed_key, lc_data, mc_merge, param_collection=param_collection
        )

        dustfree_linelum_gal, phot_data, *_ = linelum_gal_dustfree(
            sed_key,
            lc_data,
            ssp_data_ha_uv,
            *param_collection,
        )
        log_halpha_uv = np.log10(
            dustfree_linelum_gal[:, 0] / dustfree_linelum_gal[:, 1]
        )

        lgmp_obs = lc_data.logmp_obs
        lgsm_obs = photline_data.logsm_obs

        Lg_L_halpha = np.log10(photline_data.Ba_alpha_6563)

        A_halpha = -2.5 * np.log10(
            photline_data.Ba_alpha_6563 / dustfree_linelum_gal[:, 0]
        )

        lgsfr100 = get_logsfr_tau(photline_data, lc_data, ssp_data_ha_uv)
        lgssfr100 = lgsfr100 - lgsm_obs

        unmerged = photline_data.p_merge < 0.5

        sc_ssfr = _plot_scatter(
            ax_ssfr[z],
            lgmp_obs[unmerged],
            Lg_L_halpha[unmerged],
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
            Lg_L_halpha[unmerged],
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
            Lg_L_halpha[unmerged],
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
            Lg_L_halpha[unmerged],
            xlim,
            ylim,
            z_label,
            c=A_halpha[unmerged],
            cmin=0.0,
            cmax=2.0,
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
            Lg_L_halpha[unmerged & mc_is_q],
            xlim,
            ylim,
            z_label,
            c="darkred",
        )
        _ = _plot_scatter(
            ax_q_ms_bursty[z],
            lgmp_obs[unmerged & mc_is_ms],
            Lg_L_halpha[unmerged & mc_is_ms],
            xlim,
            ylim,
            z_label,
            c="deepskyblue",
        )
        _ = _plot_scatter(
            ax_q_ms_bursty[z],
            lgmp_obs[unmerged & mc_is_bursty],
            Lg_L_halpha[unmerged & mc_is_bursty],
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
    fig_ssfr.supylabel("log$_{10}$ (L$_{Hα}$ [erg/s])", fontsize=fontsize)
    fig_ssfr.savefig(f"{savedir}/{run_label}_ha_mhalo_density_mc_ssfr.png", dpi=600)

    fig_burst_ratio.colorbar(
        sc_burst_ratio,
        ax=axes_burst_ratio,
        extend="both",
        label=rf"$b_{{{short_tau_myr}-{long_tau_myr}}} \equiv \log_{{10}}\left(\mathrm{{SFR}}_{{{short_tau_myr}}}/\mathrm{{SFR}}_{{{short_tau_myr}-{long_tau_myr}}}\right)$",
    )
    fig_burst_ratio.supxlabel(r"log$_{10}$ (M$_{h}$ [M$_{\odot}$])", fontsize=fontsize)
    fig_burst_ratio.supylabel("log$_{10}$ (L$_{Hα}$ [erg/s])", fontsize=fontsize)
    fig_burst_ratio.savefig(
        f"{savedir}/{run_label}_ha_mhalo_density_mc_burst_ratio_{short_tau_myr}-{long_tau_myr}.png",
        dpi=600,
    )

    fig_ha_uv.colorbar(
        sc_ha_uv,
        ax=axes_ha_uv,
        extend="both",
        label=r"log$_{10}$ (L$_{H\alpha}$ / L$_{UV}$)",
    )
    fig_ha_uv.supxlabel(r"log$_{10}$ (M$_{h}$ [M$_{\odot}$])", fontsize=fontsize)
    fig_ha_uv.supylabel("log$_{10}$ (L$_{Hα}$ [erg/s])", fontsize=fontsize)
    fig_ha_uv.savefig(f"{savedir}/{run_label}_ha_mhalo_density_mc_ha_uv.png", dpi=600)

    fig_dust.colorbar(
        sc_dust,
        ax=axes_dust,
        extend="both",
        label=r"A$_{H\alpha}$ [mag]",
    )
    fig_dust.supxlabel(r"log$_{10}$ (M$_{h}$ [M$_{\odot}$])", fontsize=fontsize)
    fig_dust.supylabel("log$_{10}$ (L$_{Hα}$ [erg/s])", fontsize=fontsize)
    fig_dust.savefig(f"{savedir}/{run_label}_ha_mhalo_density_mc_dust.png", dpi=600)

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
    fig_q_ms_bursty.supylabel("log$_{10}$ (L$_{Hα}$ [erg/s])", fontsize=fontsize)
    fig_q_ms_bursty.savefig(
        f"{savedir}/{run_label}_ha_mhalo_density_mc_q_ms_bursty.png",
        dpi=600,
    )

    if plt_show:
        plt.show()
    plt.close()
