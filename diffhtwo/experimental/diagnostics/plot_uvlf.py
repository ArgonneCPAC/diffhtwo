import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from dsps.cosmology.defaults import DEFAULT_COSMOLOGY
from matplotlib.lines import Line2D

from ..data_loaders import load_uv
from ..data_loaders.load_lit_lfs import load_lowz_uvlf
from ..kernels.lc_photline_kern import mc_photline_kern_merging_wrapper
from ..kernels.line_dustfree import linelum_gal_dustfree
from ..kernels.uv_luminosity import compute_M_UV_from_L_UV
from ..lc_utils import zbin_vol
from ..lightcone_generators import generate_lc_data
from ..tab_blue_orange_cmap import make_cmap
from ..utils import weighted_percentiles
from .plot_ha_uv_lf import _uv_model, compute_uv_lf
from .plot_phot import minerva_colors

cmap = make_cmap()
plt.rc("font", family="serif", serif=["Times New Roman"])


COLORS_Z = ["#2d0b52", "#0491a1", "#a1d661", "#ee6920", "#8a0f17"]

LOGHUV_MIN, LOGHUV_MAX = -3.5, -0.5
LOGMP_OBS_MIN, LOGMP_OBS_MAX = 10.0, 13.0
LOGSM_OBS_MIN, LOGSM_OBS_MAX = 7.0, 12.5

# copied from astropy import units as u: d = (10 * u.pc).to(u.cm).value
D_10pc_in_cm = 3.085677581491367e19


def plot_uvlf(
    ran_key,
    param_collection,
    ssp_data_uv,
    tcurves,
    run_label,
    savedir,
    bouwens21_drn,
    n_z_phot_table=15,
    lgmp_min=10.0,
    lgmp_max=15.0,
    lc_sky_area_degsq=100,
    num_halos=1000,
    bin_width=0.5,
    plt_show=True,
    cosmo_params=DEFAULT_COSMOLOGY,
    mc_merge=1,
):
    assert ssp_data_uv.ssp_emline_wave._fields == ("UV",)
    z_min, z_max = 1.5, 6.5
    zbin_edges = np.arange(z_min, z_max + 1, 1)
    z_centers = 0.5 * (zbin_edges[1:] + zbin_edges[:-1])

    n_zbins = len(zbin_edges) - 1
    z_phot_table = 10 ** jnp.linspace(
        jnp.log10(z_min), jnp.log10(z_max), n_z_phot_table
    )

    lc_data = generate_lc_data(
        ran_key,
        num_halos,
        z_min,
        z_max,
        lgmp_min,
        lgmp_max,
        lc_sky_area_degsq,
        ssp_data_uv,
        tcurves,
        z_phot_table,
        cosmo_params=cosmo_params,
    )
    gal_weight = lc_data.cen_weight * lc_data.sat_weight

    # Dust-free
    dustfree_linelum_gal, dustfree_phot_data = linelum_gal_dustfree(
        ran_key,
        lc_data,
        ssp_data_uv,
        param_collection.diffstarpop_params,
        param_collection.mzr_params,
        param_collection.spspop_params,
        param_collection.scatter_params,
        param_collection.ssperr_params,
        param_collection.merging_params,
        mc_merge=mc_merge,
    )
    dustfree_unmerged = dustfree_phot_data.p_merge < 0.5
    dustfree_M_uv = compute_M_UV_from_L_UV(dustfree_linelum_gal[:, 0])

    # Dust-obscured
    phot_data, phot_randoms, photline_data = mc_photline_kern_merging_wrapper(
        ran_key,
        param_collection,
        lc_data,
        mc_merge=mc_merge,
    )
    M_uv = compute_M_UV_from_L_UV(photline_data.linelum_gal[:, 0])
    unmerged = phot_data.p_merge < 0.5

    labelsize = 11
    legendsize = 7
    alpha = 0.6
    colors = minerva_colors(n_zbins)
    bin_edges = np.arange(-23, -15, bin_width)
    bin_centers = 0.5 * (bin_edges[1:] + bin_edges[:-1])
    fig, ax = plt.subplots(1, figsize=(3.5, 3.5), constrained_layout=True)

    for zbin in range(n_zbins):
        bouwens_uvlf = np.loadtxt(
            f"{bouwens21_drn}/uvlf_z{str(int(z_centers[zbin]))}.txt"
        )
        ax.errorbar(
            bouwens_uvlf[:, 0],
            bouwens_uvlf[:, 1],
            bouwens_uvlf[:, 2],
            color=colors[zbin],
            fmt="s",
            alpha=0.8,
            ms=4,
        )

        z_min_current = zbin_edges[zbin]
        z_max_current = zbin_edges[zbin + 1]

        z_mask = (lc_data.z_obs > z_min_current) & (lc_data.z_obs < z_max_current)

        z_med = "z=" + str(np.median([z_min_current, z_max_current]))

        lc_tot_vol_mpc3 = zbin_vol(
            lc_data.sky_area_degsq, z_min_current, z_max_current, cosmo_params
        )
        dustfree_phi, _ = np.histogram(
            dustfree_M_uv[dustfree_unmerged & z_mask],
            weights=gal_weight[dustfree_unmerged & z_mask]
            * (1 / lc_tot_vol_mpc3)
            * (1 / bin_width),
            bins=bin_edges,
        )
        ax.plot(bin_centers, dustfree_phi, color=colors[zbin], alpha=0.3, ls="--")

        phi, _ = np.histogram(
            M_uv[unmerged & z_mask],
            weights=gal_weight[unmerged & z_mask]
            * (1 / lc_tot_vol_mpc3)
            * (1 / bin_width),
            bins=bin_edges,
        )
        ax.plot(
            bin_centers,
            phi,
            color=colors[zbin],
            alpha=0.8,
            label=z_med,
        )

    ax.set_yscale("log")
    ax.set_ylim(1e-6, 5e-2)
    ax.set_xlim(-23, -16)
    ax.minorticks_on()
    ax.tick_params(
        which="major",
        direction="in",
        top=True,
        right=True,
        left=True,
        bottom=True,
        length=6,
        width=1,
        labelsize=labelsize,
    )
    ax.tick_params(
        which="minor",
        direction="in",
        top=True,
        right=True,
        left=True,
        bottom=True,
        length=3,
        width=0.8,
        labelsize=labelsize,
    )

    handles, labels = ax.get_legend_handles_labels()
    handle_bouwens21 = ax.errorbar(
        [],
        [],
        yerr=[[0.2], [0.2]],
        fmt="s",
        color="k",
        markersize=6,
        linestyle="none",
        lw=1,
    )
    handle_dustfree = ax.plot([], [], color="k", ls="--", alpha=alpha)[0]

    fig.legend(
        handles + [handle_bouwens21, handle_dustfree],
        labels + ["Bouwens+21", "Dust-free"],
        loc="outside upper center",
        ncol=4,
        fontsize=legendsize,
    )

    ax.set_xlabel(r"M$_{UV, 1600\AA}$ [AB]", fontsize=labelsize)
    ax.set_ylabel(r"$\phi$ [mag$^{-1}$ Mpc$^{-3}$]", fontsize=labelsize)

    fig.savefig(
        savedir + "/" + run_label + "_uvlf" + ".png",
        dpi=400,
    )

    if plt_show:
        plt.show()

    plt.close()


def plot_uvlf_moutard(
    ran_key,
    moutard20_drn,
    param_collection,
    ssp_data_uv,
    tcurves,
    run_label,
    savedir,
    num_halos=100,
    lgmp_min=10.5,
    lgmp_max=15.0,
    bin_width=0.5,
    plt_show=True,
):
    uv_data = load_uv.get_uv_data(
        moutard20_drn,
        ran_key,
        ssp_data_uv,
        tcurves,
        num_halos=num_halos,
        lgmp_min=lgmp_min,
        lgmp_max=lgmp_max,
    )

    alpha = 0.75
    lw = 2

    ylim = (-6.0, 0.5)
    xlim = (-16, -22.5)

    n_z_bins = len(load_uv.UVLF_data)
    shift_dex = 0.4
    offsets_z = shift_dex * np.arange(n_z_bins)
    colors = minerva_colors(n_z_bins)

    bin_edges = np.arange(-23, -15, bin_width)
    bin_centers = 0.5 * (bin_edges[1:] + bin_edges[:-1])

    fig, (ax_A, ax) = plt.subplots(
        2,
        1,
        figsize=(4.3, 5),
        sharex=True,
        height_ratios=(1, 4),
        constrained_layout=True,
    )

    for i in range(0, n_z_bins):
        z_data = uv_data[i]
        fname, _ = load_uv.UVLF_data[i]

        # all clean points, uv_data only has the fitted ones
        (lf,) = load_lowz_uvlf(f"{moutard20_drn}/{fname}")
        lgphi = np.log10(lf.phi)
        lgphi_err_lo = lgphi - np.log10(lf.phi - lf.phi_err[0])
        lgphi_err_hi = np.log10(lf.phi + lf.phi_err[1]) - lgphi
        fitted = lf.x < z_data.uv_lf_data.bin_hi.max()

        dustfree, dusty = _uv_model(
            ran_key, z_data.lc_data, ssp_data_uv, param_collection
        )
        lf_args = (
            z_data.z_min,
            z_data.z_max,
            z_data.lc_data.sky_area_degsq,
            bin_edges,
        )
        phi_dustfree = compute_uv_lf(dustfree, *lf_args)
        phi_dusty = compute_uv_lf(dusty, *lf_args)

        # median A_UV of galaxies in each (dust-attenuated) magnitude bin
        M_uv = np.asarray(dusty.M_uv)
        A_uv = M_uv - np.asarray(dustfree.M_uv)
        weight = np.asarray(dusty.halo_weight)
        A_uv_med = np.full(len(bin_centers), np.nan)
        for b in range(0, len(bin_centers)):
            in_bin = (M_uv > bin_edges[b]) & (M_uv <= bin_edges[b + 1])
            if weight[in_bin].sum() > 0:
                (A_uv_med[b],) = weighted_percentiles(
                    A_uv[in_bin], weight[in_bin], percentiles=(50,)
                )

        mfc = [colors[i] if f else "none" for f in fitted]

        for b in range(0, len(mfc)):
            ax.errorbar(
                lf.x[b],
                lgphi[b] + offsets_z[i],
                [[lgphi_err_lo[b]], [lgphi_err_hi[b]]],
                mec=colors[i],
                mew=1.2,
                ecolor=colors[i],
                fmt="s",
                mfc=mfc[b],
                markersize=5,
                alpha=alpha,
            )

        ax.plot(
            bin_centers,
            np.log10(phi_dusty) + offsets_z[i],
            color=colors[i],
            alpha=alpha,
            label=f"{z_data.z_min:g} < z < {z_data.z_max:g}",
            lw=lw,
        )
        ax.plot(
            bin_centers,
            np.log10(phi_dustfree) + offsets_z[i],
            color=colors[i],
            alpha=alpha,
            ls="--",
            lw=1,
        )
        ax_A.plot(
            bin_centers,
            A_uv_med,
            color=colors[i],
            alpha=alpha,
            marker="o",
            markersize=2.5,
            lw=1,
        )

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)

    for a in (ax_A, ax):
        a.minorticks_on()
        a.tick_params(
            which="major",
            direction="in",
            top=True,
            right=True,
            length=6,
            width=1,
            labelsize=10,
        )
        a.tick_params(
            which="minor",
            direction="in",
            top=True,
            right=True,
            length=3,
            width=0.8,
            labelsize=10,
        )
    ax_A.set_ylim(0, 3)
    ax_A.set_ylabel(r"A$_{UV}$ [mag]", fontsize=12)

    handles_z, labels_z = ax.get_legend_handles_labels()
    handles = [
        Line2D([], [], color="k", lw=lw, label="diffsky"),
        Line2D([], [], color="k", lw=1, ls="--", label="diffsky (dust-free)"),
        ax.errorbar(
            [],
            [],
            yerr=[[0.2], [0.2]],  # vertical error bar
            fmt="s",
            color="k",
            markersize=6,
            linestyle="none",
            lw=lw,
            label="Moutard+20 (fitted)",
        ),
        ax.errorbar(
            [],
            [],
            yerr=[[0.2], [0.2]],  # vertical error bar
            fmt="s",
            mfc="none",
            mec="k",
            ecolor="k",
            markersize=6,
            linestyle="none",
            lw=lw,
            label="Moutard+20 (not fitted)",
        ),
    ]
    handles = handles_z + handles
    ax.legend(
        handles=handles,
        loc="lower left",
        frameon=False,
        fontsize=9,
    )

    ax.annotate(
        "",
        xy=(0.93, 0.94),
        xytext=(0.93, 0.8),
        xycoords="axes fraction",
        arrowprops=dict(arrowstyle="->", lw=0.75, color="k"),
    )
    ax.text(
        0.89,
        0.87,
        f"shifted by\n{shift_dex} dex per z-bin",
        transform=ax.transAxes,
        ha="right",
        va="center",
        fontsize=9,
    )

    ax.set_xlabel(r"M$_{UV, 1600\AA}$ [AB]", fontsize=14)
    ax.set_ylabel("log$_{10}($\u03d5 [Mpc$^{-3}$ mag$^{-1}$])", fontsize=14)

    fig.savefig(
        savedir + "/" + run_label + "_uvlf_moutard" + ".png",
        dpi=400,
    )
    if plt_show:
        plt.show()
    plt.close()
