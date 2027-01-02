import random

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import ascii
from diffsky.experimental.inference import utils
from matplotlib.lines import Line2D

from ..kernels.lc_phot_kern import multiband_lc_phot_kern
from ..kernels.smhm import (
    mc_median_smhm,
    median_smhm_and_exsitu_frac,
)
from ..tab_blue_orange_cmap import make_cmap
from ..utils import get_logY_weighted_median
from .plot_utils import (
    get_n_colors,
    make_thresholded_reduce_C_function,
    percentile_norm,
)

plt.rc("font", family="serif", serif=["Times New Roman"])
cmap = make_cmap()
ex_situ_frac_color = "#3E7CB1"

LOGSM_OBS_MIN, LOGSM_OBS_MAX = 8.0, 12.5

COLORS_Z = ["#2d0b52", "#0491a1", "#a1d661", "#ee6920", "#8a0f17"]

labelsize = 10
fontsize = 10
labelsize = 10
legendsize = 8
alpha = 0.7


def plot_smhm_samples(
    ran_key,
    param_collection_gd,
    param_collection_samples,
    num_halos,
    ssp_data,
    tcurves,
    run_label,
    savedir,
    um_drn,
    um_scatter_drn,
    lgmp_min=10.5,
    lgmp_max=15.0,
    plt_show=True,
):
    zbins = np.array(
        [
            [0.02, 0.2],
            [0.4, 0.6],
            [0.8, 1.2],
            [1.5, 2.5],
            [2.5, 3.5],
            [3.5, 4.5],
            [4.5, 5.5],
            [5.5, 6.5],
        ]
    )

    um_smhm_true_icl_zname = [
        "smhm_true_icl_med_z0.1.txt",
        "smhm_true_icl_med_z0.5.txt",
        "smhm_true_icl_med_z1.0.txt",
        "smhm_true_icl_med_z2.0.txt",
        "smhm_true_icl_med_z3.0.txt",
        "smhm_true_icl_med_z4.0.txt",
        "smhm_true_icl_med_z5.0.txt",
        "smhm_true_icl_med_z6.0.txt",
    ]

    # z = 0.1, 0.5, 1, 2, 3, 4, 5, 6
    um_scatter_aname = [
        "smhm_scatter_a0.911187.dat",
        "smhm_scatter_a0.668184.dat",
        "smhm_scatter_a0.501122.dat",
        "smhm_scatter_a0.334060.dat",
        "smhm_scatter_a0.247998.dat",
        "smhm_scatter_a0.202435.dat",
        "smhm_scatter_a0.166998.dat",
        "smhm_scatter_a0.141685.dat",
    ]

    if param_collection_samples is not None:
        param_collection_list = utils.unpack_nested_samples(param_collection_samples)
        param_collection_list = random.sample(param_collection_list, 3)

    n_z_bins = len(zbins)
    colors = get_n_colors(n_z_bins)
    fig_width = 7.1
    fig_height = 4.4
    fig, axes = plt.subplots(
        2,
        4,
        figsize=(fig_width, fig_height),
        constrained_layout=True,
        gridspec_kw={"wspace": 0},
        squeeze=False,
    )
    ax = axes.ravel()

    fig_scatter, ax_scatter = plt.subplots(
        1,
        figsize=(3.55, 3.55),
        constrained_layout=True,
    )

    for zbin in range(n_z_bins):
        z_min = zbins[zbin][0]
        z_max = zbins[zbin][1]
        z_med = str(np.median(zbins[zbin]))
        ax[zbin].set_title(r"$z = $" + z_med)

        (
            logmp_bin_centers,
            logsm_surv_weighted_median,
            logsm_surv_weighted_scatter,
            logsm_obs_weighted_median_cen_in_situ,
            logsm_surv_weighted_median_cen,
            logsm_obs_weighted_median_sat_in_situ,
            logsm_surv_weighted_median_sat,
            ex_situ_frac_median,
        ) = median_smhm_and_exsitu_frac(
            ran_key,
            param_collection_gd,
            z_min,
            z_max,
            num_halos,
            ssp_data,
            tcurves,
            lgmp_min=lgmp_min,
            lgmp_max=lgmp_max,
        )

        um_smhm_true_icl = ascii.read(um_drn + "/" + um_smhm_true_icl_zname[zbin])
        ax[zbin].plot(
            um_smhm_true_icl["Log10(Mpeak/Msun)"],
            um_smhm_true_icl["Log10(Median_SM/Msun)"],
            color=colors[zbin],
            lw=1.0,
            ls="--",
            alpha=alpha,
        )

        ax[zbin].plot(
            logmp_bin_centers,
            logsm_surv_weighted_median,
            color=colors[zbin],
            lw=1.5,
            alpha=0.75,
        )

        ax_scatter.plot(
            logmp_bin_centers,
            logsm_surv_weighted_scatter,
            color=colors[zbin],
            lw=1.5,
            alpha=0.75,
            label=r"$z = $" + z_med,
        )
        # True_Med_All scatter; zeros mean no data
        um_logmp, um_scatter, um_err_hi, um_err_lo = np.loadtxt(
            um_scatter_drn + "/" + um_scatter_aname[zbin],
            usecols=(0, 22, 23, 24),
            unpack=True,
        )
        sel = (um_scatter > 0) & (um_logmp >= lgmp_min)
        ax_scatter.errorbar(
            um_logmp[sel],
            um_scatter[sel],
            # a few errors are slightly negative in the DR1 files
            yerr=np.clip([um_err_lo[sel], um_err_hi[sel]], 0, None),
            fmt="o",
            ms=3,
            lw=0.8,
            color=colors[zbin],
            alpha=alpha,
        )

        if param_collection_samples is not None:
            logsm_samples = []
            for pc in param_collection_list:
                (
                    logmp_bin_centers,
                    logsm_surv_weighted_median,
                    logsm_surv_weighted_scatter,
                    logsm_obs_weighted_median_cen_in_situ,
                    logsm_surv_weighted_median_cen,
                    logsm_obs_weighted_median_sat_in_situ,
                    logsm_surv_weighted_median_sat,
                    ex_situ_frac_median,
                ) = median_smhm_and_exsitu_frac(
                    ran_key,
                    pc,
                    z_min,
                    z_max,
                    num_halos,
                    ssp_data,
                    tcurves,
                    lgmp_min=lgmp_min,
                    lgmp_max=lgmp_max,
                )
                logsm_samples.append(logsm_surv_weighted_median)

            ax[zbin].fill_between(
                logmp_bin_centers,
                np.percentile(logsm_samples, 16, axis=0),
                np.percentile(logsm_samples, 84, axis=0),
                color=colors[zbin],
                lw=0,
                alpha=0.12,
            )

        ax[zbin].set_xlim(lgmp_min, lgmp_max)
        ax[zbin].set_ylim(LOGSM_OBS_MIN, LOGSM_OBS_MAX)

        ax[zbin].tick_params(
            which="major",
            direction="in",
            top=True,
            right=True,
            length=6,
            width=1,
            labelsize=labelsize,
        )

        ax[zbin].minorticks_on()
        ax[zbin].tick_params(
            which="minor",
            direction="in",
            top=True,
            right=True,
            length=3,
            width=0.8,
            labelsize=labelsize,
        )

        ax_scatter.tick_params(
            which="major",
            direction="in",
            top=True,
            right=True,
            length=6,
            width=1,
            labelsize=labelsize,
        )

        ax_scatter.minorticks_on()
        ax_scatter.tick_params(
            which="minor",
            direction="in",
            top=True,
            right=True,
            length=3,
            width=0.8,
            labelsize=labelsize,
        )

        ax[zbin].set_xlabel(r"log$_{10}$ (M$_{h}$ [M$_{\odot}$])", fontsize=fontsize)
        ax_scatter.set_xlabel(r"log$_{10}$ (M$_{h}$ [M$_{\odot}$])", fontsize=fontsize)

    ax[0].set_ylabel(r"log$_{10}$ (M$_{*}$ [M$_{\odot}$])", fontsize=fontsize)
    ax[4].set_ylabel(r"log$_{10}$ (M$_{*}$ [M$_{\odot}$])", fontsize=fontsize)
    ax_scatter.set_ylabel(r"$\sigma_{\log_{10} M_{*}}$ [dex]", fontsize=fontsize)
    ax_scatter.errorbar([], [], fmt="o", ms=3, color="gray", label="UMachine-DR1")
    ax_scatter.legend(fontsize=legendsize, frameon=False)

    diffsky_handle = Line2D([], [], linestyle="solid", color="gray")
    um_true_icl_handle = Line2D([], [], linestyle="--", color="gray")

    fig.legend(
        [diffsky_handle, um_true_icl_handle],
        [
            "diffsky",
            "UMachine-DR1 (true med+ICL)",
        ],
        loc="outside upper center",
        ncol=4,
        fontsize=legendsize,
        frameon=False,
        handlelength=1.5,
        handletextpad=0.4,
        columnspacing=1.0,
    )

    fig.savefig(
        savedir + "/" + run_label + "_smhm_med_samples.png",
        dpi=400,
    )
    fig_scatter.savefig(
        savedir + "/" + run_label + "_smhm_scatter_samples.png",
        dpi=400,
    )

    if plt_show:
        plt.show()
    plt.close()


def plot_smhm(
    ran_key,
    param_collection,
    zbins,
    num_halos,
    ssp_data,
    tcurves,
    run_label,
    savedir,
    lgmp_min=10.5,
    lgmp_max=15.0,
    plt_show=True,
):
    n_z_bins = len(zbins)
    fig_width = 7.1
    fig_height = 4.4
    fig, ax = plt.subplots(
        2,
        4,
        figsize=(fig_width, fig_height),
        constrained_layout=True,
        gridspec_kw={"wspace": 0},
    )
    ax = ax.flatten()

    for zbin in range(n_z_bins):
        z_min = zbins[zbin][0]
        z_max = zbins[zbin][1]
        z_med = str(np.median(zbins[zbin]))
        ax[zbin].set_title(r"$z = $" + z_med)

        (
            logmp_bin_centers,
            logsm_surv_weighted_median,
            logsm_surv_weighted_scatter,
            logsm_obs_weighted_median_cen_in_situ,
            logsm_surv_weighted_median_cen,
            logsm_obs_weighted_median_sat_in_situ,
            logsm_surv_weighted_median_sat,
            ex_situ_frac_median,
        ) = median_smhm_and_exsitu_frac(
            ran_key,
            param_collection,
            z_min,
            z_max,
            num_halos,
            ssp_data,
            tcurves,
            lgmp_min=lgmp_min,
            lgmp_max=lgmp_max,
        )

        # cen+sat
        ax[zbin].plot(
            logmp_bin_centers,
            logsm_surv_weighted_median,
            label="cen+sat post-merging",
            color="#000000",
            lw=2,
            alpha=1,
        )

        # cen
        ax[zbin].plot(
            logmp_bin_centers,
            logsm_obs_weighted_median_cen_in_situ,
            label="cen pre-merging",
            color="#FFB689",
            lw=1.5,
            ls=":",
        )
        ax[zbin].plot(
            logmp_bin_centers,
            logsm_surv_weighted_median_cen,
            label="cen post-merging",
            color="#FFB689",
            lw=1.5,
            alpha=0.7,
        )

        # sat
        # ax[zbin].plot(
        #     logmp_bin_centers,
        #     logsm_obs_weighted_median_sat_in_situ,
        #     label="sat pre-merging",
        #     color="#61C0BF",
        #     lw=1.5,
        #     ls=":",
        # )
        # ax[zbin].plot(
        #     logmp_bin_centers,
        #     logsm_surv_weighted_median_sat,
        #     label="sat post-merging",
        #     color="#61C0BF",
        #     lw=1.5,
        #     alpha=0.7,
        # )

        # ex-situ frac
        ax_ex_situ_frac = ax[zbin].twinx()
        ax_ex_situ_frac.plot(
            logmp_bin_centers,
            ex_situ_frac_median,
            color=ex_situ_frac_color,  # C8102E",
            lw=1.0,
            alpha=0.8,
            # ls=":",
        )
        ax_ex_situ_frac.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])

        ax[zbin].set_xlim(lgmp_min, lgmp_max)
        ax[zbin].set_ylim(LOGSM_OBS_MIN, LOGSM_OBS_MAX)
        # ax[zbin].set_xticks(np.arange(lgmp_min, lgmp_max + 1, 1))
        # ax[zbin].set_yticks(np.arange(LOGSM_OBS_MIN, LOGSM_OBS_MAX + 1, 1))

        ax[zbin].tick_params(
            which="major",
            direction="in",
            top=True,
            right=False,
            length=6,
            width=1,
            labelsize=labelsize,
        )

        ax[zbin].minorticks_on()
        ax[zbin].tick_params(
            which="minor",
            direction="in",
            top=True,
            length=3,
            width=0.8,
            labelsize=labelsize,
        )

        ax_ex_situ_frac.tick_params(
            which="major",
            direction="in",
            top=True,
            right=True,
            left=False,
            length=6,
            width=1,
            labelsize=labelsize,
            colors=ex_situ_frac_color,
        )

        ax_ex_situ_frac.minorticks_on()
        ax_ex_situ_frac.tick_params(
            which="minor",
            direction="in",
            right=True,
            left=False,
            length=3,
            width=0.8,
            labelsize=labelsize,
            colors=ex_situ_frac_color,
        )

        ax_ex_situ_frac.set_ylim(-0.01, 1)
        ax_ex_situ_frac.spines["right"].set_color(ex_situ_frac_color)

        if zbin % 4 == 3:
            ax_ex_situ_frac.set_ylabel(
                "$\U0001D453_{ex-situ}$", color=ex_situ_frac_color, fontsize=fontsize
            )

        ax[zbin].set_xlabel(r"log$_{10}$ (M$_{h}$ [M$_{\odot}$])", fontsize=fontsize)

    ax[0].set_ylabel(r"log$_{10}$ (M$_{*}$ [M$_{\odot}$])", fontsize=fontsize)
    ax[4].set_ylabel(r"log$_{10}$ (M$_{*}$ [M$_{\odot}$])", fontsize=fontsize)
    handles, labels = ax[-1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside upper center",
        ncol=len(labels),
        fontsize=labelsize,
        frameon=False,
        handlelength=1.5,
        handletextpad=0.4,
        columnspacing=1.0,
    )

    fig.savefig(
        savedir + "/" + run_label + "_smhm_med.png",
        dpi=400,
    )

    if plt_show:
        plt.show()
    plt.close()


def plot_smhm_median(
    ran_key,
    param_collection,
    zbins,
    num_halos,
    ssp_data,
    tcurves,
    run_label,
    savedir,
    lgmp_min=10.5,
    lgmp_max=15.0,
    d_mh=0.15,
    plt_show=True,
):
    n_z_bins = len(zbins)
    fig_width = 3.5
    fig_height = 3.5
    fig, ax = plt.subplots(
        1,
        figsize=(fig_width, fig_height),
        constrained_layout=True,
        gridspec_kw={"wspace": 0, "hspace": 0},
    )
    colors_z = [
        "#001219",  # near-black teal
        "#0A6F73",  # deep teal
        "#5EB59D",  # sage green
        "#C48A2E",  # amber
        "#9B1D20",  # brick red
    ]
    fontsize = 12
    legendsize = 12
    labelsize = 11
    x_offset_step = 0.02
    for zbin in range(n_z_bins):
        z_min = zbins[zbin][0]
        z_max = zbins[zbin][1]
        z_med = str(np.median(zbins[zbin]))
        (
            lc_data,
            phot_data,
            gal_weight,
            phot_randoms,
            merging_randoms,
        ) = multiband_lc_phot_kern(
            ran_key,
            param_collection,
            z_min,
            z_max,
            num_halos,
            ssp_data,
            tcurves,
            lgmp_min=lgmp_min,
            lgmp_max=lgmp_max,
            mc_merge=1,
        )
        logmp_obs = lc_data.logmp_obs
        logsm_surv = phot_data.logsm_surv
        unmerged = phot_data.p_merge < 0.5
        logmp_bins = np.arange(lgmp_min, lgmp_max + d_mh, d_mh)
        logmp_bin_centers = (logmp_bins[:-1] + logmp_bins[1:]) / 2
        (
            logsm_surv_weighted_l16,
            logsm_surv_weighted_median,
            logsm_surv_weighted_u84,
            _,
        ) = get_logY_weighted_median(
            logmp_bins,
            logmp_obs[unmerged],
            logsm_surv[unmerged],
            gal_weight[unmerged],
        )
        yerr = np.vstack(
            [
                logsm_surv_weighted_median - logsm_surv_weighted_l16,
                logsm_surv_weighted_u84 - logsm_surv_weighted_median,
            ]
        )
        x_offset = (zbin - (n_z_bins - 1) / 2) * x_offset_step
        ax.plot(
            logmp_bin_centers,
            logsm_surv_weighted_median,
            label=r"$z = $" + z_med,
            color=colors_z[zbin],
            lw=2,
            alpha=0.6,
        )
        ax.errorbar(
            logmp_bin_centers + x_offset,
            logsm_surv_weighted_median,
            yerr=yerr,
            fmt="none",
            ecolor=colors_z[zbin],
            elinewidth=1.0,
            alpha=0.5,
            capsize=1.5,
        )
    ax.tick_params(
        which="major",
        direction="in",
        top=True,
        right=False,
        length=6,
        width=1,
        labelsize=labelsize,
    )
    ax.minorticks_on()
    ax.tick_params(
        which="minor",
        direction="in",
        top=True,
        length=3,
        width=0.8,
        labelsize=labelsize,
    )
    ax.set_xlim(lgmp_min, lgmp_max)
    ax.set_ylim(LOGSM_OBS_MIN, LOGSM_OBS_MAX)
    ax.set_xticks([11, 12, 13, 14])
    ax.set_yticks([7, 8, 9, 10, 11, 12])
    fig.supylabel(r"log$_{10}$ (M$_{*}$ [M$_{\odot}$])", fontsize=fontsize)
    fig.supxlabel(r"log$_{10}$ (M$_{h}$ [M$_{\odot}$])", fontsize=fontsize)
    ax.legend(fontsize=legendsize)
    fig.savefig(
        savedir + "/" + run_label + "_smhm_med_l16_u84.png",
        dpi=600,
    )
    if plt_show:
        plt.show()
    plt.close()


def plot_smhm_hexbin(
    ran_key,
    param_collection,
    num_halos,
    ssp_data,
    tcurves,
    run_label,
    savedir,
    lgmp_min=10.5,
    lgmp_max=15.0,
    d_mh=0.15,
    cmap=cmap,
    gridsize=(70, 60),
    plt_show=True,
):
    zbins = np.array(
        [
            [0.02, 0.2],
            [0.4, 0.6],
            [0.8, 1.2],
            [1.5, 2.5],
            [2.5, 3.5],
            [3.5, 4.5],
            [4.5, 5.5],
            [5.5, 6.5],
        ]
    )
    n_z_bins = len(zbins)
    fig_width = 7.1
    fig_height = 4.0
    fig, axes = plt.subplots(
        2,
        4,
        figsize=(fig_width, fig_height),
        constrained_layout=True,
        gridspec_kw={"wspace": 0, "hspace": 0},
    )
    ax = axes.ravel()

    hbs = []
    all_counts = []

    # first pass: plot each panel (norm/cmap set later) and stash the counts
    for zbin in range(n_z_bins):
        z_min, z_max = zbins[zbin]

        z_med = str(np.round(np.median(zbins[zbin]), 2))
        ax[zbin].set_title(r"$z = $" + z_med)
        (
            lc_data,
            phot_data,
            gal_weight,
            phot_randoms,
            merging_randoms,
        ) = multiband_lc_phot_kern(
            ran_key,
            param_collection,
            z_min,
            z_max,
            num_halos,
            ssp_data,
            tcurves,
            lgmp_min=lgmp_min,
            lgmp_max=lgmp_max,
            mc_merge=1,
        )
        logmp_obs = lc_data.logmp_obs
        logsm_surv = phot_data.logsm_surv
        p_merge = phot_data.p_merge

        unmerged = p_merge < 0.5

        reduce_C_function = make_thresholded_reduce_C_function(
            gal_weight[unmerged],
            threshold=1e-8,
            vol_mpc3=lc_data.lc_tot_vol_mpc3,
        )

        hb = ax[zbin].hexbin(
            logmp_obs[unmerged],
            logsm_surv[unmerged],
            C=gal_weight[unmerged],
            reduce_C_function=reduce_C_function,
            cmap=cmap,
            gridsize=gridsize,
            extent=(lgmp_min, lgmp_max, LOGSM_OBS_MIN, LOGSM_OBS_MAX),
        )
        hbs.append(hb)
        all_counts.append(hb.get_array())

        logmp_bins = np.arange(lgmp_min, lgmp_max + d_mh, d_mh)
        logmp_bin_centers = (logmp_bins[:-1] + logmp_bins[1:]) / 2
        _, logsm_surv_weighted_median, _, _ = get_logY_weighted_median(
            logmp_bins,
            logmp_obs[unmerged],
            logsm_surv[unmerged],
            gal_weight[unmerged],
        )
        ax[zbin].plot(
            logmp_bin_centers,
            logsm_surv_weighted_median,
            label="median",
            color="#000000",
            lw=2,
            alpha=0.6,
        )

        ax[zbin].tick_params(
            which="major",
            direction="in",
            top=True,
            right=False,
            length=6,
            width=1,
            labelsize=labelsize,
        )
        ax[zbin].minorticks_on()
        ax[zbin].tick_params(
            which="minor",
            direction="in",
            top=True,
            length=3,
            width=0.8,
            labelsize=labelsize,
        )
        ax[zbin].set_xlabel(r"log$_{10}$ (M$_{h}$ [M$_{\odot}$])", fontsize=fontsize)

        ax[zbin].set_xticks(np.arange(lgmp_min, lgmp_max + 1, 1))
        ax[zbin].set_yticks(np.arange(LOGSM_OBS_MIN, LOGSM_OBS_MAX + 1, 1))
        ax[zbin].set_xlim(lgmp_min, lgmp_max)
        ax[zbin].set_ylim(LOGSM_OBS_MIN, LOGSM_OBS_MAX)

    ax[0].set_ylabel(r"log$_{10}$ (M$_{*}$ [M$_{\odot}$])", fontsize=fontsize)

    # second pass: shared norm from ALL panels' data, applied to every panel
    norm = percentile_norm(all_counts)
    for hb in hbs:
        hb.set_norm(norm)

    fig.colorbar(hbs[-1], ax=ax, label=r"$n$ [cMpc$^{-3}$]", pad=0.01)
    ax[-1].legend(fontsize=legendsize)

    fig.savefig(
        savedir + "/" + run_label + "_smhm_hexbin.png",
        dpi=400,
    )
    if plt_show:
        plt.show()
    plt.close()


def plot_smhm_cen_sat(
    ran_key,
    param_collection,
    num_halos,
    ssp_data,
    tcurves,
    run_label,
    savedir,
    um_drn,
    lgmp_min=10.5,
    lgmp_max=15.0,
    plt_show=True,
):
    zbins = np.array(
        [
            [0.05, 0.15],
            [0.30, 0.40],
            [0.70, 0.80],
            [1.20, 1.30],
            [1.95, 2.05],
        ]
    )
    um_smhm_zname = [
        "smhm_med_z0.1.txt",
        "smhm_med_z0.35.txt",
        "smhm_med_z0.75.txt",
        "smhm_med_z1.25.txt",
        "smhm_med_z2.0.txt",
    ]
    um_smhm_cen_zname = [
        "smhm_med_cen_z0.1.txt",
        "smhm_med_cen_z0.35.txt",
        "smhm_med_cen_z0.75.txt",
        "smhm_med_cen_z1.25.txt",
        "smhm_med_cen_z2.0.txt",
    ]
    um_smhm_sat_zname = [
        "smhm_med_sat_z0.1.txt",
        "smhm_med_sat_z0.35.txt",
        "smhm_med_sat_z0.75.txt",
        "smhm_med_sat_z1.25.txt",
        "smhm_med_sat_z2.0.txt",
    ]

    n_z_bins = len(zbins)
    fig_width = 7.1
    fig_height = 3.2
    fig, ax = plt.subplots(
        1,
        3,
        figsize=(fig_width, fig_height),
        constrained_layout=True,
        gridspec_kw={"wspace": 0},
    )

    ax[0].set_title("all")
    ax[1].set_title("centrals")
    ax[2].set_title("satellites")

    for zbin in range(n_z_bins):
        z_min = zbins[zbin][0]
        z_max = zbins[zbin][1]
        z_med = str(np.median(zbins[zbin]))

        (
            logmp_bin_centers,
            logsm_surv_weighted_median,
            logsm_surv_weighted_scatter,
            logsm_obs_weighted_median_cen_in_situ,
            logsm_surv_weighted_median_cen,
            logsm_obs_weighted_median_sat_in_situ,
            logsm_surv_weighted_median_sat,
            ex_situ_frac_median,
        ) = median_smhm_and_exsitu_frac(
            ran_key,
            param_collection,
            z_min,
            z_max,
            num_halos,
            ssp_data,
            tcurves,
            lgmp_min=lgmp_min,
            lgmp_max=lgmp_max,
        )

        # cen+sat
        ax[0].plot(
            logmp_bin_centers,
            logsm_surv_weighted_median,
            label=r"$z = $" + z_med,
            color=COLORS_Z[zbin],
            lw=1.5,
            alpha=alpha,
        )
        um_smhm = ascii.read(um_drn + "/" + um_smhm_zname[zbin])
        ax[0].plot(
            um_smhm["Log10(Mpeak/Msun)"],
            um_smhm["Log10(Median_SM/Msun)"],
            color=COLORS_Z[zbin],
            lw=1.0,
            ls="--",
            alpha=alpha,
        )

        # cen
        ax[1].plot(
            logmp_bin_centers,
            logsm_surv_weighted_median_cen,
            color=COLORS_Z[zbin],
            lw=1.5,
            alpha=alpha,
        )
        um_smhm_cen = ascii.read(um_drn + "/" + um_smhm_cen_zname[zbin])
        ax[1].plot(
            um_smhm_cen["Log10(Mpeak/Msun)"],
            um_smhm_cen["Log10(Median_SM/Msun)"],
            color=COLORS_Z[zbin],
            lw=1.0,
            ls="--",
            alpha=alpha,
        )

        # sat
        ax[2].plot(
            logmp_bin_centers,
            logsm_surv_weighted_median_sat,
            color=COLORS_Z[zbin],
            lw=1.5,
            alpha=alpha,
        )
        um_smhm_sat = ascii.read(um_drn + "/" + um_smhm_sat_zname[zbin])
        ax[2].plot(
            um_smhm_sat["Log10(Mpeak/Msun)"],
            um_smhm_sat["Log10(Median_SM/Msun)"],
            color=COLORS_Z[zbin],
            lw=1.0,
            ls="--",
            alpha=alpha,
        )

    for i in range(0, 3):
        ax[i].set_xlim(lgmp_min, lgmp_max)
        ax[i].set_ylim(LOGSM_OBS_MIN, LOGSM_OBS_MAX)

        ax[i].tick_params(
            which="major",
            direction="in",
            top=True,
            right=True,
            length=6,
            width=1,
            labelsize=labelsize,
        )

        ax[i].minorticks_on()
        ax[i].tick_params(
            which="minor",
            direction="in",
            top=True,
            right=True,
            length=3,
            width=0.8,
            labelsize=labelsize,
        )

        ax[i].set_xlabel(r"log$_{10}$ (M$_{h}$ [M$_{\odot}$])", fontsize=fontsize)

    ax[0].set_ylabel(r"log$_{10}$ (M$_{*}$ [M$_{\odot}$])", fontsize=fontsize)

    fig.get_layout_engine().set(rect=[0, 0, 1, 0.94])
    handles, labels = ax[0].get_legend_handles_labels()
    diffsky_handle = Line2D([], [], linestyle="solid", color="gray", label="cen+sat")
    um_handle = Line2D([], [], linestyle="--", color="gray", label="UMachine-DR1")

    leg1 = fig.legend(
        handles,
        labels,
        loc="outside upper center",
        ncol=len(labels),
        fontsize=labelsize,
        frameon=False,
        handlelength=1.5,
        handletextpad=0.4,
        columnspacing=1.0,
    )
    fig.add_artist(leg1)

    fig.legend(
        [diffsky_handle, um_handle],
        ["diffsky", "UMachine-DR1"],
        loc="outside upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=2,
        fontsize=labelsize,
        frameon=False,
        handlelength=1.5,
        handletextpad=0.4,
        columnspacing=1.0,
    )

    fig.savefig(
        savedir + "/" + run_label + "_smhm_med_cen_sat.png",
        dpi=400,
    )

    if plt_show:
        plt.show()
    plt.close()


def plot_mc_smhm_cen_sat(
    ran_key,
    param_collection,
    ssp_data,
    tcurves,
    run_label,
    savedir,
    um_drn,
    lgmp_min=10.5,
    lgmp_max=15.0,
    sky_area_degsq=0.1,
    d_mh=0.15,
    plt_show=True,
):
    zbins = np.array(
        [
            [0.05, 0.15],
            [0.30, 0.40],
            [0.70, 0.80],
            [1.20, 1.30],
            [1.95, 2.05],
        ]
    )
    um_smhm_zname = [
        "smhm_med_z0.1.txt",
        "smhm_med_z0.35.txt",
        "smhm_med_z0.75.txt",
        "smhm_med_z1.25.txt",
        "smhm_med_z2.0.txt",
    ]
    um_smhm_cen_zname = [
        "smhm_med_cen_z0.1.txt",
        "smhm_med_cen_z0.35.txt",
        "smhm_med_cen_z0.75.txt",
        "smhm_med_cen_z1.25.txt",
        "smhm_med_cen_z2.0.txt",
    ]
    um_smhm_sat_zname = [
        "smhm_med_sat_z0.1.txt",
        "smhm_med_sat_z0.35.txt",
        "smhm_med_sat_z0.75.txt",
        "smhm_med_sat_z1.25.txt",
        "smhm_med_sat_z2.0.txt",
    ]

    n_z_bins = len(zbins)
    fig_width = 7.1
    fig_height = 3.2
    fig, ax = plt.subplots(
        1,
        3,
        figsize=(fig_width, fig_height),
        constrained_layout=True,
        gridspec_kw={"wspace": 0},
    )

    ax[0].set_title("all")
    ax[1].set_title("centrals")
    ax[2].set_title("satellites")

    for zbin in range(n_z_bins):
        z_min = zbins[zbin][0]
        z_max = zbins[zbin][1]
        z_med = str(np.median(zbins[zbin]))

        (
            lgmp_bin_centers,
            median_logsm_obs,
            median_logsm_obs_cen_in_situ,
            median_logsm_obs_cen,
            median_logsm_obs_sat_in_situ,
            median_logsm_obs_sat,
        ) = mc_median_smhm(
            ran_key,
            param_collection,
            z_min,
            z_max,
            ssp_data,
            tcurves,
            lgmp_min=lgmp_min,
            lgmp_sub_min=lgmp_min,
            lgmp_max=lgmp_max,
            sky_area_degsq=sky_area_degsq,
            d_mh=d_mh,
        )

        # cen+sat
        ax[0].plot(
            lgmp_bin_centers,
            median_logsm_obs,
            label=r"$z = $" + z_med,
            color=COLORS_Z[zbin],
            lw=1.5,
            alpha=alpha,
        )
        um_smhm = ascii.read(um_drn + "/" + um_smhm_zname[zbin])
        ax[0].plot(
            um_smhm["Log10(Mpeak/Msun)"],
            um_smhm["Log10(Median_SM/Msun)"],
            color=COLORS_Z[zbin],
            lw=1.0,
            ls="--",
            alpha=alpha,
        )

        # cen
        ax[1].plot(
            lgmp_bin_centers,
            median_logsm_obs_cen,
            color=COLORS_Z[zbin],
            lw=1.5,
            alpha=alpha,
        )
        um_smhm_cen = ascii.read(um_drn + "/" + um_smhm_cen_zname[zbin])
        ax[1].plot(
            um_smhm_cen["Log10(Mpeak/Msun)"],
            um_smhm_cen["Log10(Median_SM/Msun)"],
            color=COLORS_Z[zbin],
            lw=1.0,
            ls="--",
            alpha=alpha,
        )

        # sat
        ax[2].plot(
            lgmp_bin_centers,
            median_logsm_obs_sat,
            color=COLORS_Z[zbin],
            lw=1.5,
            alpha=alpha,
        )
        um_smhm_sat = ascii.read(um_drn + "/" + um_smhm_sat_zname[zbin])
        ax[2].plot(
            um_smhm_sat["Log10(Mpeak/Msun)"],
            um_smhm_sat["Log10(Median_SM/Msun)"],
            color=COLORS_Z[zbin],
            lw=1.0,
            ls="--",
            alpha=alpha,
        )

    for i in range(0, 3):
        ax[i].set_xlim(lgmp_min, lgmp_max)
        ax[i].set_ylim(LOGSM_OBS_MIN, LOGSM_OBS_MAX)
        ax[i].set_xticks([11, 12, 13, 14, 15])

        ax[i].tick_params(
            which="major",
            direction="in",
            top=True,
            right=True,
            length=6,
            width=1,
            labelsize=labelsize,
        )

        ax[i].minorticks_on()
        ax[i].tick_params(
            which="minor",
            direction="in",
            top=True,
            right=True,
            length=3,
            width=0.8,
            labelsize=labelsize,
        )

        ax[i].set_xlabel(r"log$_{10}$ (M$_{h}$ [M$_{\odot}$])", fontsize=fontsize)

    ax[0].set_ylabel(r"log$_{10}$ (M$_{*}$ [M$_{\odot}$])", fontsize=fontsize)

    fig.get_layout_engine().set(rect=[0, 0, 1, 0.94])
    handles, labels = ax[0].get_legend_handles_labels()
    diffsky_handle = Line2D([], [], linestyle="solid", color="gray", label="cen+sat")
    um_handle = Line2D([], [], linestyle="--", color="gray", label="UMachine-DR1")

    leg1 = fig.legend(
        handles,
        labels,
        loc="outside upper center",
        ncol=len(labels),
        fontsize=labelsize,
        frameon=False,
        handlelength=1.5,
        handletextpad=0.4,
        columnspacing=1.0,
    )
    fig.add_artist(leg1)

    fig.legend(
        [diffsky_handle, um_handle],
        ["diffsky", "UMachine-DR1"],
        loc="outside upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=2,
        fontsize=labelsize,
        frameon=False,
        handlelength=1.5,
        handletextpad=0.4,
        columnspacing=1.0,
    )

    fig.savefig(
        savedir + "/" + run_label + "mc_smhm_med_cen_sat.png",
        dpi=400,
    )

    if plt_show:
        plt.show()
    plt.close()


def plot_smhm_ratio_cen_sat(
    ran_key,
    param_collection,
    num_halos,
    ssp_data,
    tcurves,
    run_label,
    savedir,
    um_drn,
    lgmp_min=10.5,
    lgmp_max=15.0,
    plt_show=True,
):
    zbins = np.array(
        [
            [0.05, 0.15],
            [0.30, 0.40],
            [0.70, 0.80],
            [1.20, 1.30],
            [1.95, 2.05],
        ]
    )
    um_smhm_zname = [
        "smhm_med_z0.1.txt",
        "smhm_med_z0.35.txt",
        "smhm_med_z0.75.txt",
        "smhm_med_z1.25.txt",
        "smhm_med_z2.0.txt",
    ]
    um_smhm_cen_zname = [
        "smhm_med_cen_z0.1.txt",
        "smhm_med_cen_z0.35.txt",
        "smhm_med_cen_z0.75.txt",
        "smhm_med_cen_z1.25.txt",
        "smhm_med_cen_z2.0.txt",
    ]
    um_smhm_sat_zname = [
        "smhm_med_sat_z0.1.txt",
        "smhm_med_sat_z0.35.txt",
        "smhm_med_sat_z0.75.txt",
        "smhm_med_sat_z1.25.txt",
        "smhm_med_sat_z2.0.txt",
    ]

    n_z_bins = len(zbins)
    fig_width = 7.1
    fig_height = 3.2
    fig, ax = plt.subplots(
        1,
        3,
        figsize=(fig_width, fig_height),
        constrained_layout=True,
        gridspec_kw={"wspace": 0},
    )

    ax[0].set_title("all")
    ax[1].set_title("centrals")
    ax[2].set_title("satellites")

    for zbin in range(n_z_bins):
        z_min = zbins[zbin][0]
        z_max = zbins[zbin][1]
        z_med = str(np.median(zbins[zbin]))

        (
            logmp_bin_centers,
            logsm_surv_weighted_median,
            logsm_surv_weighted_scatter,
            logsm_obs_weighted_median_cen_in_situ,
            logsm_surv_weighted_median_cen,
            logsm_obs_weighted_median_sat_in_situ,
            logsm_surv_weighted_median_sat,
            ex_situ_frac_median,
        ) = median_smhm_and_exsitu_frac(
            ran_key,
            param_collection,
            z_min,
            z_max,
            num_halos,
            ssp_data,
            tcurves,
            lgmp_min=lgmp_min,
            lgmp_max=lgmp_max,
        )

        # cen+sat
        ax[0].plot(
            logmp_bin_centers,
            logsm_surv_weighted_median - logmp_bin_centers,
            label=r"$z = $" + z_med,
            color=COLORS_Z[zbin],
            lw=1.5,
            alpha=alpha,
        )
        um_smhm = ascii.read(um_drn + "/" + um_smhm_zname[zbin])
        ax[0].plot(
            um_smhm["Log10(Mpeak/Msun)"],
            um_smhm["Log10(Median_SM/Mpeak)"],
            color=COLORS_Z[zbin],
            lw=1.0,
            ls="--",
            alpha=alpha,
        )

        # cen
        ax[1].plot(
            logmp_bin_centers,
            logsm_surv_weighted_median_cen - logmp_bin_centers,
            color=COLORS_Z[zbin],
            lw=1.5,
            alpha=alpha,
        )
        um_smhm_cen = ascii.read(um_drn + "/" + um_smhm_cen_zname[zbin])
        ax[1].plot(
            um_smhm_cen["Log10(Mpeak/Msun)"],
            um_smhm_cen["Log10(Median_SM/Mpeak)"],
            color=COLORS_Z[zbin],
            lw=1.0,
            ls="--",
            alpha=alpha,
        )

        # sat
        ax[2].plot(
            logmp_bin_centers,
            logsm_surv_weighted_median_sat - logmp_bin_centers,
            color=COLORS_Z[zbin],
            lw=1.5,
            alpha=alpha,
        )
        um_smhm_sat = ascii.read(um_drn + "/" + um_smhm_sat_zname[zbin])
        ax[2].plot(
            um_smhm_sat["Log10(Mpeak/Msun)"],
            um_smhm_sat["Log10(Median_SM/Mpeak)"],
            color=COLORS_Z[zbin],
            lw=1.0,
            ls="--",
            alpha=alpha,
        )

    for i in range(0, 3):
        ax[i].set_xlim(lgmp_min, lgmp_max)
        ax[i].set_ylim(-3.2, -1.2)

        ax[i].tick_params(
            which="major",
            direction="in",
            top=True,
            right=True,
            length=6,
            width=1,
            labelsize=labelsize,
        )

        ax[i].minorticks_on()
        ax[i].tick_params(
            which="minor",
            direction="in",
            top=True,
            right=True,
            length=3,
            width=0.8,
            labelsize=labelsize,
        )

        ax[i].set_xlabel(r"log$_{10}$ (M$_{h}$ [M$_{\odot}$])", fontsize=fontsize)

    ax[0].set_ylabel(r"log$_{10}$ (M$_{*}$ / M$_{h}$)", fontsize=fontsize)

    fig.get_layout_engine().set(rect=[0, 0, 1, 0.94])
    handles, labels = ax[0].get_legend_handles_labels()
    diffsky_handle = Line2D([], [], linestyle="solid", color="gray", label="cen+sat")
    um_handle = Line2D([], [], linestyle="--", color="gray", label="UMachine-DR1")

    leg1 = fig.legend(
        handles,
        labels,
        loc="outside upper center",
        ncol=len(labels),
        fontsize=labelsize,
        frameon=False,
        handlelength=1.5,
        handletextpad=0.4,
        columnspacing=1.0,
    )
    fig.add_artist(leg1)

    fig.legend(
        [diffsky_handle, um_handle],
        ["diffsky", "UMachine-DR1"],
        loc="outside upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=2,
        fontsize=labelsize,
        frameon=False,
        handlelength=1.5,
        handletextpad=0.4,
        columnspacing=1.0,
    )

    fig.savefig(
        savedir + "/" + run_label + "_smhm_med_cen_sat_ratio.png",
        dpi=400,
    )

    if plt_show:
        plt.show()
    plt.close()
