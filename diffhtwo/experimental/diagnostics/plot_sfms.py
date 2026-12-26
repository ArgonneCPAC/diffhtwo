import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import gaussian_filter1d

from diffhtwo.experimental.defaults import COSMO

from ..kernels.lc_phot_kern import multiband_lc_phot_kern
from ..kernels.sfh_utils import get_logsfr_tau
from ..tab_blue_orange_cmap import make_cmap

# from ..utils import weighted_percentiles
from .plot_utils import make_thresholded_reduce_C_function, percentile_norm

cmap = make_cmap()

plt.rc("font", family="serif", serif=["Times New Roman"])


pantone_colors = [
    "#2D3142",  # deep indigo (Pantone Graphite-ish)
    "#4F5D75",  # blue fog
    "#BB5A81",  # radiant orchid
    "#EF8354",  # coral
    "#F4D06F",  # buttercup gold
]

pantone_cmap = LinearSegmentedColormap.from_list("pantone_dusk", pantone_colors, N=256)

calm_colors = [
    "#1B3A4B",  # deep slate blue
    "#3E6680",  # muted steel blue
    "#7DA6A0",  # sage teal
    "#B8CFC1",  # soft sage
    "#EAE3D2",  # warm sand
]

calm_cmap = LinearSegmentedColormap.from_list("calm_sage", calm_colors, N=256)


# def _get_logsfr_obs_weighted_mean(logsm_obs, logsfr_obs, gal_weight):
#     logsm_bins = np.arange(logsm_obs.min(), logsm_obs.max() + 0.25, 0.25)
#     logsm_bin_centers = (logsm_bins[:-1] + logsm_bins[1:]) / 2

#     logsfr_obs_weighted_mean = []
#     for b in range(0, len(logsm_bins) - 1):
#         in_bin = (logsm_obs > logsm_bins[b]) & (logsm_obs <= logsm_bins[b + 1])
#         logsfr_obs_weighted_mean.append(
#             np.nansum(logsfr_obs[in_bin] * gal_weight[in_bin])
#             / np.nansum(gal_weight[in_bin])
#         )
#     logsfr_obs_weighted_mean = np.array(logsfr_obs_weighted_mean)

#     return logsm_bin_centers, logsfr_obs_weighted_mean


# def _get_logsfr_obs_weighted_median(logm_obs, logsfr_obs, gal_weight, t_obs, t_q):
#     sf = t_q > t_obs

#     logm_bins = np.arange(logm_obs.min(), logm_obs.max() + 0.25, 0.25)
#     logm_bin_centers = (logm_bins[:-1] + logm_bins[1:]) / 2

#     logsfr_obs_weighted_median = []
#     for b in range(0, len(logm_bins) - 1):
#         in_bin = (logm_obs > logm_bins[b]) & (logm_obs <= logm_bins[b + 1])
#         sel = in_bin & sf

#         if sel.sum() > 0:
#             l16, median, u84 = weighted_percentiles(logsfr_obs[sel], gal_weight[sel])
#             logsfr_obs_weighted_median.append(median)
#         else:
#             logsfr_obs_weighted_median.append(np.nan)

#     logsfr_obs_weighted_median = np.array(logsfr_obs_weighted_median)


#     return logm_bin_centers, logsfr_obs_weighted_median


def _quench_line(lgsm, z):
    t_obs = COSMO.age(z).to("yr").value
    lgsfr = lgsm + np.log10(0.2 / t_obs)
    return lgsfr


def _get_logsfr_weighted_mode(logsm_bins, logsm, logsfr, weight, d_sfr=0.05, sig=0.1):
    """Ridge line: peak of the weighted logsfr histogram in each logsm bin,
    smoothed by sig dex. NaN for bins with less than 50 galaxies."""
    logsfr_bins = np.arange(-4, 4 + d_sfr, d_sfr)
    logsfr_bin_centers = (logsfr_bins[:-1] + logsfr_bins[1:]) / 2

    logsfr_weighted_mode = []
    for b in range(0, len(logsm_bins) - 1):
        in_bin = (logsm > logsm_bins[b]) & (logsm <= logsm_bins[b + 1])

        if in_bin.sum() > 50:
            hist, _ = np.histogram(logsfr[in_bin], logsfr_bins, weights=weight[in_bin])
            hist = gaussian_filter1d(hist, sig / d_sfr)
            logsfr_weighted_mode.append(logsfr_bin_centers[np.argmax(hist)])
        else:
            logsfr_weighted_mode.append(np.nan)

    return np.array(logsfr_weighted_mode)


def plot_sfms_hexbin(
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
    xlim=(8, 12),
    ylim=(-3, 2),
    plt_show=True,
):
    xlim_halo = (lgmp_min, 13.2)

    n_z_bins = len(zbins)
    subplots_kw = dict(
        figsize=(7.1, 4.1),
        constrained_layout=True,
        gridspec_kw={"wspace": 0, "hspace": 0},
    )
    fig_sm, ax_sm = plt.subplots(2, 4, **subplots_kw)
    fig_halo, ax_halo = plt.subplots(2, 4, **subplots_kw)
    # row 0: stellar mass figure, row 1: halo mass figure
    ax = np.stack([ax_sm.flatten(), ax_halo.flatten()])

    labelsize = 9
    fontsize = 10
    logsm_arr = np.arange(8, 12, 0.1)
    logsm_bins = np.arange(8, 12.25, 0.25)
    logsm_bin_centers = (logsm_bins[:-1] + logsm_bins[1:]) / 2
    gridsize = (70, 60)

    hb_sm_row, hb_halo_row = [], []

    for zbin in range(n_z_bins):
        z_min, z_max = zbins[zbin][0], zbins[zbin][1]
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

        logsfr_100Myr = get_logsfr_tau(phot_data, lc_data, ssp_data)
        logsm_surv = phot_data.logsm_surv
        logmp_obs = lc_data.logmp_obs
        p_merge = phot_data.p_merge

        unmerged = p_merge < 0.5

        reduce_C_function = make_thresholded_reduce_C_function(
            gal_weight[unmerged], threshold=1e-6
        )

        z_med = np.median(zbins[zbin])
        logsfms_leja22 = get_leja22_sfms_at_z(z_med, logsm_arr)
        ax[0, zbin].set_title(r"$z = $" + str(z_med))
        ax[1, zbin].set_title(r"$z = $" + str(z_med))

        # -- row 0: SFR vs stellar mass --
        hb_sm = ax[0, zbin].hexbin(
            logsm_surv[unmerged],
            logsfr_100Myr[unmerged],
            C=gal_weight[unmerged],
            reduce_C_function=reduce_C_function,
            cmap=cmap,
            gridsize=gridsize,
            extent=(xlim[0], xlim[1], ylim[0], ylim[1]),
        )
        hb_sm_row.append(hb_sm)

        # Leja+22 is only calibrated to z~3
        if z_med <= 3:
            ax[0, zbin].plot(
                logsm_arr,
                logsfms_leja22,
                c="black",
                alpha=0.8,
                ls="--",
                lw=1.5,
                label="Leja+22 SFMS",
            )

        ax[0, zbin].plot(
            logsm_arr,
            _quench_line(logsm_arr, np.median((z_min, z_max))),
            c="#FF073A",
            alpha=0.8,
            ls="--",
            lw=1.5,
            label=r"ssfr = 0.2/t$_{obs}$",
        )
        ax[0, zbin].set_xlim(xlim)
        ax[0, zbin].set_ylim(ylim)
        ax[0, zbin].set_xticks([8, 9, 10, 11, 12])
        ax[0, zbin].set_yticks([-2, -1, 0, 1, 2])
        ax[0, zbin].set_xlabel(r"log$_{10}$ (M$_{*}$ [M$_{\odot}$])", fontsize=fontsize)

        # ridge line of star-forming galaxies, i.e. above the quench line
        sf = unmerged & (logsfr_100Myr > _quench_line(logsm_surv, z_med))
        logsfr_weighted_mode = _get_logsfr_weighted_mode(
            logsm_bins, logsm_surv[sf], logsfr_100Myr[sf], gal_weight[sf]
        )
        ax[0, zbin].plot(
            logsm_bin_centers,
            logsfr_weighted_mode,
            c="black",
            alpha=0.8,
            lw=1.5,
            label="SFMS ridge",
        )

        # -- row 1: SFR vs halo mass --
        hb_halo = ax[1, zbin].hexbin(
            logmp_obs[unmerged],
            logsfr_100Myr[unmerged],
            C=gal_weight[unmerged],
            reduce_C_function=reduce_C_function,
            cmap=cmap,
            gridsize=gridsize,
            extent=(xlim_halo[0], xlim_halo[1], ylim[0], ylim[1]),
        )
        hb_halo_row.append(hb_halo)

        ax[1, zbin].set_ylim(ylim)
        ax[1, zbin].set_xticks(np.arange(xlim_halo[0], xlim_halo[1] + 1, 1))
        ax[1, zbin].set_xlim(xlim_halo)
        ax[1, zbin].set_yticks([-2, -1, 0, 1, 2])
        ax[1, zbin].set_xlabel(r"log$_{10}$ (M$_{h}$ [M$_{\odot}$])", fontsize=fontsize)

        for row in range(2):
            ax[row, zbin].set_ylabel(
                r"log$_{10}$ (SFR$_{100Myr}$ [M$_{\odot}$ yr$^{-1}$])",
                fontsize=fontsize,
            )
            ax[row, zbin].label_outer()
            ax[row, zbin].minorticks_on()
            ax[row, zbin].tick_params(
                which="major",
                direction="in",
                top=True,
                right=True,
                length=6,
                width=1,
                labelsize=labelsize,
            )
            ax[row, zbin].tick_params(
                which="minor",
                direction="in",
                top=True,
                right=True,
                length=3,
                width=0.8,
                labelsize=labelsize,
            )

    # compute shared per-row norm from the already-plotted data, then apply in place
    norm_sm = percentile_norm([h.get_array() for h in hb_sm_row], lo=0.01, hi=99)
    norm_halo = percentile_norm([h.get_array() for h in hb_halo_row], lo=0.01, hi=99)
    for h in hb_sm_row:
        h.set_norm(norm_sm)
    for h in hb_halo_row:
        h.set_norm(norm_halo)

    handles, labels = ax[0, 0].get_legend_handles_labels()
    fig_sm.legend(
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

    fig_sm.colorbar(hb_sm_row[-1], ax=ax_sm)
    fig_halo.colorbar(hb_halo_row[-1], ax=ax_halo)

    fig_sm.savefig(savedir + "/" + run_label + "_sfr_mstar_hexbin.png", dpi=600)
    fig_halo.savefig(savedir + "/" + run_label + "_sfr_mhalo_hexbin.png", dpi=600)

    if plt_show:
        plt.show()
    plt.close(fig_sm)
    plt.close(fig_halo)


a = np.array([0.03746, 0.3448, -0.1156])
b = np.array([0.9605, 0.04990, -0.05984])
c = np.array([0.2516, 1.118, -0.2006])
logMt = np.array([10.22, 0.3826, -0.04491])


def get_param_at_z(z, X):
    return X[0] + (X[1] * z) + (X[2] * (z**2))


def get_leja22_sfms_at_z(z, logM, a=a, b=b, c=c, logMt=logMt):
    a_z = get_param_at_z(z, a)
    b_z = get_param_at_z(z, b)
    c_z = get_param_at_z(z, c)
    logMt_z = get_param_at_z(z, logMt)

    logsfr_above_Mt = a_z * (logM - logMt_z) + c_z
    logsfr_below_Mt = b_z * (logM - logMt_z) + c_z

    logsfr_below_Mt[logM > logMt_z] = logsfr_above_Mt[logM > logMt_z]
    logsfr = logsfr_below_Mt

    return logsfr
