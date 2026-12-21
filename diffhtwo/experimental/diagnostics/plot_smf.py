import matplotlib.pyplot as plt
import numpy as np
from astropy.io import ascii
from diffsky.utils.sfh_utils import logsm_surv_obs_galpop

from ..defaults import DEFAULT_COSMOLOGY
from ..kernels.lc_phot_kern import multiband_lc_phot_kern
from ..lc_utils import zbin_vol
from .plot_utils import get_n_colors

plt.rc("font", family="serif", serif=["Times New Roman"])
plt.rcParams["mathtext.fontset"] = "stix"


def plot_smf(
    ran_key,
    param_collection,
    ssp_data,
    tcurves,
    num_halos,
    run_label,
    savedir,
    smfs_drn,
    lgmp_min=10.0,
    lgmp_max=15.0,
    lgsm_min=8.0,
    lgsm_max=12.0,
    d_sm=0.2,
    mc_merge=1,
    cosmo_params=DEFAULT_COSMOLOGY,
    plt_show=True,
):
    lgsm_bins = np.arange(lgsm_min, lgsm_max + d_sm, d_sm)
    lgsm_bin_centers = (lgsm_bins[:-1] + lgsm_bins[1:]) / 2

    uds_smfs = [ascii.read(f"{smfs_drn}/uds_SMF_z{z}.dat") for z in range(1, 10)]
    z_bins = [(float(smf["zlow"][0]), float(smf["zupp"][0])) for smf in uds_smfs]

    phi_zbins = {"surv": [], "formed": []}
    for zlo, zhi in z_bins:
        (
            lc_data,
            phot_data,
            gal_weight,
            phot_randoms,
            merging_randoms,
        ) = multiband_lc_phot_kern(
            ran_key,
            param_collection,
            zlo,
            zhi,
            num_halos,
            ssp_data,
            tcurves,
            lgmp_min=lgmp_min,
            lgmp_max=lgmp_max,
            mc_merge=mc_merge,
        )
        unmerged = phot_data.p_merge < 0.5
        lgsm_formed = phot_data.logsm_obs
        lgsm_surv = logsm_surv_obs_galpop(
            phot_data.t_table, phot_data.sfh_table, lc_data.t_obs, lgsm_formed
        )

        vol_mpc3 = zbin_vol(lc_data.sky_area_degsq, zlo, zhi, cosmo_params)
        weight = lc_data.halo_weight * (1 / vol_mpc3) * (1 / d_sm)
        for sm_label, lgsm in (("surv", lgsm_surv), ("formed", lgsm_formed)):
            phi, _ = np.histogram(
                lgsm[unmerged], weights=weight[unmerged], bins=lgsm_bins
            )
            phi_zbins[sm_label].append(phi)

    for sm_label, phis in phi_zbins.items():
        fig, ax = plt.subplots(1, figsize=(3.46, 3.46), constrained_layout=True)
        labelsize = 10
        ms = 1
        alpha = 0.5
        lw = 0.5
        el = 1
        colors = get_n_colors(10)
        d_shift_dex = 0.5

        for z in range(1, 10):
            shift_dex = (9 - z) * d_shift_dex
            uds_SMF_zx = uds_smfs[z - 1]
            zlo, zhi = z_bins[z - 1]

            ax.errorbar(
                uds_SMF_zx["lmass"],
                uds_SMF_zx["lphi"] + shift_dex,
                yerr=[uds_SMF_zx["lphi_errlow"], uds_SMF_zx["lphi_errupp"]],
                c=colors[z],
                marker="o",
                markersize=ms,
                alpha=alpha,
                capsize=0,
                elinewidth=el / 2,
                lw=lw,
                # label=str(uds_SMF_zx["zlow"][0])
                # + " < z \u2264 "
                # + str(uds_SMF_zx["zupp"][0]),
            )

            ax.plot(
                lgsm_bin_centers,
                np.log10(phis[z - 1]) + shift_dex,
                color=colors[z],
                label=f"{zlo} < z < {zhi}",
            )

        ax.annotate(
            "",
            xy=(0.93, 0.94),
            xytext=(0.93, 0.70),
            xycoords="axes fraction",
            arrowprops=dict(arrowstyle="->", lw=0.75, color="k"),
        )
        ax.text(
            0.89,
            0.82,
            f"shift by\n+{d_shift_dex} dex",
            transform=ax.transAxes,
            ha="right",
            va="center",
            fontsize=6,
        )

        ax.set_ylim(-6.0, 2.8)
        ax.set_xlim(lgsm_min, lgsm_max)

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
        ax.legend(fontsize=6, loc="lower left")

        ax.set_title(f"{sm_label} stellar mass", fontsize=labelsize)
        ax.set_xlabel(r"log$_{10}$ (M$_{*}$ [M$_{\odot}$])", fontsize=labelsize)
        ax.set_ylabel("log$_{10}($\u03d5 [Mpc$^{-3}$ dex$^{-1}$])", fontsize=labelsize)

        fig.savefig(
            savedir + "/" + run_label + "_smf_" + sm_label + ".png",
            dpi=400,
        )
        if plt_show:
            plt.show()
            plt.close()
