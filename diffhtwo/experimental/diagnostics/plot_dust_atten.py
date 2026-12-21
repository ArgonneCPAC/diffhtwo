""" """

import os

import numpy as np
from diffsky.sed_models.ou26.kernels.ssp_weight_kernels import calc_dust_ftrans_vmap
from diffsky.sed_models.ou26.scatter import DEFAULT_SCATTER_PARAMS
from matplotlib import cm
from matplotlib import lines as mlines
from matplotlib import pyplot as plt

MBLUE = "#1f77b4"
MRED = "#d62728"
HALPHA_AA = 6562.8
FIG_WIDTH = 7.1  # inches
PANEL_ASPECT = 0.7  # panel height / panel width


def plot_dust_atten_vs_wavelength(
    *,
    dustpop_params,
    z_obs=0.0,
    logssfr_list=(-9.5, -11.5),
    lg_age_gyr_list=(-3.0, -1.0, 0.0),
    drn_out="",
    model_nickname="default",
):
    """Plot the λ-dependence of the mean dust attenuation for galaxies of
    different stellar mass, with one row of panels per stellar-population age
    and one column per specific star-formation rate.

    Parameters
    ----------
    dustpop_params : namedtuple
        param_collection.spspop_params.dustpop_params

    z_obs : float
        Redshift of the galaxy population to plot

    logssfr_list : sequence of floats
        log10 sSFR [1/yr] of each panel. Default: star-forming and quenched

    lg_age_gyr_list : sequence of floats
        log10 age [Gyr] of the stellar population of each row. Only Av depends
        on age: populations younger than about 3 Myr get the young-star Av
        boost, which fades by about 100 Myr. Default: 1 Myr (boosted),
        100 Myr and 1 Gyr

    drn_out : string
        Output directory to store plots

    model_nickname : string
        Becomes part of the output filename of the plot

    """
    if drn_out != "":
        os.makedirs(drn_out, exist_ok=True)

    ngals = 100
    wave_aa = np.linspace(1_000, 9_000, 2_000)
    logsmarr = np.linspace(8, 12, ngals)
    colors = cm.coolwarm(np.linspace(0, 1, ngals))  # blue first

    n_rows, n_cols = len(lg_age_gyr_list), len(logssfr_list)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        sharex=True,
        sharey=True,
        figsize=(FIG_WIDTH, FIG_WIDTH / n_cols * PANEL_ASPECT * n_rows),
        squeeze=False,
        layout="constrained",
    )
    for col, logssfr in enumerate(logssfr_list):
        # diffsky's galaxy x wavelength vmap of the dust kernel, as used in
        # the photometry kernels. Only the noise-free transmission is plotted.
        # The random draws and scatter parameters enter only the noisy outputs,
        # so the dummy values below are required arguments that do not affect
        # the plot.
        ones = np.ones(ngals)
        dummy_uran = 0.5 * ones
        dummy_scatter_params = DEFAULT_SCATTER_PARAMS
        ftrans, __, __, __ = calc_dust_ftrans_vmap(
            dustpop_params,
            np.tile(wave_aa, (ngals, 1)),
            logsmarr,
            logssfr * ones,
            z_obs * ones,
            np.asarray(lg_age_gyr_list, dtype=float),
            dummy_uran,  # random_draw_av
            dummy_uran,  # random_draw_delta
            dummy_uran,  # random_draw_funo
            dummy_scatter_params,
        )
        # shape (n_mass, n_wave, n_age)
        a_lambda = -2.5 * np.log10(np.asarray(ftrans))
        for row, lg_age_gyr in enumerate(lg_age_gyr_list):
            ax = axes[row, col]
            for i in range(ngals):
                ax.plot(wave_aa, a_lambda[i, :, row], color=colors[i], lw=0.8)

            ax.axvline(HALPHA_AA, ls=":", color="k")
            ax.text(
                HALPHA_AA,
                0.97,
                r"H$\alpha$",
                transform=ax.get_xaxis_transform(),
                ha="right",
                va="top",
            )
            if lg_age_gyr < 0:
                age_label = rf"{10 ** (lg_age_gyr + 3):.3g}\,{{\rm Myr}}"
            else:
                age_label = rf"{10 ** lg_age_gyr:.3g}\,{{\rm Gyr}}"
            ax.text(
                0.97,
                0.85,
                rf"${{\rm age}}={age_label}$",
                transform=ax.transAxes,
                ha="right",
                va="top",
                bbox=dict(facecolor="white", edgecolor="none", pad=1),
            )
        axes[0, col].set_title(rf"$\log_{{10}}{{\rm sSFR}}={logssfr:.1f}$")

    for ax in axes[-1, :]:
        ax.set_xlim(wave_aa.min(), wave_aa.max())
        ax.set_xlabel(r"$\lambda_{\rm rest}\ {\rm [\AA]}$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$A_{\lambda}\ [{\rm mag}]$")

    axes[0, 0].set_ylim(bottom=0)
    fig.suptitle(rf"$z={z_obs:.1f}$")
    red_line = mlines.Line2D([], [], c=MRED, label=r"$M_{\star}=10^{12}M_{\odot}$")
    blue_line = mlines.Line2D([], [], c=MBLUE, label=r"$M_{\star}=10^{8}M_{\odot}$")
    axes[0, -1].legend(handles=[red_line, blue_line])

    bnout = f"{model_nickname}_dust_atten_vs_wavelength_z={z_obs:.1f}.png"
    fnout = os.path.join(drn_out, bnout)
    fig.savefig(fnout, dpi=200)
    plt.close(fig)
    return fnout
