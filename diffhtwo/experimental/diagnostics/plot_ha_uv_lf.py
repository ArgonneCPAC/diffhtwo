import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from dsps.cosmology.defaults import DEFAULT_COSMOLOGY

from ..data_loaders.load_minerva import get_minerva_halpha
from ..kernels.lc_photline_kern import mc_photline_kern_merging_wrapper
from ..kernels.line_dustfree import linelum_gal_dustfree
from ..kernels.N_line import N_linelum2
from ..kernels.uv_luminosity import compute_M_UV_from_L_UV
from ..lc_utils import zbin_vol
from ..lightcone_generators import generate_lc_data
from ..tab_blue_orange_cmap import make_cmap
from .plot_phot import minerva_colors

cmap = make_cmap()
plt.rc("font", family="serif", serif=["Times New Roman"])


COLORS_Z = ["#2d0b52", "#0491a1", "#a1d661", "#ee6920", "#8a0f17"]

LOGHUV_MIN, LOGHUV_MAX = -3.5, -0.5
LOGMP_OBS_MIN, LOGMP_OBS_MAX = 10.0, 13.0
LOGSM_OBS_MIN, LOGSM_OBS_MAX = 7.0, 12.5


def plot_ha_uv_lf(
    ran_key,
    halpha_drn,
    bouwens21_drn,
    param_collection,
    ssp_data_ha,
    halpha_wave_aa,
    ssp_data_uv,
    tcurves,
    run_label,
    savedir,
    num_halos=150,
    lgmp_min=10.0,
    lgmp_max=15.0,
    n_z_phot_table=30,
    lc_sky_area_degsq=100,
    bin_width=0.5,
    cosmo_params=DEFAULT_COSMOLOGY,
    mc_merge=1,
    plt_show=True,
):
    fig, (ax_ha, ax_uv) = plt.subplots(
        1, 2, figsize=(7.1, 4.2), constrained_layout=True
    )
    fig.get_layout_engine().set(rect=(0, 0, 1, 1.0))

    # Halpha
    line_wave_table = jnp.array([halpha_wave_aa])
    minerva_halpha = get_minerva_halpha(
        halpha_drn,
        ran_key,
        ssp_data_ha,
        num_halos=num_halos,
        lgmp_min=lgmp_min,
        lgmp_max=lgmp_max,
    )
    n_z_bins = len(minerva_halpha)

    legendsize = 7
    labelsize = 11
    shift_dex = 0.0
    colors = minerva_colors(n_z_bins)
    for i, z in enumerate(reversed(range(n_z_bins))):
        z_data = minerva_halpha[z]
        z_label = (
            f"{round(float(z_data.z_min), 2):g} < z < {round(float(z_data.z_max), 2):g}"
        )
        label = type(z_data.lf_data).__name__ + ": " + z_label

        N_model = N_linelum2(ran_key, line_wave_table, z_data, param_collection)
        n_model = N_model / z_data.lc_data.lc_tot_vol_mpc3
        n_data = z_data.lf_data.N_data / z_data.data_vol_mpc3
        ha_bin_centers = ((z_data.lf_data.bin_lo + z_data.lf_data.bin_hi) / 2).squeeze()

        ax_ha.scatter(
            ha_bin_centers,
            n_data * 10**shift_dex,
            color=colors[z],
            marker="s",
            s=8,
        )
        ax_ha.plot(
            ha_bin_centers,
            n_model * 10**shift_dex,
            color=colors[z],
            lw=1.5,
            label=label,
        )
        shift_dex += 0.2 * 1.25**i

    handles, labels = ax_ha.get_legend_handles_labels()
    ax_ha.legend(
        handles[::-1],
        labels[::-1],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        frameon=False,
        ncol=2,
        fontsize=legendsize,
    )
    ax_ha.set_yscale("log")
    ax_ha.set_ylim(10**-5.5, 10**1.0)
    ax_ha.set_xlim(38.0, 44.3)
    ax_ha.annotate(
        "",
        xy=(0.9, 0.94),
        xytext=(0.9, 0.8),
        xycoords="axes fraction",
        arrowprops=dict(arrowstyle="->", lw=0.75, color="k"),
    )
    ax_ha.text(
        0.86,
        0.87,
        "shift by\n arb. dex",
        transform=ax_ha.transAxes,
        ha="right",
        va="center",
        fontsize=legendsize,
    )
    ax_ha.set_xlabel("log$_{10}$ (L$_{Hα}$ [erg/s])", fontsize=labelsize)
    ax_ha.set_ylabel(r"$\phi$ [Mpc$^{-3}$]", fontsize=labelsize)

    # UV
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

    line_wave_table_uv = jnp.array(ssp_data_uv.ssp_emline_wave)
    dustfree_linelum_gal, dustfree_phot_data = linelum_gal_dustfree(
        ran_key,
        lc_data,
        ssp_data_uv,
        line_wave_table_uv,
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

    phot_data, phot_randoms, photline_data = mc_photline_kern_merging_wrapper(
        ran_key,
        param_collection,
        lc_data,
        line_wave_table_uv,
        mc_merge=mc_merge,
    )
    M_uv = compute_M_UV_from_L_UV(photline_data.linelum_gal[:, 0])
    unmerged = phot_data.p_merge < 0.5

    colors = minerva_colors(n_zbins)
    bin_edges = np.arange(-23, -15, bin_width)
    uv_bin_centers = 0.5 * (bin_edges[1:] + bin_edges[:-1])

    for i, zbin in enumerate(reversed(range(n_zbins))):
        shift = 10 ** (0.5 * i)
        bouwens_uvlf = np.loadtxt(f"{bouwens21_drn}/uvlf_z{int(z_centers[zbin])}.txt")
        ax_uv.errorbar(
            bouwens_uvlf[:, 0],
            bouwens_uvlf[:, 1] * shift,
            bouwens_uvlf[:, 2] * shift,
            color=colors[zbin],
            fmt="s",
            alpha=0.8,
            ms=4,
        )

        z_lo, z_hi = zbin_edges[zbin], zbin_edges[zbin + 1]
        z_mask = (lc_data.z_obs > z_lo) & (lc_data.z_obs < z_hi)
        norm = 1 / (
            zbin_vol(lc_data.sky_area_degsq, z_lo, z_hi, cosmo_params) * bin_width
        )

        msk = dustfree_unmerged & z_mask
        dustfree_phi, _ = np.histogram(
            dustfree_M_uv[msk], weights=gal_weight[msk] * norm, bins=bin_edges
        )
        ax_uv.plot(
            uv_bin_centers, dustfree_phi * shift, color=colors[zbin], alpha=0.3, ls="--"
        )

        msk = unmerged & z_mask
        phi, _ = np.histogram(M_uv[msk], weights=gal_weight[msk] * norm, bins=bin_edges)
        ax_uv.plot(
            uv_bin_centers,
            phi * shift,
            color=colors[zbin],
            alpha=0.8,
            label=f"z={np.median([z_lo, z_hi])}",
        )

    ax_uv.set_yscale("log")
    ax_uv.set_ylim(1e-6, 5e0)
    ax_uv.set_xlim(-16, -23)
    ax_uv.annotate(
        "",
        xy=(0.9, 0.94),
        xytext=(0.9, 0.8),
        xycoords="axes fraction",
        arrowprops=dict(arrowstyle="->", lw=0.75, color="k"),
    )
    ax_uv.text(
        0.86,
        0.87,
        "shift by\n arb. dex",
        transform=ax_uv.transAxes,
        ha="right",
        va="center",
        fontsize=legendsize,
    )

    handles, labels = ax_uv.get_legend_handles_labels()
    handles, labels = handles[::-1], labels[::-1]
    handle_bouwens21 = ax_uv.errorbar(
        [],
        [],
        yerr=[[0.2], [0.2]],
        fmt="s",
        color="k",
        markersize=6,
        linestyle="none",
        lw=1,
    )
    handle_dustfree = ax_uv.plot([], [], color="k", ls="--", alpha=0.6)[0]
    ax_uv.legend(
        handles + [handle_bouwens21, handle_dustfree],
        labels + ["Bouwens+21", "Dust-free"],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        frameon=False,
        ncol=4,
        fontsize=legendsize,
    )
    ax_uv.set_xlabel(r"M$_{UV, 1600\AA}$ [AB]", fontsize=labelsize)
    ax_uv.set_ylabel(r"$\phi$ [mag$^{-1}$ Mpc$^{-3}$]", fontsize=labelsize)

    for ax in (ax_ha, ax_uv):
        ax.minorticks_on()
        ax.tick_params(
            which="major",
            direction="in",
            top=True,
            right=True,
            length=6,
            width=1,
            labelsize=10,
        )
        ax.tick_params(
            which="minor",
            direction="in",
            top=True,
            right=True,
            length=3,
            width=0.8,
            labelsize=10,
        )

    fig.savefig(f"{savedir}/{run_label}_halpha_uv_LF_minerva.png", dpi=400)
    if plt_show:
        plt.show()
    plt.close()
