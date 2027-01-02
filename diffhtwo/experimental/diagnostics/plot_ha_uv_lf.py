"""Halpha and UV LF figures, with one redshift bin per panel"""
from collections import namedtuple

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import ascii
from diffsky import diffndhist_lomem
from dsps.cosmology.defaults import DEFAULT_COSMOLOGY

from ..data_loaders.load_hizels import LOG_LHA_HALO_LIMIT, LOGHA_FLUX_LIMIT
from ..data_loaders.load_lit_lfs import (
    SUN24_COSMOLOGY,
    LitLF,
    load_covelopaz25_halpha_lf,
    load_hizels_halpha_lf,
    load_martis26_halpha_lf,
    load_uvlf,
    load_uvlf_schechter,
)
from ..data_loaders.load_uv import BOUWENS21_UVLF_data, Uvlf, UVLF_data
from ..data_loaders.space_utils import Lf
from ..kernels.lc_photline_kern import mc_photline_kern_merging_wrapper
from ..kernels.line_dustfree import linelum_gal_dustfree
from ..kernels.line_kern import get_lf_from_linelum
from ..kernels.N_line import N_UV, N_linelum
from ..kernels.uv_luminosity import compute_M_UV_from_L_UV
from ..lc_utils import zbin_vol
from ..lightcone_generators import generate_lc_data
from .plot_phot import minerva_colors

plt.rc("font", family="serif", serif=["Times New Roman"])

# Martis+26 bins shown: the ones left out (2.25-2.75, 3.25-3.75 and 3.75-4.25) are
# close to their neighbors, and 4.25-4.75 has the z = 4.45 LF of Covelo-Paz+25
MARTIS26_Z_BINS = [
    (1.25, 1.75),
    (1.75, 2.25),
    (2.75, 3.25),
    (4.25, 4.75),
    (4.75, 5.5),
    (5.5, 6.6),
]
# Bouwens+21 bins shown
UV_HIGHZ_BINS = [(1.5, 2.5), (2.5, 3.5), (3.5, 4.5), (4.5, 5.5), (5.5, 6.5)]

LGLHA_BIN_EDGES = np.arange(40.5, 44.3, 0.2)

# styles, in the order of the legend. Filled points are used in the fits, and empty
# points are not
MODEL_STYLE = dict(label="diffsky (This paper)", lw=1.5)
DUSTFREE_STYLE = dict(label="diffsky (This paper), dust-free", alpha=0.5, ls="--")
SCHECHTER_STYLE = dict(
    label="Schechter fits (literature)", color="gray", lw=0.8, alpha=0.7
)
HALPHA_STYLES = {
    "hizels_fit": dict(label="Sobral+13 (fitted)", fmt="^", ms=4.5, lw=1),
    "hizels": dict(label="Sobral+13 (not fitted)", fmt="^", ms=4.5, lw=1, mfc="none"),
    "martis26": dict(label="Martis+26 (CANUCS)", fmt="o", ms=3.5, lw=1, mfc="none"),
    "covelopaz25": dict(
        label="Covelo-Paz+25 (FRESCO/CONGRESS)", fmt="D", ms=3.5, lw=1, mfc="none"
    ),
}
UV_STYLES = {
    survey: dict(ms=4, lw=1, alpha=0.8, **style)
    for survey, style in {
        "moutard20_fit": dict(label="Moutard+20 (fitted)", fmt="o"),
        "moutard20": dict(label="Moutard+20 (not fitted)", fmt="o", mfc="none"),
        "uvcandels": dict(label="Sun+24,26 (UVCANDELS)", fmt="D", mfc="none"),
        "bouwens21_fit": dict(label="Bouwens+21 (fitted)", fmt="s"),
        "bouwens21": dict(label="Bouwens+21 (not fitted)", fmt="s", mfc="none"),
    }.items()
}

# galaxies of a lightcone, without the merged satellites
UVGals = namedtuple("UVGals", ["M_uv", "z_obs", "halo_weight"])

# LFs of the model in one z bin
ModelLF = namedtuple("ModelLF", ["phi_dustfree", "phi_dusty"])


def plot_ha_uv_lf(
    ran_key,
    martis26_drn,
    hizels_drn,
    covelopaz25_drn,
    uv_drn,
    uvcandels_drn,
    param_collection,
    ssp_data_ha,
    ssp_data_uv,
    tcurves,
    run_label,
    savedir,
    bin_width=0.5,
    num_halos=150,
    lgmp_min=10.0,
    lgmp_max=15.0,
    n_z_phot_table=30,
    lc_sky_area_degsq=100,
    logHa_flux_limit_fit=LOGHA_FLUX_LIMIT,
    logLHa_halo_limit=LOG_LHA_HALO_LIMIT,
    plt_show=True,
):
    """Halpha and UV LF figures, in the DEFAULT_COSMOLOGY.

    HiZELS points brighter than the two Halpha limits are shown as fitted.
    """

    def make_lightcone(z_min, z_max, ssp_data):
        z_phot_table = 10 ** jnp.linspace(
            jnp.log10(z_min), jnp.log10(z_max), n_z_phot_table
        )
        return generate_lc_data(
            ran_key,
            num_halos,
            z_min,
            z_max,
            lgmp_min,
            lgmp_max,
            lc_sky_area_degsq,
            ssp_data,
            tcurves,
            z_phot_table,
            logmp_cutoff=lgmp_min,
        )

    """Halpha"""
    lit_lfs = load_halpha_lit_lfs(
        martis26_drn,
        hizels_drn,
        covelopaz25_drn,
        logHa_flux_limit_fit,
        logLHa_halo_limit,
    )
    # the HiZELS slices below the Martis+26 bins get their own panels
    hizels_z_bins = [(lf.z_min, lf.z_max) for lf in lit_lfs["hizels"]]
    z_bins = [z for z in hizels_z_bins if z[1] < MARTIS26_Z_BINS[0][0]]
    z_bins += MARTIS26_Z_BINS
    model_lfs = [
        _halpha_model_lf(
            ran_key, make_lightcone(*z, ssp_data_ha), ssp_data_ha, param_collection
        )
        for z in z_bins
    ]

    fig, axes = _make_panels(z_bins, lit_lfs, HALPHA_STYLES, LGLHA_BIN_EDGES, model_lfs)
    axes[0].set_xlim(LGLHA_BIN_EDGES[0], LGLHA_BIN_EDGES[-1])
    axes[0].set_ylim(3e-6, 1e-1)
    fig.supxlabel("log$_{10}$ (L$_{Hα}$ [erg/s])", fontsize=11)
    fig.supylabel(r"$\phi$ [Mpc$^{-3}$ dex$^{-1}$]", fontsize=11)
    fig.savefig(f"{savedir}/{run_label}_halpha_LF_panels.png", dpi=400)

    """UV"""
    lit_lfs = load_uv_lit_lfs(uv_drn, uvcandels_drn)
    z_bins = [(lf.z_min, lf.z_max) for lf in lit_lfs["moutard20"]] + UV_HIGHZ_BINS
    bin_edges = np.arange(-23, -15, bin_width)

    model_lfs = []
    for z in z_bins:
        lc_data = make_lightcone(*z, ssp_data_uv)
        model_lf = _uv_model_lf(
            ran_key, z, lc_data, ssp_data_uv, param_collection, bin_edges
        )
        model_lfs.append(model_lf)

    # one fit per panel, as the files are in the same order as z_bins. The fits go up
    # to the brightest bin of the file, also if it is not clean
    schechter_fits = []
    for fname, _ in UVLF_data + BOUWENS21_UVLF_data:
        (lf,) = load_uvlf(f"{uv_drn}/{fname}", only_clean=False)
        M_uv = np.linspace(lf.x.min(), lf.x.max(), 100)
        phi = load_uvlf_schechter(f"{uv_drn}/{fname}", M_uv)
        schechter_fits.append((M_uv, phi))

    fig, axes = _make_panels(
        z_bins, lit_lfs, UV_STYLES, bin_edges, model_lfs, schechter_fits
    )
    axes[0].set_xlim(-16, -23)
    axes[0].set_ylim(1e-6, 1e-1)
    fig.supxlabel(r"M$_{UV, 1600\AA}$ [AB]", fontsize=11)
    fig.supylabel(r"$\phi$ [Mpc$^{-3}$ mag$^{-1}$]", fontsize=11)
    fig.savefig(f"{savedir}/{run_label}_uv_LF_panels.png", dpi=400)

    if plt_show:
        plt.show()
    plt.close("all")


def _select_points(lf, sel):
    return LitLF(lf.z_min, lf.z_max, lf.x[sel], lf.phi[sel], lf.phi_err[:, sel])


def load_halpha_lit_lfs(
    martis26_drn, hizels_drn, covelopaz25_drn, logHa_flux_limit_fit, logLHa_halo_limit
):
    """Observed Halpha LFs, as a dict of {survey: list of LitLF}"""
    hizels = load_hizels_halpha_lf(hizels_drn)
    hizels_fit = load_hizels_halpha_lf(
        hizels_drn, logHa_flux_limit_fit, logLHa_halo_limit
    )
    # the limits only cut the faint end, and can cut a whole redshift slice
    faintest_fit = {lf.z_min: lf.x.min() for lf in hizels_fit}
    return {
        "hizels_fit": hizels_fit,
        "hizels": [
            _select_points(lf, lf.x < faintest_fit.get(lf.z_min, np.inf))
            for lf in hizels
        ],
        "martis26": load_martis26_halpha_lf(martis26_drn),
        "covelopaz25": load_covelopaz25_halpha_lf(covelopaz25_drn),
    }


def load_uv_lit_lfs(uv_drn, uvcandels_drn):
    """Observed UV LFs, as a dict of {survey: list of LitLF}.

    uv_drn has the Moutard+20 and Bouwens+21 files that are used in the fits.
    """
    lit_lfs = {survey: [] for survey in UV_STYLES}

    for fname, M_uv_limit in UVLF_data + BOUWENS21_UVLF_data:
        (lf,) = load_uvlf(f"{uv_drn}/{fname}")

        # same selection of points as in load_uv.get_uv_data
        uvlf_z = ascii.read(
            f"{uv_drn}/{fname}", format="commented_header", header_start=-1
        )
        is_clean = uvlf_z["clean"] == 1
        fitted = uvlf_z["bin_hi"][is_clean].data <= M_uv_limit

        survey = "bouwens21" if "bouwens21" in fname else "moutard20"
        lit_lfs[f"{survey}_fit"].append(_select_points(lf, fitted))
        lit_lfs[survey].append(_select_points(lf, ~fitted))

    lit_lfs["uvcandels"] = [
        *load_uvlf(
            f"{uvcandels_drn}/uvcandels_uvlf_z0.8.txt", lit_cosmo=SUN24_COSMOLOGY
        ),
        *load_uvlf(f"{uvcandels_drn}/uvcandels_uvlf_z1.75.txt"),
    ]
    return lit_lfs


def _halpha_model_lf(ran_key, lc_data, ssp_data_ha, param_collection):
    """ModelLF at the LGLHA_BIN_EDGES, in Mpc^-3 dex^-1.

    Both LFs weight the quenched, smooth and bursty luminosities of each galaxy by
    their probabilities, as in the HiZELS fits.
    """
    lo, hi = LGLHA_BIN_EDGES[:-1], LGLHA_BIN_EDGES[1:]

    # with dust
    N_dusty = N_linelum(ran_key, (lo, hi), lc_data, param_collection)
    phi_dusty = N_dusty / lc_data.lc_tot_vol_mpc3 / (hi - lo)

    # without dust. mc_merge=0 as in N_linelum
    _, phot_data, linelum_q, linelum_ms, linelum_bursty = linelum_gal_dustfree(
        ran_key,
        lc_data,
        ssp_data_ha,
        *param_collection,
        mc_merge=0,
    )
    weights_q = lc_data.halo_weight * phot_data.weights_q
    weights_ms = lc_data.halo_weight * phot_data.weights_ms
    weights_bursty = lc_data.halo_weight * phot_data.weights_bursty
    lgphi_dustfree = get_lf_from_linelum(
        jnp.concatenate([linelum_q, linelum_ms, linelum_bursty]),
        jnp.concatenate([weights_q, weights_ms, weights_bursty]),
        (lo, hi),
        lc_data,
    )
    return ModelLF(10**lgphi_dustfree, phi_dusty)


def _uv_model_lf(ran_key, z_bin, lc_data, ssp_data_uv, param_collection, bin_edges):
    """ModelLF at the M_uv bin_edges, in Mpc^-3 mag^-1.

    Both LFs weight the quenched, smooth and bursty luminosities of each galaxy by
    their probabilities, as in the UV fits.
    """
    bin_lo = bin_edges[:-1].reshape(-1, 1)
    bin_hi = bin_edges[1:].reshape(-1, 1)
    sig = (bin_hi - bin_lo) / 2

    # with dust
    uv_lf_bins = Lf(sig, bin_lo, bin_hi, N_data=None, fit=False)
    z_data = Uvlf(*z_bin, None, lc_data, uv_lf_bins)
    N_dusty = N_UV(ran_key, z_data, param_collection)

    # without dust. mc_merge=0 as in N_UV
    _, phot_data, linelum_q, linelum_ms, linelum_bursty = linelum_gal_dustfree(
        ran_key, lc_data, ssp_data_uv, *param_collection, mc_merge=0
    )
    M_uv = compute_M_UV_from_L_UV(
        jnp.concatenate([linelum_q, linelum_ms, linelum_bursty])
    )
    weights_q = lc_data.halo_weight * phot_data.weights_q
    weights_ms = lc_data.halo_weight * phot_data.weights_ms
    weights_bursty = lc_data.halo_weight * phot_data.weights_bursty
    weights = jnp.concatenate([weights_q, weights_ms, weights_bursty])
    N_dustfree = diffndhist_lomem.tw_ndhist_weighted(
        M_uv, sig, weights, bin_lo, bin_hi
    )

    vol_times_dmag = lc_data.lc_tot_vol_mpc3 * np.diff(bin_edges)
    return ModelLF(N_dustfree / vol_times_dmag, N_dusty / vol_times_dmag)


def _uv_model(ran_key, lc_data, ssp_data_uv, param_collection):
    """UVGals of the lightcone without and with dust.

    Merged satellites are left out, as their light is already in their central.
    This needs mc_merge=1, which draws each satellite as either merged or not.
    """
    linelum_dustfree, phot_data_dustfree, *_ = linelum_gal_dustfree(
        ran_key, lc_data, ssp_data_uv, *param_collection, mc_merge=1
    )
    phot_data, _, photline_data = mc_photline_kern_merging_wrapper(
        ran_key, param_collection, lc_data, mc_merge=1
    )

    uv_indx = ssp_data_uv.ssp_emline_wave._fields.index("UV")
    gals = []
    for linelum_gal, p_merge in (
        (linelum_dustfree, phot_data_dustfree.p_merge),
        (photline_data.linelum_gal, phot_data.p_merge),
    ):
        unmerged = p_merge < 0.5
        M_uv = compute_M_UV_from_L_UV(linelum_gal[unmerged, uv_indx])
        gals.append(
            UVGals(M_uv, lc_data.z_obs[unmerged], lc_data.halo_weight[unmerged])
        )
    return gals


def compute_uv_lf(uv_gals, z_min, z_max, sky_area_degsq, bin_edges):
    """UV LF of the galaxies at z_min < z < z_max, in mag^-1 Mpc^-3."""
    in_zbin = (uv_gals.z_obs > z_min) & (uv_gals.z_obs < z_max)
    N_gal, _ = np.histogram(
        uv_gals.M_uv[in_zbin], weights=uv_gals.halo_weight[in_zbin], bins=bin_edges
    )
    vol_mpc3 = zbin_vol(sky_area_degsq, z_min, z_max, DEFAULT_COSMOLOGY)
    return N_gal / (vol_mpc3 * np.diff(bin_edges))


def _make_panels(z_bins, lit_lfs, styles, bin_edges, model_lfs, schechter_fits=()):
    """Figure with the observed and model LFs of each z bin in its own panel.

    An observed LF goes in the first panel that its z bin is centered in, if any.
    schechter_fits has the (x, phi) of the published fit of each panel, if any.
    The legend goes in the first empty panel, or above the panels if all are used.
    """
    n_rows = int(np.ceil(len(z_bins) / 4))
    fig, axes = plt.subplots(
        n_rows,
        4,
        figsize=(7.1, 1.0 + 1.5 * n_rows),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0, hspace=0)
    axes = axes.flatten()
    bin_centers = 0.5 * (bin_edges[1:] + bin_edges[:-1])

    colors = minerva_colors(len(z_bins))
    for survey, style in styles.items():
        for lf in lit_lfs[survey]:
            z_mid = 0.5 * (lf.z_min + lf.z_max)
            for ax, color, (z_min, z_max) in zip(axes, colors, z_bins):
                if z_min < z_mid < z_max:
                    ax.errorbar(lf.x, lf.phi, yerr=lf.phi_err, color=color, **style)
                    break

    for ax, color, (z_min, z_max), model_lf in zip(axes, colors, z_bins, model_lfs):
        ax.plot(bin_centers, model_lf.phi_dustfree, color=color, **DUSTFREE_STYLE)
        ax.plot(bin_centers, model_lf.phi_dusty, color=color, **MODEL_STYLE)

        # narrow-band slices are labeled by their center
        label = f"{z_min:g} < z < {z_max:g}"
        if z_max - z_min < 0.1:
            label = f"z = {0.5 * (z_min + z_max):.2f}"
        ax.text(0.06, 0.07, label, transform=ax.transAxes, fontsize=8)
        ax.set_yscale("log")
        ax.minorticks_on()
        ax.tick_params(which="both", direction="in", top=True, right=True, labelsize=9)
        ax.tick_params(which="major", length=5, width=1)
        ax.tick_params(which="minor", length=2.5, width=0.8)

    for ax, (x, phi) in zip(axes, schechter_fits):
        ax.plot(x, phi, **SCHECHTER_STYLE)

    # legend with the model lines and markers in black
    handles = [
        axes[0].plot([], [], color="k", **MODEL_STYLE)[0],
        axes[0].plot([], [], color="k", **DUSTFREE_STYLE)[0],
        *(
            axes[0].errorbar([], [], yerr=[[], []], color="k", **style)
            for style in styles.values()
        ),
    ]
    if len(schechter_fits) > 0:
        handles.append(axes[0].plot([], [], **SCHECHTER_STYLE)[0])
    empty_axes = axes[len(z_bins) :]
    if len(empty_axes) == 0:
        fig.legend(
            handles=handles,
            loc="outside upper center",
            ncol=3,
            frameon=False,
            fontsize=8,
        )
    else:
        empty_axes[0].legend(handles=handles, loc="center", frameon=False, fontsize=7)
    for ax in empty_axes:
        ax.set_axis_off()
    # the panels above the empty ones need their own x tick labels
    for ax in axes[len(z_bins) - 4 : -4]:
        ax.tick_params(labelbottom=True)
    return fig, axes
