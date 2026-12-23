from collections import namedtuple
from pathlib import Path

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from dsps.cosmology.defaults import DEFAULT_COSMOLOGY
from dsps.cosmology.flat_wcdm import CosmoParams, luminosity_distance_to_z

from ..data_loaders.load_hizels import get_hizels_halpha
from ..data_loaders.space_utils import Lf
from ..kernels.lc_photline_kern import mc_photline_kern_merging_wrapper
from ..kernels.line_dustfree import linelum_gal_dustfree
from ..kernels.line_kern import get_lf_from_linelum
from ..kernels.N_line import N_linelum2
from ..kernels.uv_luminosity import compute_M_UV_from_L_UV
from ..lc_utils import zbin_vol
from ..lightcone_generators import generate_lc_data
from .plot_phot import minerva_colors

plt.rc("font", family="serif", serif=["Times New Roman"])

# cosmology assumed by Martis+26, Covelo-Paz+25, Bouwens+21, Moutard+20 and Sun+26
LIT_COSMOLOGY = CosmoParams(Om0=0.3, w0=-1.0, wa=0.0, h=0.7)
# cosmology assumed by Sun+24
SUN24_COSMOLOGY = CosmoParams(Om0=0.315, w0=-1.0, wa=0.0, h=0.674)

# HiZELS limits used in the fits
HIZELS_LOGHA_FLUX_LIMIT = -16.5
HIZELS_LOGLHA_HALO_LIMIT = 40.0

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

# legend name of the model curves
MODEL_LABEL = "diffsky (This paper)"

# Moutard+20 bins shown in the low-z UV LF panels
UV_LOWZ_BINS = [(0.3, 0.45), (0.6, 0.9), (1.3, 1.8)]

# Bouwens+21 bins shown, contiguous as they share one lightcone
UV_HIGHZ_BINS = [(1.5, 2.5), (2.5, 3.5), (3.5, 4.5), (4.5, 5.5), (5.5, 6.5)]

LGLHA_BIN_EDGES = np.arange(40.5, 44.3, 0.2)

HaLfData = namedtuple("HaLfData", ["z_min", "z_max", "lc_data", "lf_data"])

# observed LF in one z bin: x is log10(L_Ha) or M_uv, and phi_err has shape (2, n)
LitLF = namedtuple("LitLF", ["z_min", "z_max", "x", "phi", "phi_err"])

# one panel of a figure, with lit_lfs a dict of {survey: LitLF}
Panel = namedtuple("Panel", ["z_min", "z_max", "label", "lit_lfs"])

# galaxies of a lightcone, without the merged satellites
UVGals = namedtuple("UVGals", ["M_uv", "z_obs", "halo_weight"])

# marker of each survey, in the order of the legend
HALPHA_STYLES = {
    "martis26": dict(label="Martis+26 (CANUCS)", fmt="o", ms=3.5, lw=1),
    "hizels": dict(label="Sobral+13 (HiZELS)", fmt="^", ms=4.5, lw=1, mfc="white"),
    "covelopaz25": dict(
        label="Covelo-Paz+25 (FRESCO/CONGRESS)", fmt="D", ms=3.5, lw=1, mfc="white"
    ),
}
UV_STYLES = {
    "moutard20": dict(
        label="Moutard+20 (CLAUDS+HSC)", fmt="o", ms=4, lw=1, alpha=0.8
    ),
    "uvcandels": dict(
        label="Sun+24,26 (UVCANDELS)", fmt="D", ms=4, lw=1, alpha=0.8, mfc="none"
    ),
    "bouwens21": dict(label="Bouwens+21", fmt="s", ms=4, lw=1, alpha=0.8),
}
MODEL_STYLE = dict(label=MODEL_LABEL, lw=1.5)
DUSTFREE_STYLE = dict(label=f"{MODEL_LABEL}, dust-free", alpha=0.5, ls="--")


def lit_cosmology_shifts(z_min, z_max, cosmo_params, lit_cosmo=LIT_COSMOLOGY):
    """Shifts in dex of (L, phi) going from lit_cosmo to cosmo_params.

    L scales as d_L^2 at the bin midpoint, and phi as 1 / (volume of the z bin).
    """
    z_mid = 0.5 * (z_min + z_max)
    d_lum = luminosity_distance_to_z(z_mid, *cosmo_params)
    d_lum_lit = luminosity_distance_to_z(z_mid, *lit_cosmo)

    vol = zbin_vol(1.0, z_min, z_max, cosmo_params)
    vol_lit = zbin_vol(1.0, z_min, z_max, lit_cosmo)

    return 2 * np.log10(d_lum / d_lum_lit), -np.log10(vol / vol_lit)


def _iter_zbins(data):
    """Yield (z_min, z_max, remaining columns) for each z bin of a stored table."""
    for z_min, z_max in np.unique(data[:, :2], axis=0):
        in_zbin = (data[:, 0] == z_min) & (data[:, 1] == z_max)
        yield z_min, z_max, data[in_zbin, 2:].T


def _dex_to_linear(lgphi, err_lo, err_hi):
    """phi and its (lower, upper) errors from log10(phi) and errors in dex."""
    phi = 10**lgphi
    phi_err = np.array([phi - 10 ** (lgphi - err_lo), 10 ** (lgphi + err_hi) - phi])
    return phi, phi_err


def load_bouwens21_uvlf(bouwens21_drn, z_min, z_max, cosmo_params=DEFAULT_COSMOLOGY):
    """UV LF of Bouwens+21 at the center of the z bin, converted to cosmo_params.

    Returns a LitLF with phi in mag^-1 Mpc^-3.
    """
    z_center = round(0.5 * (z_min + z_max))
    M_uv, phi, phi_err = np.loadtxt(f"{bouwens21_drn}/uvlf_z{z_center}.txt", ndmin=2).T

    dlgL, dlgphi = lit_cosmology_shifts(z_min, z_max, cosmo_params)
    phi_err = np.array([phi_err, phi_err])
    return LitLF(
        z_min, z_max, M_uv - 2.5 * dlgL, phi * 10**dlgphi, phi_err * 10**dlgphi
    )


def load_lowz_uvlf(fname, cosmo_params=DEFAULT_COSMOLOGY, lit_cosmo=LIT_COSMOLOGY):
    """Observed UV LF of Moutard+20 or UVCANDELS, converted to cosmo_params.

    Points flagged in the file as contaminated by stars and QSOs are left out.
    Returns a list of LitLF, one per redshift bin, with phi in mag^-1 Mpc^-3.
    """
    data = np.loadtxt(fname, ndmin=2)
    is_clean = data[:, 6] == 1

    lfs = []
    for z_min, z_max, columns in _iter_zbins(data[is_clean]):
        M_uv, lgphi, err_lo, err_hi, *_ = columns
        dlgL, dlgphi = lit_cosmology_shifts(z_min, z_max, cosmo_params, lit_cosmo)
        phi, phi_err = _dex_to_linear(lgphi + dlgphi, err_lo, err_hi)
        lfs.append(LitLF(z_min, z_max, M_uv - 2.5 * dlgL, phi, phi_err))
    return lfs


def load_martis26_halpha_lf(martis26_drn, cosmo_params=DEFAULT_COSMOLOGY):
    """Observed CANUCS Halpha LF of Martis+26 Fig. 4, converted to cosmo_params.

    Points below 50% completeness are left out.
    Returns a list of LitLF, one per redshift bin, with phi in Mpc^-3 dex^-1.
    """
    data = np.loadtxt(f"{martis26_drn}/canucs_halpha_lf_observed.txt", ndmin=2)
    is_complete = data[:, 6] == 1

    lfs = []
    for z_min, z_max, columns in _iter_zbins(data[is_complete]):
        lgLha, lgphi, err_lo, err_hi, *_ = columns
        dlgL, dlgphi = lit_cosmology_shifts(z_min, z_max, cosmo_params)
        phi, phi_err = _dex_to_linear(lgphi + dlgphi, err_lo, err_hi)
        lfs.append(LitLF(z_min, z_max, lgLha + dlgL, phi, phi_err))
    return lfs


def load_covelopaz25_halpha_lf(covelopaz25_drn, cosmo_params=DEFAULT_COSMOLOGY):
    """Observed FRESCO and CONGRESS Halpha LF of Covelo-Paz+25 Table 1.

    Same format and cosmology conversion as load_martis26_halpha_lf.
    """
    data = np.loadtxt(f"{covelopaz25_drn}/covelopaz25_halpha_lf_observed.txt", ndmin=2)

    lfs = []
    for z_min, z_max, columns in _iter_zbins(data):
        lgLha, _, _, phi, err_lo, err_hi = columns
        dlgL, dlgphi = lit_cosmology_shifts(z_min, z_max, cosmo_params)
        phi_err = np.array([err_lo, err_hi])
        lfs.append(
            LitLF(z_min, z_max, lgLha + dlgL, phi * 10**dlgphi, phi_err * 10**dlgphi)
        )
    return lfs


def load_hizels_halpha_lf(
    hizels_drn,
    logflux_limit=HIZELS_LOGHA_FLUX_LIMIT,
    logLHa_halo_limit=HIZELS_LOGLHA_HALO_LIMIT,
):
    """HiZELS Halpha LF as used in the fits, from the stored tables.

    get_hizels_halpha removes the 1 mag dust correction of HiZELS, converts to
    the DEFAULT_COSMOLOGY h, and applies the limits. Returns the same format as
    load_martis26_halpha_lf, one entry per narrow-band redshift slice.
    """
    lgL_edges, _, _, lg_phi_data, z, dz, *_ = get_hizels_halpha(
        Path(hizels_drn), logflux_limit, logLHa_halo_limit
    )
    lfs = []
    for (lo, hi), lg_phi, z_i, dz_i in zip(lgL_edges, lg_phi_data, z, dz):
        lgLha = 0.5 * np.array(lo + hi)
        lgphi, lgphi_err = np.array(lg_phi)
        phi, phi_err = _dex_to_linear(lgphi, lgphi_err, lgphi_err)
        z_i = float(z_i)
        lfs.append(LitLF(z_i - dz_i / 2, z_i + dz_i / 2, lgLha, phi, phi_err))
    return lfs


def add_to_panels(panels, survey, lfs):
    """Add each LF to the panel its z bin is centered in; return those without one."""
    unplaced = []
    for lf in lfs:
        z_mid = 0.5 * (lf.z_min + lf.z_max)
        matches = [panel for panel in panels if panel.z_min < z_mid < panel.z_max]
        if not matches:
            unplaced.append(lf)
            continue
        lit_lfs = matches[0].lit_lfs
        if survey in lit_lfs:
            raise ValueError(f"two {survey} LFs in the panel at z = {z_mid:.2f}")
        lit_lfs[survey] = lf
    return unplaced


def _zbin_panel(z_min, z_max):
    return Panel(z_min, z_max, f"{z_min:g} < z < {z_max:g}", {})


def make_halpha_panels(martis26_lfs, hizels_lfs, covelopaz25_lfs=()):
    """Panels of the Halpha LF figure, in increasing order of redshift.

    HiZELS slices inside a Martis+26 bin join that bin; the others get their own.
    Covelo-Paz+25 bins centered inside a Martis+26 bin join it; others are dropped.
    """
    panels = [_zbin_panel(lf.z_min, lf.z_max) for lf in martis26_lfs]
    add_to_panels(panels, "martis26", martis26_lfs)
    add_to_panels(panels, "covelopaz25", covelopaz25_lfs)

    for lf in add_to_panels(panels, "hizels", hizels_lfs):
        label = f"z = {0.5 * (lf.z_min + lf.z_max):.2f}"
        panels.append(Panel(lf.z_min, lf.z_max, label, {"hizels": lf}))
    return sorted(panels, key=lambda panel: panel.z_min)


def select_zbins(lfs, zbins):
    """LFs of the given (z_min, z_max) bins; raises if one of them is missing."""
    lfs_by_zbin = {(lf.z_min, lf.z_max): lf for lf in lfs}
    missing = [zbin for zbin in zbins if zbin not in lfs_by_zbin]
    if missing:
        raise ValueError(f"z bins {missing} not in the data: {list(lfs_by_zbin)}")
    return [lfs_by_zbin[zbin] for zbin in zbins]


def _style_panel(ax, label):
    ax.set_yscale("log")
    ax.text(0.06, 0.07, label, transform=ax.transAxes, fontsize=8)
    ax.minorticks_on()
    for which, length, width in (("major", 5, 1), ("minor", 2.5, 0.8)):
        ax.tick_params(
            which=which,
            direction="in",
            top=True,
            right=True,
            length=length,
            width=width,
            labelsize=9,
        )


def plot_halpha_lf_panels(
    ran_key,
    martis26_drn,
    hizels_drn,
    covelopaz25_drn,
    param_collection,
    ssp_data_ha,
    halpha_wave_aa,
    tcurves,
    run_label,
    savedir,
    num_halos=150,
    lgmp_min=10.0,
    lgmp_max=15.0,
    n_z_phot_table=30,
    lc_sky_area_degsq=100,
    plt_show=True,
):
    """Halpha LF with one redshift bin per panel, in the DEFAULT_COSMOLOGY."""
    panels = make_halpha_panels(
        select_zbins(load_martis26_halpha_lf(martis26_drn), MARTIS26_Z_BINS),
        load_hizels_halpha_lf(hizels_drn),
        load_covelopaz25_halpha_lf(covelopaz25_drn),
    )

    bin_lo = jnp.array(LGLHA_BIN_EDGES[:-1]).reshape(-1, 1)
    bin_hi = jnp.array(LGLHA_BIN_EDGES[1:]).reshape(-1, 1)
    dlogL = (bin_hi - bin_lo).squeeze(-1)
    ha_bin_centers = ((bin_lo + bin_hi) / 2).squeeze(-1)
    lf_bins = Lf(
        sig=0.5 * (bin_hi - bin_lo),
        bin_lo=bin_lo,
        bin_hi=bin_hi,
        N_data=None,
        fit=False,
    )
    line_wave_table = jnp.array([halpha_wave_aa])

    fig, axes = plt.subplots(
        2, 4, figsize=(7.1, 4.0), sharex=True, sharey=True, constrained_layout=True
    )
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0, hspace=0)
    if len(panels) > axes.size:
        raise ValueError(f"{len(panels)} panels do not fit in {axes.size} axes")
    for ax in axes.flat[len(panels) :]:
        ax.set_axis_off()

    for ax, color, panel in zip(axes.flat, minerva_colors(len(panels)), panels):
        z_phot_table = 10 ** jnp.linspace(
            jnp.log10(panel.z_min), jnp.log10(panel.z_max), n_z_phot_table
        )
        lc_data = generate_lc_data(
            ran_key,
            num_halos,
            panel.z_min,
            panel.z_max,
            lgmp_min,
            lgmp_max,
            lc_sky_area_degsq,
            ssp_data_ha,
            tcurves,
            z_phot_table,
            logmp_cutoff=lgmp_min,
        )
        z_data = HaLfData(panel.z_min, panel.z_max, lc_data, lf_bins)
        N_dusty = N_linelum2(ran_key, line_wave_table, z_data, param_collection)
        phi_dusty = N_dusty / lc_data.lc_tot_vol_mpc3 / dlogL

        # as in _uv_model, merged satellites are left out, which needs mc_merge=1
        linelum_dustfree, phot_data = linelum_gal_dustfree(
            ran_key,
            lc_data,
            ssp_data_ha,
            line_wave_table,
            *param_collection,
            mc_merge=1,
        )
        unmerged = phot_data.p_merge < 0.5
        lgphi_dustfree = get_lf_from_linelum(
            linelum_dustfree[unmerged],
            lc_data.halo_weight[unmerged],
            (LGLHA_BIN_EDGES[:-1], LGLHA_BIN_EDGES[1:]),
            lc_data,
        )

        for survey, lf in panel.lit_lfs.items():
            style = HALPHA_STYLES[survey]
            ax.errorbar(lf.x, lf.phi, yerr=lf.phi_err, color=color, **style)
        ax.plot(ha_bin_centers, 10**lgphi_dustfree, color=color, **DUSTFREE_STYLE)
        ax.plot(ha_bin_centers, phi_dusty, color=color, **MODEL_STYLE)
        _style_panel(ax, panel.label)

    axes[0, 0].set_xlim(LGLHA_BIN_EDGES[0], LGLHA_BIN_EDGES[-1])
    axes[0, 0].set_ylim(3e-6, 1e-1)

    # legend with every line and marker in black
    ax = axes[0, 0]
    handles = [
        ax.plot([], [], color="k", **MODEL_STYLE)[0],
        ax.plot([], [], color="k", **DUSTFREE_STYLE)[0],
        *(
            ax.errorbar([], [], yerr=[[], []], color="k", **style)
            for style in HALPHA_STYLES.values()
        ),
    ]
    fig.legend(
        handles=handles,
        loc="outside upper center",
        ncol=3,
        frameon=False,
        fontsize=8,
    )
    fig.supxlabel("log$_{10}$ (L$_{Hα}$ [erg/s])", fontsize=11)
    fig.supylabel(r"$\phi$ [Mpc$^{-3}$ dex$^{-1}$]", fontsize=11)

    fig.savefig(f"{savedir}/{run_label}_halpha_LF_panels.png", dpi=400)
    if plt_show:
        plt.show()
    plt.close(fig)


def _uv_model(ran_key, lc_data, ssp_data_uv, param_collection):
    """UVGals of the lightcone without and with dust.

    Merged satellites are left out, as their light is already in their central.
    This needs mc_merge=1, which draws each satellite as either merged or not.
    """
    uv_indx = ssp_data_uv.ssp_emline_wave._fields.index("UV")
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
        mc_merge=1,
    )
    phot_data, _, photline_data = mc_photline_kern_merging_wrapper(
        ran_key, param_collection, lc_data, line_wave_table_uv, mc_merge=1
    )

    unmerged = dustfree_phot_data.p_merge < 0.5
    dustfree = UVGals(
        M_uv=compute_M_UV_from_L_UV(dustfree_linelum_gal[unmerged, uv_indx]),
        z_obs=lc_data.z_obs[unmerged],
        halo_weight=lc_data.halo_weight[unmerged],
    )
    unmerged = phot_data.p_merge < 0.5
    dusty = UVGals(
        M_uv=compute_M_UV_from_L_UV(photline_data.linelum_gal[unmerged, uv_indx]),
        z_obs=lc_data.z_obs[unmerged],
        halo_weight=lc_data.halo_weight[unmerged],
    )
    return dustfree, dusty


def compute_uv_lf(uv_gals, z_min, z_max, sky_area_degsq, bin_edges):
    """UV LF of the galaxies at z_min < z < z_max, in mag^-1 Mpc^-3."""
    in_zbin = (uv_gals.z_obs > z_min) & (uv_gals.z_obs < z_max)
    N_gal, _ = np.histogram(
        uv_gals.M_uv[in_zbin], weights=uv_gals.halo_weight[in_zbin], bins=bin_edges
    )
    vol_mpc3 = zbin_vol(sky_area_degsq, z_min, z_max, DEFAULT_COSMOLOGY)
    return N_gal / (vol_mpc3 * np.diff(bin_edges))


def load_uv_panels(moutard20_drn, uvcandels_drn, bouwens21_drn):
    """Panels of the UV LF figure, as two lists: UV_LOWZ_BINS and UV_HIGHZ_BINS."""
    moutard20_lfs = [
        lf
        for fname in sorted(Path(moutard20_drn).glob("FUV_LF_z*.dat"))
        for lf in load_lowz_uvlf(fname)
    ]
    sun24_lfs = load_lowz_uvlf(
        f"{uvcandels_drn}/uvcandels_uvlf_z0.8.txt", lit_cosmo=SUN24_COSMOLOGY
    )
    sun26_lfs = load_lowz_uvlf(f"{uvcandels_drn}/uvcandels_uvlf_z1.75.txt")
    bouwens21_lfs = [load_bouwens21_uvlf(bouwens21_drn, *z) for z in UV_HIGHZ_BINS]

    lowz_panels = [_zbin_panel(*zbin) for zbin in UV_LOWZ_BINS]
    add_to_panels(lowz_panels, "moutard20", select_zbins(moutard20_lfs, UV_LOWZ_BINS))
    unplaced = add_to_panels(lowz_panels, "uvcandels", sun24_lfs + sun26_lfs)
    if unplaced:
        raise ValueError(f"no panel for UVCANDELS at {[lf[:2] for lf in unplaced]}")

    highz_panels = [_zbin_panel(*zbin) for zbin in UV_HIGHZ_BINS]
    add_to_panels(highz_panels, "bouwens21", bouwens21_lfs)
    return lowz_panels, highz_panels


def plot_uv_lf_panels(
    ran_key,
    moutard20_drn,
    uvcandels_drn,
    bouwens21_drn,
    param_collection,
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
    plt_show=True,
):
    """UV LF with one redshift bin per panel, in the DEFAULT_COSMOLOGY.

    The UV_LOWZ_BINS have Moutard+20 and UVCANDELS, and a lightcone of their own.
    The UV_HIGHZ_BINS have Bouwens+21, and share one lightcone.
    """
    lowz_panels, highz_panels = load_uv_panels(
        moutard20_drn, uvcandels_drn, bouwens21_drn
    )
    panels = lowz_panels + highz_panels

    fig, axes = plt.subplots(
        2, 4, figsize=(7.1, 4.0), sharex=True, sharey=True, constrained_layout=True
    )
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0, hspace=0)
    if len(panels) > axes.size:
        raise ValueError(f"{len(panels)} panels do not fit in {axes.size} axes")
    for ax in axes.flat[len(panels) :]:
        ax.set_axis_off()

    # one lightcone per low-z panel, and one for all the high-z panels
    highz_range = (highz_panels[0].z_min, highz_panels[-1].z_max)
    models = []
    for z_min, z_max in [*UV_LOWZ_BINS, highz_range]:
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
            logmp_cutoff=lgmp_min,
        )
        models.append(_uv_model(ran_key, lc_data, ssp_data_uv, param_collection))

    *lowz_models, highz_model = models
    models = lowz_models + [highz_model] * len(highz_panels)

    bin_edges = np.arange(-23, -15, bin_width)
    bin_centers = 0.5 * (bin_edges[1:] + bin_edges[:-1])

    colors = minerva_colors(len(panels))
    for ax, color, panel, model in zip(axes.flat, colors, panels, models):
        dustfree, dusty = model
        lf_args = (panel.z_min, panel.z_max, lc_sky_area_degsq, bin_edges)
        phi_dustfree = compute_uv_lf(dustfree, *lf_args)
        phi_dusty = compute_uv_lf(dusty, *lf_args)

        for survey, lf in panel.lit_lfs.items():
            style = UV_STYLES[survey]
            ax.errorbar(lf.x, lf.phi, yerr=lf.phi_err, color=color, **style)
        ax.plot(bin_centers, phi_dustfree, color=color, **DUSTFREE_STYLE)
        ax.plot(bin_centers, phi_dusty, color=color, **MODEL_STYLE)
        _style_panel(ax, panel.label)

    axes[0, 0].set_xlim(-16, -23)
    axes[0, 0].set_ylim(1e-6, 1e-1)

    # legend with every line and marker in black
    ax = axes[0, 0]
    handles = [
        ax.plot([], [], color="k", **MODEL_STYLE)[0],
        ax.plot([], [], color="k", **DUSTFREE_STYLE)[0],
        *(
            ax.errorbar([], [], yerr=[[], []], color="k", **style)
            for style in UV_STYLES.values()
        ),
    ]
    fig.legend(
        handles=handles,
        loc="outside upper center",
        ncol=3,
        frameon=False,
        fontsize=8,
    )
    fig.supxlabel(r"M$_{UV, 1600\AA}$ [AB]", fontsize=11)
    fig.supylabel(r"$\phi$ [Mpc$^{-3}$ mag$^{-1}$]", fontsize=11)

    fig.savefig(f"{savedir}/{run_label}_uv_LF_panels.png", dpi=400)
    if plt_show:
        plt.show()
    plt.close(fig)


def plot_ha_uv_lf(
    ran_key,
    martis26_drn,
    hizels_drn,
    covelopaz25_drn,
    moutard20_drn,
    uvcandels_drn,
    bouwens21_drn,
    param_collection,
    ssp_data_ha,
    halpha_wave_aa,
    ssp_data_uv,
    tcurves,
    run_label,
    savedir,
    bin_width=0.5,
    **kwargs,
):
    """Halpha and UV LF figures; kwargs are passed to both."""
    plot_halpha_lf_panels(
        ran_key,
        martis26_drn,
        hizels_drn,
        covelopaz25_drn,
        param_collection,
        ssp_data_ha,
        halpha_wave_aa,
        tcurves,
        run_label,
        savedir,
        **kwargs,
    )
    plot_uv_lf_panels(
        ran_key,
        moutard20_drn,
        uvcandels_drn,
        bouwens21_drn,
        param_collection,
        ssp_data_uv,
        tcurves,
        run_label,
        savedir,
        bin_width=bin_width,
        **kwargs,
    )
