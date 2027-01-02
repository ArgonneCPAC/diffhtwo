"""Observed Halpha and UV luminosity functions, converted to our cosmology"""
from collections import namedtuple
from pathlib import Path

import numpy as np
from dsps.cosmology.defaults import DEFAULT_COSMOLOGY
from dsps.cosmology.flat_wcdm import CosmoParams, luminosity_distance_to_z

from ..lc_utils import zbin_vol
from .load_hizels import LOG_LHA_HALO_LIMIT, LOGHA_FLUX_LIMIT, get_hizels_halpha

# cosmology assumed by Martis+26, Covelo-Paz+25, Bouwens+21, Moutard+20 and Sun+26
LIT_COSMOLOGY = CosmoParams(Om0=0.3, w0=-1.0, wa=0.0, h=0.7)
# cosmology assumed by Sun+24
SUN24_COSMOLOGY = CosmoParams(Om0=0.315, w0=-1.0, wa=0.0, h=0.674)

# observed LF in one z bin: x is log10(L_Ha) or M_uv, and phi_err has shape (2, n)
LitLF = namedtuple("LitLF", ["z_min", "z_max", "x", "phi", "phi_err"])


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


def load_uvlf(
    fname, cosmo_params=DEFAULT_COSMOLOGY, lit_cosmo=LIT_COSMOLOGY, only_clean=True
):
    """Observed UV LF of Moutard+20, Bouwens+21 or UVCANDELS, converted to cosmo_params.

    Points flagged in the file as contaminated by stars and QSOs are left out, unless
    only_clean=False.
    Returns a list of LitLF, one per redshift bin, with phi in mag^-1 Mpc^-3.
    """
    data = np.loadtxt(fname, ndmin=2)
    if only_clean:
        data = data[data[:, 6] == 1]

    lfs = []
    for z_min, z_max, columns in _iter_zbins(data):
        M_uv, lgphi, err_lo, err_hi, *_ = columns
        dlgL, dlgphi = lit_cosmology_shifts(z_min, z_max, cosmo_params, lit_cosmo)
        phi, phi_err = _dex_to_linear(lgphi + dlgphi, err_lo, err_hi)
        lfs.append(LitLF(z_min, z_max, M_uv - 2.5 * dlgL, phi, phi_err))
    return lfs


def load_uvlf_schechter(fname, M_uv, cosmo_params=DEFAULT_COSMOLOGY):
    """Schechter fit of Moutard+20 or Bouwens+21 at M_uv, converted to cosmo_params.

    The best-fit parameters are in the "# schechter:" line of the file.
    Returns phi in mag^-1 Mpc^-3.
    """
    with open(fname) as f:
        for line in f:
            if line.startswith("# schechter:"):
                params = line.split(":")[1].split()
    M_star = float(params[0])
    phi_star = float(params[2]) * 1e-3
    alpha = float(params[5])

    z_min, z_max = np.loadtxt(fname)[0, :2]
    dlgL, dlgphi = lit_cosmology_shifts(z_min, z_max, cosmo_params)
    M_star = M_star - 2.5 * dlgL
    phi_star = phi_star * 10**dlgphi

    L_ratio = 10 ** (0.4 * (M_star - M_uv))
    return 0.4 * np.log(10) * phi_star * L_ratio ** (alpha + 1) * np.exp(-L_ratio)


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
            LitLF(
                z_min, z_max, lgLha + dlgL, phi * 10**dlgphi, phi_err * 10**dlgphi
            )
        )
    return lfs


def load_hizels_halpha_lf(
    hizels_drn,
    logflux_limit=LOGHA_FLUX_LIMIT,
    logLHa_halo_limit=LOG_LHA_HALO_LIMIT,
):
    """HiZELS Halpha LF brighter than the limits, from the stored tables.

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
