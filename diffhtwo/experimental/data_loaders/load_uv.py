from collections import namedtuple

import jax.numpy as jnp
import numpy as np
from astropy.io import ascii
from dsps.cosmology.defaults import DEFAULT_COSMOLOGY

from ..lc_utils import zbin_vol
from ..lightcone_generators import generate_lc_data
from .load_lit_lfs import lit_cosmology_shifts, load_uvlf_schechter
from .space_utils import Lf

Uvlf = namedtuple(
    "Uvlf",
    ["z_min", "z_max", "data_vol_mpc3", "lc_data", "uv_lf_data"],
)


# (file, faint M_uv limit of the fit). At z < 0.9, M_FUV is extrapolated from the
# U-band, so only fit where GALEX, closer to rest-frame FUV, is deep enough to
# check the U-band based points (Moutard+20 Fig. 3). At z > 0.9 no points are cut
# UVLF_data = [
#     ("FUV_LF_moutard20_z0p05_0p3.dat", -17.0),
#     ("FUV_LF_moutard20_z0p3_0p45.dat", -18.0),
#     ("FUV_LF_moutard20_z0p45_0p6.dat", -18.0),
#     ("FUV_LF_moutard20_z0p6_0p9.dat", -19.0),
#     ("FUV_LF_moutard20_z0p9_1p3.dat", -17.0),
#     ("FUV_LF_moutard20_z1p3_1p8.dat", -17.0),
# ]

UVLF_data = [
    ("FUV_LF_moutard20_z0p05_0p3.dat", -16.0),
    ("FUV_LF_moutard20_z0p3_0p45.dat", -16.0),
    ("FUV_LF_moutard20_z0p45_0p6.dat", -16.0),
    ("FUV_LF_moutard20_z0p6_0p9.dat", -16.0),
    ("FUV_LF_moutard20_z0p9_1p3.dat", -17.0),
    ("FUV_LF_moutard20_z1p3_1p8.dat", -17.0),
]

# Bouwens+21, area_deg2 is the effective area that gives the published errors
BOUWENS21_UVLF_data = [
    ("FUV_LF_bouwens21_z2.dat", -17.0),
    ("FUV_LF_bouwens21_z3.dat", -17.0),
    ("FUV_LF_bouwens21_z4.dat", -17.0),
    ("FUV_LF_bouwens21_z5.dat", -17.0),
    ("FUV_LF_bouwens21_z6.dat", -17.0),
]

# Halo lightcone defaults
NUM_HALOS = 150
LGMP_MIN = 10.0
LGMP_MAX = 15.0
LC_SKY_AREA_DEGSQ = 100
N_Z_PHOT_TABLE = 30


def get_uv_data(
    drn,
    ran_key,
    ssp_data,
    tcurves,
    num_halos=NUM_HALOS,
    lgmp_min=LGMP_MIN,
    lgmp_max=LGMP_MAX,
    lc_sky_area_degsq=LC_SKY_AREA_DEGSQ,
    n_z_phot_table=N_Z_PHOT_TABLE,
    cosmo_params=DEFAULT_COSMOLOGY,
    schechter=False,
):
    """UV LFs of Moutard+20 and Bouwens+21 to fit, one Uvlf per redshift bin.

    With schechter=True, N_data is from the published Schechter fits instead of the
    data points, in the same magnitude bins. The bins contaminated by stars and QSOs
    (clean = 0) are then used too, as the Schechter fits are not contaminated.
    """
    uv_lfs = []
    for fname, M_uv_limit in UVLF_data + BOUWENS21_UVLF_data:
        uvlf_z = ascii.read(
            f"{drn}/{fname}", format="commented_header", header_start=-1
        )
        sel = uvlf_z["bin_hi"] <= M_uv_limit
        if not schechter:
            sel = sel & (uvlf_z["clean"] == 1)

        z_min, z_max = uvlf_z["z_min"][sel][0], uvlf_z["z_max"][sel][0]

        bin_lo, bin_hi = uvlf_z["bin_lo"][sel].data, uvlf_z["bin_hi"][sel].data
        # shift bins to cosmo params
        dlgL, dlgphi = lit_cosmology_shifts(z_min, z_max, cosmo_params)
        bin_lo, bin_hi = bin_lo - 2.5 * dlgL, bin_hi - 2.5 * dlgL

        dMuv = bin_hi - bin_lo
        sig = dMuv.reshape(-1, 1) / 2

        bin_lo = bin_lo.reshape(-1, 1)
        bin_hi = bin_hi.reshape(-1, 1)

        if schechter:
            # mean of the Schechter fit in each bin
            M_uv = np.linspace(bin_lo[:, 0], bin_hi[:, 0], 100)
            phi = load_uvlf_schechter(f"{drn}/{fname}", M_uv, cosmo_params)
            phi = np.trapezoid(phi, M_uv, axis=0) / dMuv
        else:
            # convert lgphi to cosmo_params
            lgphi = uvlf_z["lgphi"][sel].data
            phi = 10 ** (lgphi + dlgphi)

        area_degsq = uvlf_z["area_deg2"][sel].data
        data_vol_mpc3 = zbin_vol(area_degsq, z_min, z_max, cosmo_params)
        N_data = phi * dMuv * data_vol_mpc3

        UvlfData = namedtuple("UvlfData", Lf._fields)
        uv_lf_data = UvlfData(sig, bin_lo, bin_hi, N_data, True)

        z_phot_table = 10 ** jnp.linspace(
            jnp.log10(z_min), jnp.log10(z_max), n_z_phot_table
        )
        lc_args = (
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
        )

        lc_data = generate_lc_data(
            *lc_args,
            logmp_cutoff=lgmp_min,
            cosmo_params=cosmo_params,
        )

        uv_lfs.append(Uvlf(z_min, z_max, data_vol_mpc3, lc_data, uv_lf_data))
    return uv_lfs
