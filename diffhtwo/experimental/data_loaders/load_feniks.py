import warnings
from collections import namedtuple
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from astropy.io import ascii
from diffsky import diffndhist_lomem
from dsps.cosmology.defaults import DEFAULT_COSMOLOGY
from dsps.data_loaders.defaults import TransmissionCurve

from ..defaults import (
    FENIKS_AREA_DEG2,
    FENIKS_MAGK_THRESH,
    FENIKS_Z_MAX,
    FENIKS_Z_MIN,
    FilterInfo,
)
from ..latin_hypercube import latin_hypercube as lh
from ..lightcone_generators import generate_lc_data
from ..utils import add_random_rows, load_feniks_tcurve
from .space_utils import (
    AppMagFunc,
    ColorColor,
    CondColor,
    CondColorColor,
    MagColor,
    get_ccd_spaces_at_z,
    get_cmd_spaces_at_z,
    get_condc_spaces_at_z,
    get_condccd_spaces_at_z,
    get_mag_spaces_at_z,
    split_space_entries,
)

BASE_PATH = Path(__file__).resolve().parent.parent
FENIKS_FILTERS_PATH = BASE_PATH / "data" / "feniks_filters"


PHOT = "feniks_phot_selected.cat"
ZOUT = "feniks_zout_selected.ecsv"

Feniks = namedtuple(
    "Feniks",
    [
        "redshift",
        "mags",
        "mags_err",
        "mags_sels",
        "mags_labels",
        "spaces",
        "zbins",
        "filter_info",
        "parent_cut_idx",
        "data_sky_area_degsq",
        "color",
        "color_idx",
        "color_label",
    ],
)

# Latin hypercube defaults (currently unused)
LH_SIG = 3.0
LH_N_CENTROIDS = 30_000
LH_D_Z = 0.3

# space binning defaults
D_MAG_1d = 0.1
D_MAG_2d = 0.1
GAUSS_SIG_2d = 3.0
D_MAG_COND = 1.0

# Halo lightcone defaults
NUM_HALOS = 150
LGMP_MIN = 10.0
LGMP_MAX = 15.0
LC_SKY_AREA_DEGSQ = 100
N_Z_PHOT_TABLE = 30

ZP = 25.0


SPACES_AT_Z = [
    # {
    #     "z": (0.2, 0.35),
    #     "md": [
    #         ("u", True, (0.2, 0.35)),
    #         ("g", True, (0.2, 0.35)),
    #         ("r", True, (0.2, 0.35)),
    #         ("i", True, (0.2, 0.35)),
    #         ("z", True, (0.2, 0.35)),
    #         ("J", True, (0.2, 0.35)),
    #         ("H", True, (0.2, 0.35)),
    #         ("K", True, (0.2, 0.35)),
    #     ],
    #     "ccd": [("Gr_ri", True, (0.2, 0.35))],
    #     "cmd": [
    #         ("K_ri", True, (0.2, 0.35)),
    #         ("K_gr", True, (0.2, 0.35)),
    #         ("K_JH", True, (0.2, 0.35)),
    #         ("NB0816_iNB0816", False, (0.233, 0.251)),
    #     ],
    #     "condc": [
    #         ("K_ur", False, (0.2, 0.35)),
    #         ("K_gr", False, (0.2, 0.35)),
    #         ("K_ri", False, (0.2, 0.35)),
    #     ],
    #     "condccd": [
    #         ("K_ug_gr", False, (0.2, 0.35)),
    #         ("K_gr_ri", True, (0.2, 0.35)),
    #     ],
    # },
    {
        "z": (0.4, 0.7),
        "md": [
            ("u", True, (0.4, 0.7)),
            ("g", True, (0.4, 0.7)),
            ("r", True, (0.4, 0.7)),
            ("i", True, (0.4, 0.7)),
            ("z", True, (0.4, 0.7)),
            ("J", True, (0.4, 0.7)),
            ("H", True, (0.4, 0.7)),
            ("K", True, (0.4, 0.7)),
        ],
        "ccd": [("Gr_ri", True, (0.4, 0.7))],
        "cmd": [
            ("K_ri", True, (0.4, 0.7)),
            ("K_gr", True, (0.4, 0.7)),
            ("K_JH", True, (0.4, 0.7)),
            # ("NB0921_zNB0921", False, (0.3907, 0.4108)),
        ],
        "condc": [
            ("K_ur", False, (0.4, 0.7)),
            ("K_gr", False, (0.4, 0.7)),
            ("K_ri", False, (0.4, 0.7)),
        ],
        "condccd": [
            ("K_ug_gr", False, (0.4, 0.7)),
            ("K_gr_ri", True, (0.4, 0.7)),
        ],
    },
    {
        "z": (0.7, 1.0),
        "md": [
            ("u", True, (0.7, 1.0)),
            ("g", True, (0.7, 1.0)),
            ("r", True, (0.7, 1.0)),
            ("i", True, (0.7, 1.0)),
            ("z", True, (0.7, 1.0)),
            ("J", True, (0.7, 1.0)),
            ("H", True, (0.7, 1.0)),
            ("K", True, (0.7, 1.0)),
        ],
        "ccd": [("Rz_zJ", True, (0.7, 1.0))],
        "cmd": [
            ("K_ug", True, (0.7, 1.0)),
            ("K_rz", True, (0.7, 1.0)),
            ("K_JH", True, (0.7, 1.0)),
        ],
        "condc": [
            ("K_ur", False, (0.7, 1.0)),
            ("K_gr", False, (0.7, 1.0)),
            ("K_rz", False, (0.7, 1.0)),
        ],
        "condccd": [
            ("K_ug_gr", False, (0.7, 1.0)),
            ("K_ur_ri", False, (0.7, 1.0)),
            ("K_gr_ri", True, (0.7, 1.0)),
        ],
    },
    {
        "z": (1.0, 1.5),
        "md": [
            ("u", True, (1.0, 1.5)),
            ("g", True, (1.0, 1.5)),
            ("r", True, (1.0, 1.5)),
            ("i", True, (1.0, 1.5)),
            ("z", True, (1.0, 1.5)),
            ("J", True, (1.0, 1.5)),
            ("H", True, (1.0, 1.5)),
            ("K", True, (1.0, 1.5)),
        ],
        "ccd": [("Rz_zJ", True, (1.0, 1.5))],
        "cmd": [
            ("K_ug", True, (1.0, 1.5)),
            ("K_rz", True, (1.0, 1.5)),
            ("K_JH", True, (1.0, 1.5)),
        ],
        "condc": [
            ("K_ur", False, (1.0, 1.5)),
            ("K_gr", False, (1.0, 1.5)),
            ("K_rz", False, (1.0, 1.5)),
        ],
        "condccd": [
            ("K_ug_gr", False, (1.0, 1.5)),
            ("K_ur_ri", False, (1.0, 1.5)),
            ("K_gr_rz", True, (1.0, 1.5)),
        ],
    },
    {
        "z": (1.5, 2.0),
        "md": [
            ("u", True, (1.5, 2.0)),
            ("g", True, (1.5, 2.0)),
            ("r", True, (1.5, 2.0)),
            ("i", True, (1.5, 2.0)),
            ("z", True, (1.5, 2.0)),
            ("J", True, (1.5, 2.0)),
            ("H", True, (1.5, 2.0)),
            ("K", True, (1.5, 2.0)),
        ],
        "ccd": [("ZJ_JH", True, (1.5, 2.0)), ("Ug_gr", True, (1.5, 2.0))],
        "cmd": [
            ("K_ug", True, (1.5, 2.0)),
            ("K_gr", True, (1.5, 2.0)),
            ("K_JH", True, (1.5, 2.0)),
        ],
        "condc": [
            ("K_ur", False, (1.5, 2.0)),
            ("K_gr", False, (1.5, 2.0)),
            ("K_rz", False, (1.5, 2.0)),
        ],
        "condccd": [
            ("K_ug_gr", False, (1.5, 2.0)),
            ("K_ur_ri", False, (1.5, 2.0)),
            ("K_gr_rz", True, (1.5, 2.0)),
        ],
    },
]


def get_mag_ab_col(phot_table, col_name, zp=ZP):
    flux = phot_table["fcol_" + col_name]
    err = phot_table["ecol_" + col_name]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        mag_ab_col = -2.5 * np.log10(flux) + zp
        mag_err_col = (2.5 / np.log(10)) * err / flux

    mag_ab_col[~np.isfinite(mag_ab_col)] = -99.0
    mag_err_col[~np.isfinite(mag_err_col)] = -99.0

    return mag_ab_col.data, mag_err_col.data


def get_mag_ab_tot(phot_table, col_name, zp=ZP):
    flux = phot_table["fcol_" + col_name]
    err = phot_table["ecol_" + col_name]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        mag_ab_tot = -2.5 * np.log10(flux * phot_table["aper_to_tot_corr"]) + zp
        mag_err_tot = (2.5 / np.log(10)) * err / flux

    mag_ab_tot[~np.isfinite(mag_ab_tot)] = -99.0
    mag_err_tot[~np.isfinite(mag_err_tot)] = -99.0

    return mag_ab_tot.data, mag_err_tot.data


def refresh_lh_centroids(DATASET, lh_d_mag):
    lh_centroids, d_centroids = get_lh_centroids(DATASET.dataset, lh_d_mag)

    dataset_sig = jnp.zeros(lh_centroids.shape) + (d_centroids / 2)
    lh_centroids_lo = lh_centroids - (d_centroids / 2)
    lh_centroids_hi = lh_centroids + (d_centroids / 2)
    N_data_lh = diffndhist_lomem.tw_ndhist(
        DATASET.dataset,
        dataset_sig,
        lh_centroids_lo,
        lh_centroids_hi,
    )

    DATASET = DATASET._replace(
        lh_centroids=lh_centroids, d_centroids=d_centroids, N_data=N_data_lh
    )

    return DATASET


def get_lh_centroids(dataset, lh_d_mag):
    mu = np.mean(dataset, axis=0)

    mu[0] = mu[0] + 0.4  # u - g
    mu[-3] = mu[-3] - 1.0  # u
    mu[-2] = mu[-2] - 1.0  # K

    cov = np.cov(dataset.T)

    lh_centroids = lh.latin_hypercube_from_cov(
        mu, cov, LH_SIG, LH_N_CENTROIDS, seed=None
    )

    redshift_mask = (lh_centroids[:, -1] > (FENIKS_Z_MIN + (LH_D_Z / 2))) & (
        lh_centroids[:, -1] < (FENIKS_Z_MAX - (LH_D_Z / 2))
    )
    k_mask = lh_centroids[:, -2] < FENIKS_MAGK_THRESH
    u_mask = lh_centroids[:, -3] < 24.9
    lh_centroids = lh_centroids[redshift_mask & k_mask & u_mask]

    redshift_centers = [0.45, 0.95, 1.45, 1.95, 2.45, 2.95, 3.45, 3.95]
    k_mins = [16, 17.8, 19, 19.7, 20.2, 20.8, 21.2, 21.8]
    coeffs = np.polyfit(redshift_centers, k_mins, deg=2)
    k_min = np.poly1d(coeffs)
    k_bright = lh_centroids[:, -2] > k_min(lh_centroids[:, -1])
    lh_centroids = lh_centroids[k_bright]

    d_centroids = jnp.ones_like(lh_centroids) * lh_d_mag
    d_centroids = d_centroids.at[:, -1].set(LH_D_Z)

    return lh_centroids, d_centroids


def get_feniks_data(
    drn,
    ran_key,
    ssp_data,
    spaces_at_z=SPACES_AT_Z,
    d_mag_1d=D_MAG_1d,
    d_mag_2d=D_MAG_2d,
    gauss_sig_2d=GAUSS_SIG_2d,
    d_mag_cond=D_MAG_COND,
    phot=PHOT,
    zout=ZOUT,
    num_halos=NUM_HALOS,
    lgmp_min=LGMP_MIN,
    lgmp_max=LGMP_MAX,
    lc_sky_area_degsq=LC_SKY_AREA_DEGSQ,
    n_z_phot_table=N_Z_PHOT_TABLE,
    add_random_rows_for_testing=False,
    testing=False,
    cosmo_params=DEFAULT_COSMOLOGY,
):
    drn_path = Path(drn)
    phot = ascii.read(drn_path / phot)
    zout = ascii.read(drn_path / zout)

    if add_random_rows_for_testing:
        phot = add_random_rows(phot, N=400)
        zout = add_random_rows(zout, N=400)

    # get total and optimal aperture (for colors) mags
    megacam_uS_col, megacam_uS_col_err = get_mag_ab_col(phot, "MegaCam_uS")
    megacam_uS_tot, megacam_uS_tot_err = get_mag_ab_tot(phot, "MegaCam_uS")

    hsc_g_col, hsc_g_col_err = get_mag_ab_col(phot, "HSC_G")
    hsc_g_tot, hsc_g_tot_err = get_mag_ab_tot(phot, "HSC_G")

    hsc_r_col, hsc_r_col_err = get_mag_ab_col(phot, "HSC_R")
    hsc_r_tot, hsc_r_tot_err = get_mag_ab_tot(phot, "HSC_R")

    hsc_i_col, hsc_i_col_err = get_mag_ab_col(phot, "HSC_I")
    hsc_i_tot, hsc_i_tot_err = get_mag_ab_tot(phot, "HSC_I")

    nb0816_col, nb0816_col_err = get_mag_ab_col(phot, "NB0816")
    nb0816_tot, nb0816_tot_err = get_mag_ab_tot(phot, "NB0816")

    hsc_z_col, hsc_z_col_err = get_mag_ab_col(phot, "HSC_Z")
    hsc_z_tot, hsc_z_tot_err = get_mag_ab_tot(phot, "HSC_Z")

    nb0921_col, nb0921_col_err = get_mag_ab_col(phot, "NB0921")
    nb0921_tot, nb0921_tot_err = get_mag_ab_tot(phot, "NB0921")

    uds_J_col, uds_J_col_err = get_mag_ab_col(phot, "UDS_J")
    uds_J_tot, uds_J_tot_err = get_mag_ab_tot(phot, "UDS_J")

    uds_H_col, uds_H_col_err = get_mag_ab_col(phot, "UDS_H")
    uds_H_tot, uds_H_tot_err = get_mag_ab_tot(phot, "UDS_H")

    uds_K_col, uds_K_col_err = get_mag_ab_col(phot, "UDS_K")
    uds_K_tot, uds_K_tot_err = get_mag_ab_tot(phot, "UDS_K")

    """
    The FENIKS_AREA_DEG2 is calculated using individual band masks which were used to assign
    flux in a given band to -99.0. for objects near bright stars, etc.
    This means that the removal of objects as below will be mostly from the masked areas already taken into account in area calculation.
    That's good. However, the masks sets flux=-99.0 only for bad areas. What about objects with flux<0 & flux!=-99.0, essentially the droputs?
    These objects will get their magnitudes be set to -99.0 through the get_mag_ab functions above. So, they will
    also be removed below. It turns out that's ok! We don't need to rederive area due to dropout removal because, these dropouts will anyway be discarded
    due to the magnitude cuts defined in feniks_mag_thresh
    """
    clean = (
        (megacam_uS_col != -99.0)
        & (megacam_uS_tot != -99.0)
        & (hsc_g_col != -99.0)
        & (hsc_g_tot != -99.0)
        & (hsc_r_col != -99.0)
        & (hsc_r_tot != -99.0)
        & (hsc_i_col != -99.0)
        & (hsc_i_tot != -99.0)
        & (nb0816_col != -99.0)
        & (nb0816_tot != -99.0)
        & (hsc_z_col != -99.0)
        & (hsc_z_tot != -99.0)
        & (nb0921_col != -99.0)
        & (nb0921_tot != -99.0)
        & (uds_J_col != -99.0)
        & (uds_J_tot != -99.0)
        & (uds_H_col != -99.0)
        & (uds_H_tot != -99.0)
        & (uds_K_col != -99.0)
        & (uds_K_tot != -99.0)
    )

    phot = phot[clean]
    zout = zout[clean]
    z_best = zout["z_phot"].data

    megacam_uS_col = megacam_uS_col[clean]
    megacam_uS_tot = megacam_uS_tot[clean]
    megacam_uS_col_err = megacam_uS_col_err[clean]
    megacam_uS_tot_err = megacam_uS_tot_err[clean]

    hsc_g_col = hsc_g_col[clean]
    hsc_g_tot = hsc_g_tot[clean]
    hsc_g_col_err = hsc_g_col_err[clean]
    hsc_g_tot_err = hsc_g_tot_err[clean]

    hsc_r_col = hsc_r_col[clean]
    hsc_r_tot = hsc_r_tot[clean]
    hsc_r_col_err = hsc_r_col_err[clean]
    hsc_r_tot_err = hsc_r_tot_err[clean]

    hsc_i_col = hsc_i_col[clean]
    hsc_i_tot = hsc_i_tot[clean]
    hsc_i_col_err = hsc_i_col_err[clean]
    hsc_i_tot_err = hsc_i_tot_err[clean]

    nb0816_col = nb0816_col[clean]
    nb0816_tot = nb0816_tot[clean]
    nb0816_col_err = nb0816_col_err[clean]
    nb0816_tot_err = nb0816_tot_err[clean]

    hsc_z_col = hsc_z_col[clean]
    hsc_z_tot = hsc_z_tot[clean]
    hsc_z_col_err = hsc_z_col_err[clean]
    hsc_z_tot_err = hsc_z_tot_err[clean]

    nb0921_col = nb0921_col[clean]
    nb0921_tot = nb0921_tot[clean]
    nb0921_col_err = nb0921_col_err[clean]
    nb0921_tot_err = nb0921_tot_err[clean]

    uds_J_col = uds_J_col[clean]
    uds_J_tot = uds_J_tot[clean]
    uds_J_col_err = uds_J_col_err[clean]
    uds_J_tot_err = uds_J_tot_err[clean]

    uds_H_col = uds_H_col[clean]
    uds_H_tot = uds_H_tot[clean]
    uds_H_col_err = uds_H_col_err[clean]
    uds_H_tot_err = uds_H_tot_err[clean]

    uds_K_col = uds_K_col[clean]
    uds_K_tot = uds_K_tot[clean]
    uds_K_col_err = uds_K_col_err[clean]
    uds_K_tot_err = uds_K_tot_err[clean]

    mags = np.vstack(
        (
            megacam_uS_tot,
            hsc_g_tot,
            hsc_r_tot,
            hsc_i_tot,
            nb0816_tot,
            hsc_z_tot,
            nb0921_tot,
            uds_J_tot,
            uds_H_tot,
            uds_K_tot,
        )
    ).T

    mags_err = np.vstack(
        (
            megacam_uS_tot_err,
            hsc_g_tot_err,
            hsc_r_tot_err,
            hsc_i_tot_err,
            nb0816_tot_err,
            hsc_z_tot_err,
            nb0921_tot_err,
            uds_J_tot_err,
            uds_H_tot_err,
            uds_K_tot_err,
        )
    ).T

    mag_labels = [
        r"$uS_{MegaCam}$",
        r"$g_{HSC}$",
        r"$r_{HSC}$",
        r"$i_{HSC}$",
        r"$NB0816_{HSC}$",
        r"$z_{HSC}$",
        r"$NB0921_{HSC}$",
        r"$J_{UDS}$",
        r"$H_{UDS}$",
        r"$K_{UDS}$",
    ]

    feniks_mag_thresh = FeniksFilters(
        MegaCam_uS=(21.4, 25.7),
        HSC_G=(20.6, 25.4),
        HSC_R=(19.8, 25.1),
        HSC_I=(19.0, 25.0),
        NB0816=(19.0, 24.3),
        HSC_Z=(18.8, 24.7),
        NB0921=(18.8, 24.4),
        UDS_J=(18.4, 24.3),
        UDS_H=(18.2, 24.2),
        UDS_K=(18.0, FENIKS_MAGK_THRESH),
    )

    # Transmission curves and filter mag thresholds
    tcurves = []
    mag_sel_per_band = []

    K_mag_thresh = getattr(feniks_mag_thresh, "UDS_K")
    K_idx = FeniksFilters._fields.index("UDS_K")
    K_mag_sel = (mags[:, K_idx] > K_mag_thresh[0]) & (mags[:, K_idx] < K_mag_thresh[1])
    for f in range(len(FeniksFilters._fields)):
        feniks_filter = FeniksFilters._fields[f]

        tcurve_filename = FENIKS_FILTERS_PATH / f"{feniks_filter}.txt"
        feniks_filter_wave_aa, feniks_filter_trans = load_feniks_tcurve(tcurve_filename)
        tcurves.append(TransmissionCurve(feniks_filter_wave_aa, feniks_filter_trans))

        mag_limit = getattr(feniks_mag_thresh, feniks_filter)
        mag_sel = (mags[:, f] > mag_limit[0]) & (mags[:, f] < mag_limit[1])
        mag_sel *= K_mag_sel

        mag_sel_per_band.append(mag_sel)

    mags_sels = np.vstack(mag_sel_per_band).T
    filter_info = FilterInfo(feniks_mag_thresh, tcurves)

    # derive colors from mags
    megacam_hsc_uSg = megacam_uS_col - hsc_g_col
    hsc_gr = hsc_g_col - hsc_r_col
    hsc_ri = hsc_r_col - hsc_i_col
    hsc_iz = hsc_i_col - hsc_z_col
    hsc_uds_zJ = hsc_z_col - uds_J_col
    uds_JH = uds_J_col - uds_H_col
    uds_HK = uds_H_col - uds_K_col

    # stack colors_mag
    color = np.vstack(
        (
            megacam_hsc_uSg,
            hsc_gr,
            hsc_ri,
            hsc_iz,
            hsc_uds_zJ,
            uds_JH,
            uds_HK,
        )
    ).T

    color_idx = [[0, 1], [1, 2], [2, 3], [3, 5], [5, 7], [7, 8], [8, 9]]

    color_label = [
        r"$u - g$",
        r"$g - r$",
        r"$r - i$",
        r"$i - z$",
        r"$z - J$",
        r"$J - H$",
        r"$H - K$",
    ]

    ##############################################################################
    spaces = []
    z_bins = np.array([sp["z"] for sp in spaces_at_z])
    for zbin in range(len(z_bins)):
        z_min, z_max = z_bins[zbin]

        md, md_fit, md_z = split_space_entries(spaces_at_z[zbin].get("md", []))
        ccd, ccd_fit, ccd_z = split_space_entries(spaces_at_z[zbin].get("ccd", []))
        cmd, cmd_fit, cmd_z = split_space_entries(spaces_at_z[zbin].get("cmd", []))
        condc, condc_fit, condc_z = split_space_entries(
            spaces_at_z[zbin].get("condc", [])
        )
        condccd, condccd_fit, condccd_z = split_space_entries(
            spaces_at_z[zbin].get("condccd", [])
        )

        mag_namedtuples = {i: namedtuple(i, AppMagFunc._fields) for i in md}
        ccd_namedtuples = {i: namedtuple(i, ColorColor._fields) for i in ccd}
        cmd_namedtuples = {i: namedtuple(i, MagColor._fields) for i in cmd}
        condc_namedtuples = {i: namedtuple(i, CondColor._fields) for i in condc}
        condccd_namedtuples = {
            i: namedtuple(i, CondColorColor._fields) for i in condccd
        }

        Spaces = namedtuple(
            "Spaces",
            [
                "z_min",
                "z_max",
                "lc_data",
                *[f"md_{n}" for n in mag_namedtuples],
                *[f"ccd_{n}" for n in ccd_namedtuples],
                *[f"cmd_{n}" for n in cmd_namedtuples],
                *[f"condc_{n}" for n in condc_namedtuples],
                *[f"condccd_{n}" for n in condccd_namedtuples],
            ],
        )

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
        )

        mag_z_tuples = get_mag_spaces_at_z(
            mag_namedtuples,
            FeniksFilters,
            md_z,
            md_fit,
            z_best,
            mags_sels,
            mags,
            K_idx,
            d_mag_1d,
            lc_sky_area_degsq,
            data_sky_area_degsq=FENIKS_AREA_DEG2,
        )

        ccd_z_tuples = get_ccd_spaces_at_z(
            ccd_namedtuples,
            FeniksFilters,
            ccd_z,
            ccd_fit,
            z_best,
            mags_sels,
            mags,
            K_idx,
            d_mag_2d,
            gauss_sig_2d,
            lc_sky_area_degsq,
            data_sky_area_degsq=FENIKS_AREA_DEG2,
        )

        cmd_z_tuples = get_cmd_spaces_at_z(
            cmd_namedtuples,
            FeniksFilters,
            cmd_z,
            cmd_fit,
            z_best,
            mags_sels,
            mags,
            K_idx,
            d_mag_2d,
            gauss_sig_2d,
            lc_sky_area_degsq,
            data_sky_area_degsq=FENIKS_AREA_DEG2,
            mags_err=mags_err,
            ZP=ZP,
        )

        condc_z_lists = get_condc_spaces_at_z(
            condc_namedtuples,
            FeniksFilters,
            condc_z,
            condc_fit,
            z_best,
            mags_sels,
            mags,
            K_idx,
            d_mag_1d,
            d_mag_cond,
            lc_sky_area_degsq,
            data_sky_area_degsq=FENIKS_AREA_DEG2,
        )

        condccd_z_lists = get_condccd_spaces_at_z(
            condccd_namedtuples,
            FeniksFilters,
            condccd_z,
            condccd_fit,
            z_best,
            mags_sels,
            mags,
            K_idx,
            d_mag_2d,
            gauss_sig_2d,
            d_mag_cond,
            lc_sky_area_degsq,
            data_sky_area_degsq=FENIKS_AREA_DEG2,
        )

        spaces.append(
            Spaces(
                z_min,
                z_max,
                lc_data,
                *mag_z_tuples,
                *ccd_z_tuples,
                *cmd_z_tuples,
                *condc_z_lists,
                *condccd_z_lists,
            )
        )

    return Feniks(
        z_best,
        mags,
        mags_err,
        mags_sels,
        mag_labels,
        spaces,
        z_bins,
        filter_info,
        K_idx,
        FENIKS_AREA_DEG2,
        color,
        color_idx,
        color_label,
    )


def get_feniks_fitting_data(
    feniks_drn,
    ran_key,
    ssp_data,
    spaces_at_z=SPACES_AT_Z,
    d_mag_1d=D_MAG_1d,
    d_mag_2d=D_MAG_2d,
    gauss_sig_2d=GAUSS_SIG_2d,
    d_mag_cond=D_MAG_COND,
    phot=PHOT,
    zout=ZOUT,
    num_halos=NUM_HALOS,
    lgmp_min=LGMP_MIN,
    lgmp_max=LGMP_MAX,
    add_random_rows_for_testing=False,
    testing=False,
):
    feniks = get_feniks_data(
        feniks_drn,
        ran_key,
        ssp_data,
        spaces_at_z=spaces_at_z,
        d_mag_1d=d_mag_1d,
        d_mag_2d=d_mag_2d,
        gauss_sig_2d=gauss_sig_2d,
        d_mag_cond=d_mag_cond,
        phot=phot,
        zout=zout,
        num_halos=num_halos,
        lgmp_min=lgmp_min,
        lgmp_max=lgmp_max,
        add_random_rows_for_testing=add_random_rows_for_testing,
    )
    remove = {"mags_labels", "color_label"}
    FeniksFitting = namedtuple("Feniks", [f for f in feniks._fields if f not in remove])
    feniks_fitting_data = FeniksFitting(
        **{f: getattr(feniks, f) for f in FeniksFitting._fields}
    )

    return feniks_fitting_data


FeniksFilters = namedtuple(
    "FeniksFilters",
    [
        "MegaCam_uS",
        "HSC_G",
        "HSC_R",
        "HSC_I",
        "NB0816",
        "HSC_Z",
        "NB0921",
        "UDS_J",
        "UDS_H",
        "UDS_K",
    ],
)
