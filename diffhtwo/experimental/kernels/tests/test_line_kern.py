import numpy as np
from diffsky.param_utils.diffsky_param_wrapper_merging import DEFAULT_PARAM_COLLECTION
from jax import random as jran

from ..line_kern import get_A_line_median, get_halpha_LF_q_ms_burst


def test_line_kern(fake_subset_ssp_data, hizels_fitting_data, feniks):
    ssp_data, emline_wave_aa = fake_subset_ssp_data

    ran_key = jran.key(0)

    _res = get_halpha_LF_q_ms_burst(
        ran_key,
        DEFAULT_PARAM_COLLECTION,
        emline_wave_aa,
        hizels_fitting_data.lg_Lbin_edges[0][0],
        hizels_fitting_data.z[0][0],
        hizels_fitting_data.dz[0][0],
        ssp_data,
        feniks.filter_info.tcurves,
    )
    (
        lgL_bin_centers,
        lg_halpha_LF,
        lg_halpha_LF_q,
        lg_halpha_LF_ms,
        lg_halpha_LF_burst,
        lg_halpha_LF_in_situ,
        phot_kern_results,
        spec_kern_results,
        lg_halpha_Lbin_edges,
        lc_data,
    ) = _res
    assert np.isfinite(lg_halpha_LF.all())
    assert np.isfinite(lg_halpha_LF_q.all())
    assert np.isfinite(lg_halpha_LF_ms.all())
    assert np.isfinite(lg_halpha_LF_burst.all())


def test_line_kern_dustfree(fake_subset_ssp_data, hizels_fitting_data, feniks):
    ssp_data, emline_wave_aa = fake_subset_ssp_data

    *_, lg_halpha_LF_dustfree, A_halpha_med = get_halpha_LF_q_ms_burst(
        jran.key(0),
        DEFAULT_PARAM_COLLECTION,
        emline_wave_aa,
        hizels_fitting_data.lg_Lbin_edges[0][0],
        hizels_fitting_data.z[0][0],
        hizels_fitting_data.dz[0][0],
        ssp_data,
        feniks.filter_info.tcurves,
        return_dustfree=True,
    )
    assert np.isfinite(lg_halpha_LF_dustfree).all()
    assert lg_halpha_LF_dustfree.shape == A_halpha_med.shape

    # dust can only dim the line
    has_gals = np.isfinite(A_halpha_med)
    assert has_gals.any()
    assert (A_halpha_med[has_gals] >= 0).all()


def test_get_A_line_median():
    # 3 galaxies with the same observed luminosity but different attenuation
    A_line = np.array([0.5, 1.0, 1.5])
    linelum = np.array([1e41, 1e41, 1e41])
    linelum_nodust = linelum * 10 ** (0.4 * A_line)

    # all 3 galaxies are in the first bin, and the second bin is empty
    bin_lo = np.array([40.5, 41.5])
    bin_hi = np.array([41.5, 42.5])
    lg_Lbin_edges = (bin_lo, bin_hi)

    # equal weights: the middle value
    weight = np.array([1.0, 1.0, 1.0])
    A_med = get_A_line_median(linelum, linelum_nodust, weight, lg_Lbin_edges)
    assert np.allclose(A_med[0], 1.0)
    assert np.isnan(A_med[1])

    # most of the weight on the last galaxy: its value
    weight = np.array([1.0, 1.0, 5.0])
    A_med = get_A_line_median(linelum, linelum_nodust, weight, lg_Lbin_edges)
    assert np.allclose(A_med[0], 1.5)
