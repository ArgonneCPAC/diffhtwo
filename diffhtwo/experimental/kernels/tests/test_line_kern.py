import numpy as np
import pytest
from diffsky.sed_models.ou26.diffsky_param_wrapper_merging import (
    DEFAULT_PARAM_COLLECTION,
)
from diffsky.sed_models.ou26.ssp_err_model.defaults import ZERO_SSPERR_PARAMS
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


def _grey_param_collection(dmag):
    """Shift every band by the same dmag via the SSP error model"""
    dr_keys = [k for k in ZERO_SSPERR_PARAMS._fields if "_dr_y" in k]
    grey = ZERO_SSPERR_PARAMS._replace(**{k: dmag for k in dr_keys})
    return DEFAULT_PARAM_COLLECTION._replace(ssperr_params=grey)


@pytest.mark.parametrize("ssperr_dmag", [None, -0.5, 0.5])
def test_line_kern_dustfree(
    ssperr_dmag, fake_subset_ssp_data, hizels_fitting_data, feniks
):
    """A(Halpha) is non-negative even under a large SSP offset, which only holds
    if the dust-free line luminosity gets the same SSP error as the dusty one"""
    ssp_data, emline_wave_aa = fake_subset_ssp_data
    param_collection = (
        DEFAULT_PARAM_COLLECTION
        if ssperr_dmag is None
        else _grey_param_collection(ssperr_dmag)
    )

    # The fake SSP data give log L_Halpha ~ 45-48, above the HiZELS bins, so
    # use bins that cover the model galaxies
    lg_Lbin_lo = np.arange(44.0, 48.5, 0.5)
    lg_Lbin_edges = (lg_Lbin_lo, lg_Lbin_lo + 0.5)

    *_, lg_halpha_LF_dustfree, A_halpha_med = get_halpha_LF_q_ms_burst(
        jran.key(0),
        param_collection,
        emline_wave_aa,
        lg_Lbin_edges,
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
