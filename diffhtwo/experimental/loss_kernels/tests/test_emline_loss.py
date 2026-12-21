import numpy as np
from diffsky.sed_models.ou26.diffsky_param_wrapper_merging import (
    DEFAULT_PARAM_COLLECTION,
)
from jax import random as jran

from ... import param_utils as pu
from ..emline_loss import _loss_emline_kern, get_emline_loss


def test_emline_loss(fake_subset_ssp_data, hizels_fitting_data):
    ssp_data, emline_wave_aa = fake_subset_ssp_data

    # pick first line, first zbin
    line_wave_aa = hizels_fitting_data.line_wave_aa[0]
    lg_Lbin_edges = hizels_fitting_data.lg_Lbin_edges[0][0]
    N_data = hizels_fitting_data.N_data[0][0]
    vol_Mpc3_data = hizels_fitting_data.vol_Mpc3_data[0][0]
    lc_data = hizels_fitting_data.lc_data[0][0]

    ran_key = jran.key(0)

    emline_loss = get_emline_loss(
        ran_key,
        line_wave_aa,
        lg_Lbin_edges,
        N_data,
        vol_Mpc3_data,
        lc_data,
        DEFAULT_PARAM_COLLECTION,
    )

    assert np.isfinite(emline_loss)

    u_theta = pu.get_u_theta_from_param_collection(DEFAULT_PARAM_COLLECTION)
    emline_loss_kern = _loss_emline_kern(
        u_theta,
        ran_key,
        line_wave_aa,
        lg_Lbin_edges,
        N_data,
        vol_Mpc3_data,
        lc_data,
    )
    assert np.isfinite(emline_loss_kern)
