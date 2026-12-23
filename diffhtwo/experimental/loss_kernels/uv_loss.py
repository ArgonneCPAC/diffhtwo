import jax.numpy as jnp
from jax import jit as jjit

from ..kernels.N_line import N_UV
from ..param_utils import get_param_collection_from_u_theta
from .loss_functions import negbinom_nll


@jjit
def get_uv_loss_multiz(
    ran_key,
    uv_wave_aa,
    data,
    param_collection,
):
    line_wave_table = jnp.array([uv_wave_aa])
    uv_loss = 0.0
    for z in range(len(data)):
        z_data = data[z]

        N_model = N_UV(
            ran_key,
            line_wave_table,
            z_data,
            param_collection,
        )

        N_model = (N_model / z_data.lc_data.lc_tot_vol_mpc3) * z_data.data_vol_mpc3
        N_data = z_data.uv_lf_data.N_data

        uv_loss += negbinom_nll(N_model, N_data, f=0.2)

    return uv_loss


def _loss_uv_kern_multiz(
    u_theta,
    ran_key,
    uv_wave_aa,
    data,
):
    param_collection = get_param_collection_from_u_theta(u_theta)
    uv_loss_args = (
        ran_key,
        uv_wave_aa,
        data,
        param_collection,
    )
    uv_loss = get_uv_loss_multiz(*uv_loss_args)
    return uv_loss
