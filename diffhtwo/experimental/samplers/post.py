############################################
#  code adapted from Natalia Rodriguez's  ##
############################################
from diffsky.experimental.inference import prior, utils
from diffsky.sed_models.ou26 import diffsky_param_wrapper_merging as dpwm
from jax import random as jran

from ..loss_kernels.emline_loss import get_emline_loss_multi_line_multi_z
from ..loss_kernels.phot_loss import get_phot_loss_2d_multiz
from ..loss_kernels.uv_loss import get_uv_loss_multiz

# same as w_hizels and w_uv in fit_fsmhu
W_HIZELS = 100.0
W_UV = 30.0


def loglikelihood_from_param_coll(
    param_coll,
    sdss_fitting_data,
    feniks_fitting_data,
    minerva_fitting_data,
    hizels_fitting_data,
    uv_fitting_data,
    lik_key,
):
    (
        sdss_sed_key,
        feniks_sed_key,
        minerva_sed_key,
        hizels_sed_key,
        uv_sed_key,
    ) = jran.split(lik_key, 5)

    sdss_loglik = -1 * get_phot_loss_2d_multiz(
        sdss_sed_key,
        param_coll,
        sdss_fitting_data.spaces,
        sdss_fitting_data.filter_info.mag_thresh,
    )

    feniks_loglik = -1 * get_phot_loss_2d_multiz(
        feniks_sed_key,
        param_coll,
        feniks_fitting_data.spaces,
        feniks_fitting_data.filter_info.mag_thresh,
    )

    minerva_loglik = -1 * get_phot_loss_2d_multiz(
        minerva_sed_key,
        param_coll,
        minerva_fitting_data.spaces,
        minerva_fitting_data.filter_info.mag_thresh,
    )

    hizels_loglik = -1 * get_emline_loss_multi_line_multi_z(
        hizels_sed_key,
        param_coll,
        hizels_fitting_data,
    )

    uv_loglik = -1 * get_uv_loss_multiz(
        uv_sed_key,
        uv_fitting_data,
        param_coll,
    )

    return (
        sdss_loglik
        + feniks_loglik
        + minerva_loglik
        + W_HIZELS * hizels_loglik
        + W_UV * uv_loglik
    )


def flat_loglikelihood_fn(
    var_uparam_flat,
    diffsky_params,
    sdss_fitting_data,
    feniks_fitting_data,
    minerva_fitting_data,
    hizels_fitting_data,
    uv_fitting_data,
    lik_key,
):
    # \theta* from \theta-*_var
    uparam_coll = utils.get_uparam_coll_from_var_uparam_flat(
        var_uparam_flat, diffsky_params
    )
    # \theta from \theta*
    param_coll = dpwm.get_param_collection_from_u_param_collection(*uparam_coll)

    return loglikelihood_from_param_coll(
        param_coll,
        sdss_fitting_data,
        feniks_fitting_data,
        minerva_fitting_data,
        hizels_fitting_data,
        uv_fitting_data,
        lik_key,
    )


def flat_logposterior_fn(
    var_uparam_flat,
    diffsky_params,
    sdss_fitting_data,
    feniks_fitting_data,
    minerva_fitting_data,
    hizels_fitting_data,
    uv_fitting_data,
    var_flat_idx,
    lik_key,
):
    loglik = flat_loglikelihood_fn(
        var_uparam_flat,
        diffsky_params,
        sdss_fitting_data,
        feniks_fitting_data,
        minerva_fitting_data,
        hizels_fitting_data,
        uv_fitting_data,
        lik_key,
    )

    logprior = prior.flat_logprior_fn(var_uparam_flat, diffsky_params, var_flat_idx)

    return loglik + logprior
