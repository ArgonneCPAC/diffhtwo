import jax.numpy as jnp
from diffsky import diffndhist_lomem
from jax import jit as jjit

from .lc_photline_kern import mc_photline_kern_merging_wrapper
from .uv_luminosity import compute_M_UV_from_L_UV


@jjit
def N_linelum(
    ran_key,
    line_wave_table,
    lg_Lbin_edges,
    lc_data,
    param_collection,
):
    (
        phot_data,
        phot_randoms,
        photline_data,
    ) = mc_photline_kern_merging_wrapper(
        ran_key,
        param_collection,
        lc_data,
        line_wave_table,
    )

    gal_weight = lc_data.cen_weight * lc_data.sat_weight

    lo, hi = lg_Lbin_edges
    sig = (hi - lo).reshape(-1, 1) / 2
    Lbin_lo = lo.reshape(-1, 1)
    Lbin_hi = hi.reshape(-1, 1)

    weight_q = phot_data.weights_q
    weight_ms = phot_data.weights_ms
    weight_bursty = phot_data.weights_bursty

    # ms
    lg_linelum_ms = jnp.log10(photline_data.linelum_ms)
    N_linelum_ms = diffndhist_lomem.tw_ndhist_weighted(
        lg_linelum_ms,
        sig,
        gal_weight * weight_ms,
        Lbin_lo,
        Lbin_hi,
    )

    # q
    lg_linelum_q = jnp.log10(photline_data.linelum_q)
    N_linelum_q = diffndhist_lomem.tw_ndhist_weighted(
        lg_linelum_q,
        sig,
        gal_weight * weight_q,
        Lbin_lo,
        Lbin_hi,
    )

    # bursty
    lg_linelum_bursty = jnp.log10(photline_data.linelum_bursty)
    N_linelum_bursty = diffndhist_lomem.tw_ndhist_weighted(
        lg_linelum_bursty,
        sig,
        gal_weight * weight_bursty,
        Lbin_lo,
        Lbin_hi,
    )

    N_linelum_composite = N_linelum_ms + N_linelum_q + N_linelum_bursty

    return N_linelum_composite


@jjit
def N_UV(
    ran_key,
    line_wave_table,
    z_data,
    param_collection,
):
    (
        phot_data,
        phot_randoms,
        photline_data,
    ) = mc_photline_kern_merging_wrapper(
        ran_key,
        param_collection,
        z_data.lc_data,
        line_wave_table,
    )

    gal_weight = z_data.lc_data.cen_weight * z_data.lc_data.sat_weight

    weight_q = phot_data.weights_q
    weight_ms = phot_data.weights_ms
    weight_bursty = phot_data.weights_bursty

    # ms
    M_UV_ms = compute_M_UV_from_L_UV(photline_data.linelum_ms)
    N_UV_ms = diffndhist_lomem.tw_ndhist_weighted(
        M_UV_ms,
        z_data.uv_lf_data.sig,
        gal_weight * weight_ms,
        z_data.uv_lf_data.bin_lo,
        z_data.uv_lf_data.bin_hi,
    )

    # q
    M_UV_q = compute_M_UV_from_L_UV(photline_data.linelum_q)
    N_UV_q = diffndhist_lomem.tw_ndhist_weighted(
        M_UV_q,
        z_data.uv_lf_data.sig,
        gal_weight * weight_q,
        z_data.uv_lf_data.bin_lo,
        z_data.uv_lf_data.bin_hi,
    )

    # bursty
    M_UV_bursty = compute_M_UV_from_L_UV(photline_data.linelum_bursty)
    N_UV_bursty = diffndhist_lomem.tw_ndhist_weighted(
        M_UV_bursty,
        z_data.uv_lf_data.sig,
        gal_weight * weight_bursty,
        z_data.uv_lf_data.bin_lo,
        z_data.uv_lf_data.bin_hi,
    )

    N_UV_composite = N_UV_ms + N_UV_q + N_UV_bursty

    return N_UV_composite


@jjit
def N_linelum2(
    ran_key,
    line_wave_table,
    z_data,
    param_collection,
):
    (
        phot_data,
        phot_randoms,
        photline_data,
    ) = mc_photline_kern_merging_wrapper(
        ran_key,
        param_collection,
        z_data.lc_data,
        line_wave_table,
    )

    gal_weight = z_data.lc_data.cen_weight * z_data.lc_data.sat_weight

    weight_q = phot_data.weights_q
    weight_ms = phot_data.weights_ms
    weight_bursty = phot_data.weights_bursty

    # ms
    lg_linelum_ms = jnp.log10(photline_data.linelum_ms)
    N_linelum_ms = diffndhist_lomem.tw_ndhist_weighted(
        lg_linelum_ms,
        z_data.lf_data.sig,
        gal_weight * weight_ms,
        z_data.lf_data.bin_lo,
        z_data.lf_data.bin_hi,
    )

    # q
    lg_linelum_q = jnp.log10(photline_data.linelum_q)
    N_linelum_q = diffndhist_lomem.tw_ndhist_weighted(
        lg_linelum_q,
        z_data.lf_data.sig,
        gal_weight * weight_q,
        z_data.lf_data.bin_lo,
        z_data.lf_data.bin_hi,
    )

    # bursty
    lg_linelum_bursty = jnp.log10(photline_data.linelum_bursty)
    N_linelum_bursty = diffndhist_lomem.tw_ndhist_weighted(
        lg_linelum_bursty,
        z_data.lf_data.sig,
        gal_weight * weight_bursty,
        z_data.lf_data.bin_lo,
        z_data.lf_data.bin_hi,
    )

    N_linelum_composite = N_linelum_ms + N_linelum_q + N_linelum_bursty

    return N_linelum_composite
