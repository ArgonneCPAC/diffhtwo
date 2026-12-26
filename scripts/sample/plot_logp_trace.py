import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from diffsky.experimental.inference import prior, utils
from diffsky.sed_models.ou26 import diffsky_param_wrapper_merging as dpwm
from diffsky.param_utils.load_calib_params import load_param_collection
from dsps import load_ssp_templates
from dsps.data_loaders import load_emline_info as lemi
from jax import random as jran
from jax.flatten_util import ravel_pytree

from diffhtwo.experimental.data_loaders import (
    load_feniks,
    load_hizels,
    load_minerva,
    load_sdss,
    load_uv,
)
from diffhtwo.experimental.kernels.uv_luminosity import append_uv_luminosity_to_ssp_data
from diffhtwo.experimental.loss_kernels.emline_loss import (
    _loss_emline_kern_multi_line_multi_z,
)
from diffhtwo.experimental.loss_kernels.phot_loss import _loss_phot_kern_2d_multiz
from diffhtwo.experimental.loss_kernels.uv_loss import _loss_uv_kern_multiz
from diffhtwo.experimental.param_utils import get_u_theta_from_param_collection
from diffhtwo.experimental.samplers import post

matplotlib.use("Agg")
BASE_PATH = "/Users/kumail/diffdir"
RUN_LABEL = "run400"
RUN_TYPE = "diffstarpop+spspop+merging"
PARAM_FILE = (
    f"{BASE_PATH}/fits/{RUN_LABEL}/diffsky_{RUN_LABEL}_{RUN_TYPE}_param_collection.hdf5"
)
MINERVA_DIR = "/Users/kumail/minerva/cats"
SSP_FILE = f"{BASE_PATH}/ssp_data/ssp_w_emlines/fsps_v0.4.7_mist_c3k_a_kroupa_wNE_logGasU-2.0_logGasZ0.0.h5"

HALO_SEED = 0
RAN_SEED = 0
LGMP_MIN = 10.5
LGMP_MAX = 15.0
SDSS_NUM_HALOS = 500
FENIKS_NUM_HALOS = 500
MINERVA_NUM_HALOS = 500
MINERVA_APPLY_IGM = True
HIZELS_NUM_HALOS = 500
UV_NUM_HALOS = 500
HIZELS_LOGHA_FLUX_LIMIT = -15.9
HIZELS_LOGLHA_HALO_LIMIT = 40.0

VAR_UPARAMS_LIST = [
    "u_mean_ulgm_mseq_ytp",
    "u_mean_ulgy_qseq_ytp",
    "u_suav_logsm_x0",
    "u_suav_logssfr_x0",
    "u_mzr_t0_ytp",
]

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--positions",
        default=f"{BASE_PATH}/inference/{RUN_LABEL}/{RUN_LABEL}_{RUN_TYPE}.npz",
    )
    p.add_argument("--n_draws", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=1)
    args = p.parse_args()

    pos_path = Path(args.positions)

    sdss_lc_key, feniks_lc_key, minerva_lc_key, hizels_lc_key, uv_lc_key = jran.split(
        jran.key(HALO_SEED), 5
    )
    *_, lik_key = jran.split(jran.key(RAN_SEED), 5)

    ssp_data = load_ssp_templates(fn=SSP_FILE)
    ssp_data = lemi.get_subset_emline_data(ssp_data, ["Ba_alpha_6563"])

    # ssp data for uv
    ssp_data_uv = load_ssp_templates(fn=SSP_FILE)
    ssp_data_uv = append_uv_luminosity_to_ssp_data(ssp_data_uv)
    ssp_data_uv = lemi.get_subset_emline_data(ssp_data_uv, ["UV"])

    kw = dict(lgmp_min=LGMP_MIN, lgmp_max=LGMP_MAX)
    sdss_fitting_data = load_sdss.get_sdss_fitting_data(
        f"{BASE_PATH}/sdss", sdss_lc_key, ssp_data, num_halos=SDSS_NUM_HALOS, **kw
    )
    feniks_fitting_data = load_feniks.get_feniks_fitting_data(
        f"{BASE_PATH}/feniks", feniks_lc_key, ssp_data, num_halos=FENIKS_NUM_HALOS, **kw
    )
    minerva_fitting_data = load_minerva.get_minerva_phot_fitting_data(
        MINERVA_DIR,
        minerva_lc_key,
        ssp_data,
        num_halos=MINERVA_NUM_HALOS,
        apply_igm=MINERVA_APPLY_IGM,
        **kw,
    )
    hizels_fitting_data = load_hizels.get_hizels_data(
        Path(BASE_PATH) / "hizels",
        hizels_lc_key,
        ssp_data,
        feniks_fitting_data.filter_info.tcurves,
        logflux_limit=HIZELS_LOGHA_FLUX_LIMIT,
        logLHa_halo_limit=HIZELS_LOGLHA_HALO_LIMIT,
        num_halos=HIZELS_NUM_HALOS,
        **kw,
    )

    uv_fitting_data = load_uv.get_uv_data(
        f"{BASE_PATH}/uv",
        uv_lc_key,
        ssp_data_uv,
        feniks_fitting_data.filter_info.tcurves,
        num_halos=UV_NUM_HALOS,
        **kw,
    )

    param_collection = load_param_collection(PARAM_FILE)
    uparam_collection = dpwm.get_u_param_collection_from_param_collection(
        *param_collection
    )
    uparam_flat = dpwm.unroll_u_param_collection_into_flat_array(*uparam_collection)
    var_uparam_flat = utils.get_var_param_flat_from_param_flat(
        uparam_flat, VAR_UPARAMS_LIST
    )
    var_flat_idx = utils.compute_varied_params_indices(var_uparam_flat, uparam_flat)

    def logp(x):
        return post.flat_logposterior_fn(
            x,
            diffsky_params=uparam_flat,
            sdss_fitting_data=sdss_fitting_data,
            feniks_fitting_data=feniks_fitting_data,
            minerva_fitting_data=minerva_fitting_data,
            hizels_fitting_data=hizels_fitting_data,
            uv_fitting_data=uv_fitting_data,
            var_flat_idx=var_flat_idx,
            lik_key=lik_key,
        )

    d = np.load(pos_path)
    positions = var_uparam_flat._replace(**{k: jnp.asarray(d[k]) for k in d.files})

    if jax.tree_util.tree_leaves(positions)[0].ndim == 1:
        positions = jax.tree_util.tree_map(lambda x: x[None], positions)
    num_chains, num_samples = jax.tree_util.tree_leaves(positions)[0].shape
    idx = np.linspace(0, num_samples - 1, args.n_draws).astype(int)
    shape = (num_chains, len(idx))
    flat = jax.tree_util.tree_map(lambda x: x[:, idx].reshape(-1), positions)

    logdens = jax.jit(lambda xs: jax.lax.map(logp, xs, batch_size=args.batch_size))(
        flat
    )
    logdens = np.asarray(logdens).reshape(shape)
    lp_best = float(jax.jit(logp)(var_uparam_flat))

    print(f"best-fit logp: {lp_best:.3f}")
    print(f"sample logp: median {np.median(logdens):.3f}, max {logdens.max():.3f}")
    np.savez(pos_path.with_name(pos_path.stem + "_logp.npz"), idx=idx, logp=logdens)

    fig, ax = plt.subplots()
    for c, ld in enumerate(logdens):
        ax.plot(idx, ld, "o-", lw=0.8, ms=3, label=f"chain {c}")
    ax.axhline(lp_best, color="k", ls="--", label="best fit")
    ax.set_xlabel("iteration")
    ax.set_ylabel("log posterior")
    ax.legend()
    out_png = pos_path.with_name(pos_path.stem + "_logp_trace.png")
    fig.savefig(out_png, dpi=150)
    print(f"saved {out_png}")

    def logpost_terms(x):
        uparam_coll = utils.get_uparam_coll_from_var_uparam_flat(x, uparam_flat)
        param_coll = prior.f(*uparam_coll)
        u_theta = get_u_theta_from_param_collection(param_coll)
        *phot_keys, hizels_key, uv_key = jran.split(lik_key, 5)
        loglik = -sum(
            _loss_phot_kern_2d_multiz(u_theta, k, data)
            for k, data in zip(
                phot_keys,
                [sdss_fitting_data, feniks_fitting_data, minerva_fitting_data],
            )
        )
        loglik -= post.W_HIZELS * _loss_emline_kern_multi_line_multi_z(
            u_theta, hizels_key, hizels_fitting_data
        )
        loglik -= post.W_UV * _loss_uv_kern_multiz(
            u_theta, uv_key, uv_fitting_data
        )
        param_flat, _ = ravel_pytree(param_coll)
        lg_dist = jnp.sum(
            prior._soft_uniform_log_prior(
                param_flat[var_flat_idx],
                prior.DEFAULT_LOW_FLAT[var_flat_idx],
                prior.DEFAULT_HIGH_FLAT[var_flat_idx],
            )
        )
        jac = prior._var_jac_logdet(uparam_coll, var_flat_idx)
        return float(loglik), float(lg_dist), float(jac)

    draw = var_uparam_flat._replace(**{k: jnp.asarray(d[k][1, 3332]) for k in d.files})
    print("best fit:", logpost_terms(var_uparam_flat))
    print("draw:    ", logpost_terms(draw))
