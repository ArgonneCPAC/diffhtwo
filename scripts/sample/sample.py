#################################################
#  Script based on code from Natalia Rodriguez  #
#################################################
import argparse
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import yaml
from diffsky.data_loaders.hacc_utils import lc_mock
from diffsky.experimental.inference import fisher, hmc, utils
from diffsky.param_utils import diffsky_param_wrapper_merging as dpwm
from diffsky.param_utils.diffsky_param_wrapper_merging import (
    check_param_collection_is_ok,
)
from diffsky.param_utils.load_calib_params import load_param_collection
from dsps import load_ssp_templates
from dsps.data_loaders import load_emline_info as lemi
from jax import random as jran

from diffhtwo.experimental.data_loaders import load_feniks, load_minerva, load_sdss
from diffhtwo.experimental.samplers import hmc_post

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config_sample.yaml")
    args = p.parse_args()

    n_devices = jax.local_device_count()
    print(f"n_devices: {n_devices}")

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    feniks_drn = cfg["base_path"] + "/feniks"
    sdss_drn = cfg["base_path"] + "/sdss"
    minerva_drn = cfg["base_path"] + "/minerva/cats"
    hizels_drn = Path(cfg["base_path"]) / "hizels"
    ssp_filename = (
        cfg["base_path"]
        + "/ssp_data/ssp_w_emlines/fsps_v0.4.7_mist_c3k_a_kroupa_wNE_logGasU-2.0_logGasZ0.0.h5"
    )
    out_drn = f'{cfg["base_path"]}/inference/{cfg["run_label"]}/halo{cfg["halo_seed"]}/'

    os.makedirs(out_drn, exist_ok=True)

    # keys
    sdss_lc_key, feniks_lc_key, minerva_lc_key = jran.split(
        jran.key(cfg["halo_seed"]), 3
    )
    fisher_key, warmup_key, sampler_key, init_key, lik_key = jran.split(
        jran.key(cfg["ran_seed"]), 5
    )
    warmup_keys = jran.split(warmup_key, cfg["hmc_num_chains"])
    sampler_keys = jran.split(sampler_key, cfg["hmc_num_chains"])

    ssp_data = load_ssp_templates(fn=ssp_filename)
    ssp_data = lemi.get_subset_emline_data(ssp_data, ["Ba_alpha_6563"])
    halpha_wave_aa = ssp_data.ssp_emline_wave[0]

    # load sdss data
    sdss_fitting_data = load_sdss.get_sdss_fitting_data(
        sdss_drn,
        sdss_lc_key,
        ssp_data,
        num_halos=cfg["sdss"]["num_halos"],
        lgmp_min=cfg["lgmp_min"],
        lgmp_max=cfg["lgmp_max"],
    )

    # load feniks data
    feniks_fitting_data = load_feniks.get_feniks_fitting_data(
        feniks_drn,
        feniks_lc_key,
        ssp_data,
        num_halos=cfg["feniks"]["num_halos"],
        lgmp_min=cfg["lgmp_min"],
        lgmp_max=cfg["lgmp_max"],
    )

    # load minerva data
    minerva_fitting_data = load_minerva.get_minerva_phot_fitting_data(
        minerva_drn,
        minerva_lc_key,
        ssp_data,
        num_halos=cfg["minerva"]["num_halos"],
        lgmp_min=cfg["lgmp_min"],
        lgmp_max=cfg["lgmp_max"],
        apply_igm=cfg["minerva"]["apply_igm"],
    )

    diffsky_param_file = (
        cfg["base_path"]
        + "/fits/"
        + cfg["run_label"]
        + "/diffsky_"
        + cfg["run_label"]
        + "_"
        + cfg["run_type"]
        + "_param_collection.hdf5"
    )
    param_collection = load_param_collection(diffsky_param_file)

    var_uparams_list = cfg["var_uparams_list"]
    var_params_list = [utils.bounded_name(name) for name in var_uparams_list]
    uparam_collection = dpwm.get_u_param_collection_from_param_collection(
        *param_collection
    )
    uparam_flat = dpwm.unroll_u_param_collection_into_flat_array(*uparam_collection)

    var_uparam_flat = utils.get_var_param_flat_from_param_flat(
        uparam_flat, var_uparams_list
    )

    # List of indices of varied parameters in the flatten namedtuple
    var_flat_idx = utils.compute_varied_params_indices(var_uparam_flat, uparam_flat)

    # imm_path = f"{out_drn}/covariance_matrix.npy"
    # if os.path.exists(imm_path):
    #     imm = np.load(imm_path)
    #     print(f"loaded precomputed IMM from {imm_path}")
    # else:
    #     print(f"computing IMM {imm_path}")
    #     res = fisher.compute_fisher_matrix(
    #         var_uparam_flat,
    #         hmc_post.flat_logposterior_fn,
    #         include_prior=False,
    #         verbose=True,
    #         diffsky_params=uparam_flat,
    #         sdss_fitting_data=sdss_fitting_data,
    #         feniks_fitting_data=feniks_fitting_data,
    #         minerva_fitting_data=minerva_fitting_data,
    #         var_flat_idx=var_flat_idx,
    #         lik_key=lik_key,
    #     )
    #     imm = res.covariance_matrix
    #     np.save(imm_path, imm)
    # assert imm.shape == (len(var_uparam_flat),) * 2
    imm = None

    if cfg["sample_fisher"]:
        print("Fisher Sampling ...")
        fisher_samples = jax.random.multivariate_normal(
            fisher_key,
            mean=jnp.asarray(var_uparam_flat),
            cov=imm,
            shape=(int(cfg["fisher_num_samples"]),),
        )
        # build dictionary with flat samples from the Laplace approximation
        samples_dict = dict(zip(var_uparams_list, fisher_samples.T))

        # build flat namedtuple with samples
        uparam_flat_samples = uparam_flat._replace(**samples_dict)
        # get uniform depth pytree
        uparam_flat_samples = utils.get_flat_params_all_same_shape(uparam_flat_samples)
        # convert into collection
        uparam_coll_samples = dpwm.get_u_param_collection_from_u_param_array(
            uparam_flat_samples
        )
        # convert into bounded
        param_coll_samples = dpwm.get_param_collection_from_u_param_collection(
            *uparam_coll_samples
        )

        lc_mock.write_diffsky_param_collection_merging(
            out_drn, f'{cfg["run_label"]}_{cfg["run_type"]}_fisher', param_coll_samples
        )
        assert check_param_collection_is_ok(param_coll_samples)

    if cfg["sample_hmc"]:
        hmc_settings = {
            "warmup_num_steps": cfg["hmc_warmup_num_steps"],
            "max_num_doublings": cfg["hmc_max_num_doublings"],
            "target_accept": cfg["hmc_target_accept"],
            "initial_step_size": cfg["hmc_initial_step_size"],
        }

        # Run chain initialization
        chain_inits = hmc.make_chain_inits(
            var_uparam_flat,
            cfg["hmc_num_chains"],
            cfg["hmc_init_jitter"],
            imm,
            init_key,
        )

        # w = np.linalg.eigvalsh(imm)  # added: IMM eigenvalues
        # print(
        #     f"imm eig [{w.min():.3e}, {w.max():.3e}] cond {w.max()/w.min():.3e} asym {np.abs(imm - imm.T).max():.3e} {imm.dtype}"
        # )  # added: PD / conditioning / symmetry

        # bad0 = [
        #     k
        #     for k, v in var_uparam_flat._asdict().items()
        #     if not np.all(np.isfinite(v))
        # ]  # added: init uparams at bounds -> inf
        # print("non-finite init uparams:", bad0)  # added

        # vg = jax.jit(
        #     jax.value_and_grad(
        #         lambda x: hmc_post.flat_logposterior_fn(  # added: logp + grad fn
        #             x,  # added
        #             diffsky_params=uparam_flat,  # added
        #             sdss_fitting_data=sdss_fitting_data,  # added
        #             feniks_fitting_data=feniks_fitting_data,  # added
        #             minerva_fitting_data=minerva_fitting_data,  # added
        #             var_flat_idx=var_flat_idx,  # added
        #             lik_key=lik_key,  # added
        #         )
        #     )
        # )  # added
        # for i in range(cfg["hmc_num_chains"]):  # added: check each chain start
        #     x = jax.tree_util.tree_map(lambda a: a[i], chain_inits)  # added
        #     lp, g = vg(x)  # added
        #     badx = [
        #         k for k, v in x._asdict().items() if not np.all(np.isfinite(v))
        #     ]  # added: non-finite positions
        #     badg = [
        #         k for k, v in g._asdict().items() if not np.all(np.isfinite(v))
        #     ]  # added: non-finite gradients
        #     print(f"chain {i}: logp {lp}  bad x {badx}  bad grad {badg}")  # added

        # warmup
        print("HMC Warming up ...")
        warmup_states, step_sizes, warmup_info, imm_out = hmc.run_warmup(
            hmc_post.flat_logposterior_fn,
            warmup_keys,
            chain_inits,
            hmc_settings,
            inverse_mass_matrix=imm,
            diffsky_params=uparam_flat,
            sdss_fitting_data=sdss_fitting_data,
            feniks_fitting_data=feniks_fitting_data,
            minerva_fitting_data=minerva_fitting_data,
            var_flat_idx=var_flat_idx,
            lik_key=lik_key,
        )

        # sampling
        print("HMC Sampling ...")
        positions, sample_info = hmc.run_sampling(
            hmc_post.flat_logposterior_fn,
            imm_out,
            cfg["hmc_max_num_doublings"],
            cfg["hmc_num_samples"],
            sampler_keys,
            warmup_states,
            step_sizes,
            diffsky_params=uparam_flat,
            sdss_fitting_data=sdss_fitting_data,
            feniks_fitting_data=feniks_fitting_data,
            minerva_fitting_data=minerva_fitting_data,
            var_flat_idx=var_flat_idx,
            lik_key=lik_key,
        )
        np.savez(
            out_drn + f'{cfg["run_label"]}_{cfg["run_type"]}', **positions._asdict()
        )

        positions_concat = jax.tree_util.tree_map(lambda x: x.reshape(-1), positions)
        uparam_flat_samples = uparam_flat._replace(**positions_concat._asdict())

        # get uniform depth pytree
        uparam_flat_samples = utils.get_flat_params_all_same_shape(uparam_flat_samples)
        # convert into collection
        uparam_collection_samples = dpwm.get_u_param_collection_from_u_param_array(
            uparam_flat_samples
        )
        # convert into bounded
        param_collection_samples = dpwm.get_param_collection_from_u_param_collection(
            *uparam_collection_samples
        )

        lc_mock.write_diffsky_param_collection_merging(
            out_drn,
            f'{cfg["run_label"]}_{cfg["run_type"]}_hmc',
            param_collection_samples,
        )
        assert check_param_collection_is_ok(param_collection_samples)
