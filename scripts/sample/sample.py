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
from diffsky.param_utils.load_calib_params import load_param_collection
from diffsky.sed_models.ou26 import diffsky_param_wrapper_merging as dpwm
from diffsky.sed_models.ou26.diffsky_param_wrapper_merging import (
    check_param_collection_is_ok,
)
from dsps import load_ssp_templates
from dsps.data_loaders import load_emline_info as lemi
from jax import random as jran

from diffhtwo.experimental.data_loaders.load_data import load_fitting_data
from diffhtwo.experimental.kernels.uv_luminosity import append_uv_luminosity_to_ssp_data
from diffhtwo.experimental.samplers import post
from diffhtwo.experimental.samplers.lc_var import attach_f_seed

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config_sample.yaml")
    p.add_argument("--halo_seed", type=int)
    args = p.parse_args()

    n_devices = jax.local_device_count()
    print(f"n_devices: {n_devices}")

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.halo_seed is not None:
        cfg["halo_seed"] = args.halo_seed

    feniks_drn = cfg["base_path"] + "/feniks"
    sdss_drn = cfg["base_path"] + "/sdss"
    minerva_drn = cfg["base_path"] + "/minerva/cats"
    hizels_drn = Path(cfg["base_path"]) / "hizels"
    uv_drn = cfg["base_path"] + "/uv"
    ssp_filename = (
        cfg["base_path"]
        + "/ssp_data/ssp_w_emlines/fsps_v0.4.7_mist_c3k_a_kroupa_wNE_logGasU-2.0_logGasZ0.0.h5"
    )
    out_drn = f'{cfg["base_path"]}/inference/{cfg["run_label"]}/'
    fits_drn = f'{cfg["base_path"]}/fits/{cfg["run_label"]}'

    os.makedirs(out_drn, exist_ok=True)
    with open(out_drn + "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    # keys
    fisher_key, warmup_key, sampler_key, init_key, lik_key = jran.split(
        jran.key(cfg["ran_seed"]), 5
    )
    warmup_keys = jran.split(warmup_key, cfg["hmc_num_chains"])
    sampler_keys = jran.split(sampler_key, cfg["hmc_num_chains"])

    ssp_data = load_ssp_templates(fn=ssp_filename)
    ssp_data = append_uv_luminosity_to_ssp_data(ssp_data)
    ssp_data = lemi.get_subset_emline_data(ssp_data, ["Ba_alpha_6563", "UV"])

    load_args = (
        sdss_drn,
        feniks_drn,
        minerva_drn,
        hizels_drn,
        uv_drn,
        ssp_data,
        cfg["num_halos"],
        cfg["lgmp_min"],
        cfg["lgmp_max"],
        cfg["hizels"]["logHa_flux_limit"],
        cfg["hizels"]["logLHa_halo_limit"],
    )
    (
        sdss_fitting_data,
        feniks_fitting_data,
        minerva_fitting_data,
        hizels_fitting_data,
        uv_fitting_data,
    ) = load_fitting_data(cfg["halo_seed"], *load_args)

    # attach lightcone-to-lightcone variance
    # surveys = ("sdss", "feniks", "minerva")

    # f_seeds = {s: defaultdict(lambda: cfg["f_seed_const"]) for s in surveys}

    # f_seeds = {
    #     s: np.load(
    #         f'{fits_drn}/f_seed_{s}_n{cfg["f_seed_n"]}.npy', allow_pickle=True
    #     ).item()[
    #         "f_seed"
    #     ]  # saved dict is {"f_seed": ..., "bin_center": ...}
    #     for s in surveys
    # }

    # sdss_fitting_data = attach_f_seed(sdss_fitting_data, f_seeds["sdss"])
    # feniks_fitting_data = attach_f_seed(feniks_fitting_data, f_seeds["feniks"])
    # minerva_fitting_data = attach_f_seed(minerva_fitting_data, f_seeds["minerva"])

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

    imm_path = f"{out_drn}/covariance_matrix.npy"
    if os.path.exists(imm_path):
        imm = np.load(imm_path)
        print(f"loaded precomputed IMM from {imm_path}")
    else:
        print(f"computing IMM {imm_path}")
        jax.clear_caches()
        res = fisher.compute_fisher_matrix(
            var_uparam_flat,
            post.flat_loglikelihood_fn,
            include_prior=False,
            verbose=True,
            diffsky_params=uparam_flat,
            sdss_fitting_data=sdss_fitting_data,
            feniks_fitting_data=feniks_fitting_data,
            minerva_fitting_data=minerva_fitting_data,
            hizels_fitting_data=hizels_fitting_data,
            uv_fitting_data=uv_fitting_data,
            lik_key=lik_key,
        )
        imm = res.covariance_matrix
        np.save(imm_path, imm)
    assert imm.shape == (len(var_uparam_flat),) * 2
    assert np.all(np.linalg.eigvalsh(imm) > 0), "IMM is not positive definite"

    if cfg["sample_fisher"]:
        print("Fisher Sampling ...")
        # C_total = F^-1 + F^-1 Cov_seeds(g) F^-1
        grads_path = f'{out_drn}/grads_{cfg["run_type"]}.npy'
        if os.path.exists(grads_path):
            grads = np.load(grads_path)
        else:
            grad_fn = jax.grad(post.flat_loglikelihood_fn)
            grads = []
            for seed in range(cfg["fisher_num_seeds"]):
                print(f"gradient for halo seed {seed}")
                g = grad_fn(
                    var_uparam_flat,
                    uparam_flat,
                    *load_fitting_data(seed, *load_args),
                    jran.fold_in(lik_key, seed),
                )
                grads.append(np.asarray(g))
                jax.clear_caches()
            grads = np.stack(grads)
            np.save(grads_path, grads)
        cov_g = np.atleast_2d(np.cov(grads, rowvar=False))
        cov = imm + imm @ cov_g @ imm
        fisher_samples = jax.random.multivariate_normal(
            fisher_key,
            mean=jnp.asarray(var_uparam_flat),
            cov=cov,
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
            "target_acceptance_rate": cfg["hmc_target_accept"],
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

        # warmup
        print("HMC Warming up ...")
        warmup_states, step_sizes, warmup_info, imm_out = hmc.run_warmup(
            post.flat_logposterior_fn,
            warmup_keys,
            chain_inits,
            hmc_settings,
            inverse_mass_matrix=imm,
            diffsky_params=uparam_flat,
            sdss_fitting_data=sdss_fitting_data,
            feniks_fitting_data=feniks_fitting_data,
            minerva_fitting_data=minerva_fitting_data,
            hizels_fitting_data=hizels_fitting_data,
            uv_fitting_data=uv_fitting_data,
            var_flat_idx=var_flat_idx,
            lik_key=lik_key,
        )

        print("imm_out:", type(imm_out))
        print("devices:", jax.devices())

        # sampling
        print("HMC Sampling ...")
        positions, sample_info = hmc.run_sampling(
            post.flat_logposterior_fn,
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
            hizels_fitting_data=hizels_fitting_data,
            uv_fitting_data=uv_fitting_data,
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
