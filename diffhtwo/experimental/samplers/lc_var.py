import gc
from collections import namedtuple

import jax
import jax.numpy as jnp
import jax.random as jran
import numpy as np

from ..data_loaders import load_feniks, load_minerva, load_sdss
from ..kernels.N_phot import add_N_model_to_spaces

SKIP = {"z_min", "z_max", "lc_data"}


def get_N(sed_key, param_collection, fitting_data):
    N = {}
    for z, z_data in enumerate(fitting_data.spaces):
        z_model = add_N_model_to_spaces(
            sed_key, param_collection, z_data, fitting_data.filter_info.mag_thresh
        )
        for sp in z_model._fields:
            if sp in SKIP:
                continue
            spaces = getattr(z_model, sp)
            for j, s in enumerate(spaces if isinstance(spaces, list) else [spaces]):
                N[(z, sp, j)] = np.asarray(s.N_model)
    return N


def get_N_pred(sed_key, param_collection, fitting_data):
    N_pred = {}
    for z, z_data in enumerate(fitting_data.spaces):
        z_model = add_N_model_to_spaces(
            sed_key, param_collection, z_data, fitting_data.filter_info.mag_thresh
        )
        for sp in z_model._fields:
            if sp in SKIP:
                continue
            spaces = getattr(z_model, sp)
            for j, s in enumerate(spaces if isinstance(spaces, list) else [spaces]):
                N_pred[(z, sp, j)] = np.asarray(s.N_model)
    return N_pred


def collect_and_save_N_pred(
    halo_seeds,
    param_collection,
    ssp_data,
    sdss_drn,
    feniks_drn,
    minerva_drn,
    sed_keys,
    num_halos,
    lgmp_min,
    lgmp_max,
    apply_igm,
    savedir,
):
    sdss_sed_key, feniks_sed_key, minerva_sed_key = sed_keys
    N_preds = {"sdss": [], "feniks": [], "minerva": []}

    for halo_seed in halo_seeds:
        sdss_lc_key, feniks_lc_key, minerva_lc_key = jran.split(jran.key(halo_seed), 3)

        sdss_data = load_sdss.get_sdss_fitting_data(
            sdss_drn,
            sdss_lc_key,
            ssp_data,
            num_halos=num_halos,
            lgmp_min=lgmp_min,
            lgmp_max=lgmp_max,
        )
        N_preds["sdss"].append(get_N_pred(sdss_sed_key, param_collection, sdss_data))
        del sdss_data

        feniks_data = load_feniks.get_feniks_fitting_data(
            feniks_drn,
            feniks_lc_key,
            ssp_data,
            num_halos=num_halos,
            lgmp_min=lgmp_min,
            lgmp_max=lgmp_max,
        )
        N_preds["feniks"].append(
            get_N_pred(feniks_sed_key, param_collection, feniks_data)
        )
        del feniks_data

        minerva_data = load_minerva.get_minerva_phot_fitting_data(
            minerva_drn,
            minerva_lc_key,
            ssp_data,
            num_halos=num_halos,
            lgmp_min=lgmp_min,
            lgmp_max=lgmp_max,
            apply_igm=apply_igm,
        )
        N_preds["minerva"].append(
            get_N_pred(minerva_sed_key, param_collection, minerva_data)
        )
        del minerva_data

        gc.collect()
        jax.clear_caches()

    for survey, N_pred_list in N_preds.items():
        f_seed = {}
        for k in N_pred_list[0]:
            stack = np.stack([N_pred[k] for N_pred in N_pred_list])
            f_seed[k] = stack.std(0, ddof=1) / np.maximum(stack.mean(0), 1e-30)
            print(f_seed[k])
        np.save(
            f"{savedir}/f_seed_{survey}_n{len(N_pred_list)}.npy",
            f_seed,
            allow_pickle=True,
        )

    return N_preds


def with_f_seed(space, f_seed):
    NewTuple = namedtuple(type(space).__name__, [*space._fields, "f_seed"])
    return NewTuple(*space, jnp.asarray(f_seed))


def attach_f_seed(fitting_data, f_seed):
    new_spaces = []
    for z, z_data in enumerate(fitting_data.spaces):
        for sp in z_data._fields:
            if sp in SKIP:
                continue
            spaces = getattr(z_data, sp)
            new = [
                with_f_seed(s, f_seed[(z, sp, j)])
                for j, s in enumerate(spaces if isinstance(spaces, list) else [spaces])
            ]
            z_data = z_data._replace(
                **{sp: new if isinstance(spaces, list) else new[0]}
            )
        new_spaces.append(z_data)
    return fitting_data._replace(spaces=new_spaces)
