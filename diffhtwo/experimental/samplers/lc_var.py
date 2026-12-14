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


def _bin_centers(data, keys):
    spaces = [
        (name, s)
        for zs in data.spaces
        for name in zs._fields
        if name not in ("z_min", "z_max", "lc_data")
        for s in (
            getattr(zs, name)
            if isinstance(getattr(zs, name), list)
            else [getattr(zs, name)]
        )
    ]
    out = {}
    for k, (name, s) in zip(keys, spaces, strict=True):
        assert k[1] == name, (k, name)
        out[k] = 0.5 * (np.asarray(s.bin_lo) + np.asarray(s.bin_hi))
    return out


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
    bin_centers = {}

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
        N_pred = get_N_pred(sdss_sed_key, param_collection, sdss_data)
        bin_centers.setdefault("sdss", _bin_centers(sdss_data, N_pred))
        N_preds["sdss"].append(N_pred)
        del sdss_data

        feniks_data = load_feniks.get_feniks_fitting_data(
            feniks_drn,
            feniks_lc_key,
            ssp_data,
            num_halos=num_halos,
            lgmp_min=lgmp_min,
            lgmp_max=lgmp_max,
        )
        N_pred = get_N_pred(feniks_sed_key, param_collection, feniks_data)
        bin_centers.setdefault("feniks", _bin_centers(feniks_data, N_pred))
        N_preds["feniks"].append(N_pred)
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
        N_pred = get_N_pred(minerva_sed_key, param_collection, minerva_data)
        bin_centers.setdefault("minerva", _bin_centers(minerva_data, N_pred))
        N_preds["minerva"].append(N_pred)
        del minerva_data

        gc.collect()
        jax.clear_caches()

    for survey, N_pred_list in N_preds.items():
        n = len(N_pred_list)
        f_seed = {}
        stacks = {}
        for k in N_pred_list[0]:
            stack = np.stack([N_pred[k] for N_pred in N_pred_list])
            stacks[k] = stack
            f_seed[k] = stack.std(0, ddof=1) / np.maximum(stack.mean(0), 1e-30)
        bc = bin_centers[survey]
        np.save(
            f"{savedir}/f_seed_{survey}_n{n}.npy",
            {"f_seed": f_seed, "bin_center": bc},
            allow_pickle=True,
        )
        np.save(
            f"{savedir}/N_pred_{survey}_n{n}.npy",
            {"N_pred": stacks, "bin_center": bc},
            allow_pickle=True,
        )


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
