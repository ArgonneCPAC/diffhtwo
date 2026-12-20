import numpy as np
from diffsky.sed_models.ou26.diffsky_param_wrapper_merging import (
    DEFAULT_PARAM_COLLECTION,
)

from ..lc_var import SKIP, attach_f_seed, get_N_pred


def test_get_N_pred(ran_key, feniks_fitting_data):
    N_pred = get_N_pred(ran_key, DEFAULT_PARAM_COLLECTION, feniks_fitting_data)
    n_expected = 0
    for z, z_data in enumerate(feniks_fitting_data.spaces):
        for sp in z_data._fields:
            if sp in SKIP:
                continue
            spaces = getattr(z_data, sp)

            for j, s in enumerate(spaces if isinstance(spaces, list) else [spaces]):
                N = N_pred[(z, sp, j)]
                assert N.shape == np.shape(s.N_data)
                assert np.all(np.isfinite(N))
                assert np.all(N >= 0)
                n_expected += 1
    assert len(N_pred) == n_expected


def test_attach_f_seed(feniks_fitting_data):
    f_seed = {}
    for z, z_data in enumerate(feniks_fitting_data.spaces):
        for sp in z_data._fields:
            if sp in SKIP:
                continue
            spaces = getattr(z_data, sp)
            for j, s in enumerate(spaces if isinstance(spaces, list) else [spaces]):
                f_seed[(z, sp, j)] = np.full(np.shape(s.N_data), len(f_seed) + 1.0)

    new_data = attach_f_seed(feniks_fitting_data, f_seed)

    assert len(new_data.spaces) == len(feniks_fitting_data.spaces)
    for z, (z_old, z_new) in enumerate(
        zip(feniks_fitting_data.spaces, new_data.spaces)
    ):
        for sp in z_old._fields:
            old, new = getattr(z_old, sp), getattr(z_new, sp)
            if sp in SKIP:
                assert new is old
                continue
            assert isinstance(new, list) == isinstance(old, list)
            olds = old if isinstance(old, list) else [old]
            news = new if isinstance(new, list) else [new]
            assert len(news) == len(olds)
            for j, (s_old, s_new) in enumerate(zip(olds, news)):
                assert np.array_equal(s_new.f_seed, f_seed[(z, sp, j)])
                assert s_new._fields == (*s_old._fields, "f_seed")
                for f in s_old._fields:
                    assert np.array_equal(getattr(s_new, f), getattr(s_old, f))
