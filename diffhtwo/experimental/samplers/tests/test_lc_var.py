import numpy as np
from diffsky.param_utils.diffsky_param_wrapper_merging import DEFAULT_PARAM_COLLECTION

from ..lc_var import SKIP, get_N_pred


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
