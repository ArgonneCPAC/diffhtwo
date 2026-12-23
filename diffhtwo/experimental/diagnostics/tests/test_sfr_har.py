from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
from diffmah import DEFAULT_MAH_PARAMS

from diffhtwo.experimental.diagnostics.sfr_har import get_dmhdt_obs


def test_get_dmhdt_obs_near_t_peak():
    t_table = jnp.linspace(0.01, 13.8, 100)
    t_obs = 0.5 * (t_table[10] + t_table[11])
    dt = t_table[1] - t_table[0]
    t_peak = jnp.array(
        [
            20.0,  # peaks far in the future: normal growth
            t_obs + 0.1 * dt,  # peaks just after t_obs: still growing
            t_obs - 0.1 * dt,  # peaked just before t_obs: growth stopped
        ]
    )
    mah_params = DEFAULT_MAH_PARAMS._make(
        [jnp.full(3, p) for p in DEFAULT_MAH_PARAMS]
    )._replace(t_peak=t_peak)
    lc_data = SimpleNamespace(
        mah_params=mah_params, t_table=t_table, t_obs=jnp.full(3, t_obs)
    )

    dmhdt_obs = np.asarray(get_dmhdt_obs(lc_data))
    assert dmhdt_obs.shape == (3,)
    assert dmhdt_obs[0] > 0
    # t_peak has no effect on the rate before the peak
    assert np.allclose(dmhdt_obs[1], dmhdt_obs[0], rtol=1e-4)
    # no growth after the peak
    assert dmhdt_obs[2] == 0.0
