from functools import partial

import jax.numpy as jnp
from jax import jit as jjit


@jjit
def mse_w(lg_n_pred, lg_n_target, lg_n_target_err, lg_n_thresh=-10):
    mask = lg_n_target > lg_n_thresh
    nbins = jnp.maximum(jnp.sum(mask), 1)

    resid = (lg_n_pred - lg_n_target) ** 2
    chi2 = resid / lg_n_target_err
    chi2 = jnp.where(mask, chi2, 0.0)

    return jnp.sum(chi2) / nbins


# nll: negative log-likelihood
@jjit
def poisson_nll(N_pred, N_target, eps=1e-12):
    N_pred = jnp.clip(N_pred, eps, None)
    return jnp.sum(N_pred - N_target * jnp.log(N_pred))


@partial(jjit, static_argnames=("f", "K"))
def negbinom_nll(N_pred, N_target, f_seed=None, f=0.1, K=1, eps=1e-12):
    if f == 0 and f_seed is None:
        return poisson_nll(N_pred, N_target, eps)
    N_pred = jnp.clip(N_pred, eps, None)
    a = f**2
    if f_seed is not None:
        a = a + (1.0 + 1.0 / K) * f_seed**2
    a = jnp.maximum(a, eps)
    return jnp.sum(
        (N_target + 1.0 / a) * jnp.log1p(a * N_pred) - N_target * jnp.log(N_pred)
    )
