import matplotlib.pyplot as plt
import numpy as np
from dsps.cosmology.defaults import DEFAULT_COSMOLOGY

from ..kernels.fq import is_quenched
from ..kernels.lc_phot_kern import multiband_lc_phot_kern
from ..kernels.sfh_utils import get_logsfr_tau
from ..lc_utils import zbin_vol

plt.rc("font", family="serif", serif=["Times New Roman"])


def plot_q_func(
    ran_key,
    param_collection,
    z_min,
    z_max,
    num_halos,
    ssp_data,
    tcurves,
    run_label,
    q_funcs_drn,
    savedir,
    d_z=0.2,
    sm_cut=10.0,
    lgmp_min=10.5,
    lgmp_max=15.0,
    cosmo_params=DEFAULT_COSMOLOGY,
    plt_show=True,
):
    lit_csv = f"{q_funcs_drn}/quiescent_number_density_z2-8_digitized.csv"
    (
        lc_data,
        phot_data,
        gal_weight,
        phot_randoms,
        merging_randoms,
    ) = multiband_lc_phot_kern(
        ran_key,
        param_collection,
        z_min,
        z_max,
        num_halos,
        ssp_data,
        tcurves,
        lgmp_min=lgmp_min,
        lgmp_max=lgmp_max,
        mc_merge=1,
    )
    t_obs_yr = lc_data.t_obs * 1e9
    z_obs = lc_data.z_obs
    sky_area_degsq = lc_data.sky_area_degsq

    p_merge = phot_data.p_merge
    logsm_surv = phot_data.logsm_surv

    unmerged = p_merge < 0.5

    lgsfr_100 = get_logsfr_tau(phot_data, lc_data, ssp_data)
    lgssfr_100 = lgsfr_100 - logsm_surv
    ssfr_100 = 10**lgssfr_100

    quenched = is_quenched(ssfr_100, t_obs_yr)
    sm_thresh = logsm_surv > sm_cut

    z_bin_edges = np.arange(z_min, z_max + d_z, d_z)
    z_bin_centers = 0.5 * (z_bin_edges[1:] + z_bin_edges[:-1])

    n_q = []
    for z in range(0, len(z_bin_edges) - 1):
        zlo = z_bin_edges[z]
        zhi = min(z_bin_edges[z + 1], z_max)

        vol_mpc3 = zbin_vol(sky_area_degsq, zlo, zhi, cosmo_params)

        in_z_bin = (z_obs > zlo) & (z_obs <= zhi)

        N = np.sum(gal_weight * sm_thresh * quenched * unmerged * in_z_bin)
        n = N / vol_mpc3
        n_q.append(n)
    n_q = np.array(n_q)

    fig, ax = plt.subplots(
        1,
        figsize=(3.5, 4.3),
        constrained_layout=True,
    )
    labelsize = 10
    fontsize = 11

    sim_h = ax.plot(
        z_bin_centers,
        np.log10(n_q),
        c="k",
        alpha=0.5,
        lw=2,
        zorder=10,
        label="This Work: Diffsky",
    )

    lit = np.genfromtxt(lit_csv, delimiter=",", names=True, dtype=None, encoding=None)
    curves = lit[lit["kind"] == "sim_curve"]
    for name in np.unique(curves["source"]):
        g = curves[curves["source"] == name]
        sim_h += ax.plot(g["z"], g["log_n"], lw=1, label=name)

    obs = lit[lit["kind"] == "obs"]
    obs_h = []
    for name in sorted(np.unique(obs["source"]), key=lambda s: s.startswith("Robbins")):
        g = obs[obs["source"] == name]
        xerr = [g["z"] - g["z_lo"], g["z_hi"] - g["z"]]
        yerr = np.nan_to_num([g["log_n"] - g["log_n_lo"], g["log_n_hi"] - g["log_n"]])
        obs_h.append(
            ax.errorbar(
                g["z"],
                g["log_n"],
                xerr=xerr,
                yerr=yerr,
                fmt="o",
                ms=3,
                lw=0.8,
                label=name.replace(" incl. ", "\nincl. "),
            )
        )

    kw = dict(
        ncol=2,
        fontsize=5,
        frameon=False,
        columnspacing=1.0,
        title_fontproperties={"weight": "bold", "size": 5},
    )
    fig.legend(
        handles=sim_h,
        title=rf"Models (lg M$_{{*}}$ / M$_{{\odot}}$ > {sm_cut})",
        loc="outside upper left",
        **kw,
    )
    fig.legend(handles=obs_h, title="Observations", loc="outside upper right", **kw)

    ax.set_ylabel("log$_{10}$ (n [Mpc$^{-3}$])", fontsize=fontsize)
    ax.set_xlabel("redshift", fontsize=fontsize)

    ax.minorticks_on()
    ax.tick_params(
        which="major",
        direction="in",
        top=True,
        bottom=True,
        left=True,
        right=True,
        length=6,
        width=1,
        labelsize=labelsize,
    )
    ax.tick_params(
        which="minor",
        direction="in",
        top=True,
        bottom=True,
        left=True,
        right=True,
        length=3,
        width=0.8,
        labelsize=labelsize,
    )

    fig.savefig(
        savedir + "/" + run_label + "_q_func.png",
        dpi=400,
    )

    if plt_show:
        plt.show()
    plt.close()
