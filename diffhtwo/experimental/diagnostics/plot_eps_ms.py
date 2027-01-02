import matplotlib.pyplot as plt
import numpy as np

from ..kernels.eps_ms import get_eps_ms
from .plot_utils import get_n_colors

plt.rc("font", family="serif", serif=["Times New Roman"])
plt.rcParams["mathtext.fontset"] = "stix"


def plot_eps_ms(
    ran_key,
    param_collection,
    ssp_data,
    tcurves,
    run_label,
    savedir,
    lgmp_min=10.0,
    lgmp_max=13.0,
    num_halos=10000,
    mc_merge=1,
    d_mh=0.1,
    plt_show=True,
):
    """Plot eps_ms vs halo mass, one curve per redshift bin.

    Saves <run_label>_eps_ms.png with panels:
        left : mean log10(eps_ms)
        right : scatter in log10(eps_ms)
    Each z-bin gets its own lightcone of num_halos halos.
    """

    z_bins = np.array(
        [
            (0.4, 0.6),
            (0.9, 1.1),
            (1.9, 2.1),
            (4.9, 5.1),
        ]
    )
    eps_ms_zbins = []
    for z_min, z_max in z_bins:
        eps_ms, _, _ = get_eps_ms(
            ran_key,
            param_collection,
            z_min,
            z_max,
            ssp_data,
            tcurves,
            lgmp_min=lgmp_min,
            lgmp_max=lgmp_max,
            num_halos=num_halos,
            mc_merge=mc_merge,
            d_mh=d_mh,
        )
        eps_ms_zbins.append(eps_ms)

    labelsize = 10
    colors = get_n_colors(len(z_bins))
    z_labels = [f"{z_min} < z < {z_max}" for z_min, z_max in z_bins]
    xlabel = r"log$_{10}$ (M$_{\rm h}$ [M$_{\odot}$])"

    fig, ax = plt.subplots(1, 2, figsize=(7.1, 3.46), constrained_layout=True)
    for res, c, label in zip(eps_ms_zbins, colors, z_labels):
        # mean log10(eps_ms)
        ax[0].plot(res.lgmh_bins, res.lgeps_mean, c=c, label=label)
        # scatter in log10(eps_ms)
        ax[1].plot(res.lgmh_bins, res.lgeps_scatter, c=c, label=label)

    ax[0].set_ylabel(r"log$_{10}$ ($\epsilon_{\rm ms}$)", fontsize=labelsize)
    ax[1].set_ylabel(r"$\sigma_{\log_{10}\epsilon_{\rm ms}}$ [dex]", fontsize=labelsize)
    ax[1].legend(fontsize=8)

    for i in range(2):
        ax[i].set_xlim(lgmp_min, lgmp_max)
        ax[i].set_xlabel(xlabel, fontsize=labelsize)
        ax[i].minorticks_on()
        ax[i].tick_params(
            which="both", direction="in", top=True, right=True, labelsize=9
        )
        ax[i].tick_params(which="major", length=5, width=1)
        ax[i].tick_params(which="minor", length=2.5, width=0.8)

    fig.savefig(savedir + "/" + run_label + "_eps_ms.png", dpi=400)
    if plt_show:
        plt.show()
    plt.close(fig)

    return eps_ms_zbins
