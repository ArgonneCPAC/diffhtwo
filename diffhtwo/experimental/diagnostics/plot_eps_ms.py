import matplotlib.pyplot as plt

from ..kernels.eps_ms import get_eps_ms
from .plot_utils import get_n_colors

plt.rc("font", family="serif", serif=["Times New Roman"])
plt.rcParams["mathtext.fontset"] = "stix"


def plot_eps_ms(
    ran_key,
    param_collection,
    z_bins,
    ssp_data,
    tcurves,
    line_wave_table,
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

    Saves two figures:
        <run_label>_eps_ms_scatter.png : scatter in log10(eps_ms) vs halo mass
        <run_label>_eps_ms_mean.png : mean log10(eps_ms) with a +/-1 sigma band
    Each z-bin gets its own lightcone of num_halos halos.
    """
    eps_ms_zbins = []
    for z_min, z_max in z_bins:
        eps_ms, _, _ = get_eps_ms(
            ran_key,
            param_collection,
            z_min,
            z_max,
            ssp_data,
            tcurves,
            line_wave_table,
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

    # scatter in log10(eps_ms)
    fig, ax = plt.subplots(1, figsize=(3.46, 3.46), constrained_layout=True)
    for res, c, label in zip(eps_ms_zbins, colors, z_labels):
        ax.plot(res.lgmh_bins, res.lgeps_scatter, c=c, label=label)
    ax.set_xlim(lgmp_min, lgmp_max)
    ax.set_xlabel(xlabel, fontsize=labelsize)
    ax.set_ylabel(r"$\sigma_{\log_{10}\epsilon_{\rm ms}}$ [dex]", fontsize=labelsize)
    ax.legend(fontsize=6)
    fig.savefig(savedir + "/" + run_label + "_eps_ms_scatter.png", dpi=400)
    if plt_show:
        plt.show()
    plt.close(fig)

    # mean log10(eps_ms) with +/-1 sigma band
    fig, ax = plt.subplots(1, figsize=(3.46, 3.46), constrained_layout=True)
    for res, c, label in zip(eps_ms_zbins, colors, z_labels):
        ax.plot(res.lgmh_bins, res.lgeps_mean, c=c, label=label)
        ax.fill_between(
            res.lgmh_bins,
            res.lgeps_mean - res.lgeps_scatter,
            res.lgeps_mean + res.lgeps_scatter,
            color=c,
            alpha=0.25,
            lw=0,
        )
    ax.set_xlim(lgmp_min, lgmp_max)
    ax.set_xlabel(xlabel, fontsize=labelsize)
    ax.set_ylabel(r"log$_{10}$ ($\epsilon_{\rm ms}$)", fontsize=labelsize)
    ax.legend(fontsize=6)
    fig.savefig(savedir + "/" + run_label + "_eps_ms_mean.png", dpi=400)
    if plt_show:
        plt.show()
    plt.close(fig)

    return eps_ms_zbins
