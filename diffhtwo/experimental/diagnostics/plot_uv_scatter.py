import matplotlib.pyplot as plt
import numpy as np

from ..kernels.uv_scatter import get_uv_scatter, get_uv_terms

plt.rc("font", family="serif", serif=["Times New Roman"])
plt.rcParams["mathtext.fontset"] = "stix"

# term: (label, color, marker)
TERM_STYLES = {
    "smooth": ("smooth SFH", "#257de0", "s"),
    "burst": ("bursts", "#00b894", "^"),
    "dust_typical": ("typical dust", "#f2a600", "D"),
    "dust_random": ("random dust", "#ee7fac", "v"),
}


def plot_uv_scatter_terms(
    ran_key,
    param_collection,
    z_min,
    z_max,
    ssp_data_uv,
    tcurves,
    run_label,
    savedir,
    M_uv_max=-17.0,
    lgmp_min=10.0,
    lgmp_max=13.0,
    num_halos=10000,
    mc_merge=1,
    d_mh=0.5,
    plt_show=True,
):
    """Plot the share of the M_UV variance from each term at fixed halo mass.

    Saves <run_label>_uv_scatter_terms_z<z_min>_<z_max>.png with panels:
        top left : Cov(term, M_UV) / Var(M_UV) of each term, for all galaxies. The
            shares add up to 1, and are negative if a term offsets the others
        top right : same, for galaxies with total M_UV < M_uv_max
        bottom left : total scatter in M_UV, for both samples
        bottom right : fraction of galaxies with M_UV < M_uv_max
    """
    uv_terms = get_uv_terms(
        ran_key,
        param_collection,
        z_min,
        z_max,
        ssp_data_uv,
        tcurves,
        lgmp_min=lgmp_min,
        lgmp_max=lgmp_max,
        num_halos=num_halos,
        mc_merge=mc_merge,
    )
    lgmh_edges = np.arange(lgmp_min, lgmp_max + 0.5 * d_mh, d_mh)
    full = get_uv_scatter(uv_terms, lgmh_edges)
    cut = get_uv_scatter(uv_terms, lgmh_edges, M_uv_max=M_uv_max)

    labelsize = 10
    cut_label = rf"M$_{{\rm UV}}$ < {M_uv_max:g}"
    fig, axes = plt.subplots(
        2, 2, figsize=(7.1, 5.5), sharex=True, constrained_layout=True
    )
    axes = axes.ravel()

    # link before plotting, so the y range covers both panels
    axes[0].sharey(axes[1])
    for ax, res, title in zip(axes, (full, cut), ("all", cut_label)):
        for name, (label, color, marker) in TERM_STYLES.items():
            ax.errorbar(
                res.lgmh_bins,
                res.share[name],
                yerr=res.share_err[name],
                c=color,
                marker=marker,
                ms=4,
                label=label,
            )
        ax.axhline(0, c="k", lw=0.8, ls=":")
        ax.set_title(title, fontsize=labelsize)
    axes[0].set_ylabel(r"share of M$_{\rm UV}$ variance", fontsize=labelsize)

    axes[2].plot(full.lgmh_bins, full.sigma, c="k", marker="o", ms=4, label="all")
    axes[2].plot(
        cut.lgmh_bins, cut.sigma, c="k", ls="--", marker="o", ms=4, label=cut_label
    )
    axes[2].set_ylim(bottom=0)
    axes[2].set_ylabel(r"total $\sigma_{\rm UV}$ [mag]", fontsize=labelsize)
    axes[2].legend(fontsize=8)

    axes[3].plot(cut.lgmh_bins, cut.f_pass, c="k", marker="o", ms=4)
    axes[3].set_ylim(0, 1.05)
    axes[3].set_ylabel(f"fraction with {cut_label}", fontsize=labelsize)

    for ax in axes[2:]:
        ax.set_xlabel(r"log$_{10}$ (M$_{\rm peak}$ [M$_{\odot}$])", fontsize=labelsize)
    axes[0].set_xlim(lgmp_min, lgmp_max)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, ncol=4, loc="outside lower center")
    fig.suptitle(f"{z_min:g} < z < {z_max:g}", fontsize=labelsize)

    fig.savefig(
        f"{savedir}/{run_label}_uv_scatter_terms_z{z_min:g}_{z_max:g}.png", dpi=400
    )
    if plt_show:
        plt.show()
    plt.close(fig)

    return uv_terms, full, cut
