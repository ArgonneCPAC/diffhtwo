import matplotlib.pyplot as plt
import numpy as np

from ..kernels.uv_scatter import get_uv_scatter, get_uv_terms

plt.rc("font", family="serif", serif=["Times New Roman"])
plt.rcParams["mathtext.fontset"] = "stix"

# term: (label, color, marker)
TERM_STYLES = {
    "smooth": ("smooth SFH (sum of dotted lines)", "#8fbff0", "s"),
    "burst": ("bursts", "#8e44ad", "^"),
    "dust_typical": ("typical dust", "#f2a600", "D"),
    "dust_random": ("random dust", "#ee7fac", "v"),
}

# these two add up to the smooth SFH share
SMOOTH_TERM_STYLES = {
    "efficiency": ("    efficiency", "#0b3c78", "o"),
    "remainder": ("    rest of smooth SFH", "#b22222", "x"),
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
    M_uv_max=-16.0,
    lgmp_min=10.0,
    lgmp_max=13.0,
    num_halos=10000,
    mc_merge=1,
    d_mh=0.5,
    plt_show=True,
):
    """Plot the contribution of each term to the M_UV scatter at fixed halo mass.

    Saves <run_label>_uv_scatter_terms_z<z_min>_<z_max>.png with panels:
        top left : total scatter in M_UV, for all galaxies and for galaxies with
            total M_UV < M_uv_max
        top right : fractional contribution of each term to the scatter,
            Cov(term, M_UV) / Var(M_UV), for galaxies with M_UV < M_uv_max.
            Negative if a term offsets the others. All but the dotted lines add up
            to 1, and the dotted lines add up to the smooth SFH line
        bottom left : same, for all galaxies
        bottom right : fraction of galaxies with M_UV < M_uv_max
    Solid lines are for M_UV < M_uv_max, and faded dashed lines for no M_UV cut.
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
    cut_label = rf"M$_{{\rm UV}} < {M_uv_max:g}$"
    full_label = r"no M$_{\rm UV}$ cut"
    fig, axes = plt.subplots(
        2, 2, figsize=(7.1, 5.5), sharex=True, constrained_layout=True
    )
    axes = axes.ravel()

    axes[0].plot(
        cut.lgmh_bins,
        cut.sigma,
        c="k",
        alpha=0.9,
        marker="o",
        ms=4,
        label=cut_label,
    )
    axes[0].plot(
        full.lgmh_bins,
        full.sigma,
        c="k",
        ls="--",
        alpha=0.5,
        marker="o",
        ms=4,
        label=full_label,
    )
    axes[0].set_ylim(bottom=0)
    axes[0].set_ylabel(r"total $\sigma_{\rm UV}$ [mag]", fontsize=labelsize)
    axes[0].legend(fontsize=8)

    # link before plotting, so the y range covers both panels
    axes[2].sharey(axes[1])
    panels = [
        (axes[1], cut, cut_label, "-", 0.9),
        (axes[2], full, full_label, "--", 0.5),
    ]
    for ax, res, title, ls, alpha in panels:
        for name, (label, color, marker) in TERM_STYLES.items():
            ax.errorbar(
                res.lgmh_bins,
                res.share[name],
                yerr=res.share_err[name],
                c=color,
                marker=marker,
                ms=4,
                ls=ls,
                alpha=alpha,
                # keep bursts on top of dust
                zorder=3 if name == "burst" else 2,
                label=label,
            )
        for name, (label, color, marker) in SMOOTH_TERM_STYLES.items():
            ax.errorbar(
                res.lgmh_bins,
                res.share[name],
                yerr=res.share_err[name],
                c=color,
                marker=marker,
                ms=3,
                ls=":",
                lw=1,
                alpha=0.7,
                label=label,
            )
        ax.axhline(0, c="k", lw=0.8, ls=":")
        ax.set_title(title, fontsize=labelsize)
        ax.set_ylabel(
            r"fractional contribution to $\sigma_{\rm UV}$"
            "\n(non-dotted lines sum to 1)",
            fontsize=labelsize,
        )

    axes[3].plot(cut.lgmh_bins, cut.f_pass, c="k", alpha=0.9, marker="o", ms=4)
    axes[3].set_ylim(0, 1.05)
    axes[3].set_ylabel(f"fraction with {cut_label}", fontsize=labelsize)

    for ax in axes[2:]:
        ax.set_xlabel(r"log$_{10}$ (M$_{\rm peak}$ [M$_{\odot}$])", fontsize=labelsize)
    axes[0].set_xlim(lgmp_min, lgmp_max)

    for ax in axes:
        ax.minorticks_on()
        ax.tick_params(which="both", direction="in", top=True, right=True, labelsize=9)
        ax.tick_params(which="major", length=5, width=1)
        ax.tick_params(which="minor", length=2.5, width=0.8)

    handles, labels = axes[1].get_legend_handles_labels()
    # left column: smooth SFH and its two parts, right column: bursts and dust
    order = [0, 4, 5, 1, 2, 3]
    handles = [handles[i] for i in order]
    labels = [labels[i] for i in order]
    fig.legend(handles, labels, fontsize=8, ncol=2, loc="outside lower center")
    fig.suptitle(f"{z_min:g} < z < {z_max:g}", fontsize=labelsize)

    fig.savefig(
        f"{savedir}/{run_label}_uv_scatter_terms_z{z_min:g}_{z_max:g}.png", dpi=400
    )
    if plt_show:
        plt.show()
    plt.close(fig)

    return uv_terms, full, cut
