import re

import matplotlib.pyplot as plt

from ..data_loaders.space_utils import get_filt_indx, pick_line_emitters
from .plot_contour import parse_color_labels

plt.rc("font", family="serif", serif=["Times New Roman"])
plt.rc(
    "mathtext",
    fontset="custom",
    rm="Times New Roman",
    it="Times New Roman:italic",
    bf="Times New Roman:bold",
)


def plot_line_emitters(
    ran_key,
    dataset,
    savedir,
    filters_namedtuple,
    survey_tag,
    zp,
    Sigma_thresh=3.0,
    figwidth=7.1,
    xlim=(20, 28),
    ylim=(-1, 2),
    plt_show=True,
):
    labelsize = 9
    panels = [
        (z, sp)
        for z in range(len(dataset.zbins))
        for sp in dataset.spaces[z]._fields
        if sp.startswith("cmd") and re.search(r"F\d+m|NB\d+", sp, re.I)
    ]
    n_panels = len(panels)
    nrows = 1 if n_panels <= 4 else 2
    ncols = -(-n_panels // nrows)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(figwidth, nrows * figwidth / ncols + 0.8),
        constrained_layout=True,
        squeeze=False,
    )
    axes = axes.ravel()

    fig.get_layout_engine().set(
        h_pad=0.0, wspace=0.05, hspace=0.05, rect=(0, 0, 1, 0.925)
    )
    for ax, (z, lec) in zip(axes, panels):
        space = getattr(dataset.spaces[z], lec)
        color_name = lec.removeprefix("cmd_")

        xlabel, ylabel = parse_color_labels(color_name)

        mag_idx, b, c = get_filt_indx(color_name, filters_namedtuple)

        MB = dataset.mags[:, mag_idx]
        BB = dataset.mags[:, b]

        MB_err = dataset.mags_err[:, mag_idx]
        BB_err = dataset.mags_err[:, b]

        sel = dataset.mags_sels[:, mag_idx] & dataset.mags_sels[:, b]
        z_sel = (dataset.redshift > space.zlo) & (dataset.redshift <= space.zhi)
        emitter_sel = pick_line_emitters(
            BB, MB, BB_err, MB_err, Sigma_thresh=Sigma_thresh, ZP=zp
        )

        excess_color = BB - MB
        ax.scatter(
            MB[sel & z_sel],
            excess_color[sel & z_sel],
            s=0.2,
            alpha=0.8,
            c="gray",
            label="all",
        )
        ax.scatter(
            MB[sel & z_sel & emitter_sel],
            excess_color[sel & z_sel & emitter_sel],
            s=10,
            alpha=0.5,
            marker="s",
            facecolor="none",
            edgecolor="purple",
            linewidths=0.5,
            label="emitters",
        )

        ax.set_title(f"{space.zlo} < z < {space.zhi}")
        # ax.set_xlim(xlim)
        # ax.set_ylim(ylim)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.minorticks_on()
        ax.tick_params(
            which="major",
            direction="in",
            top=True,
            right=True,
            length=6,
            width=1,
            labelsize=labelsize,
        )
        ax.tick_params(
            which="minor",
            direction="in",
            top=True,
            right=True,
            length=3,
            width=0.8,
            labelsize=labelsize,
        )

    for ax in axes[n_panels:]:
        ax.set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    leg = fig.legend(
        handles,
        labels,
        loc="outside upper center",
        ncol=2,
        fontsize=labelsize,
        frameon=False,
    )
    leg.legend_handles[0].set_sizes([20])
    leg.legend_handles[1].set_sizes([40])

    fig.savefig(f"{savedir}/{survey_tag}_line_emitters.png", dpi=600)
    if plt_show:
        plt.show()
    plt.close(fig)
