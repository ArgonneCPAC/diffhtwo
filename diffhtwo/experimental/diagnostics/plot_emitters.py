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
    n_panels = sum(
        1
        for z in range(len(dataset.zbins))
        for sp in dataset.spaces[z]._fields
        if sp.startswith("cmd") and re.search(r"F\d+m|NB\d+", sp, re.I)
    )
    fig, ax = plt.subplots(
        1,
        n_panels,
        figsize=(figwidth, figwidth / n_panels + 0.8),
        constrained_layout=True,
        squeeze=False,
    )

    fig.get_layout_engine().set(
        h_pad=0.0, wspace=0.05, hspace=0.05, rect=(0, 0, 1, 0.925)
    )
    row = 0
    col = 0
    for z in range(len(dataset.zbins)):
        cmds = [sp for sp in dataset.spaces[z]._fields if sp.startswith("cmd")]
        line_emitter_cmds = [n for n in cmds if re.search(r"F\d+m|NB\d+", n, re.I)]
        for lec in line_emitter_cmds:
            space = getattr(dataset.spaces[z], lec)

            print(parse_color_labels(lec.removeprefix("cmd_")))
            xlabel, ylabel = parse_color_labels(lec.removeprefix("cmd_"))

            mag_idx, b, c = get_filt_indx(lec.removeprefix("cmd_"), filters_namedtuple)

            MB = dataset.mags[:, mag_idx]
            BB = dataset.mags[:, b]

            MB_err = dataset.mags_err[:, mag_idx]
            BB_err = dataset.mags_err[:, b]

            sel = dataset.mags_sels[:, mag_idx] & dataset.mags_sels[:, b]
            z_sel = (dataset.redshift > space.zlo) & (dataset.redshift < space.zhi)
            emitter_sel = pick_line_emitters(
                BB, MB, BB_err, MB_err, Sigma_thresh=Sigma_thresh, ZP=zp
            )

            excess_color = BB - MB
            ax[row][col].scatter(
                MB[sel & z_sel],
                excess_color[sel & z_sel],
                s=0.2,
                alpha=0.8,
                c="gray",
                label="all",
            )
            ax[row][col].scatter(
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

            ax[row][col].set_title(f"{space.zlo} < z < {space.zhi}")
            # ax[row][col].set_xlim(xlim)
            # ax[row][col].set_ylim(ylim)
            ax[row][col].set_xlabel(xlabel)
            ax[row][col].set_ylabel(ylabel)
            ax[row][col].minorticks_on()
            ax[row][col].tick_params(
                which="major",
                direction="in",
                top=True,
                right=True,
                length=6,
                width=1,
                labelsize=labelsize,
            )
            ax[row][col].tick_params(
                which="minor",
                direction="in",
                top=True,
                right=True,
                length=3,
                width=0.8,
                labelsize=labelsize,
            )

            col += 1

    handles, labels = ax[0][0].get_legend_handles_labels()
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
    plt.close()
