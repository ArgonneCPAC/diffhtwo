import warnings
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from ..data_loaders.load_minerva import MinervaFilters
from ..kernels.N_phot import add_N_model_to_spaces

blue = "#1E90FF"  # DodgerBlue
orange = "#FF8C00"  # DarkOrange

mblue = "tab:blue"
morange = "tab:orange"
mred = "tab:red"

color1 = orange
color2 = "k"
color_data = blue

alpha1 = 1.0
alpha2 = 0.7
alpha_data = 0.5


lw = 1.5
fontsize = 40
labelsize = 40
legend_fontsize = 30

BASE_PATH = Path(__file__).resolve().parent.parent
IGM_DRN = BASE_PATH / "data" / "igm"
IGM_BN = "igm_attenuation_minerva.h5"

try:
    import matplotlib.lines as mlines
    from matplotlib import pyplot as plt

    plt.rc("font", family="serif", serif=["Times New Roman"])

    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

MINERVA_ANCHORS = [
    "#7C93D6",
    "#8DC8D3",
    "#A3DBB4",
    "#BCDC9F",
    "#DAD9AB",
    "#EACFA2",
    "#E9C19D",
    "#D99B9B",
]


def minerva_colors(n):
    cmap = LinearSegmentedColormap.from_list("minerva", MINERVA_ANCHORS)
    return [cmap(x) for x in np.linspace(0, 1, n)]


def fitted_spaces(dataset):
    for z_data in dataset.spaces:
        fields = [
            f for f in z_data._fields if f.startswith("md_") and getattr(z_data, f).fit
        ]
        if fields:
            yield z_data, fields


def band_legend(a, entries, ncol, fontsize):
    fig = a.figure
    renderer = fig.canvas.get_renderer()
    texts = [a.text(0, 0, label, fontsize=fontsize) for label, _ in entries]
    widest = max(texts, key=lambda t: t.get_window_extent(renderer).width)
    extent = widest.get_window_extent(renderer)
    dx = extent.width * 72 / fig.dpi + 3.4
    dy = extent.height * 72 / fig.dpi + 3.4
    widest = widest.get_text()
    for t in texts:
        t.remove()

    cell = dict(
        xy=(0, 1),
        xycoords="axes fraction",
        textcoords="offset points",
        ha="center",
        va="center",
        fontsize=fontsize,
        zorder=5,
    )
    boxes = []
    for i, (label, color) in enumerate(entries):
        if color is None:
            continue
        row, col = divmod(i, ncol)
        xy = (6 + (col + 0.5) * dx, -6 - (row + 0.5) * dy)
        # Widest label drawn in the box colour so every box has the same size.
        boxes.append(
            a.annotate(
                widest,
                xytext=xy,
                color=color,
                bbox=dict(facecolor=color, edgecolor="none", pad=1.2),
                **cell,
            )
        )
        a.annotate(label, xytext=xy, color="w", **cell)
    return boxes


def plot_app_mag_funcs_sdss_feniks_minerva(
    ran_key,
    param_collection,
    sdss,
    feniks,
    minerva,
    run_label,
    savedir,
    plt_show=True,
):
    fontsize = 10
    labelsize = 8
    legendsize = 8
    band_legendsize = 5
    shift_legendsize = 5.5
    alpha = 0.95
    lw = 0.75
    s = 2.5
    ypad = 0.2
    gap = 0.03
    shift_height = 0.2
    y_floor = -7

    sources = [
        (survey, z_data, fields, dataset.filter_info.mag_thresh)
        for survey, dataset in [("SDSS", sdss), ("FENIKS", feniks)]
        for z_data, fields in fitted_spaces(dataset)
    ]
    minerva_sources = list(fitted_spaces(minerva))

    fig, ax = plt.subplots(
        2, len(sources), figsize=(7.1, 4.2), constrained_layout=True, squeeze=False
    )

    palette = minerva_colors(max(len(fields) for _, _, fields, _ in sources))

    panels = []
    for a, (survey, z_data, fields, mag_thresh) in zip(ax[0], sources):
        colors = palette[: len(fields)]
        panels.append(
            dict(
                a=a,
                survey=survey,
                z_data=z_data,
                fields=fields,
                mag_thresh=mag_thresh,
                colors=colors,
                entries=[
                    (f"${f.removeprefix('md_')}$", c) for f, c in zip(fields, colors)
                ],
                shift=0.2,
                ncol=5,
            )
        )

    fitted_bands = {
        f.removeprefix("md_").lower() for _, fields in minerva_sources for f in fields
    }
    minerva_bands = {
        band.lower(): (label, color)
        for band, label, color in zip(
            MinervaFilters._fields,
            minerva.mags_labels,
            minerva_colors(len(MinervaFilters._fields)),
        )
        if band.lower() in fitted_bands
    }
    for a, (z_data, fields) in zip(ax[1], minerva_sources):
        bands = [f.removeprefix("md_").lower() for f in fields]
        panels.append(
            dict(
                a=a,
                survey="JWST-MINERVA",
                z_data=z_data,
                fields=fields,
                mag_thresh=minerva.filter_info.mag_thresh,
                colors=[minerva_bands[b][1] for b in bands],
                # Unfitted bands keep an empty slot so positions match across panels.
                entries=[
                    (label, color if b in bands else None)
                    for b, (label, color) in minerva_bands.items()
                ],
                shift=0.5,
                ncol=3,
            )
        )

    for p in panels:
        a, shift = p["a"], p["shift"]
        model = add_N_model_to_spaces(
            ran_key, param_collection, p["z_data"], p["mag_thresh"]
        )

        z_fmt = ".2f" if p["survey"] == "SDSS" else ".1f"
        a.set_title(
            f"{float(model.z_min):{z_fmt}} < z < {float(model.z_max):.1f}\n{p['survey']}",
            fontsize=fontsize,
        )

        xs, ys, mxs, mys = [], [], [], []
        for i, (field, color) in enumerate(zip(p["fields"], p["colors"])):
            space = getattr(model, field)
            bin_lo, bin_hi = space.bin_lo.ravel(), space.bin_hi.ravel()
            x = (bin_lo + bin_hi) / 2

            with np.errstate(divide="ignore", invalid="ignore"):
                y = np.log10(space.N_data / space.vol_mpc3_data) + i * shift
                my = np.log10(space.N_model / space.vol_mpc3_model) + i * shift

            a.scatter(x, y, color=color, alpha=alpha, s=s)
            a.plot(x, my, color=color, alpha=alpha, lw=lw)

            xs.append(x[np.isfinite(y)])
            ys.append(y[np.isfinite(y)])
            mxs.append(x[np.isfinite(my)])
            mys.append(my[np.isfinite(my)])

        a.set_xticks(np.arange(10, 30, 2))
        a.minorticks_on()
        a.tick_params(
            which="both", direction="in", top=True, right=True, labelsize=labelsize
        )
        a.tick_params(which="major", length=4, width=1)
        a.tick_params(which="minor", length=2, width=0.8)

        dmag = bin_hi[0] - bin_lo[0]
        p["x"], p["y"] = np.concatenate(xs), np.concatenate(ys)
        p["mx"], p["my"] = np.concatenate(mxs), np.concatenate(mys)
        a.set_xlim(p["x"].min() - dmag, p["x"].max() + dmag)

        p["legend"] = band_legend(a, p["entries"], p["ncol"], band_legendsize)

        a.annotate(
            "",
            xy=(0.93, shift_height),
            xytext=(0.93, 0.04),
            xycoords="axes fraction",
            arrowprops=dict(arrowstyle="->", lw=0.75, color="k"),
        )
        p["shift_text"] = a.text(
            0.89,
            (0.04 + shift_height) / 2,
            f"shift by\n+{shift} dex",
            transform=a.transAxes,
            ha="right",
            va="center",
            fontsize=shift_legendsize,
        )

    for a in ax[:, 0]:
        a.set_ylabel("log$_{10}$ (n [Mpc$^{-3}$])", fontsize=fontsize)

    # Y-limits depend on rendered legend/annotation sizes.
    fig.canvas.draw()

    for p in panels:
        a, x, y, mx, my = p["a"], p["x"], p["y"], p["mx"], p["my"]
        to_axes = a.transAxes.inverted()
        legend_boxes = [
            b.get_bbox_patch().get_window_extent().transformed(to_axes)
            for b in p["legend"]
        ]
        shift_box = p["shift_text"].get_window_extent().transformed(to_axes)

        legend_x = max(b.x1 for b in legend_boxes) + gap
        legend_y = max(min(b.y0 for b in legend_boxes) - gap, 0.05)
        shift_x = shift_box.x0 - gap
        shift_y = min(shift_box.y1 + gap, 0.95)

        x_lo, x_hi = a.get_xlim()
        y_min = max(y.min() - ypad, y_floor)

        for _ in range(50):
            previous_y_min = y_min

            visible = my > y_min
            px = np.concatenate((x, mx[visible]))
            py = np.concatenate((y, my[visible]))
            xf = (px - x_lo) / (x_hi - x_lo)

            y_max = py.max() + ypad

            under_legend = py[xf < legend_x]
            if under_legend.size:
                y_max = max(y_max, y_min + (under_legend.max() - y_min) / legend_y)

            above_shift = py[xf > shift_x]
            if above_shift.size:
                y_min = max(
                    y_floor,
                    min(y_min, (above_shift.min() - shift_y * y_max) / (1 - shift_y)),
                )

            if np.isclose(y_min, previous_y_min):
                break

        a.set_ylim(y_min, y_max)

    for a in ax[1, len(minerva_sources) :]:
        a.axis("off")

    if len(minerva_sources) < len(sources):
        ax[1, len(minerva_sources)].legend(
            handles=[
                Line2D(
                    [],
                    [],
                    linestyle="none",
                    marker="o",
                    markerfacecolor="gray",
                    markeredgecolor="none",
                    markersize=3,
                    label="data",
                ),
                Line2D([], [], linestyle="-", lw=1, color="gray", label="diffsky"),
            ],
            loc="center",
            frameon=False,
            fontsize=legendsize,
        )

    fig.supxlabel("apparent magnitude [AB]", fontsize=fontsize)
    fig.savefig(f"{savedir}/{run_label}_app_mag_funcs_fsm.png", dpi=400)

    if plt_show:
        plt.show()
    plt.close(fig)


def plot_app_mag_pulls_sdss_feniks_minerva(
    ran_key,
    param_collection,
    sdss,
    feniks,
    minerva,
    run_label,
    savedir,
    f=0.1,
    ylim=8,
    plt_show=True,
):
    rows = [
        [
            (survey, z_data, fields, dataset.filter_info.mag_thresh)
            for survey, dataset in [("SDSS", sdss), ("FENIKS", feniks)]
            for z_data, fields in fitted_spaces(dataset)
        ],
        [
            ("JWST-MINERVA", z_data, fields, minerva.filter_info.mag_thresh)
            for z_data, fields in fitted_spaces(minerva)
        ],
    ]
    ncols = max(len(r) for r in rows)

    bands = list(
        dict.fromkeys(
            field.removeprefix("md_")
            for r in rows
            for *_, fields, _ in r
            for field in fields
        )
    )
    color = dict(zip(bands, minerva_colors(len(bands))))

    fig, ax = plt.subplots(
        2,
        ncols + 1,
        figsize=(2.2 * ncols + 1.2, 5.5),
        constrained_layout=True,
        squeeze=False,
        gridspec_kw=dict(width_ratios=[1] * ncols + [0.35]),
    )

    for i, row in enumerate(rows):
        handles = {}
        for a, (survey, z_data, fields, mag_thresh) in zip(ax[i], row):
            model = add_N_model_to_spaces(ran_key, param_collection, z_data, mag_thresh)
            z_fmt = ".2f" if survey == "SDSS" else ".1f"
            a.set_title(
                f"{survey}\n{float(model.z_min):{z_fmt}} < z < {float(model.z_max):.1f}",
                fontsize=9,
            )
            a.axhspan(-1, 1, color="0.9", zorder=0)
            a.axhline(0, color="k", lw=0.5)

            for field in fields:
                band = field.removeprefix("md_")
                space = getattr(model, field)
                x = ((space.bin_lo + space.bin_hi) / 2).ravel()
                N_obs = np.asarray(space.N_data).ravel()
                N_pred = np.asarray(
                    space.N_model * space.vol_mpc3_data / space.vol_mpc3_model
                ).ravel()
                with np.errstate(divide="ignore", invalid="ignore"):
                    pull = (N_obs - N_pred) / np.sqrt(N_pred + f**2 * N_pred**2)
                ok = np.isfinite(pull)
                x, pull = x[ok], pull[ok]
                out = np.abs(pull) > ylim
                pull = np.clip(pull, -ylim, ylim)

                (line,) = a.plot(x, pull, "o-", ms=2, lw=0.6, color=color[band])
                a.plot(x[out], pull[out], "^", ms=4, mfc="none", color=color[band])
                handles[band] = line

            a.set_ylim(-ylim * 1.05, ylim * 1.05)
            a.tick_params(direction="in", top=True, right=True, labelsize=8)

        for a in ax[i, len(row) :]:
            a.axis("off")
        ax[i, -1].legend(
            handles.values(),
            handles.keys(),
            loc="center left",
            fontsize=7,
            frameon=False,
        )
        ax[i, 0].set_ylabel(r"$(N_{\rm obs} - N_{\rm pred}) / \sigma$", fontsize=9)

    fig.supxlabel("apparent magnitude [AB]", fontsize=10)
    fig.suptitle(rf"$f = {f}$; open triangles clipped at $\pm{ylim}$", fontsize=10)
    fig.savefig(f"{savedir}/{run_label}_app_mag_pulls_f{f}_fsm.png", dpi=400)

    if plt_show:
        plt.show()
    plt.close(fig)


def plot_app_mag_funcs_sdss_feniks(
    ran_key,
    param_collection,
    feniks_data,
    feniks_mag_thresh,
    sdss_data,
    sdss_mag_thresh,
    run_label,
    savedir,
    plt_show=True,
):
    band_colors = [
        "#001219",
        "#064D54",
        "#1B8686",
        "#5EB59D",
        "#95B481",
        "#BE8433",
        "#B55120",
        "#9B1D20",
    ]
    bands = [r"$u$", r"$g$", r"$r$", r"$i$", r"$z$", r"$J$", r"$H$", r"$K$"]
    fields = ["md_u", "md_g", "md_r", "md_i", "md_z", "md_J", "md_H", "md_K"]
    sdss_fields = fields[:5]
    feniks_fields = fields

    fig_width = 7.1
    fig_height = 2.6

    fontsize = 10
    labelsize = 10
    legendsize = 8
    alpha = 0.95
    lw = 0.75
    s = 2.5
    ypad = 0.2
    d_shift_dex = 0.2

    sources = [("SDSS", sdss_data[0], sdss_fields, sdss_mag_thresh)]
    for data in feniks_data:
        sources.append(("FENIKS", data, feniks_fields, feniks_mag_thresh))

    fig, ax = plt.subplots(
        1, len(sources), figsize=(fig_width, fig_height), constrained_layout=True
    )
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.92))

    for col, (survey, data, band_fields, mag_thresh) in enumerate(sources):
        model = add_N_model_to_spaces(ran_key, param_collection, data, mag_thresh)
        a = ax[col]

        z_min, z_max = float(model.z_min), float(model.z_max)
        if survey == "SDSS":
            z_min_label, z_max_label = f"{z_min:.2f}", f"{z_max:.1f}"
        else:
            z_min_label, z_max_label = f"{z_min:.1f}", f"{z_max:.1f}"
        a.set_title(f"{z_min_label} < z < {z_max_label}\n{survey}", fontsize=fontsize)

        xs, ys = [], []
        for i, field in enumerate(band_fields):
            space = getattr(model, field)
            shift_dex = i * d_shift_dex
            bin_lo = space.bin_lo.ravel()
            bin_hi = space.bin_hi.ravel()
            bin_centers = (bin_lo + bin_hi) / 2
            dmag = bin_hi[0] - bin_lo[0]

            n_data = space.N_data / space.vol_mpc3_data
            n_model = space.N_model / space.vol_mpc3_model

            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=RuntimeWarning)
                y_data = np.log10(n_data) + shift_dex
                y_model = np.log10(n_model) + shift_dex

            a.scatter(bin_centers, y_data, c=band_colors[i], alpha=alpha, s=s)
            a.plot(bin_centers, y_model, c=band_colors[i], alpha=alpha, lw=lw)

            finite = np.isfinite(y_data)
            xs.append(bin_centers[finite])
            ys.append(y_data[finite])

        a.set_xticks(np.arange(10, 30, 2))
        a.minorticks_on()
        a.tick_params(
            which="major",
            direction="in",
            top=True,
            right=True,
            length=6,
            width=1,
            labelsize=labelsize,
        )
        a.tick_params(
            which="minor",
            direction="in",
            top=True,
            right=True,
            length=3,
            width=0.8,
            labelsize=labelsize,
        )

        x, y = np.concatenate(xs), np.concatenate(ys)
        a.set_xlim(x.min() - dmag, x.max() + dmag)
        a.set_ylim(y.min() - ypad, y.max() + ypad)

    ax[0].set_ylabel("log$_{10}$ (n [Mpc$^{-3}$])", fontsize=fontsize)

    ax[0].annotate(
        "",
        xy=(0.9, 0.3),
        xytext=(0.9, 0.06),
        xycoords="axes fraction",
        arrowprops=dict(arrowstyle="->", lw=0.75, color="k"),
    )
    ax[0].text(
        0.86,
        0.18,
        "shift by\n +0.2 dex",
        transform=ax[0].transAxes,
        ha="right",
        va="center",
        fontsize=legendsize - 2,
    )

    handles = [
        mlines.Line2D([], [], color=c, linewidth=6, solid_capstyle="butt", label=label)
        for c, label in zip(band_colors, bands)
    ]
    handles += [
        mlines.Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            markerfacecolor="gray",
            markeredgecolor="none",
            markersize=3,
            label="data",
        ),
        mlines.Line2D([], [], linestyle="-", lw=1, color="gray", label="diffsky"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=len(handles),
        bbox_to_anchor=(0, 1.0, 1, 0),
        mode="expand",
        frameon=False,
        fontsize=legendsize,
        handletextpad=0.4,
        borderaxespad=0.2,
    )

    fig.supxlabel("apparent magnitude [AB]")
    fig.savefig(savedir + "/" + run_label + "_app_mag_funcs.png", dpi=400)
    if plt_show:
        plt.show()
    plt.close()


def plot_app_mag_funcs_minerva(
    minerva_phot,
    run_label,
    param_collection,
    ran_key,
    savedir,
    plt_show=True,
):
    fig_width = 7.1
    fig_height = 2.5

    fontsize = 10
    labelsize = 10
    legendsize = 8
    alpha = 0.95
    lw = 0.75
    s = 2.5
    d_shift_dex = 0.3
    ypad = 0.2

    mags_labels = minerva_phot.mags_labels
    mag_thresh = minerva_phot.filter_info.mag_thresh

    sources = []
    for z_data in minerva_phot.spaces:
        fields = [f for f in z_data._fields if f.startswith("md_")]
        if fields:
            sources.append((z_data, fields))

    fig, ax = plt.subplots(
        1, len(sources), figsize=(fig_width, fig_height), constrained_layout=True
    )
    ax = np.atleast_1d(ax)
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.85))

    for col, (z_data, fields) in enumerate(sources):
        model = add_N_model_to_spaces(ran_key, param_collection, z_data, mag_thresh)
        a = ax[col]

        z_min, z_max = float(model.z_min), float(model.z_max)
        a.set_title(f"{z_min:.1f} < z < {z_max:.1f}", y=1)

        colors = minerva_colors(len(fields))
        band_colors_fitted = []
        mags_labels_fitted = []

        xs, ys = [], []
        for i, field in enumerate(fields):
            space = getattr(model, field)
            shift_dex = i * d_shift_dex
            bin_lo = space.bin_lo.ravel()
            bin_hi = space.bin_hi.ravel()
            bin_centers = (bin_lo + bin_hi) / 2
            dmag = bin_hi[0] - bin_lo[0]

            n_data = space.N_data / space.vol_mpc3_data
            n_model = space.N_model / space.vol_mpc3_model

            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=RuntimeWarning)
                y_data = np.log10(n_data) + shift_dex
                y_model = np.log10(n_model) + shift_dex

            a.scatter(bin_centers, y_data, color=colors[i], alpha=alpha, s=s)
            a.plot(bin_centers, y_model, color=colors[i], alpha=alpha, lw=lw)

            finite = np.isfinite(y_data)
            xs.append(bin_centers[finite])
            ys.append(y_data[finite])

            mag_idx = MinervaFilters._fields.index(field.removeprefix("md_").lower())
            band_colors_fitted.append(colors[i])
            mags_labels_fitted.append(mags_labels[mag_idx])

        a.set_xticks(np.arange(10, 30, 2))
        a.minorticks_on()
        a.tick_params(
            which="major",
            direction="in",
            top=True,
            right=True,
            length=6,
            width=1,
            labelsize=labelsize,
        )
        a.tick_params(
            which="minor",
            direction="in",
            top=True,
            right=True,
            length=3,
            width=0.8,
            labelsize=labelsize,
        )

        x, y = np.concatenate(xs), np.concatenate(ys)
        a.set_xlim(x.min() - dmag, x.max() + dmag)
        a.set_ylim(y.min() - ypad, y.max() + ypad)

    ax[0].set_ylabel("log$_{10}$ (n [Mpc$^{-3}$])", fontsize=fontsize)

    ax[0].annotate(
        "",
        xy=(0.9, 0.3),
        xytext=(0.9, 0.06),
        xycoords="axes fraction",
        arrowprops=dict(arrowstyle="->", lw=0.75, color="k"),
    )
    ax[0].text(
        0.86,
        0.18,
        f"shift by\n +{d_shift_dex} dex",
        transform=ax[0].transAxes,
        ha="right",
        va="center",
        fontsize=legendsize - 2,
    )

    leg = fig.legend(
        handles=[
            Line2D([], [], linestyle="none", label=l)
            for l in mags_labels_fitted  # noqa: E741
        ],
        loc="center left",
        ncol=len(mags_labels_fitted),
        frameon=False,
        fontsize=legendsize,
        handlelength=0,
        handletextpad=0,
        columnspacing=0.8,
    )
    for t, c in zip(leg.get_texts(), band_colors_fitted):
        t.set_color("w")
        t.set_bbox(dict(facecolor=c, edgecolor="none", pad=2))

    leg2 = fig.legend(
        handles=[
            Line2D(
                [],
                [],
                linestyle="none",
                marker="o",
                markerfacecolor="gray",
                markeredgecolor="none",
                markersize=3,
                label="MINERVA",
            ),
            Line2D([], [], linestyle="-", lw=1, color="gray", label="diffsky"),
        ],
        loc="center left",
        ncol=2,
        frameon=False,
        fontsize=legendsize,
    )

    fig.canvas.draw()
    inv = fig.transFigure.inverted()
    w1 = leg.get_window_extent().transformed(inv).width
    w2 = leg2.get_window_extent().transformed(inv).width
    gap = 0.03
    y = 0.93
    x0 = 0.5 - (w1 + gap + w2) / 2
    leg.set_bbox_to_anchor((x0, y), transform=fig.transFigure)
    leg2.set_bbox_to_anchor((x0 + w1 + gap, y), transform=fig.transFigure)

    fig.supxlabel("apparent magnitude [AB]")
    fig.savefig(savedir + "/" + run_label + "_minerva_app_mag_funcs.png", dpi=400)
    if plt_show:
        plt.show()
    plt.close()
