import re
import warnings

import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, LogNorm
from scipy.ndimage import gaussian_filter

from ..kernels.N_phot import add_N_model_to_spaces

plt.rc("font", family="serif", serif=["Times New Roman"])
plt.rc(
    "mathtext",
    fontset="custom",
    rm="Times New Roman",
    it="Times New Roman:italic",
    bf="Times New Roman:bold",
)
# Pantone: Dress Blues → Classic Blue → Aqua Sky → Minty Green → Illuminating
density_cmap = LinearSegmentedColormap.from_list(
    "pantone_density",
    [
        "#1B2A4A",  # Dress Blues      — empty/low
        "#0F4C81",  # Classic Blue
        "#00A591",  # Arcadia
        "#84BD00",  # Greenery
        "#FEDF00",  # Illuminating     — peak density
    ],
)

dusk = ListedColormap(
    [
        "#3E4577",  # Evening Blue   -> outermost (>3sigma)
        "#7B4F9E",  # Amethyst Orchid -> 3-2 sigma
        "#E8A598",  # Peach Pink      -> 2-1 sigma
        "#F5E6C8",  # Almond Milk     -> 1sigma-peak
    ],
    name="dusk",
)


def _style_ax(a, labelsize):
    a.minorticks_on()
    for which, length, width in (("major", 6, 1), ("minor", 3, 0.8)):
        a.tick_params(
            which=which,
            direction="in",
            top=True,
            right=True,
            length=length,
            width=width,
            labelsize=labelsize,
        )


def _combined_panels(
    ran_key,
    param_collection,
    feniks_data,
    feniks_fields,
    feniks_mag_thresh,
    sdss_data,
    sdss_fields,
    sdss_mag_thresh,
    minerva_spaces,
    minerva_fields,
    minerva_mag_thresh,
):
    groups = (
        (0, "SDSS", sdss_data, sdss_fields, sdss_mag_thresh),
        (0, "FENIKS", feniks_data, feniks_fields, feniks_mag_thresh),
        (1, "MINERVA", minerva_spaces, minerva_fields, minerva_mag_thresh),
    )

    panels, models, ncol = [], {}, [0, 0]
    for row, name, spaces, fields, mag_thresh in groups:
        for z, field in fields:
            parent = _find_parent(spaces, field, z)
            key = (name, parent.z_min, parent.z_max)
            if key not in models:
                models[key] = add_N_model_to_spaces(
                    ran_key, param_collection, parent, mag_thresh
                )
            title = f"{z[0]} < z < {z[1]}"
            panels.append((row, ncol[row], name, title, getattr(models[key], field)))
            ncol[row] += 1

    return panels


def plot_cc_or_cm_grid(
    ran_key,
    param_collection,
    feniks_data,
    feniks_fields,
    feniks_mag_thresh,
    sdss_data,
    sdss_fields,
    sdss_mag_thresh,
    minerva_spaces,
    minerva_fields,
    minerva_mag_thresh,
    run_label,
    savedir,
    ncols=5,
    tag="cc",
    plt_show=True,
    figsize=(7.1, 3.1),
):
    labelsize = 9
    fontsize = 10

    panels = _combined_panels(
        ran_key,
        param_collection,
        feniks_data,
        feniks_fields,
        feniks_mag_thresh,
        sdss_data,
        sdss_fields,
        sdss_mag_thresh,
        minerva_spaces,
        minerva_fields,
        minerva_mag_thresh,
    )
    ncols = max(ncols, max(c for _, c, *_ in panels) + 1)

    fig, ax = plt.subplots(
        2, ncols, figsize=figsize, constrained_layout=True, squeeze=False
    )
    fig.get_layout_engine().set(h_pad=0.0, wspace=0.05, hspace=0.05)
    for a in ax.ravel():
        a.axis("off")

    for r, c, name, title, space in panels:
        a = ax[r][c]
        a.axis("on")
        a.set_title(title, fontsize=fontsize, y=0.99)
        a.text(
            0.05,
            0.95,
            name,
            transform=a.transAxes,
            ha="left",
            va="top",
            fontsize=labelsize,
        )
        xlabel, ylabel = parse_color_labels(type(space).__name__)
        qm = plot_density(
            space.bin_lo,
            space.bin_hi,
            space.N_data / space.vol_mpc3_data,
            a,
            xlabel,
            ylabel,
            dusk,
            fontsize=fontsize,
            n_model=space.N_model / space.vol_mpc3_model,
        )
        _style_ax(a, labelsize)

    cax = ax[1][-1].inset_axes([0, 0.3, 1, 0.1])
    cbar = fig.colorbar(qm, cax=cax, orientation="horizontal")
    edges = np.asarray(qm.levels)[1:]
    cbar.ax.set_xlim(edges[0], edges[-1])
    cbar.set_ticks(0.5 * (edges[:-1] + edges[1:]))
    cbar.set_ticklabels([r"$3\sigma$", r"$2\sigma$", r"$1\sigma$"])
    cbar.ax.tick_params(labelsize=labelsize, direction="in", length=0)

    ax[1][-1].legend(
        handles=[
            mpatches.Patch(color=dusk(0.7), alpha=0.5, label="data"),
            mlines.Line2D(
                [],
                [],
                color=dusk(0.7),
                linewidth=1.5,
                linestyle="dashed",
                alpha=0.9,
                label="diffsky",
            ),
        ],
        loc="upper center",
        frameon=False,
        fontsize=fontsize,
    )
    fig.savefig(f"{savedir}/{run_label}_{tag}_grid.png", dpi=600)
    if plt_show:
        plt.show()
    plt.close()


def plot_cc_or_cm_grid_raw(
    ran_key,
    param_collection,
    feniks_data,
    feniks_fields,
    feniks_mag_thresh,
    sdss_data,
    sdss_fields,
    sdss_mag_thresh,
    minerva_spaces,
    minerva_fields,
    minerva_mag_thresh,
    run_label,
    savedir,
    ncols=5,
    tag="cc",
    plt_show=True,
    figsize=(7.1, 3.1),
):
    labelsize = 9
    fontsize = 10

    panels = _combined_panels(
        ran_key,
        param_collection,
        feniks_data,
        feniks_fields,
        feniks_mag_thresh,
        sdss_data,
        sdss_fields,
        sdss_mag_thresh,
        minerva_spaces,
        minerva_fields,
        minerva_mag_thresh,
    )
    ncols = max(ncols, max(c for _, c, *_ in panels) + 1)

    n_data = [p[4].N_data / p[4].vol_mpc3_data for p in panels]
    n_model = [p[4].N_model / p[4].vol_mpc3_model for p in panels]
    data_vals = np.concatenate([np.ravel(n) for n in n_data])
    norm = LogNorm(data_vals.min(), data_vals.max())

    for label, suffix, densities in (
        ("data", "data", n_data),
        ("diffsky", "model", n_model),
    ):
        fig, ax = plt.subplots(
            2, ncols, figsize=figsize, constrained_layout=True, squeeze=False
        )
        fig.get_layout_engine().set(w_pad=0.04, h_pad=0.04, wspace=0.05, hspace=0.05)
        for a in ax.ravel():
            a.axis("off")

        for (r, c, name, title, space), n in zip(panels, densities):
            a = ax[r][c]
            a.axis("on")
            a.set_title(title, fontsize=fontsize, y=1.0, pad=3)
            a.text(
                0.05,
                0.95,
                name,
                transform=a.transAxes,
                ha="left",
                va="top",
                fontsize=labelsize,
            )
            xlabel, ylabel = parse_color_labels(type(space).__name__)
            qm = plot_density_raw(
                space.bin_lo, space.bin_hi, n, a, xlabel, ylabel, dusk, norm=norm
            )
            _style_ax(a, labelsize)

        cax = ax[1][-1].inset_axes([0.05, 0.45, 0.9, 0.1])
        cbar = fig.colorbar(qm, cax=cax, orientation="horizontal", extend="both")
        cbar.set_label(r"$n\ [\mathrm{Mpc}^{-3}]$", fontsize=fontsize)
        cbar.ax.tick_params(labelsize=labelsize)

        ax[1][-1].text(
            0.5,
            0.85,
            label,
            transform=ax[1][-1].transAxes,
            ha="center",
            va="center",
            fontsize=fontsize,
        )
        fig.savefig(f"{savedir}/{run_label}_{tag}_grid_raw_{suffix}.png", dpi=600)
        if plt_show:
            plt.show()
        plt.close()


def _survey_layout(fields, max_cols=5):
    """Grid shape and per-panel (row, col, show_title) for survey grids.

    One field per z entry: wrap panels into rows of at most ``max_cols``.
    Several fields per z entry: one column per z, one row per field.
    """
    n_per_z = max(len(f) for _, f in fields)
    if n_per_z == 1:
        n = len(fields)
        nrows = 1 if n <= max_cols else 2
        ncols = -(-n // nrows)
        pos = [[(*divmod(i, ncols), True)] for i in range(n)]
    else:
        nrows, ncols = n_per_z, len(fields)
        pos = [
            [(row, i, row == 0) for row in range(len(f))]
            for i, (_, f) in enumerate(fields)
        ]
    return nrows, ncols, pos


def _find_parent(spaces, field, z):
    for sp in spaces:
        s = getattr(sp, field, None)
        if s is not None and np.allclose((s.zlo, s.zhi), z):
            return sp
    raise KeyError((field, z))


def plot_density_raw(bin_lo, bin_hi, n, ax, xlabel, ylabel, cmap=dusk, norm=None):
    w = (bin_hi - bin_lo)[0]
    ix, iy = np.round((bin_lo - bin_lo.min(0)) / w).astype(int).T
    x = bin_lo[:, 0].min() + w[0] * np.arange(ix.max() + 2)
    y = bin_lo[:, 1].min() + w[1] * np.arange(iy.max() + 2)

    Z = np.full((iy.max() + 1, ix.max() + 1), np.nan)
    Z[iy, ix] = n

    ax.set_facecolor("0.9")
    qm = ax.pcolormesh(x, y, Z, cmap=cmap, norm=norm)
    ax.set_xlabel(xlabel, labelpad=0.8)
    ax.set_ylabel(ylabel, labelpad=0.8)
    return qm


def plot_cc_cm_grid_raw(
    ran_key,
    param_collection,
    feniks_data,
    feniks_fields,
    feniks_mag_thresh,
    sdss_data,
    sdss_fields,
    sdss_mag_thresh,
    run_label,
    savedir,
    plt_show=True,
):
    labelsize = 9
    fontsize = 10

    sources = [(sdss_data[0], sdss_fields[0], sdss_mag_thresh)]
    sources += [
        (data, fields, feniks_mag_thresh)
        for data, fields in zip(feniks_data, feniks_fields)
    ]

    models = []
    panels = []
    n_data = []
    n_model = []
    for col, (data, fields, mag_thresh) in enumerate(sources):
        model = add_N_model_to_spaces(ran_key, param_collection, data, mag_thresh)
        models.append(model)
        for row, field in enumerate(fields):
            space = getattr(model, field)
            panels.append((row, col, space))
            n_data.append(space.N_data / space.vol_mpc3_data)
            n_model.append(space.N_model / space.vol_mpc3_model)

    data_vals = np.concatenate([np.ravel(n) for n in n_data])
    vmin, vmax = data_vals.min(), data_vals.max()
    norm = LogNorm(vmin, vmax)

    figures = [
        ("SDSS or FENIKS", "data", n_data),
        ("diffsky", "model", n_model),
    ]
    for label, suffix, densities in figures:
        fig, ax = plt.subplots(
            2, len(models), figsize=(7.1, 3.4), constrained_layout=True
        )
        fig.get_layout_engine().set(w_pad=0.04, h_pad=0.04, wspace=0.05, hspace=0.05)

        for col, model in enumerate(models):
            ax[0][col].set_title(
                f"{model.z_min} < z < {model.z_max}", fontsize=fontsize, y=1.0, pad=3
            )

        for (row, col, space), n in zip(panels, densities):
            a = ax[row][col]
            xlabel, ylabel = parse_color_labels(type(space).__name__)
            qm = plot_density_raw(
                space.bin_lo, space.bin_hi, n, a, xlabel, ylabel, dusk, norm=norm
            )
            a.minorticks_on()
            for which, length, width in (("major", 6, 1), ("minor", 3, 0.8)):
                a.tick_params(
                    which=which,
                    direction="in",
                    top=True,
                    right=True,
                    length=length,
                    width=width,
                    labelsize=labelsize,
                )

        cbar = fig.colorbar(
            qm,
            ax=ax.ravel().tolist(),
            location="right",
            shrink=1,
            aspect=40,
            pad=0.01,
            extend="both",
        )
        cbar.set_label(r"$n\ [\mathrm{Mpc}^{-3}]$", fontsize=fontsize)
        cbar.ax.tick_params(labelsize=labelsize)

        fig.suptitle(label, fontsize=fontsize)
        fig.savefig(f"{savedir}/{run_label}_cc_cm_grid_raw_{suffix}.png", dpi=600)
        if plt_show:
            plt.show()
        plt.close()


def sigma_levels(Z_lin, sigmas=(1, 2, 3)):
    flat = np.sort(Z_lin.ravel())[::-1]
    cumsum = np.cumsum(flat)
    cumsum /= cumsum[-1]
    fracs = 1 - np.exp(-0.5 * np.array(sigmas) ** 2)
    idx = np.searchsorted(cumsum, fracs)
    return np.sort(flat[idx])


def _strict_levels(levels):
    if np.any(np.diff(levels) <= 0):
        warnings.warn("Overlapping contour levels; shifting to keep them increasing.")
        for i in range(1, len(levels)):
            levels[i] = max(levels[i], np.nextafter(levels[i - 1], np.inf))
    return levels


def log_grid(dens, ix, iy, sigma=1.0, sigmas=(1, 2, 3)):
    Z = np.zeros((iy.max() + 1, ix.max() + 1))
    Z[iy, ix] = dens
    Z = gaussian_filter(Z, sigma).clip(np.finfo(float).tiny)
    logZ = np.log10(Z)
    levels = [logZ.min(), *np.log10(sigma_levels(Z, sigmas)), logZ.max()]
    return logZ, _strict_levels(levels)


def plot_density(
    bin_lo,
    bin_hi,
    n,
    ax,
    xlabel,
    ylabel,
    cmap,
    fontsize=18,
    n_model=None,
    sigma=1.0,
    sigmas=(1, 2, 3),
    model_own_levels=True,
):
    w = (bin_hi - bin_lo)[0]
    ix, iy = np.round((bin_lo - bin_lo.min(0)) / w).astype(int).T
    shape = iy.max() + 1, ix.max() + 1
    xc = bin_lo[:, 0].min() + w[0] * (np.arange(shape[1]) + 0.5)
    yc = bin_lo[:, 1].min() + w[1] * (np.arange(shape[0]) + 0.5)

    Z, levels = log_grid(n, ix, iy, sigma, sigmas)
    qm = ax.contourf(xc, yc, Z, levels=levels, colors=cmap.colors, alpha=0.5)

    if n_model is not None:
        Zm, levels_m = log_grid(n_model, ix, iy, sigma, sigmas)
        ax.contour(
            xc,
            yc,
            Zm,
            levels=(levels_m if model_own_levels else levels)[1:-1],
            colors=cmap.colors[1:],
            linewidths=1.5,
            linestyles="dashed",
        )

    ax.set_xlabel(xlabel, fontsize=fontsize)
    ax.set_ylabel(ylabel, fontsize=fontsize)
    return qm


def plot_cc_cm_grid(
    ran_key,
    param_collection,
    feniks_data,
    feniks_fields,
    feniks_mag_thresh,
    sdss_data,
    sdss_fields,
    sdss_mag_thresh,
    run_label,
    savedir,
    plt_show=True,
):
    labelsize = 9
    fontsize = 10

    sources = [(sdss_data[0], sdss_fields[0], sdss_mag_thresh)]
    sources += [
        (data, fields, feniks_mag_thresh)
        for data, fields in zip(feniks_data, feniks_fields)
    ]

    fig, ax = plt.subplots(2, len(sources), figsize=(7.1, 3.4), constrained_layout=True)
    fig.get_layout_engine().set(
        h_pad=0.0, wspace=0.05, hspace=0.05, rect=(0, 0, 1, 0.925)
    )

    for col, (data, fields, mag_thresh) in enumerate(sources):
        model = add_N_model_to_spaces(ran_key, param_collection, data, mag_thresh)
        ax[0][col].set_title(
            f"{model.z_min} < z < {model.z_max}", fontsize=fontsize, y=0.99
        )
        for row, field in enumerate(fields):
            space = getattr(model, field)
            xlabel, ylabel = parse_color_labels(type(space).__name__)
            qm = plot_density(
                space.bin_lo,
                space.bin_hi,
                space.N_data / space.vol_mpc3_data,
                ax[row][col],
                xlabel,
                ylabel,
                dusk,
                fontsize=fontsize,
                n_model=space.N_model / space.vol_mpc3_model,
            )
            ax[row][col].minorticks_on()
            for which, length, width in (("major", 6, 1), ("minor", 3, 0.8)):
                ax[row][col].tick_params(
                    which=which,
                    direction="in",
                    top=True,
                    right=True,
                    length=length,
                    width=width,
                    labelsize=labelsize,
                )

    cbar = fig.colorbar(
        qm, ax=ax.ravel().tolist(), location="right", shrink=1, aspect=40, pad=0.01
    )
    edges = np.asarray(qm.levels)[1:]
    cbar.ax.set_ylim(edges[0], edges[-1])
    cbar.set_ticks(0.5 * (edges[:-1] + edges[1:]))
    cbar.set_ticklabels([r"$3\sigma$", r"$2\sigma$", r"$1\sigma$"])
    cbar.ax.tick_params(
        labelsize=labelsize, labelleft=False, labelright=True, direction="in", length=0
    )

    fig.legend(
        handles=[
            mpatches.Patch(color=dusk(0.7), alpha=0.5, label="SDSS or FENIKS"),
            mlines.Line2D(
                [],
                [],
                color=dusk(0.7),
                linewidth=1.5,
                linestyle="dashed",
                alpha=0.9,
                label="diffsky",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        frameon=False,
        fontsize=fontsize,
        borderaxespad=0.0,
    )
    fig.savefig(f"{savedir}/{run_label}_cc_cm_grid.png", dpi=600)
    if plt_show:
        plt.show()
    plt.close()


def plot_color_contours(
    ran_key,
    param_collection,
    data,
    mag_thresh,
    data_label,
    run_label,
    savedir,
    plt_show=True,
):
    labelsize = 9
    fontsize = 10

    for z_data in data:
        model = add_N_model_to_spaces(ran_key, param_collection, z_data, mag_thresh)
        fields = [
            f
            for f in model._fields
            if f not in {"z_min", "z_max", "lc_data"} and "_" in f
        ]

        for field in fields:
            space = getattr(model, field)

            name = type(space).__name__
            xlabel, ylabel = parse_color_labels(name)

            fig, ax = plt.subplots(figsize=(3.55, 3.5), constrained_layout=True)
            fig.get_layout_engine().set(
                h_pad=0.0, wspace=0.05, hspace=0.05, rect=(0, 0, 1, 0.92)
            )
            ax.set_title(f"{space.zlo} < z < {space.zhi}", fontsize=fontsize)

            plot_density(
                space.bin_lo,
                space.bin_hi,
                space.N_data / space.vol_mpc3_data,
                ax,
                xlabel,
                ylabel,
                dusk,
                fontsize=fontsize,
                n_model=space.N_model / space.vol_mpc3_model,
            )

            ax.minorticks_on()
            for which, length, width in (("major", 6, 1), ("minor", 3, 0.8)):
                ax.tick_params(
                    which=which,
                    direction="in",
                    top=True,
                    right=True,
                    length=length,
                    width=width,
                    labelsize=labelsize,
                )

            fig.legend(
                handles=[
                    mpatches.Patch(color=dusk(0.7), alpha=0.5, label=data_label),
                    mlines.Line2D(
                        [],
                        [],
                        color=dusk(0.7),
                        linewidth=1.5,
                        linestyle="dashed",
                        alpha=0.9,
                        label="diffsky",
                    ),
                ],
                loc="upper center",
                bbox_to_anchor=(0.5, 1.0),
                ncol=2,
                frameon=False,
                fontsize=fontsize,
                borderaxespad=0.0,
            )

            fig.savefig(
                f"{savedir}/{run_label}_{name}_{space.zlo}-{space.zhi}.png",
                dpi=600,
            )
            if plt_show:
                plt.show()
            plt.close()


def plot_condccd_grid(
    ran_key,
    param_collection,
    spaces,
    mag_thresh,
    data_label,
    run_label,
    savedir,
    plt_show=True,
):
    labelsize = 9
    fontsize = 10
    titlesize = 12

    for z_data in spaces:
        model = add_N_model_to_spaces(ran_key, param_collection, z_data, mag_thresh)
        for field in model._fields:
            condccd_space = getattr(model, field)
            if not field.startswith("condccd_") or not condccd_space:
                continue
            name = type(condccd_space[0]).__name__
            xlabel, ylabel, cond = parse_cond_label(name)

            fig, ax = plt.subplots(
                1,
                len(condccd_space),
                figsize=(1.8 * len(condccd_space) + 0.6, 2.8),
                constrained_layout=True,
                squeeze=False,
            )
            fig.get_layout_engine().set(
                h_pad=0.04, wspace=0.05, hspace=0.05, rect=(0, 0.03, 1, 0.77)
            )

            for a, space in zip(ax[0], condccd_space):
                # print(
                #     space.cond_lo,
                #     space.cond_hi,
                #     len(space.N_data),
                #     (space.N_data > 0).sum(),
                # )
                qm = plot_density(
                    space.bin_lo,
                    space.bin_hi,
                    space.N_data / space.vol_mpc3_data,
                    a,
                    xlabel,
                    ylabel,
                    dusk,
                    fontsize=fontsize,
                    n_model=space.N_model / space.vol_mpc3_model,
                )
                a.set_title(
                    f"${space.cond_lo:.1f}<{cond}<{space.cond_hi:.1f}$",
                    fontsize=fontsize,
                )
                a.minorticks_on()
                for which, length, width in (("major", 6, 1), ("minor", 3, 0.8)):
                    a.tick_params(
                        which=which,
                        direction="in",
                        top=True,
                        right=True,
                        length=length,
                        width=width,
                        labelsize=labelsize,
                    )

            cbar = fig.colorbar(
                qm,
                ax=ax.ravel().tolist(),
                location="right",
                shrink=1,
                aspect=40,
                pad=0.01,
            )
            edges = np.asarray(qm.levels)[1:]
            cbar.ax.set_ylim(edges[0], edges[-1])
            cbar.set_ticks(0.5 * (edges[:-1] + edges[1:]))
            cbar.set_ticklabels([r"$3\sigma$", r"$2\sigma$", r"$1\sigma$"])
            cbar.ax.tick_params(
                labelsize=labelsize,
                labelleft=False,
                labelright=True,
                direction="in",
                length=0,
            )

            fig.legend(
                handles=[
                    mpatches.Patch(color=dusk(0.7), alpha=0.5, label=data_label),
                    mlines.Line2D(
                        [],
                        [],
                        color=dusk(0.7),
                        linewidth=1.5,
                        linestyle="dashed",
                        alpha=0.9,
                        label="diffsky",
                    ),
                ],
                loc="upper center",
                bbox_to_anchor=(0.5, 0.90),
                ncol=2,
                frameon=False,
                fontsize=fontsize,
                borderaxespad=0.0,
            )
            zlo, zhi = condccd_space[0].zlo, condccd_space[0].zhi
            fig.suptitle(f"{zlo} < z < {zhi}", fontsize=titlesize, y=0.97)
            fig.savefig(
                f"{savedir}/{run_label}_{name}_{zlo}-{zhi}_grid.png",
                dpi=600,
            )
            if plt_show:
                plt.show()
            plt.close()


def plot_condccd_grid_raw(
    ran_key,
    param_collection,
    spaces,
    mag_thresh,
    data_label,
    run_label,
    savedir,
    plt_show=True,
):
    labelsize = 9
    fontsize = 10
    titlesize = 12

    for z_data in spaces:
        model = add_N_model_to_spaces(ran_key, param_collection, z_data, mag_thresh)
        for field in model._fields:
            condccd_space = getattr(model, field)
            if not field.startswith("condccd_") or not condccd_space:
                continue
            name = type(condccd_space[0]).__name__
            xlabel, ylabel, cond = parse_cond_label(name)

            n_data = [s.N_data / s.vol_mpc3_data for s in condccd_space]
            n_model = [s.N_model / s.vol_mpc3_model for s in condccd_space]
            data_vals = np.concatenate([np.ravel(n) for n in n_data])
            norm = LogNorm(data_vals.min(), data_vals.max())
            zlo, zhi = condccd_space[0].zlo, condccd_space[0].zhi

            for label, suffix, densities in (
                (data_label, "data", n_data),
                ("diffsky", "model", n_model),
            ):
                fig, ax = plt.subplots(
                    1,
                    len(condccd_space),
                    figsize=(1.8 * len(condccd_space) + 0.6, 2.7),
                    constrained_layout=True,
                    squeeze=False,
                    sharex=True,
                    sharey=True,
                )
                fig.get_layout_engine().set(
                    w_pad=0.04,
                    h_pad=0.04,
                    wspace=0.05,
                    hspace=0.05,
                    rect=(0, 0, 1, 0.86),
                )

                for a, space, n in zip(ax[0], condccd_space, densities):
                    qm = plot_density_raw(
                        space.bin_lo,
                        space.bin_hi,
                        n,
                        a,
                        xlabel,
                        ylabel,
                        dusk,
                        norm=norm,
                    )
                    a.set_title(
                        f"${space.cond_lo:.1f}<{cond}<{space.cond_hi:.1f}$",
                        fontsize=fontsize,
                        y=1.0,
                        pad=3,
                    )
                    a.minorticks_on()
                    a.label_outer()
                    for which, length, width in (("major", 6, 1), ("minor", 3, 0.8)):
                        a.tick_params(
                            which=which,
                            direction="in",
                            top=True,
                            right=True,
                            length=length,
                            width=width,
                            labelsize=labelsize,
                        )

                cbar = fig.colorbar(
                    qm,
                    ax=ax.ravel().tolist(),
                    location="right",
                    shrink=1,
                    aspect=40,
                    pad=0.01,
                    extend="both",
                )
                cbar.set_label(r"$n\ [\mathrm{Mpc}^{-3}]$", fontsize=fontsize)
                cbar.ax.tick_params(labelsize=labelsize)

                fig.suptitle(f"{label}, {zlo} < z < {zhi}", fontsize=titlesize, y=0.98)
                fig.savefig(
                    f"{savedir}/{run_label}_{name}_{zlo}-{zhi}_grid_raw_{suffix}.png",
                    dpi=600,
                )
                if plt_show:
                    plt.show()
                plt.close()


def plot_cc_cm_grid_survey(
    ran_key,
    param_collection,
    spaces,
    fields,
    mag_thresh,
    run_label,
    survey,
    savedir,
    plt_show=True,
    figwidth=7.1,
    tag="",
):
    labelsize = 9
    fontsize = 10
    nrows, ncols, pos = _survey_layout(fields)

    fig, ax = plt.subplots(
        nrows,
        ncols,
        figsize=(figwidth, nrows * 1.8),
        constrained_layout=True,
        squeeze=False,
    )
    fig.get_layout_engine().set(
        w_pad=0.04, h_pad=0.04, wspace=0.05, hspace=0.05, rect=(0, 0, 1, 0.90)
    )
    for a in ax.ravel():
        a.axis("off")

    models = {}
    for i, (z, z_fields) in enumerate(fields):
        for row, field in enumerate(z_fields):
            parent = _find_parent(spaces, field, z)
            key = (parent.z_min, parent.z_max)
            if key not in models:
                models[key] = add_N_model_to_spaces(
                    ran_key, param_collection, parent, mag_thresh
                )
            space = getattr(models[key], field)
            r, c, show_title = pos[i][row]
            a = ax[r][c]
            a.axis("on")
            if show_title:
                a.set_title(f"{z[0]} < z < {z[1]}", fontsize=fontsize, y=0.99)
            xlabel, ylabel = parse_color_labels(type(space).__name__)
            qm = plot_density(
                space.bin_lo,
                space.bin_hi,
                space.N_data / space.vol_mpc3_data,
                a,
                xlabel,
                ylabel,
                dusk,
                fontsize=fontsize,
                n_model=space.N_model / space.vol_mpc3_model,
            )

            a.minorticks_on()
            for which, length, width in (("major", 6, 1), ("minor", 3, 0.8)):
                a.tick_params(
                    which=which,
                    direction="in",
                    top=True,
                    right=True,
                    length=length,
                    width=width,
                    labelsize=labelsize,
                )

    cbar = fig.colorbar(
        qm, ax=ax.ravel().tolist(), location="right", shrink=1, aspect=40, pad=0.01
    )
    edges = np.asarray(qm.levels)[1:]
    cbar.ax.set_ylim(edges[0], edges[-1])
    cbar.set_ticks(0.5 * (edges[:-1] + edges[1:]))
    cbar.set_ticklabels([r"$3\sigma$", r"$2\sigma$", r"$1\sigma$"])
    cbar.ax.tick_params(
        labelsize=labelsize, labelleft=False, labelright=True, direction="in", length=0
    )

    fig.legend(
        handles=[
            mpatches.Patch(color=dusk(0.7), alpha=0.5, label=survey),
            mlines.Line2D(
                [],
                [],
                color=dusk(0.7),
                linewidth=1.5,
                linestyle="dashed",
                alpha=0.9,
                label="diffsky",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        frameon=False,
        fontsize=fontsize,
        borderaxespad=0.0,
    )
    fig.savefig(f"{savedir}/{run_label}_{survey.lower()}_cc_cm_grid{tag}.png", dpi=600)
    if plt_show:
        plt.show()
    plt.close()


def plot_cc_cm_grid_raw_survey(
    ran_key,
    param_collection,
    spaces,
    fields,
    mag_thresh,
    run_label,
    survey,
    savedir,
    plt_show=True,
    figwidth=7.1,
    tag="",
):
    labelsize = 9
    fontsize = 10

    nrows, ncols, pos = _survey_layout(fields)

    models = {}
    panels, n_data, n_model = [], [], []
    for i, (z, z_fields) in enumerate(fields):
        for row, field in enumerate(z_fields):
            parent = _find_parent(spaces, field, z)
            key = (parent.z_min, parent.z_max)
            if key not in models:
                models[key] = add_N_model_to_spaces(
                    ran_key, param_collection, parent, mag_thresh
                )
            space = getattr(models[key], field)
            r, c, show_title = pos[i][row]
            title = f"{z[0]} < z < {z[1]}" if show_title else None
            panels.append((r, c, space, title))
            n_data.append(space.N_data / space.vol_mpc3_data)
            n_model.append(space.N_model / space.vol_mpc3_model)

    data_vals = np.concatenate([np.ravel(n) for n in n_data])
    norm = LogNorm(data_vals.min(), data_vals.max())

    figures = [
        (survey, "data", n_data),
        ("diffsky", "model", n_model),
    ]
    for label, suffix, densities in figures:
        fig, ax = plt.subplots(
            nrows,
            ncols,
            figsize=(figwidth, nrows * 1.8),
            constrained_layout=True,
            squeeze=False,
        )
        fig.get_layout_engine().set(
            w_pad=0.04, h_pad=0.04, wspace=0.05, hspace=0.05, rect=(0, 0, 1, 0.96)
        )
        for a in ax.ravel():
            a.axis("off")

        for (r, c, space, title), n in zip(panels, densities):
            a = ax[r][c]
            a.axis("on")
            if title:
                a.set_title(title, fontsize=fontsize, y=1.0, pad=3)
            xlabel, ylabel = parse_color_labels(type(space).__name__)
            qm = plot_density_raw(
                space.bin_lo, space.bin_hi, n, a, xlabel, ylabel, dusk, norm=norm
            )
            a.minorticks_on()
            for which, length, width in (("major", 6, 1), ("minor", 3, 0.8)):
                a.tick_params(
                    which=which,
                    direction="in",
                    top=True,
                    right=True,
                    length=length,
                    width=width,
                    labelsize=labelsize,
                )

        cbar = fig.colorbar(
            qm,
            ax=ax.ravel().tolist(),
            location="right",
            shrink=1,
            aspect=40,
            pad=0.01,
            extend="both",
        )
        cbar.set_label(r"$n\ [\mathrm{Mpc}^{-3}]$", fontsize=fontsize)
        cbar.ax.tick_params(labelsize=labelsize)

        fig.suptitle(label, fontsize=fontsize)
        fig.savefig(
            f"{savedir}/{run_label}_{survey.lower()}_cc_cm_grid_raw{tag}_{suffix}.png",
            dpi=600,
        )
        if plt_show:
            plt.show()
        plt.close()


def parse_axis_label(s):
    nir_bands = {"j", "h", "k"}

    def fmt(b):
        return b.upper() if b in nir_bands else b

    bands = re.findall(r"f\d+[a-z]", s) or list(s)

    if len(bands) == 2:
        return f"${fmt(bands[0])}-{fmt(bands[1])}$"
    return f"${fmt(bands[0])}$"


# def parse_color_labels(name):
#     x_str, y_str = name.lower().split("_")
#     return parse_axis_label(x_str), parse_axis_label(y_str)


def parse_color_labels(name):
    labels = []
    for s in name.lower().split("_"):
        bands = []
        for b in re.findall(r"f\d+[a-z]|nb\d+|[a-z]", s):
            if b.startswith("nb"):
                b = rf"\mathrm{{NB{int(b[2:])}}}"
            elif b in {"j", "h", "k"}:
                b = b.upper()
            bands.append(b)
        labels.append("$" + "-".join(bands) + "$")
    return tuple(labels)


def parse_cond_label(name):
    *_, cond, x_str, y_str = name.lower().split("_")
    xlabel, ylabel = parse_color_labels(f"{x_str}_{y_str}")
    return xlabel, ylabel, parse_axis_label(cond).strip("$")


# def parse_axis_label(s):
#     nir_bands = {"j", "h", "k"}

#     def fmt(b):
#         return b.upper() if b in nir_bands else b

#     if len(s) == 2:
#         return f"${fmt(s[0])}-{fmt(s[1])}$"
#     return f"${fmt(s)}$"


# def parse_color_labels(name):
#     x_str, y_str = name.lower().split("_")
#     return parse_axis_label(x_str), parse_axis_label(y_str)
