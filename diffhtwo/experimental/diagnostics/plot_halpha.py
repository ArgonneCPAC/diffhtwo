import jax.numpy as jnp
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D

from ..data_loaders import load_hizels
from ..data_loaders.load_hizels import LOGHA_FLUX_LIMIT
from ..data_loaders.load_minerva import get_minerva_halpha
from ..defaults import COSMO
from ..kernels.line_kern import get_halpha_LF_q_ms_burst, get_lf_from_linelum
from ..kernels.line_utils import luminosity_from_flux_app
from ..kernels.N_line import N_linelum2
from ..kernels.sfr_tau import get_logsfr_tau

plt.rc("font", family="serif", serif=["Times New Roman"])
plt.rcParams["mathtext.fontset"] = "stix"

colors_z = [
    # "#001219",  # deep navy
    "#0a7a80",  # teal
    "#80cca8",  # mint
    "#c8b44a",  # warm gold
    "#c87820",  # amber
]

minerva_halpha_colors = [
    "#7C93D6",
    "#8CBEDB",
    "#8FDBC4",
    "#BEDC9E",
    "#D3DCAE",
    "#EAD3A3",
    "#E8B79A",
    "#D99B9B",
]


def plot_halpha_minerva(
    ran_key,
    halpha_drn,
    param_collection,
    ssp_data_halpha,
    halpha_wave_aa,
    run_label,
    savedir,
    num_halos=150,
    lgmp_min=10.0,
    lgmp_max=15.0,
    plt_show=True,
):
    line_wave_table = jnp.array([halpha_wave_aa])
    minerva_halpha = get_minerva_halpha(
        halpha_drn,
        ran_key,
        ssp_data_halpha,
        num_halos=num_halos,
        lgmp_min=lgmp_min,
        lgmp_max=lgmp_max,
    )
    n_z_bins = len(minerva_halpha)

    fig, ax = plt.subplots(1, figsize=(4.3, 5.0), constrained_layout=True)
    fig.get_layout_engine().set(rect=(0, 0, 1, 1.0))
    legendsize = 8
    labelsize = 14
    alpha = 1
    shift_dex = 0.0
    i = 0
    for z in reversed(range(n_z_bins)):
        z_data = minerva_halpha[z]
        z_min = np.round(z_data.z_min, 2)
        z_max = np.round(z_data.z_max, 2)
        z_label = str(z_min) + " < z < " + str(z_max)

        filter_name = type(z_data.lf_data).__name__

        label = filter_name + ": " + z_label

        N_model = N_linelum2(
            ran_key,
            line_wave_table,
            z_data,
            param_collection,
        )

        bin_hi = z_data.lf_data.bin_hi.squeeze(-1)
        bin_lo = z_data.lf_data.bin_lo.squeeze(-1)

        dlogL = bin_hi - bin_lo
        n_model = N_model / z_data.lc_data.lc_tot_vol_mpc3 / dlogL
        n_data = z_data.lf_data.N_data / z_data.data_vol_mpc3 / dlogL
        bin_centers = (bin_lo + bin_hi) / 2

        ax.scatter(
            bin_centers,
            np.log10(n_data) + shift_dex,
            c=minerva_halpha_colors[z],
            marker="s",
            s=8,
            alpha=alpha,
        )
        ax.plot(
            bin_centers,
            np.log10(n_model) + shift_dex,
            c=minerva_halpha_colors[z],
            lw=1.5,
            alpha=alpha,
            label=label,
        )
        shift_dex += 0.2 * 1.25**i
        i += 1
    ax.minorticks_on()
    ax.tick_params(
        which="major",
        direction="in",
        top=True,
        right=True,
        length=6,
        width=1,
        labelsize=10,
    )
    ax.tick_params(
        which="minor",
        direction="in",
        top=True,
        right=True,
        length=3,
        width=0.8,
        labelsize=10,
    )
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles[::-1],
        labels[::-1],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        frameon=False,
        ncol=2,
        fontsize=legendsize,
    )
    ax.set_ylim(-5.0, 2.0)
    ax.set_xlim(38.0, 44.3)

    ax.annotate(
        "",
        xy=(0.9, 0.94),
        xytext=(0.9, 0.8),
        xycoords="axes fraction",
        arrowprops=dict(arrowstyle="->", lw=0.75, color="k"),
    )
    ax.text(
        0.86,
        0.87,
        "shift by\n arb. dex",
        transform=ax.transAxes,
        ha="right",
        va="center",
        fontsize=legendsize,
    )

    ax.set_xlabel("log$_{10}$ (L$_{H\u03b1}$ [erg/s])", fontsize=labelsize)
    ax.set_ylabel("log$_{10}($\u03d5 [Mpc$^{-3}$ dex$^{-1}$])", fontsize=labelsize)

    fig.savefig(
        savedir + "/" + run_label + "_halpha_LF_minerva" + ".png",
        dpi=400,
    )
    if plt_show:
        plt.show()
    plt.close()


def plot_halpha(
    ran_key,
    hizels_drn,
    param_collection,
    ssp_data,
    tcurves,
    halpha_wave_aa,
    model_nickname,
    savedir,
    num_halos=100,
    lgmp_min=10.5,
    lgmp_max=15.0,
    logHa_flux_limit_fit=LOGHA_FLUX_LIMIT,
    logLHa_halo_limit=40.0,
    plt_show=True,
):
    hizels = load_hizels.get_hizels_data(
        hizels_drn,
        ran_key,
        ssp_data,
        tcurves,
        halpha_wave_aa,
        lgmp_min=lgmp_min,
        lgmp_max=lgmp_max,
        logflux_limit=LOGHA_FLUX_LIMIT,
    )
    hizels_flux_limited = load_hizels.get_hizels_data(
        hizels_drn,
        ran_key,
        ssp_data,
        tcurves,
        halpha_wave_aa,
        lgmp_min=lgmp_min,
        lgmp_max=lgmp_max,
        logflux_limit=logHa_flux_limit_fit,
        logLHa_halo_limit=logLHa_halo_limit,
    )

    alpha = 0.75
    lw = 2

    ylim = (-5.0, -1.0)
    xlim = (39.8, 43.5)

    offsets_z = np.array([0, 0.2, 0.5, 0.8])

    fig, (ax_A, ax) = plt.subplots(
        2,
        1,
        figsize=(4.3, 5),
        sharex=True,
        height_ratios=(1, 4),
        constrained_layout=True,
    )

    cut_x, cut_y = [], []
    for i in range(0, len(hizels.z[0])):
        _res = get_halpha_LF_q_ms_burst(
            ran_key,
            param_collection,
            halpha_wave_aa,
            hizels.lg_Lbin_edges[0][i],
            hizels.z[0][i],
            hizels.dz[0][i],
            ssp_data,
            tcurves,
            num_halos=num_halos,
            lgmp_min=lgmp_min,
            lgmp_max=lgmp_max,
            return_dustfree=True,
        )
        (
            lgL_bin_centers,
            lg_halpha_LF,
            lg_halpha_LF_q,
            lg_halpha_LF_ms,
            lg_halpha_LF_burst,
            lg_halpha_LF_in_situ,
            phot_kern_results,
            spec_kern_results,
            lg_halpha_Lbin_edges,
            lc_data,
            lg_halpha_LF_dustfree,
            A_halpha_med,
        ) = _res

        logL_lim = np.log10(
            luminosity_from_flux_app(10**logHa_flux_limit_fit, hizels.z[0][i], COSMO)
        )
        cut_x.append(logL_lim)
        cut_y.append(
            np.interp(logL_lim, lgL_bin_centers, hizels.lg_phi_data[0][i][0])
            + offsets_z[i]
        )

        if hizels.z[0][i] in hizels_flux_limited.z[0]:
            i_fl = list(hizels_flux_limited.z[0]).index(hizels.z[0][i])
            lo, hi = hizels_flux_limited.lg_Lbin_edges[0][i_fl]
            lgL_bin_centers_flux_limited = 0.5 * (lo + hi)
        else:
            lgL_bin_centers_flux_limited = np.array([])

        mfc = [
            colors_z[i] if b in lgL_bin_centers_flux_limited else "none"
            for b in lgL_bin_centers
        ]

        for b in range(0, len(mfc)):
            ax.errorbar(
                lgL_bin_centers[b],
                hizels.lg_phi_data[0][i][0][b] + offsets_z[i],
                hizels.lg_phi_data[0][i][1][b],
                mec=colors_z[i],
                mew=1.2,
                ecolor=colors_z[i],
                fmt="s",
                mfc=mfc[b],
                markersize=5,
                alpha=alpha,
            )

        ax.plot(
            lgL_bin_centers,
            lg_halpha_LF + offsets_z[i],
            color=colors_z[i],
            alpha=alpha,
            label=" z = " + str(hizels.z[0][i]),
            lw=lw,
        )
        ax.plot(
            lgL_bin_centers,
            lg_halpha_LF_dustfree + offsets_z[i],
            color=colors_z[i],
            alpha=alpha,
            ls="--",
            lw=1,
        )
        # median A_Ha of galaxies in each (dust-attenuated) luminosity bin
        ax_A.plot(
            lgL_bin_centers,
            A_halpha_med,
            color=colors_z[i],
            alpha=alpha,
            marker="o",
            markersize=2.5,
            lw=1,
        )

        ax.set_xlim(xlim)
        ax.set_ylim(ylim)

    ax.plot(
        cut_x,
        cut_y,
        ls="-.",
        c="k",
        lw=1.5,
        alpha=0.5,
        label=rf"$\log_{{10}} flux_{{\mathrm{{H}}\alpha}} [cgs] > {logHa_flux_limit_fit}$",
    )

    ax.axvline(
        logLHa_halo_limit,
        ls=":",
        c="k",
        alpha=0.5,
        label=rf"$\log_{{10}} L_{{\mathrm{{H}}\alpha}} [cgs] > {logLHa_halo_limit}$",
    )
    # ax.text(
    #     logLHa_halo_limit,
    #     0.98,
    #     rf"$\log_{{10}} L_{{\mathrm{{H}}\alpha}} = {logLHa_halo_limit}$",
    #     rotation=90,
    #     ha="left",
    #     va="top",
    #     transform=plt.gca().get_xaxis_transform(),
    # )

    for a in (ax_A, ax):
        a.minorticks_on()
        a.tick_params(
            which="major",
            direction="in",
            top=True,
            right=True,
            length=6,
            width=1,
            labelsize=10,
        )
        a.tick_params(
            which="minor",
            direction="in",
            top=True,
            right=True,
            length=3,
            width=0.8,
            labelsize=10,
        )
    ax_A.set_ylim(bottom=0)
    ax_A.set_ylabel(r"A$_{H\alpha}$ [mag]", fontsize=12)

    handles_z, labels_z = ax.get_legend_handles_labels()
    handles = [
        Line2D([], [], color="k", lw=lw, label="diffsky"),
        Line2D([], [], color="k", lw=1, ls="--", label="diffsky (dust-free)"),
        ax.errorbar(
            [],
            [],
            yerr=[[0.2], [0.2]],  # vertical error bar
            fmt="s",
            color="k",
            markersize=6,
            linestyle="none",
            lw=lw,
            label="Sobral+13 (fitted)",
        ),
        ax.errorbar(
            [],
            [],
            yerr=[[0.2], [0.2]],  # vertical error bar
            fmt="s",
            mfc="none",
            mec="k",
            ecolor="k",
            markersize=6,
            linestyle="none",
            lw=lw,
            label="Sobral+13 (not fitted)",
        ),
    ]
    handles = handles_z + handles
    ax.legend(
        handles=handles,
        loc="lower left",
        frameon=False,
        fontsize=10,
    )

    ax.set_xlabel("log$_{10}$ (L$_{H\u03b1}$ [erg/s])", fontsize=14)
    ax.set_ylabel(
        "log$_{10}($\u03d5 [Mpc$^{-3}$ dex$^{-1}$])", fontsize=14
    )  # CHANGED: per dex

    fig.savefig(
        savedir + "/" + model_nickname + "_halpha_LF" + ".png",
        dpi=400,
    )
    if plt_show:
        plt.show()
    plt.close()


def plot_halpha_ltd(
    ran_key,
    hizels_drn,
    param_collection,
    ssp_data,
    tcurves,
    halpha_wave_aa,
    model_nickname,
    savedir,
    num_halos=100,
    lgmp_min=10.5,
    lgmp_max=15.0,
    logHa_flux_limit_fit=LOGHA_FLUX_LIMIT,
    logLHa_halo_limit=40.0,
    plt_show=True,
):
    hizels = load_hizels.get_hizels_data(
        hizels_drn,
        ran_key,
        ssp_data,
        tcurves,
        halpha_wave_aa,
        lgmp_min=lgmp_min,
        lgmp_max=lgmp_max,
        logflux_limit=logHa_flux_limit_fit,
        logLHa_halo_limit=logLHa_halo_limit,
    )
    alpha = 0.75
    lw = 2

    fig, ax = plt.subplots(1, figsize=(4.3, 4), constrained_layout=True)

    xs_all = []
    ys_all = []

    for i in range(0, len(hizels.z[0])):
        i_c = int(
            np.argmin(
                np.abs(np.array([0.40, 0.84, 1.47, 2.23]) - float(hizels.z[0][i]))
            )
        )
        _res = get_halpha_LF_q_ms_burst(
            ran_key,
            param_collection,
            halpha_wave_aa,
            hizels.lg_Lbin_edges[0][i],
            hizels.z[0][i],
            hizels.dz[0][i],
            ssp_data,
            tcurves,
            num_halos=num_halos,
            lgmp_min=lgmp_min,
            lgmp_max=lgmp_max,
        )
        (
            lgL_bin_centers,
            lg_halpha_LF,
            lg_halpha_LF_q,
            lg_halpha_LF_ms,
            lg_halpha_LF_burst,
            lg_halpha_LF_in_situ,
            phot_kern_results,
            spec_kern_results,
            lg_halpha_Lbin_edges,
            lc_data,
        ) = _res

        for b in range(0, len(lgL_bin_centers)):
            y = hizels.lg_phi_data[0][i][0][b]
            yerr = hizels.lg_phi_data[0][i][1][b]
            ax.errorbar(
                lgL_bin_centers[b],
                y,
                yerr,
                mec=to_rgba(colors_z[i_c], alpha),
                mew=1.2,
                ecolor=to_rgba(colors_z[i_c], 0.3),
                elinewidth=2,
                fmt="s",
                mfc=to_rgba(colors_z[i_c], alpha),
                markersize=5,
            )

            xs_all.append(lgL_bin_centers[b])
            ys_all.extend([y - yerr, y + yerr])

        ax.plot(
            lgL_bin_centers,
            lg_halpha_LF,
            color=colors_z[i_c],
            alpha=alpha,
            label=" z = " + str(hizels.z[0][i]),
            lw=lw,
        )
        m = np.isfinite(lg_halpha_LF)
        xs_all.extend(np.asarray(lgL_bin_centers)[m])
        ys_all.extend(np.asarray(lg_halpha_LF)[m])

    xs_all = np.asarray(xs_all)
    ys_all = np.asarray(ys_all)
    xmin, xmax = np.nanmin(xs_all), np.nanmax(xs_all)
    ymin, ymax = np.nanmin(ys_all), np.nanmax(ys_all)
    xpad = 0.05 * (xmax - xmin)
    ypad = 0.05 * (ymax - ymin)
    ax.set_xlim(xmin - xpad, xmax + xpad)
    ax.set_ylim(-5.0, ymax + ypad)

    ax.minorticks_on()
    ax.tick_params(
        which="major",
        direction="in",
        top=True,
        right=True,
        length=6,
        width=1,
        labelsize=10,
    )
    ax.tick_params(
        which="minor",
        direction="in",
        top=True,
        right=True,
        length=3,
        width=0.8,
        labelsize=10,
    )

    handles_z, labels_z = ax.get_legend_handles_labels()
    handles = [
        Line2D([], [], color="k", lw=lw, label="diffsky"),
        ax.errorbar(
            [],
            [],
            yerr=[[0.2], [0.2]],  # vertical error bar
            fmt="s",
            color="k",
            markersize=6,
            linestyle="none",
            lw=lw,
            label=(
                "Sobral+13\n"
                rf"$\log_{{10}}\,flux_{{\mathrm{{H}}\alpha}}\,[\mathrm{{cgs}}] > {logHa_flux_limit_fit}$"
                "\n"
                rf"& $\log_{{10}}\,L_{{\mathrm{{H}}\alpha}}\,[\mathrm{{cgs}}] > {logLHa_halo_limit}$"
            ),
        ),
    ]
    handles = handles_z + handles
    ax.legend(
        handles=handles,
        loc="upper right",
        frameon=False,
        fontsize=9,
    )

    ax.set_xlabel("log$_{10}$ (L$_{H\u03b1}$ [erg/s])", fontsize=14)
    ax.set_ylabel(
        "log$_{10}($\u03d5 [Mpc$^{-3}$ dex$^{-1}$])", fontsize=14
    )  # CHANGED: per dex

    fig.savefig(
        savedir + "/" + model_nickname + "_halpha_LF_ltd" + ".png",
        dpi=400,
    )
    if plt_show:
        plt.show()
    plt.close()


alpha = 1
lw = 2
ylim = (-5.5, -1.4)
labelsize = 11
fontsize = 14


def plot_halpha_ms_q_burst(
    ran_key,
    hizels,
    param_collection,
    ssp_data,
    tcurves,
    halpha_wave_aa,
    model_nickname,
    savedir,
    num_halos=100,
    lgmp_min=10.5,
    lgmp_max=15.0,
    plt_show=True,
):
    alpha = 1
    lw = 2

    xlims = []
    for i in range(0, 4):
        lo, hi = hizels.lg_Lbin_edges[0][i]
        xlims.append((lo.min() - 0.1, hi.max() + 0.1))

    fig, ax = plt.subplots(1, 4, figsize=(12, 3.5), constrained_layout=True)
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.9))

    for i in range(0, 4):
        _res = get_halpha_LF_q_ms_burst(
            ran_key,
            param_collection,
            halpha_wave_aa,
            hizels.lg_Lbin_edges[0][i],
            hizels.z[0][i],
            hizels.dz[0][i],
            ssp_data,
            tcurves,
            num_halos=num_halos,
            lgmp_min=lgmp_min,
            lgmp_max=lgmp_max,
        )
        (
            lgL_bin_centers,
            lg_halpha_LF,
            lg_halpha_LF_q,
            lg_halpha_LF_ms,
            lg_halpha_LF_burst,
            lg_halpha_LF_in_situ,
            phot_kern_results,
            spec_kern_results,
            lg_halpha_Lbin_edges,
            lc_data,
        ) = _res

        ax[i].errorbar(
            lgL_bin_centers,
            hizels.lg_phi_data[0][i][0],
            hizels.lg_phi_data[0][i][1],
            color="k",
            fmt="s",
            markersize=5,
            alpha=0.5,
            label="HiZELS",
        )

        ax[i].plot(
            lgL_bin_centers,
            lg_halpha_LF,
            color="k",
            alpha=alpha,
            label="diffsky",
            lw=lw,
        )
        ax[i].plot(
            lgL_bin_centers,
            lg_halpha_LF_burst,
            color="orange",
            alpha=alpha,
            label="mc_is_burst",
            lw=lw,
            ls="--",
        )
        ax[i].plot(
            lgL_bin_centers,
            lg_halpha_LF_ms,
            color="deepskyblue",
            alpha=alpha,
            label="mc_is_ms",
            lw=lw,
            ls="--",
        )
        ax[i].plot(
            lgL_bin_centers,
            lg_halpha_LF_q,
            color="darkred",
            alpha=alpha,
            label="mc_is_q",
            lw=lw,
            ls="--",
        )

        ax[i].set_xlim(xlims[i])
        ax[i].set_ylim(ylim)
        ax[i].set_title(" z = " + str(hizels.z[0][i]), y=0.85)

        ax[i].minorticks_on()
        ax[i].tick_params(
            which="major",
            direction="in",
            top=True,
            right=True,
            length=6,
            width=1,
            labelsize=labelsize,
        )
        ax[i].tick_params(
            which="minor",
            direction="in",
            top=True,
            right=True,
            length=3,
            width=0.8,
            labelsize=labelsize,
        )

    fig.supxlabel("log$_{10}$ (L$_{H\u03b1}$ [erg/s])", fontsize=fontsize)
    fig.supylabel(
        "log$_{10}($\u03d5 [Mpc$^{-3}$ dex$^{-1}$])", fontsize=fontsize
    )  # CHANGED: per dex
    handles, labels_ = ax[0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.0))

    fig.savefig(
        savedir + "/" + model_nickname + "_halpha_LF_q_ms_burst" + ".png",
        dpi=300,
    )
    if plt_show:
        plt.show()
    plt.close()


def plot_halpha_ssfr(
    ran_key,
    hizels,
    param_collection,
    ssp_data,
    tcurves,
    halpha_wave_aa,
    model_nickname,
    savedir,
    num_halos=100,
    lgmp_min=10.5,
    lgmp_max=15.0,
    plt_show=True,
):
    xlims = []
    for i in range(0, 4):
        lo, hi = hizels.lg_Lbin_edges[0][i]
        xlims.append((lo.min() - 0.1, hi.max() + 0.1))

    fig, ax = plt.subplots(1, 4, figsize=(12, 3), constrained_layout=True)

    ssfr_bin_edges = np.array([-12, -11, -10, -9, -8])
    colors = ["#C0394B", "#F07030", "#5BE4FF", "#A78BFA"]

    cmap = mcolors.ListedColormap(colors)
    norm = mcolors.BoundaryNorm(ssfr_bin_edges, len(colors))
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    fig.colorbar(sm, ax=ax, label=r"log$_{10}$ (sSFR$_{10}$ [yr$^{-1}$])", pad=0.01)

    for i in range(0, 4):
        _res = get_halpha_LF_q_ms_burst(
            ran_key,
            param_collection,
            halpha_wave_aa,
            hizels.lg_Lbin_edges[0][i],
            hizels.z[0][i],
            hizels.dz[0][i],
            ssp_data,
            tcurves,
            num_halos=num_halos,
            lgmp_min=lgmp_min,
            lgmp_max=lgmp_max,
        )
        (
            lgL_bin_centers,
            lg_halpha_LF,
            lg_halpha_LF_q,
            lg_halpha_LF_ms,
            lg_halpha_LF_burst,
            lg_halpha_LF_in_situ,
            phot_kern_results,
            spec_kern_results,
            lg_halpha_Lbin_edges,
            lc_data,
        ) = _res
        gal_weight = lc_data.cen_weight * lc_data.sat_weight

        ax[i].errorbar(
            lgL_bin_centers,
            hizels.lg_phi_data[0][i][0],
            hizels.lg_phi_data[0][i][1],
            color="k",
            fmt="s",
            markersize=5,
            alpha=0.5,
            label="HiZELS",
        )

        ax[i].plot(
            lgL_bin_centers,
            lg_halpha_LF,
            color="k",
            alpha=alpha,
            label="diffsky (total)",
            lw=lw,
        )
        logsm_obs = phot_kern_results.logsm_obs
        logsfr_10Myr = get_logsfr_tau(
            phot_kern_results, lc_data, ssp_data, tau_gyr=0.01
        )

        logssfr_obs = logsfr_10Myr - logsm_obs

        for s in range(0, len(ssfr_bin_edges) - 1):
            ssfr_label = "logssfr_10: " + str(
                np.round(np.median([ssfr_bin_edges[s], ssfr_bin_edges[s + 1]]), 1)
            )

            sel = (
                (logssfr_obs > ssfr_bin_edges[s])
                & (logssfr_obs <= ssfr_bin_edges[s + 1])
                & (phot_kern_results.p_merge < 0.5)
            )

            lg_halpha_LF_ssfr = get_lf_from_linelum(
                spec_kern_results.linelum_gal[sel],
                gal_weight[sel],
                lg_halpha_Lbin_edges,
                lc_data,
            )
            ax[i].plot(
                lgL_bin_centers,
                lg_halpha_LF_ssfr,
                color=colors[s],
                ls="--",
                alpha=alpha,
                label=ssfr_label,
                lw=lw,
            )

        ax[i].set_xlim(xlims[i])
        ax[i].set_ylim(ylim)
        ax[i].set_title(" z = " + str(hizels.z[0][i]), y=0.85)

        ax[i].minorticks_on()
        ax[i].tick_params(
            which="major",
            direction="in",
            top=True,
            right=True,
            length=6,
            width=1,
            labelsize=labelsize,
        )
        ax[i].tick_params(
            which="minor",
            direction="in",
            top=True,
            right=True,
            length=3,
            width=0.8,
            labelsize=labelsize,
        )

    fig.supxlabel("log$_{10}$ (L$_{H\u03b1}$ [erg/s])", fontsize=fontsize)
    fig.supylabel(
        "log$_{10}($\u03d5 [Mpc$^{-3}$ dex$^{-1}$])", fontsize=fontsize
    )  # CHANGED: per dex

    fig.savefig(
        savedir + "/" + model_nickname + "_halpha_LF_ssfr10" + ".png",
        dpi=300,
    )
    if plt_show:
        plt.show()
    plt.close()


def plot_halpha_sfr(
    ran_key,
    hizels,
    param_collection,
    ssp_data,
    tcurves,
    halpha_wave_aa,
    model_nickname,
    savedir,
    num_halos=100,
    lgmp_min=10.5,
    lgmp_max=15.0,
    plt_show=True,
):
    xlims = []
    for i in range(0, 4):
        lo, hi = hizels.lg_Lbin_edges[0][i]
        xlims.append((lo.min() - 0.1, hi.max() + 0.1))

    fig, ax = plt.subplots(1, 4, figsize=(12, 3.0), constrained_layout=True)

    sfr_bin_edges = np.array([-2, -1, 0, 1, 2])
    colors = ["#C0394B", "#F07030", "#5BE4FF", "#A78BFA"]

    cmap = mcolors.ListedColormap(colors)
    norm = mcolors.BoundaryNorm(sfr_bin_edges, len(colors))
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    fig.colorbar(
        sm, ax=ax, label=r"log$_{10}$ (SFR$_{10}$ [M$_{\odot}$$yr^{-1}$])", pad=0.01
    )

    for i in range(0, 4):
        _res = get_halpha_LF_q_ms_burst(
            ran_key,
            param_collection,
            halpha_wave_aa,
            hizels.lg_Lbin_edges[0][i],
            hizels.z[0][i],
            hizels.dz[0][i],
            ssp_data,
            tcurves,
            num_halos=num_halos,
            lgmp_min=lgmp_min,
            lgmp_max=lgmp_max,
        )
        (
            lgL_bin_centers,
            lg_halpha_LF,
            lg_halpha_LF_q,
            lg_halpha_LF_ms,
            lg_halpha_LF_burst,
            lg_halpha_LF_in_situ,
            phot_kern_results,
            spec_kern_results,
            lg_halpha_Lbin_edges,
            lc_data,
        ) = _res
        gal_weight = lc_data.cen_weight * lc_data.sat_weight

        ax[i].errorbar(
            lgL_bin_centers,
            hizels.lg_phi_data[0][i][0],
            hizels.lg_phi_data[0][i][1],
            color="k",
            fmt="s",
            markersize=5,
            alpha=0.5,
            label="HiZELS",
        )

        ax[i].plot(
            lgL_bin_centers,
            lg_halpha_LF,
            color="k",
            alpha=alpha,
            label="diffsky (total)",
            lw=lw,
        )

        logsfr_10Myr = get_logsfr_tau(
            phot_kern_results, lc_data, ssp_data, tau_gyr=0.01
        )

        for s in range(0, len(sfr_bin_edges) - 1):
            sfr_label = "logsfr_10: " + str(
                np.round(np.median([sfr_bin_edges[s], sfr_bin_edges[s + 1]]), 1)
            )
            sel = (
                (logsfr_10Myr > sfr_bin_edges[s])
                & (logsfr_10Myr <= sfr_bin_edges[s + 1])
                & (phot_kern_results.p_merge < 0.5)
            )

            lg_halpha_LF_sfr = get_lf_from_linelum(
                spec_kern_results.linelum_gal[sel],
                gal_weight[sel],
                lg_halpha_Lbin_edges,
                lc_data,
            )
            ax[i].plot(
                lgL_bin_centers,
                lg_halpha_LF_sfr,
                color=colors[s],
                ls="--",
                alpha=alpha,
                label=sfr_label,
                lw=lw,
            )

        ax[i].set_xlim(xlims[i])
        ax[i].set_ylim(ylim)
        ax[i].set_title(" z = " + str(hizels.z[0][i]), y=0.85)

        ax[i].minorticks_on()
        ax[i].tick_params(
            which="major",
            direction="in",
            top=True,
            right=True,
            length=6,
            width=1,
            labelsize=labelsize,
        )
        ax[i].tick_params(
            which="minor",
            direction="in",
            top=True,
            right=True,
            length=3,
            width=0.8,
            labelsize=labelsize,
        )

    fig.supxlabel("log$_{10}$ (L$_{H\u03b1}$ [erg/s])", fontsize=fontsize)
    fig.supylabel(
        "log$_{10}($\u03d5 [Mpc$^{-3}$ dex$^{-1}$])", fontsize=fontsize
    )  # CHANGED: per dex

    fig.savefig(
        savedir + "/" + model_nickname + "_halpha_LF_sfr10" + ".png",
        dpi=300,
    )
    if plt_show:
        plt.show()
    plt.close()


def plot_halpha_sfr_single_z(
    ran_key,
    hizels,
    param_collection,
    ssp_data,
    tcurves,
    halpha_wave_aa,
    model_nickname,
    savedir,
    num_halos=100,
    lgmp_min=10.5,
    lgmp_max=15.0,
    plt_show=True,
):
    xlims = []
    for i in range(0, 4):
        lo, hi = hizels.lg_Lbin_edges[0][i]
        xlims.append((lo.min() - 0.1, hi.max() + 0.1))

    fig, ax = plt.subplots(1, figsize=(3.5, 3), constrained_layout=True)

    sfr_bin_edges = np.array([-2, -1, 0, 1, 2])
    colors = ["#C0394B", "#F07030", "#5BE4FF", "#A78BFA"]

    cmap = mcolors.ListedColormap(colors)
    norm = mcolors.BoundaryNorm(sfr_bin_edges, len(colors))
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    fig.colorbar(
        sm, ax=ax, label=r"log$_{10}$ (SFR$_{10}$ [M$_{\odot}$$yr^{-1}$])", pad=0.01
    )

    i = 0
    _res = get_halpha_LF_q_ms_burst(
        ran_key,
        param_collection,
        halpha_wave_aa,
        hizels.lg_Lbin_edges[0][i],
        hizels.z[0][i],
        hizels.dz[0][i],
        ssp_data,
        tcurves,
        num_halos=num_halos,
        lgmp_min=lgmp_min,
        lgmp_max=lgmp_max,
    )
    (
        lgL_bin_centers,
        lg_halpha_LF,
        lg_halpha_LF_q,
        lg_halpha_LF_ms,
        lg_halpha_LF_burst,
        lg_halpha_LF_in_situ,
        phot_kern_results,
        spec_kern_results,
        lg_halpha_Lbin_edges,
        lc_data,
    ) = _res
    gal_weight = lc_data.cen_weight * lc_data.sat_weight

    ax.errorbar(
        lgL_bin_centers,
        hizels.lg_phi_data[0][i][0],
        hizels.lg_phi_data[0][i][1],
        color=colors_z[i],
        fmt="s",
        markersize=5,
        alpha=1.0,
        label="HiZELS",
    )

    ax.plot(
        lgL_bin_centers,
        lg_halpha_LF,
        color=colors_z[i],
        alpha=1.0,
        label="diffsky (total)",
        lw=lw,
    )

    logsfr_10Myr = get_logsfr_tau(phot_kern_results, lc_data, ssp_data, tau_gyr=0.01)

    for s in range(0, len(sfr_bin_edges) - 1):
        sfr_label = "logsfr_obs: " + str(
            np.round(np.median([sfr_bin_edges[s], sfr_bin_edges[s + 1]]), 1)
        )
        sel = (
            (logsfr_10Myr > sfr_bin_edges[s])
            & (logsfr_10Myr <= sfr_bin_edges[s + 1])
            & (phot_kern_results.p_merge < 0.5)
        )

        lg_halpha_LF_sfr = get_lf_from_linelum(
            spec_kern_results.linelum_gal[sel],
            gal_weight[sel],
            lg_halpha_Lbin_edges,
            lc_data,
        )
        ax.plot(
            lgL_bin_centers,
            lg_halpha_LF_sfr,
            color=colors[s],
            ls="--",
            alpha=alpha,
            label=sfr_label,
            lw=lw,
        )

    ax.set_xlim(xlims[i])
    ax.set_ylim(ylim)
    ax.set_title(" z = " + str(hizels.z[0][i]), y=0.85)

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

    fig.supxlabel("log$_{10}$ (L$_{H\u03b1}$ [erg/s])", fontsize=fontsize)
    fig.supylabel(
        "log$_{10}($\u03d5 [Mpc$^{-3}$ dex$^{-1}$])", fontsize=fontsize
    )  # CHANGED: per dex

    fig.savefig(
        savedir + "/" + model_nickname + "_halpha_LF_sfr10_single_z" + ".png",
        dpi=300,
    )
    if plt_show:
        plt.show()
    plt.close()


def plot_halpha_insitu_exsitu(
    ran_key,
    hizels,
    param_collection,
    ssp_data,
    tcurves,
    halpha_wave_aa,
    model_nickname,
    savedir,
    num_halos=100,
    lgmp_min=10.5,
    lgmp_max=15.0,
    plt_show=True,
):
    xlims = []
    for i in range(0, 4):
        lo, hi = hizels.lg_Lbin_edges[0][i]
        xlims.append((lo.min() - 0.1, hi.max() + 0.1))

    fig, ax = plt.subplots(1, 4, figsize=(12, 3.2), constrained_layout=True)

    for i in range(0, 4):
        _res = get_halpha_LF_q_ms_burst(
            ran_key,
            param_collection,
            halpha_wave_aa,
            hizels.lg_Lbin_edges[0][i],
            hizels.z[0][i],
            hizels.dz[0][i],
            ssp_data,
            tcurves,
            num_halos=num_halos,
            lgmp_min=lgmp_min,
            lgmp_max=lgmp_max,
        )
        (
            lgL_bin_centers,
            lg_halpha_LF,
            lg_halpha_LF_q,
            lg_halpha_LF_ms,
            lg_halpha_LF_burst,
            lg_halpha_LF_in_situ,
            phot_kern_results,
            spec_kern_results,
            lg_halpha_Lbin_edges,
            lc_data,
        ) = _res

        ax[i].errorbar(
            lgL_bin_centers,
            hizels.lg_phi_data[0][i][0],
            hizels.lg_phi_data[0][i][1],
            color="k",
            fmt="s",
            markersize=5,
            alpha=0.5,
            label="HiZELS",
        )

        ax[i].plot(
            lgL_bin_centers,
            lg_halpha_LF,
            color="k",
            alpha=alpha,
            label="in+ex-situ",
            lw=lw,
        )
        ax[i].plot(
            lgL_bin_centers,
            lg_halpha_LF_in_situ,
            color="deepskyblue",
            ls="--",
            alpha=alpha,
            label="in-situ",
            lw=lw,
        )

        ax[i].set_xlim(xlims[i])
        ax[i].set_ylim(ylim)
        ax[i].set_title(" z = " + str(hizels.z[0][i]), y=0.85)

        ax[i].minorticks_on()
        ax[i].tick_params(
            which="major",
            direction="in",
            top=True,
            right=True,
            length=6,
            width=1,
            labelsize=labelsize,
        )
        ax[i].tick_params(
            which="minor",
            direction="in",
            top=True,
            right=True,
            length=3,
            width=0.8,
            labelsize=labelsize,
        )

    fig.supxlabel("log$_{10}$ (L$_{H\u03b1}$ [erg/s])", fontsize=fontsize)
    fig.supylabel(
        "log$_{10}($\u03d5 [Mpc$^{-3}$ dex$^{-1}$])", fontsize=fontsize
    )  # CHANGED: per dex
    plt.rcParams["legend.fontsize"] = 8
    ax[-1].legend(loc="lower left", framealpha=0.5)

    fig.savefig(
        savedir + "/" + model_nickname + "_halpha_LF_insitu_exsitu" + ".png",
        dpi=300,
    )
    if plt_show:
        plt.show()
    plt.close()
