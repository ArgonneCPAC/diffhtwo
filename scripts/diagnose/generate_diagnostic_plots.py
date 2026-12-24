import argparse
import os
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import yaml
from diffsky.param_utils.load_calib_params import load_param_collection

# from diffsky.experimental.inference import utils
from diffsky.sed_models.ou26.merging.merging_model import DEFAULT_MERGE_PARAMS
from diffsky.sed_models.ou26.spspop_param_utils import DEFAULT_SPSPOP_PARAMS
from diffsky.sed_models.ou26.ssp_err_model.defaults import ZERO_SSPERR_PARAMS
from diffsky.sed_models.ou26.ssp_err_model.diagnostics import (
    plot_ssp_err_model as psspem,
)
from diffstar.diffstarpop.kernels.params.params_diffstarpopfits_mgash import (
    DiffstarPop_Params_Diffstarpopfits_mgash,
)
from dsps import load_ssp_templates
from dsps.data_loaders import load_emline_info as lemi
from jax import random as jran

from diffhtwo.experimental.data_loaders import (
    load_feniks,
    load_hizels,
    load_minerva,
    load_sdss,
)
from diffhtwo.experimental.diagnostics import plot_sm
from diffhtwo.experimental.diagnostics.plot_avpop_mono import (
    make_avpop_mono_comparison_plots,
)
from diffhtwo.experimental.diagnostics.plot_burst_ratio import plot_burst_ratio
from diffhtwo.experimental.diagnostics.plot_burstpop import (
    make_fburstpop_comparison_plot,
    plot_lgfburst_ha,
    plot_lgfburst_ha_uv,
    plot_lgfburst_smooth,
)
from diffhtwo.experimental.diagnostics.plot_cen import plot_massive_cen_colors
from diffhtwo.experimental.diagnostics.plot_color_redshift import plot_color_z
from diffhtwo.experimental.diagnostics.plot_cond_color import plot_cond_color
from diffhtwo.experimental.diagnostics.plot_contour import (
    plot_cc_cm_grid,
    plot_cc_cm_grid_raw,
    plot_cc_cm_grid_raw_survey,
    plot_cc_cm_grid_survey,
    plot_cc_or_cm_grid,
    plot_condccd_grid,
    plot_condccd_grid_raw,
)
from diffhtwo.experimental.diagnostics.plot_dust_atten import (
    plot_dust_atten_vs_wavelength,
)
from diffhtwo.experimental.diagnostics.plot_ex_situ_frac import plot_ex_situ_frac_z0
from diffhtwo.experimental.diagnostics.plot_fq import plot_fq
from diffhtwo.experimental.diagnostics.plot_ha_uv_lf import plot_ha_uv_lf
from diffhtwo.experimental.diagnostics.plot_halpha import (
    plot_halpha,
    plot_halpha_insitu_exsitu,
    plot_halpha_ltd,
    plot_halpha_minerva,
    plot_halpha_ms_q_burst,
    plot_halpha_sfr,
    plot_halpha_sfr_single_z,
    plot_halpha_ssfr,
)
from diffhtwo.experimental.diagnostics.plot_halpha_mass import (
    plot_ha_mhalo_mc,
    plot_halpha_mstar,
)
from diffhtwo.experimental.diagnostics.plot_halpha_uv_ratio import (
    plot_halpha_uv_ratio,
    plot_halpha_uv_ratio_mass_z,
)
from diffhtwo.experimental.diagnostics.plot_hod import plot_hod_sm_thresh
from diffhtwo.experimental.diagnostics.plot_mag_redshift import (
    compare_models_in_mag_z,
    compare_models_in_mag_z2,
    compare_models_in_mag_z_sfr,
)
from diffhtwo.experimental.diagnostics.plot_phot import (
    plot_app_mag_funcs_sdss_feniks,
    plot_app_mag_funcs_sdss_feniks_minerva,
    plot_app_mag_pulls_sdss_feniks_minerva,
)
from diffhtwo.experimental.diagnostics.plot_q_func import plot_q_func
from diffhtwo.experimental.diagnostics.plot_restframe_colors import plot_uvj
from diffhtwo.experimental.diagnostics.plot_sat import plot_merging_sat_colors
from diffhtwo.experimental.diagnostics.plot_satquench import (
    generate_sat_plots,
    plot_satquench_model,
)
from diffhtwo.experimental.diagnostics.plot_sfms import plot_sfms_hexbin
from diffhtwo.experimental.diagnostics.plot_smf import plot_smf
from diffhtwo.experimental.diagnostics.plot_smhm import (
    plot_smhm,
    plot_smhm_cen_sat,
    plot_smhm_hexbin,
    plot_smhm_ratio_cen_sat,
    plot_smhm_samples,
)
from diffhtwo.experimental.diagnostics.plot_uv_mass import (
    plot_uv_mhalo_density,
    plot_uv_mhalo_mc,
    plot_uv_mstar,
    plot_uv_mstar_density,
    plot_uv_pdf_burst_baselines,
    plot_uv_scatter_mhalo,
)
from diffhtwo.experimental.diagnostics.plot_uv_scatter import plot_uv_scatter_terms
from diffhtwo.experimental.diagnostics.plot_uvlf import plot_uvlf, plot_uvlf_moutard
from diffhtwo.experimental.kernels.uv_luminosity import append_uv_luminosity_to_ssp_data

DIFFSTARPOP_PARAMS = DiffstarPop_Params_Diffstarpopfits_mgash["galacticus_in_situ"]
# ['smdpl_dr1_nomerging', 'smdpl_dr1', 'tng', 'galacticus_in_situ', 'galacticus_in_plus_ex_situ']

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config_diagnostics.yaml")
    args = p.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # get directories/files
    os.environ["COSMOS20_DRN"] = cfg["cosmos20_drn"]
    os.environ["DSPS_DRN"] = cfg["dsps_drn"]

    sdss_drn = cfg["sdss_drn"]
    feniks_drn = cfg["feniks_drn"]
    hizels_drn = Path(cfg["hizels_drn"])
    minerva_drn = cfg["minerva_drn"]
    minerva_halpha_drn = cfg["minerva_halpha_drn"]

    um_drn = cfg["um_drn"]
    frac_ex_situ_lit_drn = cfg["frac_ex_situ_lit_drn"]
    fq_drn = cfg["fq_drn"]
    um_fq_drn = cfg["um_fq_drn"]
    q_funcs_drn = cfg["q_funcs_drn"]

    ssp_filename = cfg["ssp_file"]
    fit_diagnostics_save_drn = cfg["fit_diagnostics_save_drn"]

    model_nickname_cfg = cfg["model_nickname"]
    if model_nickname_cfg.endswith("ep"):
        model_nicknames = sorted(
            (
                f.name[len("diffsky_") : -len("_param_collection.hdf5")]
                for f in Path(cfg["model_drn"]).glob(
                    f"diffsky_{model_nickname_cfg}*_param_collection.hdf5"
                )
            ),
            key=lambda n: int(n.rsplit("ep", 1)[1]),
        )
        skip_epochs_lt = cfg["skip_epochs_lt"]
        skip_epochs_gt = cfg["skip_epochs_gt"]
        model_nicknames = [
            nickname
            for nickname in model_nicknames
            if skip_epochs_lt < int(nickname.rsplit("ep", 1)[1]) < skip_epochs_gt
        ]
    else:
        model_nicknames = [model_nickname_cfg]

    for model_nickname in model_nicknames:
        pf = f"{cfg['model_drn']}/diffsky_{model_nickname}_param_collection.hdf5"
        param_collection_fit = load_param_collection(pf)

        samples_pf = f"{cfg['inference_drn']}/diffsky_{model_nickname}_fisher_param_collection.hdf5"
        param_collection_samples = (
            load_param_collection(samples_pf) if os.path.exists(samples_pf) else None
        )

        if cfg["defaults"]["diffstarpop"]:
            param_collection_fit = param_collection_fit._replace(
                diffstarpop_params=DIFFSTARPOP_PARAMS
            )
        if cfg["defaults"]["spspop"]:
            param_collection_fit = param_collection_fit._replace(
                spspop_params=DEFAULT_SPSPOP_PARAMS
            )
        if cfg["defaults"]["ssperr"]:
            param_collection_fit = param_collection_fit._replace(
                ssperr_params=ZERO_SSPERR_PARAMS
            )
        if cfg["defaults"]["merging"]:
            param_collection_fit = param_collection_fit._replace(
                merging_params=DEFAULT_MERGE_PARAMS
            )

        os.system(f"cp {args.config} {fit_diagnostics_save_drn}")

        with open(args.config) as f:
            cfg = yaml.safe_load(f)

        run_label2 = "cs261020"
        pf2 = "/Users/kumail/diffdir/fits/cosmos_fits/cs261020/diffsky_cs261020_param_collection.hdf5"
        param_collection2 = load_param_collection(pf2)

        sky_area_degsq = cfg["sky_area_degsq"]

        num_halos = cfg["num_halos"]
        lgmp_min = cfg["lgmp_min"]
        lgmp_max = cfg["lgmp_max"]
        logHa_flux_limit = cfg["logHa_flux_limit"]
        logLHa_halo_limit = cfg["logLHa_halo_limit"]

        run_label = model_nickname.split("_")[0]
        if model_nickname_cfg.endswith("ep"):
            run_label += f"ep{model_nickname.rsplit('ep', 1)[1]}"

        # ssp data_ha
        ssp_data_ha = load_ssp_templates(fn=ssp_filename)
        ssp_data_ha = lemi.get_subset_emline_data(ssp_data_ha, ["Ba_alpha_6563"])
        halpha_wave_aa = ssp_data_ha.ssp_emline_wave[0]
        line_wave_table_ha = jnp.array(ssp_data_ha.ssp_emline_wave)

        # ssp data_uv
        ssp_data_uv = load_ssp_templates(fn=ssp_filename)
        ssp_data_uv = append_uv_luminosity_to_ssp_data(ssp_data_uv)
        ssp_data_uv = lemi.get_subset_emline_data(ssp_data_uv, ["UV"])
        line_wave_table_uv = jnp.array(ssp_data_uv.ssp_emline_wave)

        # ssp data_ha_uv
        ssp_data_ha_uv = load_ssp_templates(fn=ssp_filename)
        ssp_data_ha_uv = append_uv_luminosity_to_ssp_data(ssp_data_ha_uv)
        ssp_data_ha_uv = lemi.get_subset_emline_data(
            ssp_data_ha_uv, ["Ba_alpha_6563", "UV"]
        )
        line_wave_table_ha_uv = jnp.array(ssp_data_ha_uv.ssp_emline_wave)

        ran_key = jran.key(0)

        feniks_d_mag_1d = 0.5
        sdss_d_mag_1d = 0.3
        minerva_d_mag_1d = 0.5

        feniks_d_mag_2d = 0.2
        sdss_d_mag_2d = 0.1
        minerva_d_mag_2d = 0.3

        feniks_spaces_at_z = [
            {
                "z": (0.2, 0.4),
                "md": [
                    ("u", True, (0.2, 0.4)),
                    ("g", True, (0.2, 0.4)),
                    ("r", True, (0.2, 0.4)),
                    ("i", True, (0.2, 0.4)),
                    ("z", True, (0.2, 0.4)),
                    ("J", True, (0.2, 0.4)),
                    ("H", True, (0.2, 0.4)),
                    ("K", True, (0.2, 0.4)),
                ],
            },
            {
                "z": (0.4, 0.7),
                "md": [
                    ("u", True, (0.4, 0.7)),
                    ("g", True, (0.4, 0.7)),
                    ("r", True, (0.4, 0.7)),
                    ("i", True, (0.4, 0.7)),
                    ("z", True, (0.4, 0.7)),
                    ("J", True, (0.4, 0.7)),
                    ("H", True, (0.4, 0.7)),
                    ("K", True, (0.4, 0.7)),
                ],
            },
            {
                "z": (0.7, 1.0),
                "md": [
                    ("u", True, (0.7, 1.0)),
                    ("g", True, (0.7, 1.0)),
                    ("r", True, (0.7, 1.0)),
                    ("i", True, (0.7, 1.0)),
                    ("z", True, (0.7, 1.0)),
                    ("J", True, (0.7, 1.0)),
                    ("H", True, (0.7, 1.0)),
                    ("K", True, (0.7, 1.0)),
                ],
            },
            {
                "z": (1.0, 2.0),
                "md": [
                    ("u", True, (1.0, 2.0)),
                    ("g", True, (1.0, 2.0)),
                    ("r", True, (1.0, 2.0)),
                    ("i", True, (1.0, 2.0)),
                    ("z", True, (1.0, 2.0)),
                    ("J", True, (1.0, 2.0)),
                    ("H", True, (1.0, 2.0)),
                    ("K", True, (1.0, 2.0)),
                ],
            },
        ]

        feniks = load_feniks.get_feniks_data(
            feniks_drn,
            ran_key,
            ssp_data_ha,
            spaces_at_z=feniks_spaces_at_z,
            d_mag_1d=feniks_d_mag_1d,
            d_mag_2d=feniks_d_mag_2d,
            num_halos=num_halos,
            lgmp_min=lgmp_min,
            lgmp_max=lgmp_max,
        )
        sdss = load_sdss.get_sdss_data(
            sdss_drn,
            ran_key,
            ssp_data_ha,
            d_mag_1d=sdss_d_mag_1d,
            d_mag_2d=sdss_d_mag_2d,
            num_halos=num_halos,
            lgmp_min=lgmp_min,
            lgmp_max=lgmp_max,
        )

        zbins = np.array(
            [
                [0.09, 0.11],
                [0.34, 0.36],
                [0.74, 0.76],
                [1.24, 1.26],
                [1.99, 2.01],
            ]
        )

        minerva_spaces_at_z = [
            {
                "z": (1.0, 2.0),
                "md": [
                    ("F435w", True, (1.0, 2.0)),
                    ("F606w", True, (1.0, 2.0)),
                    ("F814w", True, (1.0, 2.0)),
                    ("F090w", True, (1.0, 2.0)),
                    ("F115w", True, (1.0, 2.0)),
                    ("F150w", True, (1.0, 2.0)),
                    ("F200w", True, (1.0, 2.0)),
                    ("F277w", True, (1.0, 2.0)),
                    ("F356w", True, (1.0, 2.0)),
                    ("F444w", True, (1.0, 2.0)),
                ],
            },
            {
                "z": (2.0, 3.0),
                "md": [
                    ("F435w", False, (2.0, 3.0)),
                    ("F606w", True, (2.0, 3.0)),
                    ("F814w", True, (2.0, 3.0)),
                    ("F090w", True, (2.0, 3.0)),
                    ("F115w", True, (2.0, 3.0)),
                    ("F150w", True, (2.0, 3.0)),
                    ("F200w", True, (2.0, 3.0)),
                    ("F277w", True, (2.0, 3.0)),
                    ("F356w", True, (2.0, 3.0)),
                    ("F444w", True, (2.0, 3.0)),
                ],
            },
            {
                "z": (3.0, 4.0),
                "md": [
                    ("F435w", False, (3.0, 4.0)),
                    ("F606w", False, (3.0, 4.0)),
                    ("F814w", True, (3.0, 4.0)),
                    ("F090w", True, (3.0, 4.0)),
                    ("F115w", True, (3.0, 4.0)),
                    ("F150w", True, (3.0, 4.0)),
                    ("F200w", True, (3.0, 4.0)),
                    ("F277w", True, (3.0, 4.0)),
                    ("F356w", True, (3.0, 4.0)),
                    ("F444w", True, (3.0, 4.0)),
                ],
            },
            {
                "z": (4.0, 5.0),
                "md": [
                    ("F435w", False, (4.0, 5.0)),
                    ("F606w", False, (4.0, 5.0)),
                    ("F814w", True, (4.0, 5.0)),
                    ("F090w", True, (4.0, 5.0)),
                    ("F115w", True, (4.0, 5.0)),
                    ("F150w", True, (4.0, 5.0)),
                    ("F200w", True, (4.0, 5.0)),
                    ("F277w", True, (4.0, 5.0)),
                    ("F356w", True, (4.0, 5.0)),
                    ("F444w", True, (4.0, 5.0)),
                ],
            },
            {
                "z": (5.0, 6.5),
                "md": [
                    ("F435w", False, (5.0, 6.5)),
                    ("F606w", False, (5.0, 6.5)),
                    ("F814w", False, (5.0, 6.5)),
                    ("F090w", True, (5.0, 6.5)),
                    ("F115w", True, (5.0, 6.5)),
                    ("F150w", True, (5.0, 6.5)),
                    ("F200w", True, (5.0, 6.5)),
                    ("F277w", True, (5.0, 6.5)),
                    ("F356w", True, (5.0, 6.5)),
                    ("F444w", True, (5.0, 6.5)),
                ],
            },
        ]

        minerva = load_minerva.get_minerva_phot(
            minerva_drn,
            ran_key,
            ssp_data_ha,
            spaces_at_z=minerva_spaces_at_z,
            d_mag_1d=minerva_d_mag_1d,
            d_mag_2d=minerva_d_mag_2d,
            num_halos=num_halos,
            lgmp_min=lgmp_min,
            lgmp_max=lgmp_max,
        )

        """
        Plot all fields
        """
        if cfg["plot_all"]:
            if cfg["plots"]["plot_satquench_model"]:
                plot_satquench_model(
                    param_collection_fit.diffstarpop_params,
                    "fit",
                    fit_diagnostics_save_drn,
                    plt_show=False,
                )

            if cfg["plots"]["plot_ssperr"]:
                print("Generating ssp error plot...")
                psspem.plot_ssp_err_model_delta_mag_vs_wavelength(
                    ssp_err_params=param_collection_fit.ssperr_params,
                    z_obs=0.2,
                    drn_out=fit_diagnostics_save_drn,
                    model_nickname="z=0.2",
                )
                psspem.plot_ssp_err_model_delta_mag_vs_wavelength(
                    ssp_err_params=param_collection_fit.ssperr_params,
                    z_obs=0.4,
                    drn_out=fit_diagnostics_save_drn,
                    model_nickname="z=0.4",
                )
                psspem.plot_ssp_err_model_delta_mag_vs_wavelength(
                    ssp_err_params=param_collection_fit.ssperr_params,
                    z_obs=0.7,
                    drn_out=fit_diagnostics_save_drn,
                    model_nickname="z=0.7",
                )
                psspem.plot_ssp_err_model_delta_mag_vs_wavelength(
                    ssp_err_params=param_collection_fit.ssperr_params,
                    z_obs=1.0,
                    drn_out=fit_diagnostics_save_drn,
                    model_nickname="z=1.0",
                )
                psspem.plot_ssp_err_model_delta_mag_vs_wavelength(
                    ssp_err_params=param_collection_fit.ssperr_params,
                    z_obs=1.5,
                    drn_out=fit_diagnostics_save_drn,
                    model_nickname="z=1.5",
                )
                psspem.plot_ssp_err_model_delta_mag_vs_wavelength(
                    ssp_err_params=param_collection_fit.ssperr_params,
                    z_obs=2.0,
                    drn_out=fit_diagnostics_save_drn,
                    model_nickname="z=2.0",
                )
                psspem.plot_ssp_err_model_delta_mag_vs_wavelength(
                    ssp_err_params=param_collection_fit.ssperr_params,
                    z_obs=3.0,
                    drn_out=fit_diagnostics_save_drn,
                    model_nickname="z=3.0",
                )
                psspem.plot_ssp_err_model_delta_mag_vs_wavelength(
                    ssp_err_params=param_collection_fit.ssperr_params,
                    z_obs=5.5,
                    drn_out=fit_diagnostics_save_drn,
                    model_nickname="z=5.5",
                )

            if cfg["plots"]["plot_dust_atten"]:
                print("Generating dust attenuation plot...")
                dustpop_params = param_collection_fit.spspop_params.dustpop_params
                for z_obs in (0.2, 0.7, 1.0, 1.5):
                    plot_dust_atten_vs_wavelength(
                        dustpop_params=dustpop_params,
                        z_obs=z_obs,
                        drn_out=fit_diagnostics_save_drn,
                        model_nickname=f"z={z_obs}",
                    )

            # Plot feniks Avpop
            if cfg["plots"]["plot_avpop"]:
                print("Generating Avpop plot...")
                _ = make_avpop_mono_comparison_plots(
                    param_collection_fit.spspop_params.dustpop_params.avpop_params,
                    fname=fit_diagnostics_save_drn + "/avpop_mono.png",
                )

            if cfg["plots"]["plot_burstpop"]:
                print("Generating fburstpop plot...")
                _ = make_fburstpop_comparison_plot(
                    param_collection_fit.spspop_params.burstpop_params.fburstpop_params,
                    fname=fit_diagnostics_save_drn + "/burstpop.png",
                    label1="fit",
                )

            if cfg["plots"]["plot_ha_mhalo"]:
                print("Generating H-alpha Mhalo plots...")
                plot_ha_mhalo_mc(
                    ran_key,
                    param_collection_fit,
                    sdss.filter_info.tcurves,
                    ssp_data_ha_uv,
                    line_wave_table_ha_uv,
                    run_label,
                    fit_diagnostics_save_drn,
                    lgmp_min=lgmp_min,
                    lgmp_sub_min=lgmp_min,
                    lgmp_max=14.0,
                    area_scale_factor=1,
                    plt_show=False,
                )

            if cfg["plots"]["plot_uvlf"]:
                print("Generating UV plots...")

                # plot_uvlf(
                #     ran_key,
                #     param_collection_fit,
                #     line_wave_table_uv,
                #     ssp_data_uv,
                #     sdss.filter_info.tcurves,
                #     run_label,
                #     fit_diagnostics_save_drn,
                #     cfg["bouwens21_drn"],
                #     lgmp_min=lgmp_min,
                #     lgmp_max=lgmp_max,
                #     num_halos=num_halos * 2,
                #     plt_show=False,
                # )

                plot_uvlf_moutard(
                    ran_key,
                    cfg["moutard20_drn"],
                    param_collection_fit,
                    ssp_data_uv,
                    sdss.filter_info.tcurves,
                    run_label,
                    fit_diagnostics_save_drn,
                    num_halos=num_halos,
                    lgmp_min=lgmp_min,
                    lgmp_max=lgmp_max,
                    plt_show=False,
                )
            if cfg["plots"]["plot_uv_mstar"]:
                print("Generating UV plots...")
                zbins_uv = [
                    (0.3, 0.5),
                    (0.7, 0.9),
                    (1.3, 1.7),
                    (2.0, 2.5),
                    (2.5, 3.5),
                    (3.5, 4.5),
                    (4.5, 5.5),
                    (5.5, 6.5),
                ]

                plot_uv_mstar(
                    ran_key,
                    param_collection_fit,
                    zbins_uv,
                    ssp_data_uv,
                    sdss.filter_info.tcurves,
                    line_wave_table_uv,
                    num_halos * int(len(zbins_uv) / 2),
                    run_label,
                    fit_diagnostics_save_drn,
                    lgmp_min=lgmp_min,
                    lgmp_max=lgmp_max,
                    plt_show=False,
                )

                plot_uv_mstar_density(
                    ran_key,
                    param_collection_fit,
                    zbins_uv,
                    ssp_data_uv,
                    sdss.filter_info.tcurves,
                    line_wave_table_uv,
                    num_halos * int(len(zbins_uv) / 2),
                    run_label,
                    fit_diagnostics_save_drn,
                    lgmp_min=lgmp_min,
                    lgmp_max=lgmp_max,
                    plt_show=False,
                )

                plot_uv_mhalo_density(
                    ran_key,
                    param_collection_fit,
                    zbins_uv,
                    ssp_data_uv,
                    sdss.filter_info.tcurves,
                    line_wave_table_uv,
                    num_halos,
                    run_label,
                    fit_diagnostics_save_drn,
                    lgmp_min=lgmp_min,
                    lgmp_max=lgmp_max,
                    plt_show=False,
                )
            if cfg["plots"]["plot_uv_mhalo"]:
                print("Generating UV plots...")
                plot_uv_mhalo_mc(
                    ran_key,
                    param_collection_fit,
                    sdss.filter_info.tcurves,
                    ssp_data_ha_uv,
                    line_wave_table_ha_uv,
                    run_label,
                    fit_diagnostics_save_drn,
                    lgmp_min=lgmp_min,
                    lgmp_sub_min=lgmp_min,
                    lgmp_max=14.0,
                    area_scale_factor=1,
                    plt_show=False,
                )

            if cfg["plots"]["plot_uv_scatter"]:
                print("Generating MUV|Mh scatter plots...")
                zbins_uv = [
                    (0.3, 0.5),
                    (0.7, 0.9),
                    (1.3, 1.7),
                    (2.0, 2.5),
                    (2.5, 3.5),
                    (3.5, 4.5),
                    (4.5, 5.5),
                    (5.5, 6.5),
                ]

                # plot_uv_scatter_mhalo(
                #     ran_key,
                #     param_collection_fit,
                #     zbins_uv,
                #     ssp_data_uv,
                #     sdss.filter_info.tcurves,
                #     line_wave_table_uv,
                #     num_halos,
                #     run_label,
                #     fit_diagnostics_save_drn,
                #     lgmp_min=9.75,
                #     lgmp_max=12.5,
                #     plt_show=False,
                # )

                plot_uv_pdf_burst_baselines(
                    ran_key,
                    param_collection_fit,
                    zbins_uv,
                    ssp_data_uv,
                    sdss.filter_info.tcurves,
                    line_wave_table_uv,
                    num_halos,
                    run_label,
                    fit_diagnostics_save_drn,
                    lgmp_min=9.75,
                    lgmp_max=12.5,
                    plt_show=False,
                )

            if cfg["plots"]["plot_uv_scatter_steps"]:
                print("Generating UV scatter plots...")
                plot_uv_scatter_terms(
                    ran_key,
                    param_collection_fit,
                    0.5,
                    1.0,
                    ssp_data_uv,
                    line_wave_table_uv,
                    sdss.filter_info.tcurves,
                    run_label,
                    fit_diagnostics_save_drn,
                    num_halos=num_halos * 2,
                    plt_show=False,
                )
                plot_uv_scatter_terms(
                    ran_key,
                    param_collection_fit,
                    2.0,
                    3.0,
                    ssp_data_uv,
                    line_wave_table_uv,
                    sdss.filter_info.tcurves,
                    run_label,
                    fit_diagnostics_save_drn,
                    num_halos=num_halos * 2,
                    plt_show=False,
                )
                plot_uv_scatter_terms(
                    ran_key,
                    param_collection_fit,
                    4.0,
                    6.0,
                    ssp_data_uv,
                    line_wave_table_uv,
                    sdss.filter_info.tcurves,
                    run_label,
                    fit_diagnostics_save_drn,
                    num_halos=num_halos * 2,
                    plt_show=False,
                )

            if cfg["plots"]["plot_ha_uv_lf"]:
                print("Generating Ha and UV LFs...")
                plot_ha_uv_lf(
                    ran_key,
                    cfg["martis26_drn"],
                    hizels_drn,
                    cfg["covelopaz25_drn"],
                    cfg["moutard20_drn"],
                    cfg["uvcandels_drn"],
                    cfg["bouwens21_drn"],
                    param_collection_fit,
                    ssp_data_ha,
                    halpha_wave_aa,
                    ssp_data_uv,
                    sdss.filter_info.tcurves,
                    run_label,
                    fit_diagnostics_save_drn,
                    num_halos=num_halos,
                    lgmp_min=lgmp_min,
                    lgmp_max=lgmp_max,
                    plt_show=False,
                )

            if cfg["plots"]["plot_exsitu_frac_z0"]:
                print("Generating ex_situ_frac_z0 plot...")
                plot_ex_situ_frac_z0(
                    ran_key,
                    param_collection_fit,
                    num_halos,
                    ssp_data_ha,
                    feniks.filter_info.tcurves,
                    run_label,
                    fit_diagnostics_save_drn,
                    frac_ex_situ_lit_drn,
                    lgmp_min=lgmp_min,
                    lgmp_max=lgmp_max,
                    plt_show=False,
                )

            if cfg["plots"]["plot_smhm"]:
                print("Generating SMHM plots...")
                zbins_smhm = np.array(
                    [
                        [0.02, 0.2],
                        [0.4, 0.6],
                        [0.8, 1.2],
                        [1.5, 2.5],
                        [2.5, 3.5],
                        [3.5, 4.5],
                        [4.5, 5.5],
                        [5.5, 6.5],
                    ]
                )
                if param_collection_samples is not None:
                    plot_smhm_samples(
                        ran_key,
                        param_collection_fit,
                        param_collection_samples,
                        zbins_smhm,
                        num_halos,
                        ssp_data_ha,
                        feniks.filter_info.tcurves,
                        run_label,
                        fit_diagnostics_save_drn,
                        lgmp_min=lgmp_min,
                        lgmp_max=lgmp_max,
                        plt_show=False,
                    )
                # plot_smhm(
                #     ran_key,
                #     param_collection_fit,
                #     zbins_smhm,
                #     num_halos,
                #     ssp_data_ha,
                #     feniks.filter_info.tcurves,
                #     run_label,
                #     fit_diagnostics_save_drn,
                #     lgmp_min=lgmp_min,
                #     lgmp_max=lgmp_max,
                #     plt_show=False,
                # )

                # plot_smhm_cen_sat(
                #     ran_key,
                #     param_collection_fit,
                #     num_halos,
                #     ssp_data_ha,
                #     feniks.filter_info.tcurves,
                #     run_label,
                #     fit_diagnostics_save_drn,
                #     um_drn,
                #     lgmp_min=lgmp_min,
                #     lgmp_max=lgmp_max,
                #     plt_show=False,
                # )

                # plot_smhm_ratio_cen_sat(
                #     ran_key,
                #     param_collection_fit,
                #     num_halos,
                #     ssp_data_ha,
                #     feniks.filter_info.tcurves,
                #     run_label,
                #     fit_diagnostics_save_drn,
                #     um_drn,
                #     lgmp_min=lgmp_min,
                #     lgmp_max=lgmp_max,
                #     plt_show=False,
                # )

                # plot_smhm_hexbin(
                #     ran_key,
                #     param_collection_fit,
                #     zbins_smhm,
                #     num_halos,
                #     ssp_data_ha,
                #     feniks.filter_info.tcurves,
                #     run_label,
                #     fit_diagnostics_save_drn,
                #     lgmp_min=lgmp_min,
                #     lgmp_max=lgmp_max,
                #     plt_show=False,
                # )

            if cfg["plots"]["plot_fq"]:
                print("Generating fq plots...")
                plot_fq(
                    ran_key,
                    param_collection_fit,
                    zbins,
                    num_halos,
                    ssp_data_ha,
                    feniks.filter_info.tcurves,
                    run_label,
                    fq_drn,
                    um_fq_drn,
                    fit_diagnostics_save_drn,
                    lgmp_min=lgmp_min,
                    lgmp_max=lgmp_max,
                    plt_show=False,
                )
            if cfg["plots"]["plot_q_func"]:
                print("Generating q_func plot...")
                plot_q_func(
                    ran_key,
                    param_collection_fit,
                    0.2,
                    6.0,
                    num_halos,
                    ssp_data_ha,
                    feniks.filter_info.tcurves,
                    run_label,
                    q_funcs_drn,
                    fit_diagnostics_save_drn,
                    lgmp_min=lgmp_min,
                    lgmp_max=lgmp_max,
                    plt_show=False,
                )

            if cfg["plots"]["plot_sfms"]:
                print("Generating SFMS plots...")

                # plot_sfms(
                #     ran_key,
                #     param_collection_fit,
                #     zbins,
                #     num_halos,
                #     ssp_data_ha,
                #     feniks.filter_info.tcurves,
                #     "diffsky",
                #     fit_diagnostics_save_drn,
                #     plt_show=False,
                # )
                zbins_sfms = np.array(
                    [
                        [0.02, 0.2],
                        [0.4, 0.6],
                        [0.8, 1.2],
                        [1.5, 2.5],
                        [2.5, 3.5],
                        [3.5, 4.5],
                        [4.5, 5.5],
                        [5.5, 6.5],
                    ]
                )

                plot_sfms_hexbin(
                    ran_key,
                    param_collection_fit,
                    zbins_sfms,
                    num_halos,
                    ssp_data_ha,
                    feniks.filter_info.tcurves,
                    run_label,
                    fit_diagnostics_save_drn,
                    lgmp_min=lgmp_min,
                    lgmp_max=lgmp_max,
                    plt_show=False,
                )
            if cfg["plots"]["plot_fburst_mh_z"]:
                print("Generating lgfburst plot...")
                plot_lgfburst_smooth(
                    ran_key,
                    param_collection_fit,
                    0.02,
                    6.0,
                    ssp_data_ha,
                    feniks.filter_info.tcurves,
                    run_label,
                    fit_diagnostics_save_drn,
                    num_halos=num_halos,
                    lgmp_min=lgmp_min,
                    lgmp_max=lgmp_max,
                    plt_show=False,
                )
            if cfg["plots"]["plot_fburst_ha_uv"]:
                print("Generating lgfburst ha uv plot...")
                plot_lgfburst_ha_uv(
                    ran_key,
                    param_collection_fit,
                    0.02,
                    6.0,
                    ssp_data_ha_uv,
                    feniks.filter_info.tcurves,
                    line_wave_table_ha_uv,
                    run_label,
                    fit_diagnostics_save_drn,
                    num_halos=num_halos,
                    lgmp_min=lgmp_min,
                    lgmp_max=lgmp_max,
                    plt_show=False,
                )
                plot_lgfburst_ha(
                    ran_key,
                    param_collection_fit,
                    0.02,
                    6.0,
                    ssp_data_ha,
                    feniks.filter_info.tcurves,
                    line_wave_table_ha,
                    run_label,
                    fit_diagnostics_save_drn,
                    num_halos=num_halos,
                    lgmp_min=lgmp_min,
                    lgmp_max=lgmp_max,
                    plt_show=False,
                )

            if cfg["plots"]["plot_burst_ratio"]:
                print("Generating burst ratio plot...")
                zbins_b_ratio = [
                    (0.3, 1.0),
                    (1.0, 2.0),
                    (2.0, 3.0),
                    (3.0, 4.0),
                    (4.0, 5.0),
                    (5.0, 6.0),
                ]
                plot_burst_ratio(
                    ran_key,
                    param_collection_fit,
                    zbins_b_ratio,
                    ssp_data_ha,
                    sdss.filter_info.tcurves,
                    run_label,
                    fit_diagnostics_save_drn,
                    num_halos=num_halos,
                    lgmp_min=lgmp_min,
                    lgmp_max=lgmp_max,
                    plt_show=False,
                )

            if cfg["plots"]["plot_halpha_uv_ratio"]:
                print("Generating H-alpha-to-UV ratio plot...")

                plot_halpha_uv_ratio(
                    ran_key,
                    0.2,
                    6.0,
                    param_collection_fit,
                    line_wave_table_ha_uv,
                    ssp_data_ha_uv,
                    feniks.filter_info.tcurves,
                    run_label,
                    fit_diagnostics_save_drn,
                    lgmp_min=lgmp_min,
                    lgmp_max=lgmp_max,
                    num_halos=num_halos,
                    plt_show=False,
                )
                plot_halpha_uv_ratio_mass_z(
                    ran_key,
                    0.2,
                    6.0,
                    param_collection_fit,
                    line_wave_table_ha_uv,
                    ssp_data_ha_uv,
                    feniks.filter_info.tcurves,
                    run_label,
                    fit_diagnostics_save_drn,
                    lgmp_min=lgmp_min,
                    lgmp_max=lgmp_max,
                    num_halos=num_halos,
                    plt_show=False,
                )

            if cfg["plots"]["plot_app_mag_funcs"]:
                print("Generating SDSS/FENIKS/MINERVA app mag funcs plot...")
                plot_app_mag_funcs_sdss_feniks_minerva(
                    ran_key,
                    param_collection_fit,
                    sdss,
                    feniks,
                    minerva,
                    run_label,
                    fit_diagnostics_save_drn,
                    plt_show=False,
                )
            if cfg["plots"]["plot_app_mag_pulls"]:
                print("Generating SDSS/FENIKS/MINERVA app mag pulls plot...")
                plot_app_mag_pulls_sdss_feniks_minerva(
                    ran_key,
                    param_collection_fit,
                    sdss,
                    feniks,
                    minerva,
                    run_label,
                    fit_diagnostics_save_drn,
                    plt_show=False,
                )

            if cfg["plots"]["plot_color_contours"]:
                print("Generating SDSS/FENIKS/MINERVA ccd plot...")
                sdss_ccd_fields = [
                    ((0.02, 0.2), "ccd_Gr_ri"),
                ]
                feniks_ccd_fields = [
                    ((0.2, 0.35), "ccd_Gr_ri"),
                    ((0.35, 0.7), "ccd_Gr_ri"),
                    ((0.7, 1.0), "ccd_Rz_zJ"),
                    ((1.0, 1.5), "ccd_Rz_zJ"),
                    ((1.5, 2.0), "ccd_ZJ_JH"),
                ]

                minerva_ccd_fields = [
                    ((1.0, 2.0), "ccd_F090wF150w_F150wF356w"),
                    ((2.0, 3.0), "ccd_F115wF200w_F200wF356w"),
                    ((3.0, 4.0), "ccd_F150wF277w_F277wF444w"),
                    ((4.0, 5.0), "ccd_F200wF277w_F277wF444w"),
                    ((5.0, 6.5), "ccd_F277wF356w_F356wF444w"),
                ]

                plot_cc_or_cm_grid(
                    ran_key,
                    param_collection_fit,
                    feniks.spaces,
                    feniks_ccd_fields,
                    feniks.filter_info.mag_thresh,
                    sdss.spaces,
                    sdss_ccd_fields,
                    sdss.filter_info.mag_thresh,
                    minerva.spaces,
                    minerva_ccd_fields,
                    minerva.filter_info.mag_thresh,
                    run_label,
                    fit_diagnostics_save_drn,
                    tag="ccd",
                    plt_show=False,
                )

                print("Generating SDSS/FENIKS/MINERVA cmd plot...")
                sdss_cmd_fields = [
                    ((0.02, 0.2), "cmd_R_gr"),
                ]
                feniks_cmd_fields = [
                    ((0.2, 0.35), "cmd_K_gr"),
                    ((0.35, 0.7), "cmd_K_gr"),
                    ((0.7, 1.0), "cmd_K_rz"),
                    ((1.0, 1.5), "cmd_K_rz"),
                    ((1.5, 2.0), "cmd_K_JH"),
                ]
                minerva_cmd_fields = [
                    ((1.0, 2.0), "cmd_F356w_F150wF356w"),
                    ((2.0, 3.0), "cmd_F356w_F115wF356w"),
                    ((3.0, 4.0), "cmd_F356w_F150wF356w"),
                    ((4.0, 5.0), "cmd_F444w_F150wF444w"),
                    ((5.0, 6.5), "cmd_F444w_F115wF444w"),
                ]

                plot_cc_or_cm_grid(
                    ran_key,
                    param_collection_fit,
                    feniks.spaces,
                    feniks_cmd_fields,
                    feniks.filter_info.mag_thresh,
                    sdss.spaces,
                    sdss_cmd_fields,
                    sdss.filter_info.mag_thresh,
                    minerva.spaces,
                    minerva_cmd_fields,
                    minerva.filter_info.mag_thresh,
                    run_label,
                    fit_diagnostics_save_drn,
                    tag="cmd",
                    plt_show=False,
                )
            if cfg["plots"]["plot_smf"]:
                print("Generating SMF plot...")
                plot_smf(
                    ran_key,
                    param_collection_fit,
                    ssp_data_ha,
                    sdss.filter_info.tcurves,
                    num_halos,
                    run_label,
                    fit_diagnostics_save_drn,
                    cfg["kzaidi26_uds_smfs_drn"],
                    lgmp_min=lgmp_min,
                    lgmp_max=lgmp_max,
                    plt_show=False,
                )
            if cfg["plots"]["plot_halpha_mstar"]:
                print("Generating H-alpha Mstar plot...")

                zbins_ha_mstar = [
                    (0.3, 0.5),
                    (0.7, 0.9),
                    (1.3, 1.7),
                    (2.0, 2.5),
                    (2.5, 3.5),
                    (3.5, 4.5),
                    (4.5, 5.5),
                    (5.5, 6.5),
                ]

                plot_halpha_mstar(
                    ran_key,
                    param_collection_fit,
                    zbins_ha_mstar,
                    ssp_data_ha,
                    sdss.filter_info.tcurves,
                    halpha_wave_aa,
                    num_halos * int(len(zbins_ha_mstar) / 2),
                    run_label,
                    fit_diagnostics_save_drn,
                    lgmp_min=lgmp_min,
                    lgmp_max=lgmp_max,
                    plt_show=False,
                )

        """
        Plot HiZELS
        """
        if cfg["plot_hizels"]:
            hizels_drn = Path(hizels_drn)
            hizels_label = "hizels_" + run_label
            hizels = load_hizels.get_hizels_data(
                hizels_drn,
                ran_key,
                ssp_data_ha,
                feniks.filter_info.tcurves,
                halpha_wave_aa,
                lgmp_min=lgmp_min,
                lgmp_max=lgmp_max,
            )

            print("Generating h-alpha LF plot...")
            plot_halpha(
                ran_key,
                hizels_drn,
                param_collection_fit,
                ssp_data_ha,
                feniks.filter_info.tcurves,
                halpha_wave_aa,
                hizels_label,
                fit_diagnostics_save_drn,
                num_halos=num_halos,
                lgmp_min=lgmp_min,
                lgmp_max=lgmp_max,
                logHa_flux_limit_fit=logHa_flux_limit,
                logLHa_halo_limit=logLHa_halo_limit,
                plt_show=False,
            )
            # plot_halpha_ltd(
            #     ran_key,
            #     hizels_drn,
            #     param_collection_fit,
            #     ssp_data_ha,
            #     feniks.filter_info.tcurves,
            #     halpha_wave_aa,
            #     hizels_label,
            #     fit_diagnostics_save_drn,
            #     num_halos=num_halos,
            #     lgmp_min=lgmp_min,
            #     lgmp_max=lgmp_max,
            #     logHa_flux_limit_fit=logHa_flux_limit,
            #     logLHa_halo_limit=logLHa_halo_limit,
            #     plt_show=False,
            # )

            # print("Generating h-alpha LF ms/q/burst plot...")
            # plot_halpha_ms_q_burst(
            #     ran_key,
            #     hizels,
            #     param_collection_fit,
            #     ssp_data_ha,
            #     feniks.filter_info.tcurves,
            #     halpha_wave_aa,
            #     hizels_label,
            #     fit_diagnostics_save_drn,
            #     num_halos=num_halos,
            #     lgmp_min=lgmp_min,
            #     lgmp_max=lgmp_max,
            #     plt_show=False,
            # )

            # print("Generating h-alpha LF ssfr plot...")
            # plot_halpha_ssfr(
            #     ran_key,
            #     hizels,
            #     param_collection_fit,
            #     ssp_data_ha,
            #     feniks.filter_info.tcurves,
            #     halpha_wave_aa,
            #     hizels_label,
            #     fit_diagnostics_save_drn,
            #     num_halos=num_halos,
            #     lgmp_min=lgmp_min,
            #     lgmp_max=lgmp_max,
            #     plt_show=False,
            # )

            # print("Generating h-alpha LF sfr plot...")
            # plot_halpha_sfr_single_z(
            #     ran_key,
            #     hizels,
            #     param_collection_fit,
            #     ssp_data_ha,
            #     feniks.filter_info.tcurves,
            #     halpha_wave_aa,
            #     hizels_label,
            #     fit_diagnostics_save_drn,
            #     num_halos=num_halos,
            #     lgmp_min=lgmp_min,
            #     lgmp_max=lgmp_max,
            #     plt_show=False,
            # )

            # plot_halpha_sfr(
            #     ran_key,
            #     hizels,
            #     param_collection_fit,
            #     ssp_data_ha,
            #     feniks.filter_info.tcurves,
            #     halpha_wave_aa,
            #     hizels_label,
            #     fit_diagnostics_save_drn,
            #     num_halos=num_halos,
            #     lgmp_min=lgmp_min,
            #     lgmp_max=lgmp_max,
            #     plt_show=False,
            # )

            # print("Generating h-alpha LF in-situ/ex-situ plot...")
            # plot_halpha_insitu_exsitu(
            #     ran_key,
            #     hizels,
            #     param_collection_fit,
            #     ssp_data_ha,
            #     feniks.filter_info.tcurves,
            #     halpha_wave_aa,
            #     hizels_label,
            #     fit_diagnostics_save_drn,
            #     num_halos=num_halos,
            #     lgmp_min=lgmp_min,
            #     lgmp_max=lgmp_max,
            #     plt_show=False,
            # )

        """
        Plot FENIKS
        """
        if cfg["plot_feniks"]:
            feniks_label = "feniks_" + run_label
            if cfg["plots"]["plot_app_mag_funcs"]:
                print("Generating SDSS/FENIKS app mag funcs plot...")

                sdss_feniks_zbins = np.array(
                    [
                        [0.02, 0.2],
                        [0.4, 0.7],
                        [0.7, 1.0],
                        [1.0, 1.5],
                        [1.5, 2.0],
                    ]
                )

                plot_app_mag_funcs_sdss_feniks(
                    ran_key,
                    param_collection_fit,
                    feniks.spaces,
                    feniks.filter_info.mag_thresh,
                    sdss.spaces,
                    sdss.filter_info.mag_thresh,
                    run_label,
                    fit_diagnostics_save_drn,
                    plt_show=False,
                )

            if cfg["plots"]["plot_color_contours"]:
                sdss_fields = [["ccd_Gr_ri", "cmd_R_gr"]]
                # feniks_fields = [
                #     ["ccd_Gr_ri", "cmd_K_gr"],
                #     ["ccd_Rz_zJ", "cmd_K_rz"],
                #     ["ccd_Rz_zJ", "cmd_K_rz"],
                #     ["ccd_ZJ_JH", "cmd_K_gr"],
                # ]
                feniks_fields = [
                    ["ccd_Gr_ri", "cmd_NB0816_iNB0816"],
                    ["ccd_Gr_ri", "cmd_NB0921_zNB0921"],
                    ["ccd_Rz_zJ", "cmd_K_rz"],
                    ["ccd_Rz_zJ", "cmd_K_rz"],
                ]
                print("Generating SDSS/FENIKS color contour plots...")
                # plot_cc_cm_grid(
                #     ran_key,
                #     param_collection_fit,
                #     feniks.spaces,
                #     feniks_fields,
                #     feniks.filter_info.mag_thresh,
                #     sdss.spaces,
                #     sdss_fields,
                #     sdss.filter_info.mag_thresh,
                #     run_label + "_lo_z",
                #     fit_diagnostics_save_drn,
                #     plt_show=False,
                # )
                # plot_cc_cm_grid_raw(
                #     ran_key,
                #     param_collection_fit,
                #     feniks.spaces,
                #     feniks_fields,
                #     feniks.filter_info.mag_thresh,
                #     sdss.spaces,
                #     sdss_fields,
                #     sdss.filter_info.mag_thresh,
                #     run_label + "_lo_z",
                #     fit_diagnostics_save_drn,
                #     plt_show=False,
                # )

                fields = [
                    ((0.2, 0.35), ("ccd_Gr_ri", "cmd_K_gr")),
                    (
                        (0.35, 0.7),
                        ("ccd_Gr_ri", "cmd_K_gr"),
                    ),
                    ((0.7, 1.0), ("ccd_Rz_zJ", "cmd_K_rz")),
                    ((1.0, 1.5), ("ccd_Rz_zJ", "cmd_K_rz")),
                ]
                plot_cc_cm_grid_raw_survey(
                    ran_key,
                    param_collection_fit,
                    feniks.spaces,
                    fields,
                    feniks.filter_info.mag_thresh,
                    run_label,
                    "FENIKS",
                    fit_diagnostics_save_drn,
                    plt_show=False,
                )
                plot_cc_cm_grid_survey(
                    ran_key,
                    param_collection_fit,
                    feniks.spaces,
                    fields,
                    feniks.filter_info.mag_thresh,
                    run_label,
                    "FENIKS",
                    fit_diagnostics_save_drn,
                    plt_show=False,
                )

                emitter_spaces = [
                    ((0.233, 0.251), ["cmd_NB0816_iNB0816"]),
                    ((0.3907, 0.4108), ["cmd_NB0921_zNB0921"]),
                ]
                plot_cc_cm_grid_raw_survey(
                    ran_key,
                    param_collection_fit,
                    feniks.spaces,
                    emitter_spaces,
                    feniks.filter_info.mag_thresh,
                    run_label,
                    "FENIKS",
                    fit_diagnostics_save_drn,
                    plt_show=False,
                    tag="_emitters",
                )
                plot_cc_cm_grid_survey(
                    ran_key,
                    param_collection_fit,
                    feniks.spaces,
                    emitter_spaces,
                    feniks.filter_info.mag_thresh,
                    run_label,
                    "FENIKS",
                    fit_diagnostics_save_drn,
                    plt_show=False,
                    tag="_emitters",
                )

            if cfg["plots"]["plot_condccd"]:
                print("Generating FENIKS condccd...")

                plot_condccd_grid_raw(
                    ran_key,
                    param_collection_fit,
                    feniks.spaces,
                    feniks.filter_info.mag_thresh,
                    "FENIKS",
                    run_label,
                    fit_diagnostics_save_drn,
                    plt_show=False,
                )

                plot_condccd_grid(
                    ran_key,
                    param_collection_fit,
                    feniks.spaces,
                    feniks.filter_info.mag_thresh,
                    "FENIKS",
                    run_label,
                    fit_diagnostics_save_drn,
                    plt_show=False,
                )

            if cfg["plots"]["plot_cond_colors"]:
                print("Generating FENIKS conditional color PDFs...")
                feniks_cond = load_feniks.get_feniks_data(
                    feniks_drn,
                    ran_key,
                    ssp_data_ha,
                    num_halos=num_halos,
                    lgmp_min=lgmp_min,
                    lgmp_max=lgmp_max,
                )

                plot_cond_color(
                    ran_key,
                    param_collection_fit,
                    feniks_cond,
                    feniks_cond.filter_info.mag_thresh,
                    run_label,
                    fit_diagnostics_save_drn,
                    plt_show=False,
                )

            if cfg["plots"]["plot_color_z"]:
                print("Generating FENIKS color v. redshift plot...")

                plot_color_z(
                    ran_key,
                    param_collection_fit,
                    0.4,
                    2.0,
                    feniks,
                    ssp_data_ha,
                    run_label,
                    fit_diagnostics_save_drn,
                    sky_area_degsq=sky_area_degsq,
                    lgmp_min=lgmp_min,
                    lgmp_sub_min=lgmp_min,
                    plt_show=False,
                )

            if cfg["plots"]["plot_uvj"]:
                print("Generating FENIKS UVJ plot...")
                plot_uvj(
                    ran_key,
                    param_collection_fit,
                    ssp_data_ha,
                    feniks_drn,
                    feniks_label,
                    fit_diagnostics_save_drn,
                    num_halos=num_halos,
                )

            feniks_zbins = np.array(
                [
                    [0.4, 0.8],
                    [0.8, 1.2],
                    [1.2, 1.6],
                    [1.6, 2.0],
                    [2.0, 2.5],
                ]
            )

            for zbin in range(0, len(feniks_zbins)):
                z_min = feniks_zbins[zbin][0]
                z_max = feniks_zbins[zbin][1]

                if cfg["plots"]["plot_hod"]:
                    print(
                        f"Generating FENIKS HOD plot for {zbin+1}/{len(feniks_zbins)} z-bin..."
                    )
                    plot_hod_sm_thresh(
                        ran_key,
                        param_collection_fit,
                        ssp_data_ha,
                        feniks.filter_info.tcurves,
                        z_min,
                        z_max,
                        feniks_label,
                        fit_diagnostics_save_drn,
                        num_halos=num_halos,
                        plt_show=False,
                    )

                if cfg["plots"]["plot_insitu_sm"]:
                    print(
                        f"Generating FENIKS in-situ sm plot for {zbin+1}/{len(feniks_zbins)} z-bin..."
                    )
                    plot_sm.plot_insitu_sm_obs(
                        ran_key,
                        param_collection_fit,
                        z_min,
                        z_max,
                        feniks.dataset_dim_labels,
                        ssp_data_ha,
                        feniks.filter_info.tcurves,
                        feniks_label,
                        fit_diagnostics_save_drn,
                        num_halos=num_halos,
                        plt_show=False,
                    )

                if cfg["plots"]["plot_sm"]:
                    print(
                        f"Generating FENIKS in+ex-situ sm plot for {zbin+1}/{len(feniks_zbins)} z-bin..."
                    )
                    plot_sm.plot_sm_obs(
                        ran_key,
                        param_collection_fit,
                        z_min,
                        z_max,
                        feniks.dataset_dim_labels,
                        ssp_data_ha,
                        feniks.filter_info.tcurves,
                        feniks_label,
                        fit_diagnostics_save_drn,
                        num_halos=num_halos,
                        plt_show=False,
                    )

                if cfg["plots"]["plot_massive_cen_colors"]:
                    print(
                        f"Generating FENIKS massive central colors plot for {zbin+1}/{len(feniks_zbins)} z-bin..."
                    )
                    plot_massive_cen_colors(
                        ran_key,
                        param_collection_fit,
                        z_min,
                        z_max,
                        feniks.dataset_dim_labels,
                        ssp_data_ha,
                        feniks.filter_info.tcurves,
                        feniks_label,
                        fit_diagnostics_save_drn,
                        num_halos=num_halos,
                        plt_show=False,
                    )

                if cfg["plots"]["plot_merging_sat_colors"]:
                    print(
                        f"Generating FENIKS merging sat colors plot for {zbin+1}/{len(feniks_zbins)} z-bin..."
                    )
                    plot_merging_sat_colors(
                        ran_key,
                        param_collection_fit,
                        z_min,
                        z_max,
                        feniks.dataset_dim_labels,
                        ssp_data_ha,
                        feniks.filter_info.tcurves,
                        feniks_label,
                        fit_diagnostics_save_drn,
                        num_halos=num_halos,
                        plt_show=False,
                    )

                    # print(
                    #     f"Generating massive central colors plot for {zbin+1}/{len(feniks_zbins)} z-bin with feniks specific additional weights that take into account magthresh and frac_cat..."
                    # )
                    # plot_massive_cen_colors(
                    #     ran_key,
                    #     param_collection_fit,
                    #     z_min,
                    #     z_max,
                    #     feniks.dataset_dim_labels,
                    #     ssp_data_ha,
                    #     tcurves,
                    #     feniks_label + "_weighted",
                    #     fit_diagnostics_save_drn,
                    #     num_halos=num_halos,
                    #     plt_show=False,
                    # )

                if cfg["plots"]["plot_satquench"]:
                    print(
                        f"Generating FENIKS satquench plots for {zbin+1}/{len(feniks_zbins)} z-bin..."
                    )
                    generate_sat_plots(
                        ran_key,
                        param_collection_fit,
                        z_min,
                        z_max,
                        ssp_data_ha,
                        feniks.filter_info.tcurves,
                        feniks_label,
                        fit_diagnostics_save_drn,
                        num_halos=num_halos,
                        plt_show=False,
                    )

        """
        Plot SDSS
        """
        if cfg["plot_sdss"]:
            sdss_label = "sdss_" + run_label
            sdss_zbins = np.array(
                [
                    [0.02, 0.1],
                    [0.1, 0.2],
                ]
            )
            if cfg["plots"]["plot_condccd"]:
                print("Generating SDSS condccd...")
                plot_condccd_grid_raw(
                    ran_key,
                    param_collection_fit,
                    sdss.spaces,
                    sdss.filter_info.mag_thresh,
                    "SDSS",
                    run_label,
                    fit_diagnostics_save_drn,
                    plt_show=False,
                )
                plot_condccd_grid(
                    ran_key,
                    param_collection_fit,
                    sdss.spaces,
                    sdss.filter_info.mag_thresh,
                    "SDSS",
                    run_label,
                    fit_diagnostics_save_drn,
                    plt_show=False,
                )

            if cfg["plots"]["plot_cond_colors"]:
                print("Generating SDSS conditional color PDFs...")
                sdss_cond = load_sdss.get_sdss_data(
                    sdss_drn,
                    ran_key,
                    ssp_data_ha,
                    num_halos=num_halos,
                    lgmp_min=lgmp_min,
                    lgmp_max=lgmp_max,
                )

                plot_cond_color(
                    ran_key,
                    param_collection_fit,
                    sdss_cond,
                    sdss_cond.filter_info.mag_thresh,
                    run_label,
                    fit_diagnostics_save_drn,
                    plt_show=False,
                )
            if cfg["plots"]["plot_mag_z"]:
                print("Generating mag vs. redshift plot...")
                compare_models_in_mag_z2(
                    ran_key,
                    param_collection_fit,
                    param_collection2,
                    0.05,
                    0.3,
                    sdss,
                    ssp_data_ha,
                    run_label,
                    run_label2,
                    fit_diagnostics_save_drn,
                    sky_area_degsq=sky_area_degsq,
                    lgmp_min=lgmp_min,
                    lgmp_sub_min=lgmp_min,
                    plt_show=False,
                )

                print("Generating mag vs. redshift plot color-coded with ms/q/burst...")
                compare_models_in_mag_z(
                    ran_key,
                    param_collection_fit,
                    param_collection2,
                    0.05,
                    0.3,
                    sdss,
                    ssp_data_ha,
                    run_label,
                    run_label2,
                    fit_diagnostics_save_drn,
                    sky_area_degsq=sky_area_degsq,
                    lgmp_min=lgmp_min,
                    lgmp_sub_min=lgmp_min,
                    plt_show=False,
                )

                # print("Generating mag vs. redshift plot color-coded with SFR...")
                # compare_models_in_mag_z_sfr(
                #     ran_key,
                #     param_collection_fit,
                #     param_collection2,
                #     0.05,
                #     0.3,
                #     sdss,
                #     ssp_data_ha,
                #     run_label,
                #     run_label2,
                #     fit_diagnostics_save_drn,
                #     sky_area_degsq=sky_area_degsq,
                #     lgmp_min=lgmp_min,
                #     lgmp_sub_min=lgmp_min,
                #     plt_show=False,
                # )

            # if cfg["plots"]["plot_colors_z"]:
            #     print("Generating SDSS colors v. redshift plot...")
            #     plot_colors_z(
            #         ran_key,
            #         param_collection_fit,
            #         sdss,
            #         sdss_label,
            #         sdss_zbins[0][0],
            #         sdss_zbins[-1][-1],
            #         num_halos,
            #         ssp_data_ha,
            #         fit_diagnostics_save_drn,
            #         plt_show=False,
            #     )

            # if cfg["plots"]["plot_color_contours"]:
            #     print("Generating SDSS color contour plots...")
            #     plot_color_contours(
            #         ran_key,
            #         param_collection_fit,
            #         sdss.colors,
            #         sdss.filter_info.mag_thresh,
            #         sdss.frac_cat,
            #         sdss_label,
            #         fit_diagnostics_save_drn,
            #     )

            for zbin in range(0, len(sdss_zbins)):
                z_min = sdss_zbins[zbin][0]
                z_max = sdss_zbins[zbin][1]

                if cfg["plots"]["plot_hod"]:
                    print(
                        f"Generating SDSS HOD plot for {zbin+1}/{len(sdss_zbins)} z-bin..."
                    )

                    plot_hod_sm_thresh(
                        ran_key,
                        param_collection_fit,
                        ssp_data_ha,
                        sdss.filter_info.tcurves,
                        z_min,
                        z_max,
                        sdss_label,
                        fit_diagnostics_save_drn,
                        num_halos=num_halos,
                        plt_show=False,
                    )

                if cfg["plots"]["plot_insitu_sm"]:
                    print(
                        f"Generating SDSS in-situ sm plot for {zbin+1}/{len(sdss_zbins)} z-bin..."
                    )
                    plot_sm.plot_insitu_sm_obs(
                        ran_key,
                        param_collection_fit,
                        z_min,
                        z_max,
                        sdss.dataset_dim_labels,
                        ssp_data_ha,
                        sdss.filter_info.tcurves,
                        sdss_label,
                        fit_diagnostics_save_drn,
                        num_halos=num_halos,
                        plt_show=False,
                    )

                if cfg["plots"]["plot_sm"]:
                    print(
                        f"Generating SDSS in+ex-situ sm plot for {zbin+1}/{len(sdss_zbins)} z-bin..."
                    )
                    plot_sm.plot_sm_obs(
                        ran_key,
                        param_collection_fit,
                        z_min,
                        z_max,
                        sdss.dataset_dim_labels,
                        ssp_data_ha,
                        sdss.filter_info.tcurves,
                        sdss_label,
                        fit_diagnostics_save_drn,
                        num_halos=num_halos,
                        plt_show=False,
                    )

                if cfg["plots"]["plot_massive_cen_colors"]:
                    print(
                        f"Generating SDSS massive central colors plot for {zbin+1}/{len(sdss_zbins)} z-bin..."
                    )
                    plot_massive_cen_colors(
                        ran_key,
                        param_collection_fit,
                        z_min,
                        z_max,
                        sdss.dataset_dim_labels,
                        ssp_data_ha,
                        sdss.filter_info.tcurves,
                        sdss_label,
                        fit_diagnostics_save_drn,
                        num_halos=num_halos,
                        plt_show=False,
                    )

                if cfg["plots"]["plot_merging_sat_colors"]:
                    print(
                        f"Generating SDSS merging sat colors plot for {zbin+1}/{len(sdss_zbins)} z-bin..."
                    )
                    plot_merging_sat_colors(
                        ran_key,
                        param_collection_fit,
                        z_min,
                        z_max,
                        sdss.dataset_dim_labels,
                        ssp_data_ha,
                        sdss.filter_info.tcurves,
                        sdss_label,
                        fit_diagnostics_save_drn,
                        num_halos=num_halos,
                        plt_show=False,
                    )

                if cfg["plots"]["plot_satquench"]:
                    print(
                        f"Generating SDSS satquench plots for {zbin+1}/{len(sdss_zbins)} z-bin..."
                    )
                    generate_sat_plots(
                        ran_key,
                        param_collection_fit,
                        z_min,
                        z_max,
                        ssp_data_ha,
                        sdss.filter_info.tcurves,
                        sdss_label,
                        fit_diagnostics_save_drn,
                        num_halos=num_halos,
                        plt_show=False,
                    )

        """
        Plot MINERVA
        """
        if cfg["plot_minerva"]:
            minerva = load_minerva.get_minerva_phot(
                minerva_drn,
                ran_key,
                ssp_data_ha,
                d_mag_1d=minerva_d_mag_1d,
                num_halos=num_halos,
                lgmp_min=lgmp_min,
                lgmp_max=lgmp_max,
            )

            if cfg["plots"]["plot_cond_colors"]:
                print("Generating MINERVA conditional color PDFs...")
                minerva_cond = load_minerva.get_minerva_phot(
                    minerva_drn,
                    ran_key,
                    ssp_data_ha,
                    num_halos=num_halos,
                    lgmp_min=lgmp_min,
                    lgmp_max=lgmp_max,
                )
                plot_cond_color(
                    ran_key,
                    param_collection_fit,
                    minerva_cond,
                    minerva_cond.filter_info.mag_thresh,
                    run_label,
                    fit_diagnostics_save_drn,
                    plt_show=False,
                )
            if cfg["plots"]["plot_color_contours"]:
                print("Generating MINERVA color contour plots...")
                fields = [
                    ((1.0, 2.0), ("ccd_F090wF150w_F150wF356w", "cmd_F356w_F150wF356w")),
                    ((2.0, 3.0), ("ccd_F115wF200w_F200wF356w", "cmd_F356w_F115wF356w")),
                    ((3.0, 4.0), ("ccd_F150wF277w_F277wF444w", "cmd_F356w_F150wF356w")),
                    ((4.0, 5.0), ("ccd_F200wF277w_F277wF444w", "cmd_F444w_F150wF444w")),
                    ((5.0, 6.5), ("ccd_F277wF356w_F356wF444w", "cmd_F444w_F115wF444w")),
                ]
                plot_cc_cm_grid_raw_survey(
                    ran_key,
                    param_collection_fit,
                    minerva.spaces,
                    fields,
                    minerva.filter_info.mag_thresh,
                    run_label,
                    "MINERVA",
                    fit_diagnostics_save_drn,
                    plt_show=False,
                )
                plot_cc_cm_grid_survey(
                    ran_key,
                    param_collection_fit,
                    minerva.spaces,
                    fields,
                    minerva.filter_info.mag_thresh,
                    run_label,
                    "MINERVA",
                    fit_diagnostics_save_drn,
                    plt_show=False,
                )

                emitter_spaces = [
                    ((1.03, 1.25), ["cmd_F140m_F150wF140m"]),
                    ((1.36, 1.59), ["cmd_F162m_F150wF162m"]),
                    ((1.67, 1.95), ["cmd_F182m_F200wF182m"]),
                    ((2.04, 2.35), ["cmd_F210m_F200wF210m"]),
                    ((2.68, 2.95), ["cmd_F250m_F277wF250m"]),
                    ((4.22, 4.81), ["cmd_F360m_F356wF360m"]),
                    ((5.00, 5.52), ["cmd_F410m_F444wF410m"]),
                    ((5.88, 6.23), ["cmd_F460m_F444wF460m"]),
                ]
                plot_cc_cm_grid_raw_survey(
                    ran_key,
                    param_collection_fit,
                    minerva.spaces,
                    emitter_spaces,
                    minerva.filter_info.mag_thresh,
                    run_label,
                    "MINERVA",
                    fit_diagnostics_save_drn,
                    plt_show=False,
                    tag="_emitters",
                )
                plot_cc_cm_grid_survey(
                    ran_key,
                    param_collection_fit,
                    minerva.spaces,
                    emitter_spaces,
                    minerva.filter_info.mag_thresh,
                    run_label,
                    "MINERVA",
                    fit_diagnostics_save_drn,
                    plt_show=False,
                    tag="_emitters",
                )
            if cfg["plots"]["plot_condccd"]:
                print("Generating MINERVA condccd...")
                plot_condccd_grid_raw(
                    ran_key,
                    param_collection_fit,
                    minerva.spaces,
                    minerva.filter_info.mag_thresh,
                    "MINERVA",
                    run_label,
                    fit_diagnostics_save_drn,
                    plt_show=False,
                )
                plot_condccd_grid(
                    ran_key,
                    param_collection_fit,
                    minerva.spaces,
                    minerva.filter_info.mag_thresh,
                    "MINERVA",
                    run_label,
                    fit_diagnostics_save_drn,
                    plt_show=False,
                )

            if cfg["plots"]["plot_halpha_lf"]:
                print("Generating MINERVA halpha plot...")
                plot_halpha_minerva(
                    ran_key,
                    minerva_halpha_drn,
                    param_collection_fit,
                    ssp_data_ha,
                    halpha_wave_aa,
                    run_label,
                    fit_diagnostics_save_drn,
                    num_halos=num_halos,
                    lgmp_min=lgmp_min,
                    lgmp_max=lgmp_max,
                    plt_show=False,
                )

            if cfg["plots"]["plot_halpha_mstar"]:
                print("Generating H-alpha Mstar plot...")
                zbins_ha_mstar = [(1.5, 2.5), (2.5, 3.5), (3.5, 4.5), (4.5, 5.5)]
                plot_halpha_mstar(
                    ran_key,
                    param_collection_fit,
                    zbins_ha_mstar,
                    ssp_data_ha,
                    sdss.filter_info.tcurves,
                    halpha_wave_aa,
                    num_halos * int(len(zbins_ha_mstar) / 2),
                    run_label,
                    fit_diagnostics_save_drn,
                    lgmp_min=lgmp_min,
                    lgmp_max=lgmp_max,
                    plt_show=False,
                )
