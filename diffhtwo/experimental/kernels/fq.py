import numpy as np


def is_quenched(ssfr, t_obs, criterion="redshift-dependent ssfr cut"):
    if criterion == "redshift-dependent ssfr cut":
        return ssfr < 0.2 / t_obs
    return np.log10(ssfr) < criterion


def get_fq_sm(
    logsm_surv,
    logsfr_obs,
    lc_data,
    phot_data,
    gal_weight,
    type="all",
    d_sm=0.15,
):
    if type == "all":
        sel = np.isfinite(lc_data.is_central)
    elif type == "cen":
        sel = lc_data.is_central == 1
    elif type == "sat":
        sel = lc_data.is_central != 1

    p_merge = phot_data.p_merge

    unmerged = p_merge < 0.5

    logsm_surv = logsm_surv[sel & unmerged]
    logsfr_obs = logsfr_obs[sel & unmerged]
    gal_weight = gal_weight[sel & unmerged]

    logssfr_obs = logsfr_obs - logsm_surv
    ssfr_obs = 10**logssfr_obs

    t_obs_gyr = lc_data.t_obs[sel & unmerged]
    t_obs_yr = t_obs_gyr * 1e9

    quenched = is_quenched(ssfr_obs, t_obs_yr)

    fq_list = []
    logsm_bins = np.arange(logsm_surv.min(), logsm_surv.max() + d_sm, d_sm)
    logsm_bin_centers = (logsm_bins[:-1] + logsm_bins[1:]) / 2
    for b in range(0, len(logsm_bins) - 1):
        in_bin = (logsm_surv >= logsm_bins[b]) & (logsm_surv < logsm_bins[b + 1])

        if gal_weight[in_bin].sum() > 0.0:
            f_q = gal_weight[quenched & in_bin].sum() / gal_weight[in_bin].sum()
        else:
            f_q = 0.0
        fq_list.append(f_q)

    f_q_arr = np.array(fq_list)

    return f_q_arr, logsm_bin_centers


def get_fq_hm(
    logsm_surv,
    logsfr_obs,
    lc_data,
    phot_data,
    gal_weight,
    type="all",
    d_hm=0.15,
):
    if type == "all":
        sel = np.isfinite(lc_data.is_central)
    elif type == "cen":
        sel = lc_data.is_central == 1
    elif type == "sat":
        sel = lc_data.is_central != 1

    p_merge = phot_data.p_merge

    unmerged = p_merge < 0.5

    logmp_obs = lc_data.logmp_obs[sel & unmerged]
    logsm_surv = logsm_surv[sel & unmerged]
    logsfr_obs = logsfr_obs[sel & unmerged]
    gal_weight = gal_weight[sel & unmerged]

    logssfr_obs = logsfr_obs - logsm_surv
    ssfr_obs = 10**logssfr_obs

    t_obs_gyr = lc_data.t_obs[sel & unmerged]
    t_obs_yr = t_obs_gyr * 1e9

    quenched = is_quenched(ssfr_obs, t_obs_yr)

    fq_list = []
    logmp_bins = np.arange(logmp_obs.min(), logmp_obs.max() + d_hm, d_hm)
    logmp_bin_centers = (logmp_bins[:-1] + logmp_bins[1:]) / 2
    for b in range(len(logmp_bins) - 1):
        in_bin = (logmp_obs >= logmp_bins[b]) & (logmp_obs < logmp_bins[b + 1])

        f_q = gal_weight[quenched & in_bin].sum() / gal_weight[in_bin].sum()
        fq_list.append(f_q)

    f_q_arr = np.array(fq_list)

    return f_q_arr, logmp_bin_centers
