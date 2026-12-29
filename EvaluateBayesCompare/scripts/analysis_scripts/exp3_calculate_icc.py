import os
import h5py
import pickle
import numpy as np
from tqdm import tqdm
from scipy import stats
from pathlib import Path
from BayesCompare.distances import DISTANCES

home_path = Path.home()
results_path = os.path.join(home_path, "results/")


def get_exp3_files_with_lastpart(directory):
    """
    Retrieve experiment 3 files from a directory, organized by their parameters.
    This function scans a directory for files containing "exp3" in their name and
    extracts key parameters from the filename to create organized keys.

    Args:
        directory (str): Path to the directory containing experiment 3 files.
    Returns:
        results (dict): A dictionary mapping parameter keys to filenames.
              - For "others" distance types: key format is "distance_seed_nval"
              - For "ours" distance types: key format is "distance_seed_nval_bval"
    """

    results = {}

    for f in os.listdir(directory):

        if "exp3" in f and os.path.isfile(os.path.join(directory, f)):
            name_without_ext = os.path.splitext(f)[0]
            last_part = name_without_ext.split("_")[-1]

            if last_part in DISTANCES["others"]:
                nval = name_without_ext.split("_")[-2]
                seed = name_without_ext.split("_")[-4]
                results[last_part + "_" + seed + "_" + nval] = f
            elif last_part in DISTANCES["ours"]:
                bval = name_without_ext.split("_")[-2]
                nval = name_without_ext.split("_")[-4]
                seed = name_without_ext.split("_")[-6]
                results[last_part + "_" + seed + "_" + nval + "_" + bval] = f

    return results


def get_dist_dict_from_filenames_per_num_ims_per_metric(
    directories,
    wanted_noise_level,
    wanted_N,
    wanted_metric,
    rank_transform_flag=False,
):
    """
    Retrieve distance matrices from files filtered by specified parameters.

    This function loads distance matrices from HDF5 files, filtering them based on
    noise level, number of images, and metric type. It optionally applies transformations
    such as complementing distances (1 - distance) and rank transformation.

    Args:
        directories (dict): Dictionary mapping distance names to file paths containing distance matrices.
        wanted_noise_level (str or None):The desired noise level to filter by. If None, files without noise level
            specification are included.
        wanted_N (str): The desired number of images to filter by (as a string).
        wanted_metric (str): The desired metric type to filter by.
        rank_transform_flag (bool, optional): If True, applies rank transformation to the upper triangular portion of
            distance matrices. Default is False.
    Returns:
        dists (dict):Dictionary mapping distance names to their corresponding distance matrices (numpy arrays).
            Matrices are filtered based on input parameters and may be transformed according
            to the specified flags.

    Notes:
        - Files with seeds "350223263" and "232993452" are excluded from results.
        - For certain distance types (in DISTANCES["others"], excluding "gulp" and "procrustes"),
        the complement transformation (1 - distance) is applied and diagonal is zeroed.
        - Rank transformation converts distances to their rank values across the upper
        triangular portion and mirrors them to create a symmetric matrix.
    """
    dists = {}

    for dist_name in directories:

        properties = dist_name.split("_")

        metric = properties[0]
        seed = properties[1]
        num_ims = properties[2]

        if len(properties) == 4:
            bval = properties[3]
        elif len(properties) == 3:
            bval = None

        if bval == wanted_noise_level or bval == None:
            if num_ims == wanted_N and metric == wanted_metric:
                if (
                    seed != "350223263" and seed != "232993452"
                ):  # These two seeds have problems in their covariance matrices and, therefore, are excluded from the analysis

                    with h5py.File(dists_dir + directories[dist_name], "r") as f:

                        curr_dist = f["dist"][...]

                        if (
                            metric in DISTANCES["others"]
                            and metric != "gulp"
                            and metric != "procrustes"
                        ):
                            curr_dist = 1 - curr_dist
                            np.fill_diagonal(curr_dist, 0.0)

                        if rank_transform_flag:
                            n = curr_dist.shape[0]
                            idx = np.triu_indices(n, 1)
                            ranked = stats.rankdata(curr_dist[idx], method="average")
                            rank_mat = np.zeros((n, n), dtype=ranked.dtype)
                            rank_mat[idx] = ranked
                            rank_mat[(idx[1], idx[0])] = ranked
                            curr_dist = rank_mat

                        dists[dist_name] = curr_dist
                else:
                    continue

            else:
                continue
        else:
            continue

    return dists


def create_sep_lists(dist_dict):
    """
    Extract and organize distance values from a dictionary of distance arrays.

    This function processes a dictionary of distance arrays, extracts the upper triangular
    portions of each 2D array, and organizes the results into separate lists containing
    values, event identifiers, and seed identifiers.

    Args:
        dist_dict (dict): A dictionary where keys are distance names in the format
                          "{distance_type}_{seed}_{num_ims}_{index}" for "ours" distances
                          or "{distance_type}_{seed}_{num_ims}" for "others" distances,
                          and values are 2D numpy arrays of distance values.

    Returns:
        tuple: A tuple containing three lists:
            - event_list (list): Event identifiers corresponding to each distance value,
                                formatted as "{num_ims}_{index}".
            - seed_list (list): Seed identifiers corresponding to each distance value.
            - vals_list (list): Distance values extracted from the upper triangular
                               portion of each distance array.

    Raises:
        KeyError: If DISTANCES global variable is not defined or does not contain
                  "ours" and "others" keys.

    Note:
        The function assumes that distance array keys follow a specific naming convention
        and that DISTANCES is a global dictionary defining valid distance types.
        Only upper triangular portions (excluding diagonal) of distance matrices are extracted.
    """
    vals_list = []
    event_list = []
    seed_list = []

    for dist_name, dist_array in dist_dict.items():

        dict_key_parts = dist_name.split("_")

        if dict_key_parts[0] in DISTANCES["ours"]:
            n = dist_array.shape[0]
            idx = np.triu_indices(n, 1)
            upper_triu_dists = dist_array[idx]

            for i, elements in enumerate(upper_triu_dists):
                vals_list.append(elements)
                event_list.append(dict_key_parts[-2] + "_" + str(i))
                seed_list.append(dict_key_parts[-3])

        elif dict_key_parts[0] in DISTANCES["others"]:
            n = dist_array.shape[0]
            idx = np.triu_indices(n, 1)
            upper_triu_dists = dist_array[idx]

            for i, elements in enumerate(upper_triu_dists):
                vals_list.append(elements)
                event_list.append(dict_key_parts[-1] + "_" + str(i))
                seed_list.append(dict_key_parts[-2])

    return event_list, seed_list, vals_list


def icc_per_num_ims(targets, raters, ratings):
    """
    ICC(2,1): Two-way random effects, consistency, single measure.

    Parameters
    ----------
    targets : array-like, shape (N,)
        List of strings that are the identifiers in the form: <num_ims>_<index_of_dist_element>
    raters : array-like, shape (N,)
        List of strings that correspond to seed numbers: eg. "2548536522"
    ratings : array-like, shape (N,)
        Distance in that element of the array indicated in corresponding target element

    Returns
    -------
    results : dict
        Full set of statistics ready for reporting in a paper.
    """
    ratings = np.asarray(ratings, dtype=np.float64)
    targets = np.asarray(targets)
    raters = np.asarray(raters)

    N = len(ratings)
    grand_mean = ratings.mean()

    _, target_idx = np.unique(targets, return_inverse=True)
    _, rater_idx = np.unique(raters, return_inverse=True)

    n = target_idx.max() + 1
    k = rater_idx.max() + 1

    # counts of each target idx
    row_counts = np.bincount(target_idx, minlength=n)
    # summing the ratings belonging to each target idx (per group sum)
    row_sums = np.bincount(target_idx, weights=ratings, minlength=n)
    # average of rows (average over targets)
    row_means = row_sums / row_counts
    # sum of squares over targets
    SS_rows = k * np.sum((row_means - grand_mean) ** 2)

    # counts of each seed
    col_counts = np.bincount(rater_idx, minlength=k)
    # sum over the seeds
    col_sums = np.bincount(rater_idx, weights=ratings, minlength=k)
    # mean over the seeds
    col_means = col_sums / col_counts
    # sum of squares for the seeds
    SS_cols = n * np.sum((col_means - grand_mean) ** 2)

    # total SS
    SS_total = np.sum((ratings - grand_mean) ** 2)
    # error SS (residual)
    SS_err = SS_total - SS_rows - SS_cols

    # degrees of freedom
    df_rows = n - 1
    df_cols = k - 1
    df_err = (n - 1) * (k - 1)

    # mean squares
    MS_r = SS_rows / df_rows
    MS_c = SS_cols / df_cols
    MS_e = SS_err / df_err

    icc = (MS_r - MS_e) / (MS_r + (k - 1) * MS_e)

    results = {
        "icc": icc,
        "df_targets": df_rows,
        "df_raters": df_cols,
        "df_error": df_err,
        "MS_targets": MS_r,
        "MS_raters": MS_c,
        "MS_error": MS_e,
    }

    return results


dists_dir = os.path.join(results_path, "dists/merged_dists/exp_3/")
directories = get_exp3_files_with_lastpart(dists_dir)

wanted_metric_list = [
    "wasserstein",
    "jsd",
    "tvd",
    "hellinger",
    "kldiv",
    "bhattacharyya",
    "jaccard",
    "distcorr",
    "gulp",
    "cka",
    "rsarank",
    "nbs",
]
wanted_noise_level_list = ["20", "100"]
rank_transform_flag_list = [False, True]
wanted_N_list = ["50", "100", "200", "500", "1000"]

for metric_name in tqdm(wanted_metric_list, desc="Metrics:"):

    if metric_name in DISTANCES["ours"]:

        for rank_transform_flag in rank_transform_flag_list:
            for wanted_noise_level in wanted_noise_level_list:
                all_dicts_per_metric = {}
                for wanted_N in wanted_N_list:
                    dist_dict = get_dist_dict_from_filenames_per_num_ims_per_metric(
                        directories,
                        wanted_noise_level=wanted_noise_level,
                        wanted_N=wanted_N,
                        wanted_metric=metric_name,
                        rank_transform_flag=rank_transform_flag,
                    )
                    print(
                        f"Now calculating for Noise Level {wanted_noise_level} and number of images {wanted_N} for the metric {metric_name}"
                    )
                    targets, raters, ratings = create_sep_lists(dist_dict)

                    icc_results = icc_per_num_ims(targets, raters, ratings)

                    if rank_transform_flag:
                        icc_filename = (
                            os.path.join(
                                results_path,
                                "icc_scores/ranked/",
                            )
                            + metric_name
                            + "_"
                            + wanted_noise_level
                            + "_num_ims_"
                            + wanted_N
                            + "_icc_ranked.pkl"
                        )

                    else:
                        icc_filename = (
                            os.path.join(
                                results_path,
                                "icc_scores/",
                            )
                            + metric_name
                            + "_"
                            + wanted_noise_level
                            + "_num_ims_"
                            + wanted_N
                            + "_icc.pkl"
                        )

                    with open(
                        icc_filename,
                        "wb",
                    ) as f:
                        pickle.dump(icc_results, f, pickle.HIGHEST_PROTOCOL)

                    print(f"File saved at {icc_filename}")

    elif metric_name in DISTANCES["others"]:

        all_dicts_per_metric = {}

        for rank_transform_flag in rank_transform_flag_list:
            for wanted_N in wanted_N_list:

                dist_dict = get_dist_dict_from_filenames_per_num_ims_per_metric(
                    directories,
                    wanted_noise_level=None,
                    wanted_N=wanted_N,
                    wanted_metric=metric_name,
                    rank_transform_flag=rank_transform_flag,
                )
                print(
                    f"Now calculating for number of images {wanted_N} for the metric {metric_name}"
                )
                targets, raters, ratings = create_sep_lists(dist_dict)

                icc_results = icc_per_num_ims(targets, raters, ratings)

                if rank_transform_flag:
                    icc_filename = (
                        os.path.join(
                            results_path,
                            "icc_scores/ranked/",
                        )
                        + metric_name
                        + "_num_ims_"
                        + wanted_N
                        + "_icc_ranked.pkl"
                    )
                else:
                    icc_filename = (
                        os.path.join(results_path, "icc_scores/")
                        + metric_name
                        + "_num_ims_"
                        + wanted_N
                        + "_icc.pkl"
                    )

                with open(
                    icc_filename,
                    "wb",
                ) as f:
                    pickle.dump(icc_results, f, pickle.HIGHEST_PROTOCOL)

                print(f"File saved at {icc_filename}")
