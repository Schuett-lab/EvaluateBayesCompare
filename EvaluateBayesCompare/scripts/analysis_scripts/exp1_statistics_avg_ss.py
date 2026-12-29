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
ss_files_saving_path = os.path.join(home_path, "results/exp1_statistics/")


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

        if "exp2" in f and os.path.isfile(os.path.join(directory, f)):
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
                if (  # These two seeds have problems in their covariance matrices and, therefore, are excluded from the analysis
                    seed != "350223263" and seed != "232993452"
                ):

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


def all_6x6_models_grid(dist_mtx, model_block_boundaries):
    cuts = np.cumsum([0] + list(model_block_boundaries))
    blocks = []
    for i in range(len(model_block_boundaries)):
        r0, r1 = cuts[i], cuts[i + 1]
        for j in range(len(model_block_boundaries)):
            c0, c1 = cuts[j], cuts[j + 1]
            blocks.append((i, j, dist_mtx[r0:r1, c0:c1].copy()))

    return blocks


def all_5x5_grid(B: np.ndarray, g: int = 5, wo_diag=True):
    r, c = B.shape
    rr = r // g
    cc = c // g
    out = []
    for p in range(g):
        r0, r1 = p * rr, (p + 1) * rr
        for q in range(g):
            c0, c1 = q * cc, (q + 1) * cc
            if wo_diag:
                if p == q:
                    continue
                else:
                    out.append((p, q, B[r0:r1, c0:c1].copy()))
            elif not (wo_diag):
                out.append((p, q, B[r0:r1, c0:c1].copy()))

    return out


def get_diags_off_diags_sums(off_diag_blocks):
    a_i = []
    b_i = []
    for off_diag_block in off_diag_blocks:
        diags = np.diag(off_diag_block)

        mask = ~np.eye(off_diag_block.shape[0], dtype=bool)
        off_diags = off_diag_block[mask].reshape(
            off_diag_block.shape[0], off_diag_block.shape[0] - 1
        )

        a_i.append(diags)
        b_i.append(off_diags.sum(axis=1))

    # for each model subblock, there are 20 subsubblocks.
    # Hence the resulting array is of size 20x(num layers in a model)
    # We sum over these 20 instances.
    a_i = np.array(a_i).sum(axis=0)
    b_i = np.array(b_i).sum(axis=0)

    return a_i, b_i


def per_model_sum_ss(a_i_sum, diag_blocks_b_i_sum, off_diag_blocks_b_i_sum_w_idx):
    num_models = 6
    model_ss = []
    for i in range(num_models):
        mean_a_i = a_i_sum[i] / 20
        off_diag_sum = np.zeros_like(off_diag_blocks_b_i_sum_w_idx[i * 5][2])
        for j in range(len(off_diag_blocks_b_i_sum_w_idx)):
            if off_diag_blocks_b_i_sum_w_idx[j][0] == i:
                off_diag_sum += off_diag_blocks_b_i_sum_w_idx[j][2]
        mean_b_i = (diag_blocks_b_i_sum[i] + off_diag_sum) / 611

        model_ss.append(
            (mean_b_i - mean_a_i)
            / np.max(
                np.concatenate((mean_b_i[:, None], mean_a_i[:, None]), axis=-1), axis=-1
            )
        )
    return model_ss


def compute_avg_ss(
    dist_dict,
    per_model_blocks,
):
    avg_ss_per_metric = {}

    for dist_name in dist_dict:
        a_i_sum = []
        diag_blocks_b_i_sum = []
        off_diag_blocks_b_i_sum = []
        off_diag_blocks_b_i_sum_w_idx = []

        subblocks_w_idx = all_6x6_models_grid(dist_dict[dist_name], per_model_blocks)
        subblocks = [subblck[2] for subblck in subblocks_w_idx]

        for i, subblock in enumerate(subblocks):
            if subblocks_w_idx[i][1] == subblocks_w_idx[i][0]:

                subsubblocks_w_idx = all_5x5_grid(subblock)
                subsubblocks = [subsubblck[2] for subsubblck in subsubblocks_w_idx]

                diags, off_diags = get_diags_off_diags_sums(subsubblocks)

                a_i_sum.append(diags)
                diag_blocks_b_i_sum.append(off_diags)
            else:
                subsubblocks_w_idx = all_5x5_grid(subblock)
                subsubblocks = [subsubblck[2] for subsubblck in subsubblocks_w_idx]
                subsubblocks_np = np.array(subsubblocks)
                sum_over_instances = subsubblocks_np.sum(axis=0)
                sum_over_second_dim = sum_over_instances.sum(axis=1)
                off_diag_blocks_b_i_sum.append(sum_over_second_dim)
                off_diag_blocks_b_i_sum_w_idx.append(
                    [subblocks_w_idx[i][0], subblocks_w_idx[i][1], sum_over_second_dim]
                )

        per_model_ss_list = per_model_sum_ss(
            a_i_sum, diag_blocks_b_i_sum, off_diag_blocks_b_i_sum_w_idx
        )
        all_layers_models_sum = 0
        for model_ss_list in per_model_ss_list:
            all_layers_models_sum += np.sum(model_ss_list)
        seed = dist_name.split("_")[1]
        avg_ss_per_metric[seed] = all_layers_models_sum / 123

    return avg_ss_per_metric


dists_dir = os.path.join(results_path, "dists/no_mean_removal/merged_dists/exp2/")
directories = get_exp3_files_with_lastpart(dists_dir)
num_layers_per_model = [16, 12, 13, 24, 18, 40]
per_model_blocks = [5 * num_layer for num_layer in num_layers_per_model]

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
    "unbiasedcka",
    "rsarank",
    "nbs",
]
wanted_noise_level_list = ["20", "100"]
rank_transform_flag_list = [False, True]
wanted_N_list = ["1000"]

for metric_name in tqdm(wanted_metric_list, desc="Metrics"):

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
                        f"Now calculating for Noise Level {wanted_noise_level} and for the metric {metric_name}"
                    )

                    ss_list = compute_avg_ss(
                        dist_dict,
                        per_model_blocks,
                    )

                    sorted_ss_list = dict(
                        sorted(ss_list.items(), key=lambda x: int(x[0]))
                    )

                    if rank_transform_flag:
                        ss_results_filename = (
                            ss_files_saving_path
                            + "/ranked/"
                            + metric_name
                            + "_"
                            + wanted_noise_level
                            + "_ranked_avg_ss_exp1_statistics.pkl"
                        )
                    else:
                        ss_results_filename = (
                            ss_files_saving_path
                            + "/unranked/"
                            + metric_name
                            + "_"
                            + wanted_noise_level
                            + "_avg_ss_exp1_statistics.pkl"
                        )

                    with open(
                        ss_results_filename,
                        "wb",
                    ) as f:
                        pickle.dump(sorted_ss_list, f, pickle.HIGHEST_PROTOCOL)

                    print(f"File saved at {ss_results_filename}")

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
                print(f"Now calculating for the metric {metric_name}")

                ss_list = compute_avg_ss(
                    dist_dict,
                    per_model_blocks,
                )

                sorted_ss_list = dict(sorted(ss_list.items(), key=lambda x: int(x[0])))

                if rank_transform_flag:
                    ss_results_filename = (
                        ss_files_saving_path
                        + metric_name
                        + "_ranked_avg_ss_exp1_statistics.pkl"
                    )
                else:
                    ss_results_filename = (
                        ss_files_saving_path
                        + metric_name
                        + "_avg_ss_exp1_statistics.pkl"
                    )

                with open(
                    ss_results_filename,
                    "wb",
                ) as f:
                    pickle.dump(sorted_ss_list, f, pickle.HIGHEST_PROTOCOL)

                print(f"File saved at {ss_results_filename}")
