import os
import h5py
import numpy as np
import pandas as pd
import seaborn as sns
from pathlib import Path
import scipy.stats as stats
import matplotlib.pyplot as plt
from EvaluateBayesComp.system_dirs import get_dirs
from BayesCompare.distances import DISTANCES

DIRS = get_dirs()
home_path = Path.home()

dists_path = os.path.join(DIRS["dist_path"], "exp1/")
figure_saving_path = os.path.join(home_path, "figures/")

nn_model_names = [
    "ResNet 50",
    "ViT-B/16",
    "Swin\nTiny",
    "Swin V2\nSmall",
    "ConvNeXt\nTiny",
    "EfficientNet V2\nSmall",
]


def get_exp1_files_with_lastpart(directory):
    results = {}

    for f in os.listdir(directory):
        if "exp1" in f and os.path.isfile(os.path.join(directory, f)):
            name_without_ext = os.path.splitext(f)[0]
            last_part = name_without_ext.split("_")[-1]

            if last_part in DISTANCES["others"]:
                results[last_part] = f
            elif last_part in DISTANCES["ours"]:
                bval = name_without_ext.split("_")[-2]
                results[last_part + "_" + bval] = f

    return results


def get_sublist_of_dists(dist_dict, wanted_list, noise_level):
    wanted_w_noise = []
    for wanted_element in wanted_list:
        if wanted_element in DISTANCES["ours"]:
            wanted_w_noise.append(wanted_element + "_" + noise_level)
        else:
            wanted_w_noise.append(wanted_element)

    sublist = {}
    for dist_name in dist_dict:
        if dist_name in wanted_w_noise:
            sublist[dist_name] = dist_dict[dist_name]

    sorted_sublist = {k: sublist[k] for k in wanted_w_noise if k in sublist}

    return sorted_sublist


def spearman_rho_a(ranked_d1, ranked_d2):
    ranked_d1 = ranked_d1 - np.mean(ranked_d1)
    ranked_d2 = ranked_d2 - np.mean(ranked_d2)
    n = ranked_d1.shape[0]
    rho_a = np.sum(ranked_d1 * ranked_d2) / (n**3 - n) * 12

    return rho_a


def pairwise_rank_corr(ranked_dists_dict):
    keys = list(ranked_dists_dict.keys())
    n = len(keys)
    mat = np.zeros((n, n))

    for i in range(n):
        for j in range(i, n):
            val = spearman_rho_a(ranked_dists_dict[keys[i]], ranked_dists_dict[keys[j]])
            mat[i, j] = val
            mat[j, i] = val

    corrected_keys = []
    for key in keys:
        split_key = key.split("_")
        if len(split_key) > 1:
            key = split_key[0]
        corrected_keys.append(key)

    return corrected_keys, mat


def plot_df_conf_mtx(df, fig_saving_dir, labels_list):
    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(
        df,
        annot=True,
        annot_kws={"fontsize": 14},
        fmt=".2f",
        xticklabels=labels_list,
        yticklabels=labels_list,
        vmin=0,
        vmax=1,
        cmap="Blues",
        square=True,
    )
    ax.tick_params(axis="both", labelsize=16)
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=16)
    plt.tight_layout()
    plt.savefig(
        fig_saving_dir + "/metric_similarity_mtx_bval_" + noise_level + "_Fig8.svg",
        dpi=800,
    )
    plt.close()


noise_levels = ["20"]
wanted_list = [
    "wasserstein",
    "jsd",
    "tvd",
    "hellinger",
    "bhattacharyya",
    "kldiv",
    "rsarank",
    "nbs",
    "unbiasedcka",
    "cka",
    "distcorr",
    "jaccard",
    "gulp",
]

labels_list = [
    "Wasser.",
    "JSD",
    "TVD",
    "Helli.",
    "Bhatta.",
    "KL\nDiv.",
    "RSA",
    "NBS",
    "CKA\n(Unb.)",
    "CKA",
    "Dist.\nCorr.",
    "Jaccard",
    "GULP",
]
directories = get_exp1_files_with_lastpart(dists_path)
ranked_dists = {}

for dist_name in directories:

    with h5py.File(dists_path + directories[dist_name], "r") as f:
        curr_dist = f["dist"][...]
        if (
            dist_name in DISTANCES["others"]
            and dist_name != "gulp"
            and dist_name != "procrustes"
        ):
            curr_dist = 1 - curr_dist
            np.fill_diagonal(curr_dist, 0.0)

        n = curr_dist.shape[0]
        idx = np.triu_indices(n, 1)
        ranked = stats.rankdata(curr_dist[idx], method="average")

        ranked_dists[dist_name] = ranked

for noise_level in noise_levels:
    sublist = get_sublist_of_dists(
        ranked_dists,
        wanted_list=wanted_list,
        noise_level=noise_level,
    )

    keys, mat = pairwise_rank_corr(sublist)
    df = pd.DataFrame(mat, index=keys, columns=keys)
    plot_df_conf_mtx(df, figure_saving_path, labels_list)
