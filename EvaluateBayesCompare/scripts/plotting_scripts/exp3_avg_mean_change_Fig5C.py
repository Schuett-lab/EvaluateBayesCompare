import os
import h5py
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from EvaluateBayesComp.system_dirs import get_dirs
from BayesCompare.distances import DISTANCES
from plot_style import (
    apply_style,
    get_fig,
    PALETTE,
)

DIRS = get_dirs()
home_path = Path.home()

dists_path = os.path.join(DIRS["dist_path"], "exp3/")
figure_saving_path = os.path.join(home_path, "figures/")


def get_exp3_files_with_lastpart(directory):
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
    directories, wanted_noise_level, wanted_N, wanted_metric
):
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
                if seed != "350223263" and seed != "232993452":
                    with h5py.File(dists_path + directories[dist_name], "r") as f:
                        curr_dist = f["dist"][...]

                        if (
                            metric in DISTANCES["others"]
                            and metric != "gulp"
                            and metric != "procrustes"
                        ):
                            curr_dist = 1 - curr_dist
                            np.fill_diagonal(curr_dist, 0.0)

                        dists[dist_name] = curr_dist
                else:
                    continue

            else:
                continue
        else:
            continue

    return dists


def get_avg_var_matrices(dist_dict):
    sum_array = []
    for dist_array in dist_dict.values():
        sum_array.append(dist_array)

    sum_array_np = np.array(sum_array)
    avg_array = sum_array_np.mean(axis=0)
    var_array = sum_array_np.var(axis=0)

    return avg_array, var_array


def plot_mean_vars(
    per_metric_mean_var_dict,
    wanted_noise_level,
    num_ims_names,
    saving_dir,
    operation,
):
    tick_positions = np.arange(1, 16, 3)
    apply_style()

    fig, ax = get_fig(width=3, height=3)

    for i, (metric_name, mean_vars) in enumerate(per_metric_mean_var_dict.items()):
        if operation == "subtraction":
            plotted_vals = mean_vars - mean_vars[0]
        elif operation == "division":
            plotted_vals = mean_vars / mean_vars[0]

        plt.plot(
            tick_positions,
            plotted_vals,
            alpha=0.8,
            label=metric_name.split("_")[0],
            marker="o",
            linewidth=1.5,
            color=PALETTE[i],
        )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.4)
    ax.set_axisbelow(True)
    plt.xlabel("Number of Images")
    plt.xticks(tick_positions, num_ims_names)
    plt.yticks(np.arange(0, 10, 1), ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"])
    plt.ylim(bottom=0)
    plt.ylabel("Average Mean Ratio")
    plt.savefig(
        saving_dir
        + "/mean_mean_change_"
        + wanted_noise_level
        + "_exp2_ratio_Fig5C.svg",
        dpi=800,
    )
    plt.close()


directories = get_exp3_files_with_lastpart(dists_path)
wanted_metric_list = [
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
wanted_noise_level_list = ["100"]
wanted_N_list = ["50", "100", "200", "500", "1000"]
operation_names = ["division"]

for wanted_noise_level in wanted_noise_level_list:
    per_metric_mean_mean = {}
    percent_mean_changes = {}
    for metric_name in wanted_metric_list:
        mean_means = []
        for wanted_N in wanted_N_list:
            dist_dict = get_dist_dict_from_filenames_per_num_ims_per_metric(
                directories,
                wanted_noise_level=wanted_noise_level,
                wanted_N=wanted_N,
                wanted_metric=metric_name,
            )
            avg_mtx, var_mtx = get_avg_var_matrices(dist_dict)

            mean_means.append(avg_mtx.mean())
        per_metric_mean_mean[metric_name] = mean_means
        percent_mean_changes[metric_name] = (
            (mean_means[4] - mean_means[0]) / mean_means[0] * 100
        )

    for operation_name in operation_names:
        plot_mean_vars(
            per_metric_mean_mean,
            num_ims_names=wanted_N_list,
            saving_dir=figure_saving_path,
            wanted_noise_level=wanted_noise_level,
            operation=operation_name,
        )
