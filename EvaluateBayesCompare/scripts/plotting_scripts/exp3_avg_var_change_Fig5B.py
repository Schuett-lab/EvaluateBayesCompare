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
):
    tick_positions = [50, 100, 200, 500, 1000]
    apply_style()
    fig, ax = get_fig(width=3.5, height=3.5)

    for i, (metric_name, mean_vars) in enumerate(per_metric_mean_var_dict.items()):

        plotted_vals = mean_vars / mean_vars[0]

        plt.plot(
            tick_positions,
            plotted_vals,
            alpha=0.7,
            label=metric_name.split("_")[0],
            marker="o",
            linewidth=1.5,
            color=PALETTE[i],
        )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.set_xscale("log")
    ax.set_yscale("log")

    # Calculate log-range ratio and set aspect
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    log_width = np.log10(xlim[1]) - np.log10(xlim[0])
    log_height = np.log10(ylim[1]) - np.log10(ylim[0])

    aspect_ratio = log_width / log_height
    ax.set_aspect(aspect_ratio, adjustable="box")

    # Optionally, make the figure square in pixel/aspect as well
    fig = plt.gcf()
    fig.set_size_inches(3, 3)

    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.4)
    ax.set_axisbelow(True)
    plt.xlabel("Number of Images")
    plt.xticks(tick_positions, num_ims_names)
    plt.ylabel("Average Variance Ratio")

    plt.savefig(
        saving_dir
        + "/mean_var_change_"
        + wanted_noise_level
        + "_loglog_exp3_ratio.svg",
        dpi=400,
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

for wanted_noise_level in wanted_noise_level_list:
    per_metric_mean_var = {}
    percent_var_changes = {}
    for metric_name in wanted_metric_list:
        mean_variances = []
        for wanted_N in wanted_N_list:
            dist_dict = get_dist_dict_from_filenames_per_num_ims_per_metric(
                directories,
                wanted_noise_level=wanted_noise_level,
                wanted_N=wanted_N,
                wanted_metric=metric_name,
            )
            avg_mtx, var_mtx = get_avg_var_matrices(dist_dict)

            mean_variances.append(var_mtx.mean())
        per_metric_mean_var[metric_name] = mean_variances
        percent_var_changes[metric_name] = (
            (mean_variances[4] - mean_variances[0]) / mean_variances[0] * 100
        )
    plot_mean_vars(
        per_metric_mean_var,
        num_ims_names=wanted_N_list,
        saving_dir=figure_saving_path,
        wanted_noise_level=wanted_noise_level,
    )
