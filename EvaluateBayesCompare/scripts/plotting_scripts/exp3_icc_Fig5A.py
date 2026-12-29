import os
import pickle
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from BayesCompare.distances import DISTANCES
from plot_style import (
    apply_style,
    get_fig,
    PALETTE,
)

home_path = Path.home()
iccs_dir = os.path.join(home_path, "results/icc_scores/")
figure_saving_path = os.path.join(home_path, "figures/")


def icc_line_plotting(
    icc_list, metric_names, num_ims, noise_level, rank_trasform_bool, saving_dir
):
    apply_style()
    fig, ax = get_fig(width=3.5, height=3.5)
    tick_positions = np.arange(1, 15, 3)

    for i, icc_scores in enumerate(icc_list):
        plt.plot(
            tick_positions,
            icc_scores,
            alpha=1,
            label=metric_names[i],
            marker="o",
            markersize=3.5,
            linewidth=1.8,
            color=PALETTE[i],
        )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.4)
    ax.set_axisbelow(True)
    # ax.set_ylim(top=1.002, bottom=0.9)
    ax.set_ylim(top=1.002, bottom=0.88)
    ax.set_xlim(right=13.5)
    plt.xlabel("Number of Images")
    plt.xticks(tick_positions, num_ims)
    plt.ylabel("ICC")
    plt.subplots_adjust(bottom=0.28)
    if rank_trasform_bool:
        fig_name = saving_dir + "icc_scores_bval_" + noise_level + "_exp2_ranked.svg"
    else:
        fig_name = saving_dir + "icc_scores_bval_" + noise_level + "_exp2.svg"
    plt.savefig(fig_name)
    plt.close()


def icc_line_plotting_zoomedin(
    icc_list, metric_names, num_ims, noise_level, rank_trasform_bool, saving_dir
):
    apply_style()
    fig, ax = get_fig(width=2.5, height=2.5)
    tick_positions = np.arange(1, 15, 3)
    for i, icc_scores in enumerate(icc_list):
        plt.plot(
            tick_positions,
            icc_scores,
            alpha=1,
            label=metric_names[i],
            marker="o",
            markersize=3.5,
            linewidth=1.8,
            color=PALETTE[i],
        )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.4)
    ax.set_axisbelow(True)
    ax.set_ylim(top=1.00, bottom=0.996)
    ax.set_xlim(right=13.5)
    plt.xlabel("Number of Images")
    plt.xticks(tick_positions, num_ims)
    plt.ylabel("ICC")
    plt.subplots_adjust(bottom=0.28)
    if rank_trasform_bool:
        fig_name = (
            saving_dir + "icc_scores_bval_" + noise_level + "_exp2_rankedzoomedin.svg"
        )
    else:
        fig_name = saving_dir + "icc_scores_bval_" + noise_level + "_exp2zoomedin.svg"
    plt.savefig(fig_name)
    plt.close()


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
labels_list = [
    "Wasser.",
    "JSD",
    "TVD",
    "Helli.",
    "Bhatta.",
    "KL\nDiv.",
    "RSA",
    "NBS",
    "CKA\nUnb.",
    "CKA",
    "Dist.\nCorr.",
    "Jaccard",
    "GULP",
]
wanted_noise_level_list = ["100"]
wanted_N_list = ["50", "100", "200", "500", "1000"]
rank_transform_flag_list = [True, False]
for rank_transform_flag in rank_transform_flag_list:
    for wanted_noise_level in wanted_noise_level_list:
        all_iccs = []
        for metric_name in wanted_metric_list:
            per_metric = []
            for wanted_N in wanted_N_list:
                if metric_name in DISTANCES["ours"]:

                    if rank_transform_flag:
                        with open(
                            os.path.join(iccs_dir, "ranked/")
                            + metric_name
                            + "_"
                            + wanted_noise_level
                            + "_num_ims_"
                            + wanted_N
                            + "_icc_ranked.pkl",
                            "rb",
                        ) as f:
                            icc_results = pickle.load(f)
                        per_metric.append(icc_results["icc"])

                    else:
                        with open(
                            iccs_dir
                            + metric_name
                            + "_"
                            + wanted_noise_level
                            + "_num_ims_"
                            + wanted_N
                            + "_icc.pkl",
                            "rb",
                        ) as f:
                            icc_results = pickle.load(f)
                        per_metric.append(icc_results["icc"])

                elif metric_name in DISTANCES["others"]:

                    if rank_transform_flag:
                        with open(
                            os.path.join(iccs_dir, "ranked/")
                            + metric_name
                            + "_num_ims_"
                            + wanted_N
                            + "_icc_ranked.pkl",
                            "rb",
                        ) as f:
                            icc_results = pickle.load(f)
                        per_metric.append(icc_results["icc"])
                    else:
                        with open(
                            iccs_dir
                            + metric_name
                            + "_num_ims_"
                            + wanted_N
                            + "_icc.pkl",
                            "rb",
                        ) as f:
                            icc_results = pickle.load(f)
                        per_metric.append(icc_results["icc"])

            all_iccs.append(per_metric)

        avg_iccs = {}
        for idx, distname in enumerate(wanted_metric_list):
            avg_iccs[distname] = np.mean(all_iccs[idx])

        icc_line_plotting(
            icc_list=all_iccs,
            metric_names=labels_list,
            num_ims=wanted_N_list,
            noise_level=wanted_noise_level,
            rank_trasform_bool=rank_transform_flag,
            saving_dir=figure_saving_path,
        )

        icc_line_plotting_zoomedin(
            icc_list=all_iccs,
            metric_names=labels_list,
            num_ims=wanted_N_list,
            noise_level=wanted_noise_level,
            rank_trasform_bool=rank_transform_flag,
            saving_dir=figure_saving_path,
        )
