import os
import pickle
import numpy as np
from pathlib import Path
from BayesCompare.distances import DISTANCES
import itertools
from scipy.stats import wilcoxon
import math
from matplotlib import pyplot as plt
from EvaluateBayesComp.system_dirs import get_dirs
from statsmodels.stats.multitest import multipletests
from plot_style import (
    apply_style,
    get_fig,
    PALETTE,
)

DIRS = get_dirs()
home_path = Path.home()

ss_files_saving_path = os.path.join(home_path, "results/exp1_statistics/")
figure_saving_path = os.path.join(home_path, "figures/")


def load_all_ss_files(directory, wanted_bval):
    results = {}
    for f in os.listdir(directory):
        name_without_ext = os.path.splitext(f)[0]
        dist_name = name_without_ext.split("_")[0]

        with open(directory + f, "rb") as openfile:
            ss_list = pickle.load(openfile)

        if dist_name in DISTANCES["others"]:
            results[dist_name] = ss_list
        elif dist_name in DISTANCES["ours"]:
            bval = name_without_ext.split("_")[1]
            if bval == wanted_bval:
                results[dist_name + "_" + bval] = ss_list

    return results


def plot_avg_plots(
    ss_files, significance, wanted_noise, figure_saving_dir, labels_list
):
    overall_dict = {}
    for dist_name, means_list in ss_files.items():
        total_mean = np.mean(list(means_list.values()))
        total_var = np.var(list(means_list.values()))
        overall_dict[dist_name] = [total_mean, total_var]

    DOT_COLORS = "#185FA5"
    ERR_COLOR = "black"

    sorted_items = sorted(overall_dict.items(), key=lambda x: x[1][0], reverse=True)
    names = [k for k, _ in sorted_items]
    means = [v[0] for _, v in sorted_items]
    stds = [math.sqrt(v[1]) for _, v in sorted_items]
    n = len(names)

    apply_style()
    fig, ax = get_fig()
    x_pos = list(range(n))

    ax.errorbar(
        x_pos,
        means,
        yerr=stds,
        fmt="none",
        ecolor=ERR_COLOR,
        elinewidth=2,
        capsize=12,
        capthick=2,
        zorder=2,
    )
    ax.scatter(
        x_pos,
        means,
        color=DOT_COLORS,
        s=60,
        zorder=3,
        linewidths=1.5,
    )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels_list, ha="center", fontsize=10)
    ax.set_xlim(-0.6, n - 0.4)
    ax.set_ylim(top=0.99, bottom=0.92)
    ax.tick_params(axis="y", labelsize=10)
    ax.set_ylabel("Average\n Silhouette Score", fontsize=10)
    ax.yaxis.grid(True, linestyle="--", linewidth=0.6, alpha=0.4, zorder=0)
    ax.set_axisbelow(True)

    plt.tight_layout()

    plt.savefig(
        figure_saving_dir
        + "mean_ss_"
        + wanted_noise
        + "_Fig12_exp1_statistics_ranked.svg",
    )


wanted_noise_level_list = ["100"]
labels_list = [
    "Jaccard",
    "TVD",
    "Helli.",
    "Bhatta.",
    "JSD",
    "KL\nDiv.",
    "RSA",
    "Wasser.",
    "CKA\n(Unb.)",
    "CKA",
    "Dist.\nCorr.",
    "NBS",
    "GULP",
]

for wanted_noise_level in wanted_noise_level_list:
    ss_files = load_all_ss_files(ss_files_saving_path, wanted_noise_level)

    aligned_data = {
        elem: np.array(list(inner.values()), dtype=float)
        for elem, inner in ss_files.items()
    }

    pairs = []
    pvals = []

    average_ss_vals = {}
    for metricname in list(aligned_data.keys()):
        average_ss_vals[metricname] = np.mean(aligned_data[metricname])

    for a, b in itertools.combinations(aligned_data.keys(), 2):
        x = aligned_data[a]
        y = aligned_data[b]

        stat, p = wilcoxon(x, y, alternative="two-sided", zero_method="wilcox")

        pairs.append((a, b))
        pvals.append(p)

    reject, pvals_corr, _, _ = multipletests(pvals, method="bonferroni")

    results = [
        {
            "meas_1": a,
            "meas_2": b,
            "p_raw": p_raw,
            "p_fdr": p_corr,
            "significant": sig,
        }
        for (a, b), p_raw, p_corr, sig in zip(pairs, pvals, pvals_corr, reject)
    ]

    significance = [(a, b, sig) for (a, b), sig in zip(pairs, reject)]

    plot_avg_plots(
        ss_files, significance, wanted_noise_level, figure_saving_path, labels_list
    )
