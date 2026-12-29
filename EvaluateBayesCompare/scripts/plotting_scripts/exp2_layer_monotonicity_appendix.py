import os
import h5py
import numpy as np
from pathlib import Path
import scipy.stats as stats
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

dists_path = os.path.join(DIRS["dist_path"], "exp1/")
figure_saving_path = os.path.join(home_path, "figures/")

num_layers_per_model = [16, 12, 13, 24, 18, 40]
per_model_blocks = [5 * num_layer for num_layer in num_layers_per_model]


def all_6x6_models_grid(dist_mtx, model_block_boundaries):
    cuts = np.cumsum([0] + list(model_block_boundaries))
    blocks = []
    for i in range(len(model_block_boundaries)):
        r0, r1 = cuts[i], cuts[i + 1]
        for j in range(len(model_block_boundaries)):
            c0, c1 = cuts[j], cuts[j + 1]
            blocks.append((i, j, dist_mtx[r0:r1, c0:c1].copy()))

    return blocks


def only_diag_blocks_grid_5x5(B: np.ndarray, g: int = 5):
    r, c = B.shape
    rr = r // g
    cc = c // g
    out = []

    for p in range(g):
        r0, r1 = p * rr, (p + 1) * rr
        for q in range(g):
            if p == q:
                c0, c1 = q * cc, (q + 1) * cc
                out.append((p, q, B[r0:r1, c0:c1].copy()))

    return out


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


def exp2_analysis_avged(dist_dict, saving_dir, per_model_blocks):
    results_per_dist = {}
    all_pvals = []
    for dist_name in dist_dict:
        results = []
        results_pvals = []

        subblocks_w_idx = all_6x6_models_grid(dist_dict[dist_name], per_model_blocks)
        subblocks = [subblck[2] for subblck in subblocks_w_idx]

        for i, subblock in enumerate(subblocks):
            if subblocks_w_idx[i][1] == subblocks_w_idx[i][0]:
                subsubblocks_w_idx = only_diag_blocks_grid_5x5(subblock)
                subsubblocks = [subsubblck[2] for subsubblck in subsubblocks_w_idx]
                subsubblocks_np = np.array(subsubblocks)
                avged_subsubblocks = np.mean(subsubblocks_np, axis=0)

                n = avged_subsubblocks.shape[0]
                idx = np.triu_indices(n, 1)
                hierarchy_mtx = np.abs(np.arange(n)[:, None] - np.arange(n))

                res = stats.kendalltau(avged_subsubblocks[idx], hierarchy_mtx[idx])
                results.append(res.statistic)
                results_pvals.append(res.pvalue)
        all_pvals.append(results_pvals)
        results_per_dist[dist_name] = results

    return results_per_dist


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


def exp2_bar_graph(
    values,
    wanted_measures_list,
    wanted_noise_level,
    nn_model_names,
    saving_dir,
    labels_list,
):

    values = np.array(values)

    n_groups = len(nn_model_names)
    n_bars = 13

    if values.shape != (n_groups, n_bars):
        raise ValueError(f"values must have shape ({n_groups}, {n_bars})")

    x = np.arange(n_groups)

    total_group_width = 0.8
    bar_width = total_group_width / n_bars

    apply_style()

    fig, ax = get_fig(width=6.5, height=3.0)

    for i in range(n_bars):
        offset = (i - (n_bars - 1) / 2) * bar_width
        ax.bar(
            x + offset,
            values[:, i],
            width=bar_width,
            color=PALETTE[i],
            edgecolor="black",
            linewidth=0.5,
            label=labels_list[i],
            zorder=3,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(nn_model_names)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Kendall's Tau")
    ax.set_xlabel("Models")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.4, zorder=0)

    plt.tight_layout()
    plt.savefig(
        saving_dir
        + "layer_monotonicity_bval_"
        + wanted_noise_level
        + "_exp2_Fig13.svg",
        dpi=800,
    )
    plt.close()


directories = get_exp1_files_with_lastpart(dists_path)

dists = {}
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
    "Wasserstein",
    "JSD",
    "TVD",
    "Hellinger",
    "Bhattacharyya",
    "KL Divergence",
    "RSA",
    "NBS",
    "CKA (Unb.)",
    "CKA",
    "Distance\nCorrelation",
    "Jaccard",
    "GULP",
]
noise_levels = ["500"]
nn_model_names = [
    "ResNet50",
    "ViT-B/16",
    "Swin\nTiny",
    "Swin V2\nSmall",
    "ConvNeXt\nTiny",
    "EfficientNet V2\nSmall",
]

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

        dists[dist_name] = curr_dist

all_results = exp2_analysis_avged(
    dists, saving_dir=figure_saving_path, per_model_blocks=per_model_blocks
)

for noise_level in noise_levels:
    sublist = get_sublist_of_dists(
        all_results,
        wanted_list=wanted_list,
        noise_level=noise_level,
    )

    avg_taus = {}
    for name in list(sublist.keys()):
        avg_taus[name] = np.mean(sublist[name])

    all_items = np.array([list_item for list_item in sublist.values()]).T

    exp2_bar_graph(
        all_items,
        wanted_list,
        noise_level,
        nn_model_names,
        figure_saving_path,
        labels_list,
    )
