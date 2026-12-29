import os
import h5py
import numpy as np
import pandas as pd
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

dists_path = os.path.join(DIRS["dist_path"], "exp1/")
figure_saving_path = os.path.join(home_path, "figures/")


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


def per_model_ss(a_i_sum, diag_blocks_b_i_sum, off_diag_blocks_b_i_sum_w_idx):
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


def plot_vertical_hists_per_metric(
    list_of_arrlists,
    saving_dir,
    labels_list,
):
    ss_vals_per_measure = [np.concatenate(meas_arr) for meas_arr in list_of_arrlists]
    df = pd.DataFrame(
        {"Measures": labels_list, "Silhouette Scores": ss_vals_per_measure}
    )
    df_long = df.explode("Silhouette Scores")

    means = (
        df_long.groupby("Measures")["Silhouette Scores"]
        .mean()
        .sort_values(ascending=False)
    )

    all_values = df_long["Silhouette Scores"].values
    global_min = all_values.min()
    global_max = all_values.max()
    bins = np.linspace(global_min, global_max, 51)

    order = means.index
    color_map = dict(zip(labels_list, PALETTE))

    apply_style()

    fig, ax = get_fig(width=7.0, height=3.0)
    spacing = 1
    for i, name in enumerate(order.values):
        x_pos = i * spacing
        color = color_map[name]
        values = df_long[df_long["Measures"] == name]["Silhouette Scores"].values

        # histogram
        counts, bin_edges = np.histogram(values, bins=bins, density=True)
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        counts = counts / counts.max() * 0.9

        ax.barh(
            bin_centers,
            counts,
            left=x_pos - counts / 2,
            height=(bin_edges[1] - bin_edges[0]),
            edgecolor="black",
            linewidth=0.25,
            color=color,
            alpha=1,
        )

    ax.set_xticks([i * spacing for i in range(len(order.values))])
    ax.set_xticklabels(order.values)
    ax.set_xlim(-1, len(order.values))
    ax.set_ylim(0.75, 1)
    ax.set_xlabel("Measures")
    ax.set_ylabel("Silhouette Score")
    plt.tight_layout()
    plt.savefig(
        saving_dir + "histogram_Fig3A_bval_" + noise_level + "_exp1.svg",
    )


def compute_ss_from_exp1_mtx(dist_dict, saving_dir, per_model_blocks, labels_list):

    model_ss_per_metric = []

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

        model_ss_per_metric.append(
            per_model_ss(a_i_sum, diag_blocks_b_i_sum, off_diag_blocks_b_i_sum_w_idx)
        )

    plot_vertical_hists_per_metric(
        model_ss_per_metric,
        saving_dir=saving_dir,
        labels_list=labels_list,
    )


directories = get_exp1_files_with_lastpart(dists_path)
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
noise_levels = ["20"]
num_layers_per_model = [16, 12, 13, 24, 18, 40]
per_model_blocks = [5 * num_layer for num_layer in num_layers_per_model]
dists = {}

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


for noise_level in noise_levels:
    sublist = get_sublist_of_dists(
        dists,
        wanted_list=wanted_list,
        noise_level=noise_level,
    )

    compute_ss_from_exp1_mtx(sublist, figure_saving_path, per_model_blocks, labels_list)
