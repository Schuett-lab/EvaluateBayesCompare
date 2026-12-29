import os
import h5py
import numpy as np
import pandas as pd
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
    list_of_arrlists, saving_dir, labels_list, rank_bool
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

    x_ticks_list = [
        f"{name}\n({mean_val:.3f})"
        for name, mean_val in zip(order.values, means.values)
    ]

    apply_style()

    fig, ax = get_fig()
    spacing = 1
    for i, name in enumerate(order.values):
        x_pos = i * spacing
        color = color_map[name]
        values = df_long[df_long["Measures"] == name]["Silhouette Scores"].values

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
    ax.set_xticklabels(x_ticks_list)
    ax.set_xlim(-1, len(order.values))
    ax.set_ylim(top=1)
    ax.set_xlabel("Measures")
    ax.set_ylabel("Silhouette Score")
    plt.tight_layout()

    if rank_bool:
        plt.savefig(
            saving_dir + "histogram_bval_" + noise_level + "_exp1_ranked_w_means.svg",
            dpi=800,
        )
    else:
        plt.savefig(
            saving_dir + "histogram_bval_" + noise_level + "_exp1_w_means.svg",
            dpi=800,
        )
    plt.close()


def compute_ss_from_exp1_mtx(
    dist_dict, saving_dir, per_model_blocks, labels_list, rank_bool
):
    model_ss_per_metric = {}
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

        model_ss_per_metric[dist_name] = per_model_ss(
            a_i_sum, diag_blocks_b_i_sum, off_diag_blocks_b_i_sum_w_idx
        )

    return model_ss_per_metric


def plot_avg_ss_per_noise_level(per_metric_avg_ss_array, saving_dir):
    tick_positions = np.arange(0, 5, 1)
    x_tick_names = [
        "0.002",
        "0.005",
        "0.01",
        "0.02",
        "0.05",
    ]

    apply_style()

    fig, ax = get_fig(width=3.5, height=3.0)

    for i, (metric_name, ss_vals) in enumerate(per_metric_avg_ss_array.items()):
        actual_name = metric_name.split("_")[0]
        if actual_name in DISTANCES["ours"]:
            plt.plot(
                tick_positions,
                list(reversed(ss_vals)),
                alpha=1,
                label=actual_name,
                marker="o",
                linewidth=1.5,
                color=PALETTE[i],
            )
        else:
            plt.plot(
                tick_positions,
                ss_vals,
                alpha=0.8,
                label=actual_name,
                linewidth=1.5,
                color=PALETTE[i],
            )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.4)
    ax.set_axisbelow(True)
    plt.xlabel("Noise Levels (b)")
    plt.xticks(tick_positions, x_tick_names)
    plt.ylabel("Average\nSihouette Score")
    plt.yticks(
        [0.84, 0.86, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98, 1.0],
        ["0.84", "0.86", "0.88", "0.90", "0.92", "0.94", "0.96", "0.98", "1.0"],
    )
    plt.ylim(bottom=0.84)
    plt.savefig(
        saving_dir + "/average_ss_change_Fig1B_exp1.svg",
        dpi=400,
    )
    plt.close()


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
noise_levels = ["20", "50", "100", "200", "500"]
num_layers_per_model = [16, 12, 13, 24, 18, 40]
per_model_blocks = [5 * num_layer for num_layer in num_layers_per_model]
rank_transform_flags = [False, True]
dists = {}
ss_vals = []

for rank_transform in rank_transform_flags:
    for dist_name in directories:

        with h5py.File(dists_path + directories[dist_name], "r") as f:

            curr_dist = f["dist"][...]

            if (
                dist_name in DISTANCES["others"]
                and "gulp" not in dist_name
                and "procrustes" not in dist_name
            ):
                curr_dist = 1 - curr_dist
                np.fill_diagonal(curr_dist, 0.0)

            if rank_transform:
                n = curr_dist.shape[0]
                idx = np.triu_indices(n, 1)
                ranked = stats.rankdata(curr_dist[idx], method="average")
                rank_mat = np.zeros((n, n), dtype=ranked.dtype)
                rank_mat[idx] = ranked
                rank_mat[(idx[1], idx[0])] = ranked
                curr_dist = rank_mat

            dists[dist_name] = curr_dist

    for noise_level in noise_levels:
        sublist = get_sublist_of_dists(
            dists,
            wanted_list=wanted_list,
            noise_level=noise_level,
        )

        ss_vals.append(
            compute_ss_from_exp1_mtx(
                sublist,
                figure_saving_path,
                per_model_blocks,
                labels_list,
                rank_transform,
            )
        )

    per_metric_avg_ss_array = {}
    for metric_name in wanted_list:

        if metric_name in DISTANCES["ours"]:
            avg_ss_per_noise = []
            for n_idx, noise_level in enumerate(noise_levels):
                all_ss_vals = ss_vals[n_idx][metric_name + "_" + noise_level]
                avg_ss_per_noise.append(np.sum(np.concatenate(all_ss_vals)) / 123)
            per_metric_avg_ss_array[metric_name] = avg_ss_per_noise
        elif metric_name in DISTANCES["others"]:
            all_ss_vals = ss_vals[0][metric_name]
            avg_ss = np.sum(np.concatenate(all_ss_vals)) / 123
            per_metric_avg_ss_array[metric_name] = [avg_ss] * 5

    plot_avg_ss_per_noise_level(per_metric_avg_ss_array, figure_saving_path)
