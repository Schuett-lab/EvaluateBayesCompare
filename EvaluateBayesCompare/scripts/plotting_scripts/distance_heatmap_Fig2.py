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

dists_path = os.path.join(DIRS["dist_path"], "exp1/")
figure_saving_path = os.path.join(home_path, "figures/")

num_layers_per_model = [16, 12, 13, 24, 18, 40]
per_model_blocks = [5 * num_layer for num_layer in num_layers_per_model]
per_model_block_boundaries = [0, 80, 140, 205, 325, 415, 615]
per_model_block_boundaries_avged = [0, 16, 28, 41, 65, 83, 123]
bounded_distances = [
    "jsd_20",
    "jsd_50",
    "jsd_100",
    "jsd_200",
    "jsd_500",
    "tvd_20",
    "tvd_50",
    "tvd_100",
    "tvd_200",
    "tvd_500",
    "hellinger_20",
    "hellinger_50",
    "hellinger_100",
    "hellinger_200",
    "hellinger_500",
    "cka",
    "distcorr",
    "jaccard",
    "nbs",
]


def get_model_blocks(dist_mtx, model_block_boundaries):
    # block boundaries
    cuts = np.cumsum([0] + list(model_block_boundaries))
    blocks = []  # (i, j, block)
    for i in range(len(model_block_boundaries)):
        r0, r1 = cuts[i], cuts[i + 1]
        for j in range(i, len(model_block_boundaries)):  # j >= i => diagonal + upper
            c0, c1 = cuts[j], cuts[j + 1]
            blocks.append((i, j, dist_mtx[r0:r1, c0:c1].copy()))

    return blocks


def upper_grid_5x5_offdiag(B: np.ndarray, g: int = 5):
    r, c = B.shape
    rr = r // g
    cc = c // g
    out = []
    for p in range(g):
        r0, r1 = p * rr, (p + 1) * rr
        for q in range(p + 1, g):  # strict upper triangle => q>p
            c0, c1 = q * cc, (q + 1) * cc
            out.append((p, q, B[r0:r1, c0:c1].copy()))

    return out


def all_5x5_grid(B: np.ndarray, g: int = 5):
    r, c = B.shape
    rr = r // g
    cc = c // g
    out = []
    for p in range(g):
        r0, r1 = p * rr, (p + 1) * rr
        for q in range(g):  # strict upper triangle => q>p
            c0, c1 = q * cc, (q + 1) * cc
            out.append((p, q, B[r0:r1, c0:c1].copy()))

    return out


def blockwise_mean_matrix(mat, boundaries):
    n_blocks = len(boundaries) - 1
    out = np.zeros((n_blocks, n_blocks), dtype=float)

    for i in range(n_blocks):
        r0, r1 = boundaries[i], boundaries[i + 1]
        for j in range(n_blocks):
            c0, c1 = boundaries[j], boundaries[j + 1]
            subblock = mat[r0:r1, c0:c1]
            out[i, j] = subblock.mean()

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


def averaged_matrix_plot(dist_dict, saving_dir, per_model_blocks, boundaries, y_labels):
    for dist_name in dist_dict:
        avged_matrix = np.zeros((123, 123))

        subblocks_w_idx = get_model_blocks(dist_dict[dist_name], per_model_blocks)
        subblocks = [subblck[2] for subblck in subblocks_w_idx]

        for i, subblock in enumerate(subblocks):
            if subblocks_w_idx[i][1] == subblocks_w_idx[i][0]:
                subsubblocks_w_idx = upper_grid_5x5_offdiag(subblock)
                subsubblocks = [subsubblck[2] for subsubblck in subsubblocks_w_idx]
                subsubblocks_np = np.array(subsubblocks)
                avged_subsubblocks = np.mean(subsubblocks_np, axis=0)

                avged_matrix[
                    per_model_block_boundaries_avged[
                        subblocks_w_idx[i][0]
                    ] : per_model_block_boundaries_avged[subblocks_w_idx[i][0] + 1],
                    per_model_block_boundaries_avged[
                        subblocks_w_idx[i][1]
                    ] : per_model_block_boundaries_avged[subblocks_w_idx[i][1] + 1],
                ] = avged_subsubblocks

            elif subblocks_w_idx[i][1] != subblocks_w_idx[i][0]:
                subsubblocks_w_idx = all_5x5_grid(subblock)
                subsubblocks = [subsubblck[2] for subsubblck in subsubblocks_w_idx]
                subsubblocks_np = np.array(subsubblocks)
                avged_subsubblocks = np.mean(subsubblocks_np, axis=0)

                avged_matrix[
                    per_model_block_boundaries_avged[
                        subblocks_w_idx[i][0]
                    ] : per_model_block_boundaries_avged[subblocks_w_idx[i][0] + 1],
                    per_model_block_boundaries_avged[
                        subblocks_w_idx[i][1]
                    ] : per_model_block_boundaries_avged[subblocks_w_idx[i][1] + 1],
                ] = avged_subsubblocks

                avged_matrix[
                    per_model_block_boundaries_avged[
                        subblocks_w_idx[i][1]
                    ] : per_model_block_boundaries_avged[subblocks_w_idx[i][1] + 1],
                    per_model_block_boundaries_avged[
                        subblocks_w_idx[i][0]
                    ] : per_model_block_boundaries_avged[subblocks_w_idx[i][0] + 1],
                ] = avged_subsubblocks.T

        fig, ax = plt.subplots(figsize=(12, 8), dpi=800)

        if dist_name in bounded_distances or "gulp" in dist_name:
            plt.imshow(avged_matrix, "bone", vmin=0, vmax=1)
        else:
            plt.imshow(avged_matrix, "bone", vmin=0, vmax=np.max(avged_matrix))

        ax.set_xticks([])
        ax.set_yticks([])

        for spine in ax.spines.values():
            spine.set_visible(False)
        top_y = -1.8
        top_tick_top = -0.5
        left_x = -1.8
        left_tick_end = -0.5

        for i, name in enumerate(y_labels):
            start = boundaries[i] - 0.5
            end = boundaries[i + 1] - 0.5
            center = (start + end) / 2
            ax.plot(
                [start, start],
                [top_y, top_tick_top],
                color="black",
                lw=2,
                clip_on=False,
            )
            ax.plot(
                [end, end], [top_y, top_tick_top], color="black", lw=2, clip_on=False
            )
            ax.text(
                center,
                top_y - 0.35,
                name,
                ha="center",
                va="bottom",
                fontsize=12,
                clip_on=False,
            )
            ax.plot(
                [left_x, left_tick_end],
                [start, start],
                color="black",
                lw=2,
                clip_on=False,
            )
            ax.plot(
                [left_x, left_tick_end],
                [end, end],
                color="black",
                lw=2,
                clip_on=False,
            )

            ax.text(
                left_x - 0.35,
                center,
                name,
                ha="right",
                va="center",
                fontsize=12,
                clip_on=False,
            )

        ax.set_xlim(-3, avged_matrix.shape[1] - 0.5)
        ax.set_ylim(avged_matrix.shape[0] - 0.5, -3)

        cbar = plt.colorbar()
        cbar.ax.tick_params(labelsize=12)
        plt.tight_layout()
        plt.savefig(
            saving_dir + dist_name + "_heatmap_avged_Fig2.svg",
            dpi=800,
        )
        plt.close()


directories = get_exp1_files_with_lastpart(dists_path)
dists = {}
nn_model_names = [
    "ResNet50",
    "ViT-B/16",
    "Swin\nTiny",
    "Swin V2\nSmall",
    "ConvNeXt\nTiny",
    "EfficientNet V2\nSmall",
]

wanted_keys = ["jsd_100", "cka", "jaccard"]

for dist_key in wanted_keys:

    with h5py.File(dists_path + directories[dist_key], "r") as f:

        curr_dist = f["dist"][...]

        if (
            dist_key in DISTANCES["others"]
            and dist_key != "gulp"
            and dist_key != "procrustes"
        ):
            curr_dist = 1 - curr_dist
            np.fill_diagonal(curr_dist, 0.0)

        dists[dist_key] = curr_dist


averaged_matrix_plot(
    dists,
    os.path.join(figure_saving_path),
    per_model_blocks,
    per_model_block_boundaries_avged,
    nn_model_names,
)
