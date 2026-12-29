import numpy as np
from pathlib import Path
import re
import os
import json
import matplotlib.pyplot as plt
from matplotlib import gridspec
from typing import List, Sequence
from itertools import combinations
from matplotlib.colors import Normalize
from matplotlib.ticker import LogLocator, NullFormatter
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D

## Matrix/Kornblith Plots

bounded_distances = ["jsd", "hellinger", "tvd", "JSD", "TVD", "Hellinger"]


def all_models_all_layers_heatmap(dists, dist_names, saving_dir, figure_name):

    for i, dist_name in enumerate(dist_names):

        plt.figure(figsize=(12, 8), dpi=800)
        plt.imshow(dists[i], "bone", vmin=0, vmax=np.max(dists[i]))
        plt.colorbar()
        plt.title(dist_name + " Distance")
        ax = plt.gca()
        ax.set_axis_off()
        plt.savefig(
            saving_dir
            + dist_name
            + "_"
            + figure_name
            + "_all_models_all_layers_heatmap.svg",
            dpi=800,
        )
        plt.close()


def block_sep_all_models_all_layers_heatmap(
    dists, dist_names, saving_dir, figure_name, block_boundaries
):

    N = dists[0].shape[0]
    edges = [0] + block_boundaries + [N]
    groups = [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]
    num_groups = len(groups)
    gap = 0.05  # spacing between blocks (tune this)
    gs = gridspec.GridSpec(num_groups, num_groups, wspace=gap, hspace=gap)

    for i, dist_name in enumerate(dist_names):

        plotting_dist = dists[i]

        fig = plt.figure(figsize=(12, 12), dpi=800)

        for i, (r0, r1) in enumerate(groups):
            for j, (c0, c1) in enumerate(groups):
                ax = fig.add_subplot(gs[i, j])
                block = plotting_dist[r0:r1, c0:c1]
                ax.imshow(block, cmap="bone", vmin=0, vmax=np.max(plotting_dist))
                ax.set_xticks([])
                ax.set_yticks([])

                # remove the box around the matrix plot
                for spine in ax.spines.values():
                    spine.set_visible(False)

        ax = plt.gca()
        ax.set_axis_off()
        plt.savefig(
            saving_dir
            + dist_name
            + "_"
            + figure_name
            + "_ssblock_sep_all_models_all_layers_heatmap.svg",
            dpi=800,
        )
        plt.close()


def layer_specific_all_models_all_layers_heatmap(
    dists,
    dist_names,
    saving_dir,
    figure_name,
    num_models,
    num_layers_per_model,
    all_layer_names,
    wanted_layer_names,
):

    layers = build_layer_index_groups_w_grouped_dict(
        all_layer_names, wanted_layer_names, num_models, num_layers_per_model
    )

    for d, dist_name in enumerate(dist_names):

        for i, layer in enumerate(layers):

            layer_specific_stack = []

            current_dist = dists[d]

            mtx_per_block = np.zeros((len(layer), len(layer)))

            idx_1 = 0
            for k in layer:
                idx_2 = 0
                for l in layer:
                    mtx_per_block[idx_1, idx_2] = current_dist[k, l]
                    mtx_per_block[idx_2, idx_1] = current_dist[k, l]
                    idx_2 += 1
                idx_1 += 1

            layer_specific_stack.append(mtx_per_block)

            plt.figure(figsize=(12, 8))
            plt.imshow(
                layer_specific_stack[0],
                "bone",
                vmin=0,
                vmax=np.max(layer_specific_stack[0]),
            )
            plt.colorbar()
            plt.title(
                wanted_layer_names[i]
                + " Layers "
                + dist_name.capitalize()
                + " Distance"
            )
            ax = plt.gca()
            ax.set_axis_off()
            plt.savefig(
                saving_dir
                + wanted_layer_names[i]
                + "_specific_"
                + dist_name
                + "_"
                + figure_name
                + "_heatmap.svg",
                dpi=800,
            )
            plt.close()


def get_specific_layers(
    model_name,
    layers_names_list,
    wanted_layer,
    save_selected_layers: bool = False,
    saving_folder: str = "layername_files/",
):

    home_path = Path.home()

    output_layer_names = []
    wanted_layer_indices = []

    for i, layer in enumerate(layers_names_list):

        if model_name == "resnet50":

            if wanted_layer == "ReLu-2" and i > 0:

                if "relu" in layer and "add" in list(layers_names_list.keys())[i - 1]:
                    output_layer_names.append(layer)
                    wanted_layer_indices.append(i)
                else:
                    continue

            else:
                if wanted_layer in layer:
                    output_layer_names.append(layer)
                    wanted_layer_indices.append(i)

        elif model_name == "vit_b_16":

            # Specific Layernorms of ViT/B-16
            if wanted_layer == "Layernorm-1":
                if "layernorm" in layer and "attention" in layers_names_list[i + 1]:
                    output_layer_names.append(layer)
                    wanted_layer_indices.append(i)
                else:
                    continue

            elif wanted_layer == "Layernorm-2":
                if "layernorm" in layer and "linear" in layers_names_list[i + 1]:
                    output_layer_names.append(layer)
                    wanted_layer_indices.append(i)
                else:
                    continue

            # Specific Linears of ViT/B-16
            elif wanted_layer == "Linear-1" and i + 1 < len(layers_names_list):
                if "linear" in layer and "gelu" in layers_names_list[i + 1]:
                    output_layer_names.append(layer)
                    wanted_layer_indices.append(i)
                else:
                    continue

            elif wanted_layer == "Linear-2" and i + 1 < len(layers_names_list):
                if "linear" in layer and "add" in layers_names_list[i + 1]:
                    output_layer_names.append(layer)
                    wanted_layer_indices.append(i)
                else:
                    continue

            # Specific Adds of ViT/B-16
            elif wanted_layer == "Add-1":
                if "add" in layer and layer[-2:] == ":1":
                    output_layer_names.append(layer)
                    wanted_layer_indices.append(i)
                else:
                    continue

            elif wanted_layer == "Add-2":
                if "add" in layer and layer[-2:] == ":2":
                    output_layer_names.append(layer)
                    wanted_layer_indices.append(i)
                else:
                    continue

            else:
                if wanted_layer in layer:
                    output_layer_names.append(layer)
                    wanted_layer_indices.append(i)

        elif model_name == "swin_t":

            # Specific Layernorms of Swin_t
            if wanted_layer == "Layernorm-1":
                if "layernorm" in layer and "contiguous" in layers_names_list[i + 1]:
                    output_layer_names.append(layer)
                    wanted_layer_indices.append(i)
                else:
                    continue

            elif wanted_layer == "Layernorm-2":
                if "layernorm" in layer and "linear" in layers_names_list[i + 1]:
                    output_layer_names.append(layer)
                    wanted_layer_indices.append(i)
                else:
                    continue

            else:
                if wanted_layer in layer:
                    output_layer_names.append(layer)
                    wanted_layer_indices.append(i)

        elif model_name == "swin_v2_s":

            # Specific Adds of Swin_v2_s
            if wanted_layer == "Add-1":
                if "add" in layer and layer[-2:] == ":1":
                    output_layer_names.append(layer)
                    wanted_layer_indices.append(i)
                else:
                    continue

            elif wanted_layer == "Add-2":
                if "add" in layer and layer[-2:] == ":2":
                    output_layer_names.append(layer)
                    wanted_layer_indices.append(i)
                else:
                    continue

            # Specific Layernorms of Swin_v2_s
            elif wanted_layer == "Layernorm-1":
                if "layernorm" in layer and "contiguous" in layers_names_list[i - 1]:
                    output_layer_names.append(layer)
                    wanted_layer_indices.append(i)
                else:
                    continue

            elif wanted_layer == "Layernorm-2":
                if (
                    "layernorm" in layer
                    and "linear" in layers_names_list[i - 1]
                    and "gelu" in layers_names_list[i - 2]
                ):
                    output_layer_names.append(layer)
                    wanted_layer_indices.append(i)
                else:
                    continue

            else:
                if wanted_layer in layer:
                    output_layer_names.append(layer)
                    wanted_layer_indices.append(i)

        else:
            if wanted_layer in layer:
                output_layer_names.append(layer)
                wanted_layer_indices.append(i)

        # saving selected layers - optional
        if save_selected_layers:
            with open(
                os.path.join(
                    home_path,
                    saving_folder + wanted_layer + ".json",
                ),
                "w",
            ) as f:
                json.dump(output_layer_names, f)

    return output_layer_names, wanted_layer_indices


def build_layer_index_groups(
    all_layer_names: Sequence[str],
    wanted_layer_names: Sequence[str],
    num_models: int,
    layers_per_model: int,
) -> List[List[int]]:

    # Find base indices per pattern (preserving wanted_layer_names order)
    base_indices = []

    for wanted_layer in wanted_layer_names:

        if (
            wanted_layer == "ReLu-2"
            or wanted_layer == "Layernorm-1"
            or wanted_layer == "Layernorm-2"
        ):
            model_name = "resnet50" if wanted_layer == "ReLu-2" else "vit_b_16"
            _, out_layer_indices = get_specific_layers(
                model_name=model_name,
                layers_names_list=all_layer_names,
                wanted_layer=wanted_layer,
            )
            base_indices.append(np.asarray(out_layer_indices, dtype=int))

        else:
            idx = [i for i, name in enumerate(all_layer_names) if wanted_layer in name]
            base_indices.append(np.asarray(idx, dtype=int))

    # Replicate across models by adding offsets: 0*L, 1*L, ..., (M-1)*L
    offsets = np.arange(num_models, dtype=int) * layers_per_model  # shape (M,)

    layers = []

    for idx_arr in base_indices:
        if idx_arr.size == 0:
            layers.append([])  # keep empty if nothing matched
            continue
        all_idx = (idx_arr[None, :] + offsets[:, None]).ravel()
        layers.append(all_idx.tolist())

    return layers


def build_layer_index_groups_w_grouped_dict(
    all_layer_names: Sequence[str],
    wanted_layer_names: Sequence[str],
    num_models: int,
    layers_per_model: int,
) -> List[List[int]]:

    # Find base indices per pattern (preserving wanted_layer_names order)
    base_indices = []

    for wanted_layer in wanted_layer_names:
        out_layer_indices = []

        for idx, layer in enumerate(list(all_layer_names.keys())):
            if all_layer_names[layer] == wanted_layer:
                out_layer_indices.append(idx)

        base_indices.append(np.asarray(out_layer_indices, dtype=int))

    # Replicate across models by adding offsets: 0*L, 1*L, ..., (M-1)*L
    offsets = np.arange(num_models, dtype=int) * layers_per_model  # shape (M,)

    layers = []

    for idx_arr in base_indices:
        if idx_arr.size == 0:
            layers.append([])  # keep empty if nothing matched
            continue
        all_idx = (idx_arr[None, :] + offsets[:, None]).ravel()
        layers.append(all_idx.tolist())

    return layers


## Layer retrieval line plots


def layer_retrieval_plot(
    dists,
    dist_names,
    saving_dir,
    figure_name,
    num_models,
    num_layers_per_model,
    all_layer_names,
    borders,  # list of border indexes corresponding to each block in architecture
    stacked_dists_saving_dir,
):

    borders_shifted = [i - 0.5 for i in borders]

    for i, dist_name in enumerate(dist_names):

        m = num_models
        n = num_layers_per_model

        model_names = [f"{i} {j}" for i, j in combinations(range(1, num_models + 1), 2)]

        blocks = (
            dists[i].reshape((m, n, m, n)).transpose(0, 2, 1, 3).reshape(m * m, n, n)
        )
        all_idx = np.triu(np.arange(m * m).reshape(m, m), k=1)
        idx = all_idx[np.where(all_idx != 0)]

        model_idx = 0

        # cmap = plt.cm.get_cmap("viridis", 10)

        colors = [
            "#4477AA",
            "#66CCEE",
            "#228833",
            "#CCBB44",
            "#EE6677",
            "#AA3377",
            "#BBBBBB",
            "#000000",
            "#332288",
            "#55D4A1",
        ]

        stack_diags = np.zeros((int(m * (m - 1) / 2), n))

        plt.figure(figsize=(17, 7), dpi=400)

        for i in idx:
            diags = np.diag(blocks[i])
            stack_diags[model_idx, :] = diags

            plt.plot(
                range(n),
                diags,
                ".-",
                linewidth=1,
                markersize=5,
                label="Model "
                + model_names[model_idx][0]
                + " vs Model "
                + model_names[model_idx][2],
                color=colors[model_idx],
            )

            model_idx += 1

        ax = plt.gca()

        # remove the box around the plot
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # Make y-axis start from 0
        ax.set_ylim(bottom=0)

        # Place the legend to the left of the plot
        ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize=8)

        # Set x-axis labels and ticks, and y-axis label
        plt.xlabel("Layers", fontsize=12)
        plt.xticks(ticks=range(n), labels=all_layer_names, rotation=90, fontsize=7)
        plt.ylabel(dist_name.capitalize() + " Distance", fontsize=12)

        # Arrange grid lines and layout
        plt.grid(axis="x", color="gray", alpha=0.3, linewidth=0.5)

        for x0 in borders_shifted:
            ax.axvline(x=x0, color="red", linestyle="--", linewidth=1)

        plt.tight_layout()

        plt.savefig(
            saving_dir + dist_name + "_" + figure_name + "_layer_retrieval.svg",
            dpi=400,
        )
        plt.close()
        np.save(
            stacked_dists_saving_dir + dist_name + "_stacked_dists.npy",
            stack_diags,
        )


def layer_retrieval_plot_training_diff(
    dists,
    dist_names,
    saving_dir,
    figure_name,
    num_models,
    num_layers_per_model,
    all_layer_names,
    borders,  # list of border indexes corresponding to each block in architecture
    stacked_dists_saving_dir,
    diff_list,
):

    borders_shifted = [i - 0.5 for i in borders]

    unique_diffs = list(dict.fromkeys(diff_list))

    for i, dist_name in enumerate(dist_names):

        m = num_models
        n = num_layers_per_model

        blocks = (
            dists[i].reshape((m, n, m, n)).transpose(0, 2, 1, 3).reshape(m * m, n, n)
        )
        all_idx = np.triu(np.arange(m * m).reshape(m, m), k=1)
        idx = all_idx[np.where(all_idx != 0)]

        model_idx = 0

        cmap = [
            "#4477AA",
            "#AA3377",
            "#CCBB44",
            "#000000",
            "#332288",
            "#66CCEE",
            "#228833",
            "#EE6677",
            "#BBBBBB",
            "#55D4A1",
        ]

        label_to_color = {label: cmap[i] for i, label in enumerate(unique_diffs)}

        stack_diags = np.zeros((int(m * (m - 1) / 2), n))

        plt.figure(figsize=(17, 7), dpi=400)

        for i in idx:
            diags = np.diag(blocks[i])
            stack_diags[model_idx, :] = diags

            plt.plot(
                range(n),
                diags,
                ".-",
                linewidth=1,
                markersize=5,
                label=diff_list[model_idx],
                color=label_to_color[diff_list[model_idx]],
            )

            model_idx += 1

        ax = plt.gca()

        # remove the box around the plot
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # Make y-axis start from 0
        ax.set_ylim(bottom=0)

        # Place the legend to the left of the plot
        handles, labels = ax.get_legend_handles_labels()
        unique = dict(zip(labels, handles))
        ax.legend(
            unique.values(),
            unique.keys(),
            loc="center left",
            bbox_to_anchor=(1, 0.5),
            fontsize=8,
        )

        # Set x-axis labels and ticks, and y-axis label
        plt.xlabel("Layers", fontsize=12)
        plt.xticks(ticks=range(n), labels=all_layer_names, rotation=90, fontsize=7)
        plt.ylabel(dist_name.capitalize() + " Distance", fontsize=12)

        # Arrange grid lines and layout
        plt.grid(axis="x", color="gray", alpha=0.3, linewidth=0.5)

        for x0 in borders_shifted:
            ax.axvline(x=x0, color="red", linestyle="--", linewidth=1)

        plt.tight_layout()

        plt.savefig(
            saving_dir
            + dist_name
            + "_"
            + figure_name
            + "_layer_retrieval_training_diffs.svg",
            dpi=400,
        )
        plt.close()


def averaged_line_plots(
    dist_names,
    saving_dir,
    figure_name,
    num_layers_per_model,
    all_layer_names,
    borders,  # list of border indexes corresponding to each block in architecture
    stacked_dists_saving_dir,
):

    borders_shifted = [i - 0.5 for i in borders]

    for dist_name in dist_names:

        stacked_diags = np.load(
            stacked_dists_saving_dir + dist_name + "_stacked_dists.npy",
        )

        # Get the mean and std from the stacked diagonals
        mean = stacked_diags.mean(axis=0)
        var = stacked_diags.var(axis=0, ddof=1)
        std = np.sqrt(var)

        plt.figure(figsize=(14, 6), dpi=400)
        plt.plot(
            range(num_layers_per_model),
            mean,
            "-o",
            markersize=2,
            linewidth=1,
            color="black",
        )
        plt.fill_between(
            range(num_layers_per_model),
            mean - std,
            mean + std,
            alpha=0.15,
            color="gray",
        )

        # Set x-axis labels and ticks, and y-axis label
        plt.xticks(
            ticks=range(num_layers_per_model),
            labels=all_layer_names,
            rotation=90,
            fontsize=7,
        )
        plt.xlabel("Layers", fontsize=12)
        plt.ylabel(dist_name.capitalize() + " Distance", fontsize=12)

        ax = plt.gca()

        # Remove the box around the plot
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # Make y-axis start from 0
        ax.set_ylim(bottom=0)

        # Arrange grid
        plt.grid(axis="x", color="gray", alpha=0.1, linewidth=0.5)
        plt.tight_layout()

        for x0 in borders_shifted:
            ax.axvline(x=x0, color="red", linestyle="--", linewidth=1)

        plt.savefig(
            saving_dir + dist_name + "_" + figure_name + "_avg_layer_retrieval.svg",
            dpi=400,
        )
        plt.close()


## Averaged Matrix/Kornblith Plots


def averaged_off_diag_blocks_matrix_plot(
    dists,
    dist_names,
    saving_dir,
    figure_name,
    num_models,
    num_layers_per_model,
):
    for i, dist_name in enumerate(dist_names):

        blocks = (
            dists[i]
            .reshape(
                (num_models, num_layers_per_model, num_models, num_layers_per_model)
            )
            .transpose(0, 2, 1, 3)
            .reshape(
                num_models * num_models, num_layers_per_model, num_layers_per_model
            )
        )
        all_idx = np.triu(
            np.arange(num_models * num_models).reshape(num_models, num_models), k=1
        )
        idx = all_idx[np.where(all_idx != 0)]

        stack_blocks = []

        for i in idx:
            stack_blocks.append(blocks[i])

        np_stack_blocks = np.array(stack_blocks)
        avg_stack_blocks = np.mean(np_stack_blocks, axis=0)

        plt.figure(figsize=(12, 8))
        plt.imshow(avg_stack_blocks, "bone", vmin=0, vmax=np.max(avg_stack_blocks))
        plt.colorbar()
        plt.title(dist_name.capitalize() + " Distance")
        ax = plt.gca()
        ax.set_axis_off()
        plt.savefig(
            saving_dir
            + dist_name
            + "_"
            + figure_name
            + "_off_diagonals_avged_heatmap.svg",
            dpi=800,
        )
        plt.close()


def layer_specific_averaged_off_diag_blocks_matrix_plot(
    dists,
    dist_names,
    saving_dir,
    figure_name,
    num_models,
    num_layers_per_model,
    all_layer_names,
    wanted_layer_names,
):

    layers = build_layer_index_groups_w_grouped_dict(
        all_layer_names, wanted_layer_names, num_models, num_layers_per_model
    )

    for d, dist_name in enumerate(dist_names):

        for i, layer in enumerate(layers):

            layer_specific_stack = []

            current_dist = dists[d]

            layer_len = len(layer)

            mtx_per_block = np.zeros((layer_len, layer_len))

            idx_1 = 0
            for k in layer:
                idx_2 = 0
                for l in layer:
                    mtx_per_block[idx_1, idx_2] = current_dist[k, l]
                    mtx_per_block[idx_2, idx_1] = current_dist[k, l]
                    idx_2 += 1
                idx_1 += 1

            layer_specific_stack.append(mtx_per_block)

            n_per_layer = int(layer_len / num_models)

            blocks = (
                layer_specific_stack[0]
                .reshape((num_models, n_per_layer, num_models, n_per_layer))
                .transpose(0, 2, 1, 3)
                .reshape(num_models * num_models, n_per_layer, n_per_layer)
            )
            all_idx = np.triu(
                np.arange(num_models * num_models).reshape(num_models, num_models), k=1
            )
            idx = all_idx[np.where(all_idx != 0)]

            stack_blocks = []

            for g in idx:
                stack_blocks.append(blocks[g])

            np_stack_blocks = np.array(stack_blocks)
            avg_stack_blocks = np.mean(np_stack_blocks, axis=0)

            plt.figure(figsize=(12, 8))
            if dist_name in bounded_distances:
                plt.imshow(avg_stack_blocks, "bone", vmin=0, vmax=1)
            else:
                plt.imshow(
                    avg_stack_blocks, "bone", vmin=0, vmax=np.max(avg_stack_blocks)
                )
            plt.colorbar()
            plt.title(
                wanted_layer_names[i]
                + " Layers "
                + dist_name.capitalize()
                + " Distance"
            )
            ax = plt.gca()
            ax.set_axis_off()
            plt.savefig(
                saving_dir
                + wanted_layer_names[i]
                + "_specific_avged_off_diagonal_"
                + dist_name
                + "_"
                + figure_name
                + "_heatmap.svg",
                dpi=800,
            )
            plt.close()


## Silhouette Score


def plot_sil_score(ss_list, title, plot_filename, dist_list):

    fig, ax = plt.subplots(figsize=(8, 6))

    colors = [
        "#EC2E2E",  # strong red
        "#1E88E5",  # blue
        "#FFC107",  # yellow
        "#16CCAD",  # teal
        "#117733",  # dark green
        "#332288",  # deep purple
        "#AA4499",  # magenta
        "#999933",  # olive
        "#CC6677",  # muted rose
        "#88CCEE",  # light cyan
    ]

    for i, dist_name in enumerate(dist_list):

        plt.plot(
            ss_list[i],
            linewidth=2,
            markersize=10,
            color=colors[i],
            label=dist_name,
        )

    fig.legend(
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.02),
        frameon=False,
    )

    plt.title(title)
    plt.xlabel("Layer Depth")
    plt.ylabel("Silhouette Score")
    plt.subplots_adjust(bottom=0.22)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(bottom=0, top=1)
    plt.savefig(
        plot_filename,
        dpi=800,
    )
    plt.close()


## Model vs Model scatter plots with different colorings - these are only for ViT but can be done for other models with slight changes


# coloring wrt layer depth
def model_vs_model_layer_depth(
    inp1,
    inp2,
    dist_name,
    saving_dir,
    figure_name,
    order: Sequence[str] = ["Inp1", "Inp2"],
):

    x = inp1.flatten()
    y = inp2.flatten()

    # keep only positive values (required for log scale)
    mask = (x > 0) & (y > 0)
    x = x[mask]
    y = y[mask]

    xmin = min(x.min(), y.min())
    xmax = max(x.max(), y.max())

    G, S = inp1.shape  # ex. G=10, S=176 for ResNet
    layer_idx = np.tile(np.arange(S), G)

    norm_layer = Normalize(vmin=np.min(layer_idx), vmax=np.max(layer_idx))

    fig, ax = plt.subplots(figsize=(14, 10))
    sc = ax.scatter(
        x,
        y,
        c=layer_idx,
        s=20,
        alpha=0.9,
        cmap="plasma",
        norm=norm_layer,
    )

    # log scales
    ax.set_xscale("log")
    ax.set_yscale("log")

    pad = 1.05  # 5% padding

    # equal limits
    # ax.set_xlim(xmin, xmax)
    # ax.set_ylim(xmin, xmax)
    ax.set_xlim(xmin / pad, xmax * pad)
    ax.set_ylim(xmin / pad, xmax * pad)

    ax.xaxis.set_major_locator(LogLocator(base=10.0))
    ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(LogLocator(base=10.0))
    ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1))
    ax.yaxis.set_minor_formatter(NullFormatter())

    # diagonal y = x
    xx = np.logspace(np.log10(xmin / pad), np.log10(xmax * pad), 200)
    ax.plot(xx, xx, "k--", linewidth=1)

    # square plot
    ax.set_aspect("equal", adjustable="box")

    ax.set_xlabel(order[0])
    ax.set_ylabel(order[1])
    ax.set_title(dist_name + " - Layer Depth")
    plt.colorbar(sc, ax=ax)
    plt.savefig(
        saving_dir
        + dist_name
        + "_"
        + figure_name
        + "_scatter_plot_coloring_layer_depth.svg",
        dpi=800,
    )
    plt.close()


# coloring wrt training type
def model_vs_model_training_type(
    inp1,
    inp2,
    dist_name,
    saving_dir,
    figure_name,
    order: Sequence[str] = ["Inp1", "Inp2"],
):

    x = inp1.flatten()
    y = inp2.flatten()

    # keep only positive values (required for log scale)
    mask = (x > 0) & (y > 0)
    x = x[mask]
    y = y[mask]

    xmin = min(x.min(), y.min())
    xmax = max(x.max(), y.max())

    model_names = ["1 2", "1 3", "1 4", "2 3", "2 4", "3 4"]
    # model_names = ["1 2", "1 3", "1 4", "1 5", "2 3", "2 4", "2 5", "3 4", "3 5", "4 5"]
    var_names = ["seed", "seed+aug", "pre-trained vs home-trained"]

    G, S = inp1.shape  # G=10, S=176
    group_idx = np.repeat(np.arange(G), S)

    cmap = plt.get_cmap("tab10")  # good discrete colormap
    colors = ListedColormap([cmap(i % len(group_idx)) for i in range(G)])

    fig, ax = plt.subplots(figsize=(10, 10))
    for g in range(G):
        if g == 0:
            label = var_names[0]
            col = colors[0]
        elif g in [1, 2, 4, 5, 7]:
            if g == 1:
                label = var_names[1]
            else:
                label = None
            col = colors[1]
        elif g in [3, 6, 8, 9]:
            if g == 3:
                label = var_names[2]
            else:
                label = None
            col = colors[2]

        mask = group_idx == g
        plt.scatter(x[mask], y[mask], color=col, s=20, alpha=0.9, label=label)

    # log scales
    ax.set_xscale("log")
    ax.set_yscale("log")

    pad = 1.05  # 5% padding

    # equal limits
    ax.set_xlim(xmin / pad, xmax * pad)
    ax.set_ylim(xmin / pad, xmax * pad)

    # diagonal y = x
    xx = np.logspace(np.log10(xmin / pad), np.log10(xmax * pad), 200)
    ax.plot(xx, xx, "k--", linewidth=1)

    # square plot
    ax.set_aspect("equal", adjustable="box")

    ax.set_xlabel(order[0])
    ax.set_ylabel(order[1])
    ax.set_title(dist_name + " - Training Type")

    labels = [
        "Model " + model_names[g][0] + " vs Model " + model_names[g][2]
        for g in range(len(model_names))
    ]

    label_to_color = {labels[i]: colors.colors[i] for i in range(len(labels))}

    legend_elements = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=label_to_color[k],
            markersize=8,
            label=f"{k}",
        )
        for k in label_to_color
    ]

    ax.legend(handles=legend_elements)

    plt.savefig(
        saving_dir
        + dist_name
        + "_"
        + figure_name
        + "_scatter_plot_coloring_training_type.svg",
        dpi=800,
    )
    plt.close()


# coloring wrt layer type
def model_vs_model_layer_type(
    inp1,
    inp2,
    dist_name,
    saving_dir,
    figure_name,
    all_layernames_path,
    order: Sequence[str] = ["Inp1", "Inp2"],
):

    x = inp1.flatten()
    y = inp2.flatten()

    # keep only positive values (required for log scale)
    mask = (x > 0) & (y > 0)
    x = x[mask]
    y = y[mask]

    xmin = min(x.min(), y.min())
    xmax = max(x.max(), y.max())

    with open(
        all_layernames_path,
        "r",
        encoding="utf-8",
    ) as f:
        model_layers = json.load(f)

    layer_groups = []

    # layer_groups_for_ViT
    for layer_name in model_layers:
        if "layernorm" in layer_name and int(layer_name[10:11]) % 2 == 1:
            layer_groups.append(0)
        elif "layernorm" in layer_name and int(layer_name[10:11]) % 2 == 0:
            layer_groups.append(1)
        elif "linear" in layer_name and int(layer_name[7:8]) % 2 == 1:
            layer_groups.append(2)
        elif "linear" in layer_name and int(layer_name[7:8]) % 2 == 0:
            layer_groups.append(3)
        elif "add" in layer_name and layer_name[-1:] == "1":
            layer_groups.append(4)
        elif "add" in layer_name and layer_name[-1:] == "2":
            layer_groups.append(5)
        elif "add" in layer_name:
            layer_groups.append(6)
        elif "gelu" in layer_name:
            layer_groups.append(7)
        elif "attention" in layer_name:
            layer_groups.append(8)
        elif "conv" in layer_name:
            layer_groups.append(9)

    G, S = inp1.shape  # G=10, S=176
    layer_groups_idx = np.tile(layer_groups, G)

    cmap = plt.get_cmap("tab10")
    colors = ListedColormap([cmap(i % 10) for i in range(10)])

    fig, ax = plt.subplots(figsize=(14, 10))
    sc = ax.scatter(
        x,
        y,
        c=layer_groups_idx,
        s=20,
        alpha=0.9,
        cmap=colors,
    )

    # log scales
    ax.set_xscale("log")
    ax.set_yscale("log")

    pad = 1.05  # 5% padding

    # equal limits
    ax.set_xlim(xmin / pad, xmax * pad)
    ax.set_ylim(xmin / pad, xmax * pad)

    # diagonal y = x
    xx = np.logspace(np.log10(xmin / pad), np.log10(xmax * pad), 200)
    ax.plot(xx, xx, "k--", linewidth=1)

    # square plot
    ax.set_aspect("equal", adjustable="box")

    ax.set_xlabel(order[0])
    ax.set_ylabel(order[1])
    ax.set_title(dist_name + " - Model Pair")

    labels = [
        "layernorm_1",
        "layernorm_2",
        "linear_1",
        "linear_2",
        "add_1",
        "add_2",
        "add",
        "gelu",
        "attention",
        "conv",
    ]

    label_to_color = {labels[i]: colors.colors[i] for i in range(len(labels))}

    legend_elements = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=label_to_color[k],
            markersize=8,
            label=f"{k}",
        )
        for k in label_to_color
    ]

    ax.legend(handles=legend_elements)

    plt.savefig(
        saving_dir
        + dist_name
        + "_"
        + figure_name
        + "_scatter_plot_coloring_layer_type.svg",
        dpi=800,
    )
    plt.close()


## Dist vs Dist scatter plots with different colorings


def dist_vs_dist_layer_depth(
    inp1,
    inp2,
    saving_dir,
    figure_name,
    order: Sequence[str] = ["Inp1", "Inp2"],
):

    x = inp1.flatten()
    y = inp2.flatten()

    # keep only positive values (required for log scale)
    mask = (x > 0) & (y > 0)
    x = x[mask]
    y = y[mask]

    G, S = inp1.shape
    S = int(x.shape[0] / 10)  # G=10, S=176
    layer_idx = np.tile(np.arange(S), G)

    xmin = min(x.min(), y.min())
    xmax = max(x.max(), y.max())

    norm_layer = Normalize(vmin=np.min(layer_idx), vmax=np.max(layer_idx))

    fig, ax = plt.subplots(figsize=(13, 10))
    sc = ax.scatter(
        x,
        y,
        c=layer_idx,
        s=20,
        alpha=0.9,
        cmap="plasma",
        norm=norm_layer,
    )

    # log scales
    ax.set_xscale("log")
    ax.set_yscale("log")

    pad = 1.1  # 5% padding

    ax.set_xlim(xmin / pad, xmax * pad)
    ax.set_ylim(xmin / pad, xmax * pad)

    ax.xaxis.set_major_locator(LogLocator(base=10.0))
    ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(LogLocator(base=10.0))
    ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1))
    ax.yaxis.set_minor_formatter(NullFormatter())

    # diagonal y = x
    xx = np.logspace(np.log10(xmin / pad), np.log10(xmax * pad), 200)
    ax.plot(xx, xx, "k--", linewidth=1)

    # square plot
    ax.set_aspect("equal", adjustable="box")

    ax.set_xlabel(order[0])
    ax.set_ylabel(order[1])

    # remove the box around the plot
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.set_title(order[0] + " vs " + order[1] + " - Layer Depth")
    plt.colorbar(sc, ax=ax)

    plt.savefig(
        saving_dir
        + order[0]
        + "_vs_"
        + order[1]
        + "_"
        + figure_name
        + "_scatter_plot_coloring_layer_depth.svg",
        dpi=800,
    )
    plt.close()


def dist_vs_dist_training_type(
    inp1,
    inp2,
    saving_dir,
    figure_name,
    order: Sequence[str] = ["Inp1", "Inp2"],
):
    var_names = ["seed", "seed+aug", "pre-trained vs home-trained"]

    colors = [
        "#EC2E2E",  # strong red
        "#1E88E5",  # blue
        "#FFC107",  # yellow
        "#16CCAD",  # teal
        "#117733",  # dark green
        "#332288",  # deep purple
        "#AA4499",  # magenta
        "#999933",  # olive
        "#CC6677",  # muted rose
        "#88CCEE",  # light cyan
    ]

    x = inp1.flatten()
    y = inp2.flatten()

    G, S = inp1.shape  # G=10, S=176
    group_idx = np.repeat(np.arange(G), S)

    plt.figure(figsize=(10, 10))
    for g in range(G):
        if g == 0:
            label = var_names[0]
            col = colors[0]
        elif g in [1, 2, 4, 5, 7]:
            if g == 1:
                label = var_names[1]
            else:
                label = None
            col = colors[1]
        elif g in [3, 6, 8, 9]:
            if g == 3:
                label = var_names[2]
            else:
                label = None
            col = colors[2]

        mask = group_idx == g
        plt.scatter(x[mask], y[mask], color=col, s=20, alpha=0.9, label=label)

    plt.xlabel(order[0])
    plt.ylabel(order[1])
    plt.legend(title="Variation Types", frameon=True, loc="best")
    plt.tight_layout()

    plt.savefig(
        saving_dir
        + order[0]
        + "_vs_"
        + order[1]
        + "_"
        + figure_name
        + "_scatter_plot_coloring_training_type.svg",
        dpi=800,
    )
    plt.close()


def dist_vs_dist_layer_type(
    inp1,
    inp2,
    dist_name,
    saving_dir,
    figure_name,
    all_layernames_path,
    order: Sequence[str] = ["Inp1", "Inp2"],
):
    x = inp1.flatten()
    y = inp2.flatten()

    # keep only positive values (required for log scale)
    mask = (x > 0) & (y > 0)
    x = x[mask]
    y = y[mask]

    with open(
        all_layernames_path,
        "r",
        encoding="utf-8",
    ) as f:
        model_layers = json.load(f)

    layer_groups = []

    for layer_name in model_layers:

        part1, part2, part3 = split_string(layer_name)

        if "layernorm" in layer_name and int(part2) % 2 == 1:
            layer_groups.append(0)
        elif "layernorm" in layer_name and int(part2) % 2 == 0:
            layer_groups.append(1)
        elif "linear" in layer_name and int(part2) % 2 == 1:
            layer_groups.append(2)
        elif "linear" in layer_name and int(part2) % 2 == 0:
            layer_groups.append(3)
        elif "add" in layer_name and layer_name[-1:] == "1":
            layer_groups.append(4)
        elif "add" in layer_name and layer_name[-1:] == "2":
            layer_groups.append(5)
        elif "add" in layer_name:
            layer_groups.append(6)
        elif "gelu" in layer_name:
            layer_groups.append(7)
        elif "attention" in layer_name:
            layer_groups.append(8)
        elif "conv" in layer_name:
            layer_groups.append(9)

    G, S = inp1.shape  # G=10, S=176
    layer_groups_idx = np.tile(layer_groups, G)

    cmap = plt.get_cmap("tab10")
    colors = ListedColormap([cmap(i % 10) for i in range(10)])

    fig, ax = plt.subplots(figsize=(10, 10))
    sc = ax.scatter(
        x,
        y,
        c=layer_groups_idx,
        s=20,
        alpha=0.9,
        cmap=colors,
    )

    ax.set_xlabel(order[0])
    ax.set_ylabel(order[1])

    labels = [
        "layernorm_1",
        "layernorm_2",
        "linear_1",
        "linear_2",
        "add_1",
        "add_2",
        "add",
        "gelu",
        "attention",
        "conv",
    ]

    label_to_color = {labels[i]: colors.colors[i] for i in range(len(labels))}

    legend_elements = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=label_to_color[k],
            markersize=8,
            label=f"{k}",
        )
        for k in label_to_color
    ]

    ax.legend(handles=legend_elements)

    plt.savefig(
        saving_dir
        + order[0]
        + "_vs_"
        + order[1]
        + "_"
        + figure_name
        + "_scatter_plot_coloring_layer_type.svg",
        dpi=800,
    )
    plt.close()


def split_string(s):
    pattern = re.compile(r"^([a-zA-Z]+)_(\d{1,3})_(\d{1,3})$")
    m = pattern.match(s)
    if not m:
        return [None, None, None]
    return m.group(1), m.group(2), m.group(3)


def stack_diags(dist, dist_name, num_models, num_layers_per_model, saving_dir):

    blocks = (
        dist.reshape(
            (num_models, num_layers_per_model, num_models, num_layers_per_model)
        )
        .transpose(0, 2, 1, 3)
        .reshape(num_models * num_models, num_layers_per_model, num_layers_per_model)
    )
    all_idx = np.triu(
        np.arange(num_models * num_models).reshape(num_models, num_models), k=1
    )
    idx = all_idx[np.where(all_idx != 0)]

    model_idx = 0

    stack_diags = np.zeros(
        (int(num_models * (num_models - 1) / 2), num_layers_per_model)
    )

    for i in idx:
        diags = np.diag(blocks[i])
        stack_diags[model_idx, :] = diags
        model_idx += 1

    np.save(
        saving_dir + "_stacked_diags.npy",
        stack_diags,
    )
