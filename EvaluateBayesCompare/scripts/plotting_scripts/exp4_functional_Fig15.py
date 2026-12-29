import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
from pathlib import Path
from EvaluateBayesComp.system_dirs import get_dirs
from plot_style import (
    apply_style,
    get_fig,
    PALETTE,
)

DIRS = get_dirs()
home_path = Path.home()

dataframe_path = os.path.join(DIRS["exp4_output_path"], "/all_model_results.pkl")
figure_saving_path = os.path.join(home_path, "figures/")


def exp4_bar_graph(
    dataframe_dir,
    nn_model_names,
    labels_list,
    im_set,
    projection_comp,
    noise_level,
    nn_labels,
):
    df = pd.read_pickle(dataframe_dir)
    mapping = {
        "resnet50": "ResNet50",
        "vit_b_16": "ViT-B/16",
        "swin_t": "Swin\nTiny",
        "swin_v2_s": "Swin V2\nSmall",
        "convnext_tiny": "ConvNeXt\nTiny",
        "efficientnet_v2_s": "EfficientNet V2\nSmall",
    }
    df["model"] = df["model"].map(mapping)

    df_selected = df[
        (df["image_set"] == im_set)
        & (df["projection_comps"] == projection_comp)
        & ((df["noise_level"] == noise_level) | (df["noise_level"].isna()))
    ]
    plot_df = df_selected.pivot(
        index="model", columns="dist_name", values="spearmans_rho"
    )
    plot_df = plot_df.reindex(
        index=nn_labels,
        columns=dists_list,
    )
    values = plot_df.to_numpy()

    values = np.abs(np.array(values))

    apply_style()

    n_groups = len(nn_model_names)
    n_bars = 13

    if values.shape != (n_groups, n_bars):
        raise ValueError(f"values must have shape ({n_groups}, {n_bars})")

    x = np.arange(n_groups)
    total_group_width = 0.8
    bar_width = total_group_width / n_bars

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
    ax.set_xticklabels(nn_labels)
    ax.set_ylabel("Spearman's Rho")
    ax.set_xlabel("Models")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.4, zorder=0)

    plt.tight_layout()
    plt.savefig(
        figure_saving_path
        + f"/functional_bval_{noise_level}_imset_{im_set}_exp4_Fig15.svg",
        dpi=800,
    )
    1 + 1


dists_list = [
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
model_list = [
    "resnet50",
    "vit_b_16",
    "swin_t",
    "swin_v2_s",
    "convnext_tiny",
    "efficientnet_v2_s",
]
nn_labels = [
    "ResNet50",
    "ViT-B/16",
    "Swin\nTiny",
    "Swin V2\nSmall",
    "ConvNeXt\nTiny",
    "EfficientNet V2\nSmall",
]

projection_list = ["auto"]
noise_levels = ["20", "100", "500"]
im_set_list = ["mscoco", "cub_train", "cub_test"]

for projection in projection_list:
    for im_set in im_set_list:
        for noise_level in noise_levels:
            exp4_bar_graph(
                dataframe_path,
                model_list,
                dists_list,
                im_set=im_set,
                projection_comp=projection,
                noise_level=noise_level,
                nn_labels=nn_labels,
            )
