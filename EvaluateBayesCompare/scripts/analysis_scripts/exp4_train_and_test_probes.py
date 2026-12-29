import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from EvaluateBayesComp.system_dirs import get_dirs
import tqdm
import os
import h5py
import json
import argparse
import pandas as pd

DIRS = get_dirs()
IMS_DIR = os.path.join(DIRS["input_images"], "CUB_200_2011")


def create_config(model_name):
    shared_by_model = {
        "resnet50": {
            "checkpoint_dirs": [
                "snapshot_ep99_seed128_iter7.pth",
                "snapshot_ep99_seed333_iter8.pth",
                "snapshot_ep200_seed122_iter6.pth",
                "snapshot_ep200_seed400_iter4.pth",
            ],
            "model_name": "resnet50",
            "seeds": ["128", "333", "122", "400"],
            "model_weights_name": "ResNet50_IMAGENET1K_V1",
            "wanted_layers_dir": "resnet50_relu2s.json",
            "covs_filename": "covs_resnet50_relu2s_no_mean_sub",
        },
        "vit_b_16": {
            "checkpoint_dirs": [
                "snapshot_ep199_seed111_iter4.pth",
                "snapshot_ep199_seed222_iter6.pth",
                "snapshot_ep200_seed888_iter4.pth",
                "snapshot_ep200_seed999_iter4.pth",
            ],
            "model_name": "vit_b_16",
            "seeds": ["111", "222", "888", "999"],
            "model_weights_name": "ViT_B_16_IMAGENET1K_V1",
            "wanted_layers_dir": "vit_b_16_layernorm2s.json",
            "covs_filename": "covs_vit_b_16_layernorm2s_no_mean_sub",
        },
        "swin_t": {
            "checkpoint_dirs": [
                "snapshot_ep294_seed890_iter1.pth",
                "snapshot_ep293_seed789_iter1.pth",
                "snapshot_ep300_seed741_iter1.pth",
                "snapshot_ep299_seed963_iter1.pth",
            ],
            "model_name": "swin_t",
            "seeds": ["890", "789", "741", "963"],
            "model_weights_name": "Swin_T_IMAGENET1K_V1",
            "wanted_layers_dir": "swin_t_layernorm1s.json",
            "covs_filename": "covs_swin_t_layernorms_no_mean_sub",
        },
        "swin_v2_s": {
            "checkpoint_dirs": [
                "snapshot_ep294_seed777_iter3.pth",
                "snapshot_ep300_seed888_iter2.pth",
                "snapshot_ep290_seed999_iter2.pth",
                "snapshot_ep297_seed963_iter2.pth",
            ],
            "model_name": "swin_v2_s",
            "seeds": ["777", "888", "999", "963"],
            "model_weights_name": "Swin_V2_S_IMAGENET1K_V1",
            "wanted_layers_dir": "swin_v2_s_add1s.json",
            "covs_filename": "covs_swin_v2_s_adds_no_mean_sub",
        },
        "convnext_tiny": {
            "checkpoint_dirs": [
                "snapshot_ep577_seed555_iter3.pth",
                "snapshot_ep297_seed600_iter2.pth",
                "snapshot_ep288_seed700_iter2.pth",
                "snapshot_ep293_seed800_iter2.pth",
            ],
            "model_name": "convnext_tiny",
            "seeds": ["555", "600", "700", "800"],
            "model_weights_name": "ConvNeXt_Tiny_IMAGENET1K_V1",
            "wanted_layers_dir": "convnext_tiny_adds.json",
            "covs_filename": "covs_convnext_adds_no_mean_sub",
        },
        "efficientnet_v2_s": {
            "checkpoint_dirs": [
                "snapshot_ep341_seed800_iter3.pth",
                "snapshot_ep350_seed900_iter3.pth",
                "snapshot_ep346_seed888_iter3.pth",
                "snapshot_ep345_seed999_iter2.pth",
            ],
            "model_name": "efficientnet_v2_s",
            "seeds": ["800", "900", "888", "999"],
            "model_weights_name": "EfficientNet_V2_S_IMAGENET1K_V1",
            "wanted_layers_dir": "efficientnet_v2_s_adds_batchnorms.json",
            "covs_filename": "covs_efficientnet_adds_bns_no_mean_sub",
        },
    }

    config_dict = []
    config_dict = shared_by_model[model_name].copy()
    config_dict["model_name"] = model_name
    config_dict["out_dir"] = DIRS["exp4_output_path"]
    config_dict["projected_acts_dir"] = os.join(DIRS["exp4_output_path"], "activations")

    return config_dict


def train_and_test(
    train_acts,
    train_labels,
    test_acts,
    test_labels,
    n_splits=5,
    random_state=42,
    max_iter=2000,
):
    C_grid = np.logspace(-3, 3, 13)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    pipe = Pipeline(
        [
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(l1_ratio=0, max_iter=max_iter)),
        ]
    )
    param_grid = {"clf__C": C_grid}
    search = GridSearchCV(
        pipe,
        param_grid,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
        refit=True,
    )
    search.fit(train_acts, train_labels)

    best_pipe = search.best_estimator_
    y_pred = best_pipe.predict(test_acts)

    return {
        "best_C": search.best_params_["clf__C"],
        "cv_best_accuracy": search.best_score_,
        "cv_results": search.cv_results_,
        "test_accuracy": accuracy_score(test_labels, y_pred),
        "test_balanced_accuracy": balanced_accuracy_score(test_labels, y_pred),
        "fitted_pipeline": best_pipe,
        "test_predictions": y_pred,
    }


def setup(model_args):
    with open(
        os.path.join(DIRS["configs_path"], model_args["wanted_layers_dir"]),
        "r",
        encoding="utf-8",
    ) as f:
        wanted_layers = json.load(f)

    records = []
    wanted_layer_names = list(wanted_layers.keys())

    layer_out_list_train = [
        f"{model_args["projected_acts_dir"]}/activations_train_{model_args["model_name"]}_{layer_name}.hdf5"
        for layer_name in wanted_layer_names
    ]
    layer_out_list_test = [
        f"{model_args["projected_acts_dir"]}/activations_test_{model_args["model_name"]}_{layer_name}.hdf5"
        for layer_name in wanted_layer_names
    ]

    for k, layer_file_train in enumerate(
        tqdm.tqdm(layer_out_list_train, desc="Layer Files", position=1)
    ):
        projected_acts_auto_train = np.load(
            f"{model_args["projected_acts_dir"]}/projected_acts_auto_train_{model_args["model_name"]}_{wanted_layer_names[k]}.npy",
        )
        projected_acts_auto_test = np.load(
            f"{model_args["projected_acts_dir"]}/projected_acts_auto_test_{model_args["model_name"]}_{wanted_layer_names[k]}.npy",
        )
        with h5py.File(
            layer_file_train,
            "r",
        ) as f:
            train_image_filenames = f["filenames"][:]

        with h5py.File(
            layer_out_list_test[k],
            "r",
        ) as f:
            test_image_filenames = f["filenames"][:]

        id_to_filename = {}
        with open(os.path.join(IMS_DIR, "images.txt"), "r") as f:
            for line in f:
                image_id, filename = line.strip().split()
                id_to_filename[int(image_id)] = filename

        id_to_label = {}
        with open(os.path.join(IMS_DIR, "image_class_labels.txt"), "r") as f:
            for line in f:
                image_id, label = line.strip().split()
                id_to_label[int(image_id)] = int(label)

        filename_to_label = {
            id_to_filename[image_id]: label for image_id, label in id_to_label.items()
        }
        train_image_filenames = np.array(
            [f.decode("utf-8") for f in train_image_filenames]
        )
        train_labels = [
            filename_to_label[filename] for filename in train_image_filenames
        ]
        test_image_filenames = np.array(
            [f.decode("utf-8") for f in test_image_filenames]
        )
        test_labels = [filename_to_label[filename] for filename in test_image_filenames]
        lin_prob_result = train_and_test(
            projected_acts_auto_train,
            train_labels,
            projected_acts_auto_test,
            test_labels,
        )
        records.append(
            {
                "architecture": model_args["model_name"],
                "model_name": model_args["model_name"],
                "layer": wanted_layer_names[k],
                "test_accuracy": lin_prob_result["test_accuracy"],
                "test_balanced_accuracy": lin_prob_result["test_balanced_accuracy"],
                "best_k": lin_prob_result["best_C"],
                "cv_best_accuracy": lin_prob_result["cv_best_accuracy"],
                "test_predictions": lin_prob_result["test_predictions"],
            }
        )

    results_df = pd.DataFrame(records)
    results_df.to_pickle(
        f"{model_args["out_dir"]}/cub_generalization_results_auto_{model_args["model_name"]}.pkl",
    )


def main(model):
    config = create_config(model)
    print(f"Now getting probes for {model}")
    setup(config)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_name",
        type=str,
        required=True,
        help="Model name to train and test the probes for",
    )
    args = parser.parse_args()

    main(args.model_name)
