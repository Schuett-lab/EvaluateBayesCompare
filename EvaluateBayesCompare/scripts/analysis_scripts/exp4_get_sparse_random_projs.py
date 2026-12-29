import os
import json
import h5py
import tqdm
import numpy as np
from EvaluateBayesComp.system_dirs import get_dirs
from sklearn.random_projection import SparseRandomProjection as srp

DIRS = get_dirs()

MODELS = [
    "resnet50",
    "vit_b_16",
    "swin_t",
    "swin_v2_s",
    "convnext_tiny",
    "efficientnet_v2_s",
]


def create_config():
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
            "covs_filename": "covs_resnet50_relu2s",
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
            "covs_filename": "covs_vit_b_16_layernorm2s",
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
            "covs_filename": "covs_swin_t_layernorms",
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
            "covs_filename": "covs_swin_v2_s_adds",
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
            "covs_filename": "covs_convnext_adds",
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
            "covs_filename": "covs_efficientnet_adds_bns",
        },
    }

    all_dicts = []

    for model_name in MODELS:
        config_dict = []
        config_dict = shared_by_model[model_name].copy()
        config_dict["model_name"] = model_name
        config_dict["out_dir"] = os.join(DIRS["exp4_output_path"], "activations")

        all_dicts.append(config_dict)

    return all_dicts


def project_and_save_activations(model_args):
    with open(
        os.path.join(DIRS["configs_path"], model_args["wanted_layers_dir"]),
        "r",
        encoding="utf-8",
    ) as f:
        wanted_layers = json.load(f)

    wanted_layer_names = list(wanted_layers.keys())
    srp_auto = srp(n_components="auto", eps=0.1, random_state=42)

    layer_out_list_train = [
        f"{model_args["out_dir"]}/activations_train_{model_args["model_name"]}_{layer_name}.hdf5"
        for layer_name in wanted_layer_names
    ]
    layer_out_list_test = [
        f"{model_args["out_dir"]}/activations_test_{model_args["model_name"]}_{layer_name}.hdf5"
        for layer_name in wanted_layer_names
    ]

    for k, layer_file_train in enumerate(
        tqdm.tqdm(layer_out_list_train, desc="Layer Files", position=1)
    ):

        with h5py.File(
            layer_file_train,
            "r",
        ) as f:
            activations_train = f["activations"][:]

        with h5py.File(
            layer_out_list_test[k],
            "r",
        ) as f:
            activations_test = f["activations"][:]

        projected_acts_auto_train = srp_auto.fit_transform(activations_train)
        projected_acts_auto_test = srp_auto.transform(activations_test)

        np.save(
            f"{model_args["out_dir"]}/projected_acts_auto_train_{model_args["model_name"]}_{wanted_layer_names[k]}.npy",
            projected_acts_auto_train,
        )
        np.save(
            f"{model_args["out_dir"]}/projected_acts_auto_test_{model_args["model_name"]}_{wanted_layer_names[k]}.npy",
            projected_acts_auto_test,
        )


def main():
    config = create_config()
    for config_elem in config:
        project_and_save_activations(config_elem)


if __name__ == "__main__":
    main()
