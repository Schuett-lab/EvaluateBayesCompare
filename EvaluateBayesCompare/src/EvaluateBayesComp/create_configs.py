import numpy as np

NUM_IMS_EXP1 = 1000
NUM_IMS_EXP2 = [50, 100, 200, 500, 1000]

IMS_SEEDS_EXP1 = 985472  # old seed: 594568
all_seeds = np.random.SeedSequence(189245).generate_state(102, dtype=np.uint32).tolist()
IMS_SEEDS_EXP2 = all_seeds[100:]
NOISE_BS_EXP1 = [20, 50, 100, 200, 500]
NOISE_BS_EXP2 = [20, 100]

MODELS = [
    "resnet50",
    "vit_b_16",
    "swin_t",
    "swin_v2_s",
    "convnext_tiny",
    "efficientnet_v2_s",
]
MEASURES = [
    "wasserstein",
    "JSD",
    "TVD",
    "kldiv",
    "bhattacharyya",
    "hellinger",
    "cka",
    "gulp",
    "distcorr",
    "jaccard",
    "rsarank",
    "nbs",
]
IMS_BATCH_SIZE = 10


def create_cov_from_act_config(exp_no):

    models = [
        "swin_t",
        "swin_v2_s",
        "convnext_tiny",
        "efficientnet_v2_s",
    ]

    shared_by_model = {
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

    if exp_no == 1:

        # 6 jobs in total (for each model)
        for model_name in models:

            config_dict = []
            config_dict = shared_by_model[model_name].copy()
            config_dict["model_name"] = model_name
            config_dict["ims_seed"] = IMS_SEEDS_EXP1
            config_dict["num_ims"] = NUM_IMS_EXP1
            # config_dict["ims_filename_file"] = (
            #     "image_filenames_seed_"
            #     + str(IMS_SEEDS_EXP1)
            #     + "_N_"
            #     + str(NUM_IMS_EXP1)
            #     + ".txt"
            # )
            config_dict["noise_bs"] = NOISE_BS_EXP1
            config_dict["im_batch_size"] = IMS_BATCH_SIZE

            all_dicts.append(config_dict)

    elif exp_no == 2:

        # 3000 jobs in total (for each model, each num_ims, and each ims_seed)
        for model_name in models:
            for num_im in NUM_IMS_EXP2:
                for ims_seed in IMS_SEEDS_EXP2:

                    config_dict = []
                    config_dict = shared_by_model[model_name].copy()
                    config_dict["model_name"] = model_name
                    config_dict["ims_seed"] = ims_seed
                    config_dict["num_ims"] = num_im
                    config_dict["noise_bs"] = NOISE_BS_EXP2
                    config_dict["im_batch_size"] = IMS_BATCH_SIZE

                    all_dicts.append(config_dict)

    return all_dicts


def create_cov_config(exp_no):

    models = ["resnet50", "vit_b_16"]

    shared_by_model = {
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
    }

    all_dicts = []

    if exp_no == 1:

        # 6 jobs in total (for each model)
        for model_name in models:

            config_dict = []
            config_dict = shared_by_model[model_name].copy()
            config_dict["model_name"] = model_name
            config_dict["ims_seed"] = IMS_SEEDS_EXP1
            config_dict["num_ims"] = NUM_IMS_EXP1
            # config_dict["ims_filename_file"] = (
            #     "image_filenames_seed_"
            #     + str(IMS_SEEDS_EXP1)
            #     + "_N_"
            #     + str(NUM_IMS_EXP1)
            #     + ".txt"
            # )
            config_dict["noise_bs"] = NOISE_BS_EXP1

            all_dicts.append(config_dict)

    elif exp_no == 2:

        # 3000 jobs in total (for each model, each num_ims, and each ims_seed)
        for model_name in models:
            for num_im in NUM_IMS_EXP2:
                for ims_seed in IMS_SEEDS_EXP2:

                    config_dict = []
                    config_dict = shared_by_model[model_name].copy()
                    config_dict["model_name"] = model_name
                    config_dict["ims_seed"] = ims_seed
                    config_dict["num_ims"] = num_im
                    config_dict["noise_bs"] = NOISE_BS_EXP2

                    all_dicts.append(config_dict)

    return all_dicts


def create_merge_config(exp_no):

    shared_by_jobs = {
        "model_names": MODELS,
        "cov_filenames": [
            "covs_resnet50_relu2s",
            "covs_vit_b_16_layernorm2s",
            "covs_swin_t_layernorms",
            "covs_swin_v2_s_adds",
            "covs_convnext_adds",
            "covs_efficientnet_adds_bns",
        ],
    }

    all_dicts = []

    if exp_no == 1:

        config_dict = []
        config_dict = shared_by_jobs.copy()
        config_dict["noise_bs"] = None
        config_dict["ims_seed"] = IMS_SEEDS_EXP1
        config_dict["num_ims"] = NUM_IMS_EXP1
        config_dict["merged_covs_filename"] = "merged_covs_exp1"

        all_dicts.append(config_dict)

        # 5 jobs in total (each noise_level (5))
        for noise_b in NOISE_BS_EXP1:

            config_dict = []
            config_dict = shared_by_jobs.copy()
            config_dict["noise_bs"] = [noise_b]
            config_dict["ims_seed"] = IMS_SEEDS_EXP1
            config_dict["num_ims"] = NUM_IMS_EXP1
            config_dict["merged_covs_filename"] = "merged_covs_exp1"

            all_dicts.append(config_dict)

    elif exp_no == 2:

        # 500 jobs in total (each num_ims (5), and each ims_seed (100))
        for num_im in NUM_IMS_EXP2:
            for ims_seed in IMS_SEEDS_EXP2:

                config_dict = []
                config_dict = shared_by_jobs.copy()
                config_dict["noise_bs"] = None
                config_dict["ims_seed"] = ims_seed
                config_dict["num_ims"] = num_im
                config_dict["merged_covs_filename"] = "merged_covs_exp2"

                all_dicts.append(config_dict)

                for noise_b in NOISE_BS_EXP2:

                    config_dict = []
                    config_dict = shared_by_jobs.copy()
                    config_dict["noise_bs"] = [noise_b]
                    config_dict["ims_seed"] = ims_seed
                    config_dict["num_ims"] = num_im
                    config_dict["merged_covs_filename"] = "merged_covs_exp2"

                    all_dicts.append(config_dict)

    return all_dicts


def create_dist_config(exp_no):

    shared_by_jobs = {
        "model_names": MODELS,
        "cov_filenames": [
            "covs_resnet50_relu2s",
            "covs_vit_b_16_layernorm2s",
            "covs_swin_t_layernorms",
            "covs_swin_v2_s_adds",
            "covs_convnext_adds",
            "covs_efficientnet_adds_bns",
        ],
    }

    all_dicts = []

    if exp_no == 1:

        # 60 jobs in total (for each measure (12), each noise_level (5))
        for noise_b in NOISE_BS_EXP1:
            for measure in MEASURES:

                config_dict = []
                config_dict = shared_by_jobs.copy()
                config_dict["noise_bs"] = [noise_b]
                config_dict["measure"] = [measure]
                config_dict["ims_seed"] = IMS_SEEDS_EXP1
                config_dict["num_ims"] = NUM_IMS_EXP1
                config_dict["merged_covs_filename"] = "merged_covs_exp1"

                all_dicts.append(config_dict)

    elif exp_no == 2:

        # 6000 jobs in total (for each measure (12), each num_ims (5), and each ims_seed (100))
        for num_im in NUM_IMS_EXP2:
            for ims_seed in IMS_SEEDS_EXP2:
                for measure in MEASURES:
                    for noise_b in NOISE_BS_EXP2:

                        config_dict = []
                        config_dict = shared_by_jobs.copy()
                        config_dict["noise_bs"] = [noise_b]
                        config_dict["measure"] = [measure]
                        config_dict["ims_seed"] = ims_seed
                        config_dict["num_ims"] = num_im
                        config_dict["merged_covs_filename"] = "merged_covs_exp2"

                        all_dicts.append(config_dict)

    return all_dicts
