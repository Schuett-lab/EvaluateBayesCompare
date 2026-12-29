import os
import PIL
import re
import tqdm
import pickle
import numpy as np
import torch
import json
import torchvision
import torchlens as tl
import BayesCompare as bc
from EvaluateBayesComp.system_dirs import get_dirs
from pathlib import Path

DIRS = get_dirs()


def load_trained_model(model_name, model_dir, device="cuda"):
    """
    Loads the pretrained models from their directories.

    Parameters
    ----------
    model_name (str): Model name as used for creating an instance of that model in PyTorch Vision Models.
    model_dir (str): Directory of the checkpoint model whose weights will be used.
    device (str): 'cuda' or 'cpu' indicating which device model will be. By default it is 'cpu'

    Returns
    -------
    model (nn.Module): Loaded pretrained model in eval mode.
    """

    snapshot = torch.load(model_dir, map_location=torch.device(device))
    model = torchvision.models.get_model(model_name, weights=None).to(
        torch.device(device)
    )
    if model_name == "resnet50" and ("333" in model_dir or "128" in model_dir):
        model.load_state_dict(snapshot["model_state"])
    else:
        model.load_state_dict(snapshot["model"])

    return model.eval()


def get_model_weights(model_weights_name):
    """
    Gets the pre-trained model weights. This weights instance can be used
    both for loading the pretrained weights as well as transforms for the input images.

    Parameters
    ----------
    model_weights_name (str): Model weights name as used for the PyTorch Vision Models.

    Returns
    -------
    weighs (torchvision.models._api.WeightsEnum): Pretrained torchvision model weights (e.g., ResNet, EfficientNet,
        Swin-T, ViT).
    """

    if model_weights_name == "ResNet50_IMAGENET1K_V1":
        weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V1

    elif model_weights_name == "ResNet50_IMAGENET1K_V2":
        weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V2

    elif model_weights_name == "ViT_B_16_IMAGENET1K_V1":
        weights = torchvision.models.ViT_B_16_Weights.IMAGENET1K_V1

    elif model_weights_name == "Swin_T_IMAGENET1K_V1":
        weights = torchvision.models.Swin_T_Weights.IMAGENET1K_V1

    elif model_weights_name == "Swin_V2_S_IMAGENET1K_V1":
        weights = torchvision.models.Swin_V2_S_Weights.IMAGENET1K_V1

    elif model_weights_name == "ConvNeXt_Tiny_IMAGENET1K_V1":
        weights = torchvision.models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1

    elif model_weights_name == "EfficientNet_V2_S_IMAGENET1K_V1":
        weights = torchvision.models.EfficientNet_V2_S_Weights.IMAGENET1K_V1

    return weights


def get_seed_from_filename(filename):

    pattern = re.compile(r"image_filenames_seed_(\d+)_N_\d+\.txt$")
    m = pattern.match(filename)
    if m:
        seed = int(m.group(1))
        return seed
    else:
        raise ValueError(f"Invalid filename format: {filename}")


def save_im_filenames(selected_files, seed, N, im_folder):

    output_txt_filename = "image_filenames_seed_" + str(seed) + "_N_" + str(N) + ".txt"
    output_txt_path = os.path.join(im_folder, "im_filename_files", output_txt_filename)

    if Path(output_txt_path).exists():
        print(f"{output_txt_path} already exists")

    else:
        print(f"Image filename list is saved at {output_txt_path}")
        with open(output_txt_path, "w") as f:
            for name in selected_files:
                f.write(name + "\n")


# Process functions


def load_ims(model_args):
    """
    Loads the images from which the covariance matrices will be calculated.

    Parameters
    ----------
    model_args (dict): A dictionary consisting the parameters for input image filename directory/seed and number of images.

    Returns
    -------
    act_ims (list[torch.Tensor]): A list of transformed images.
    """

    ims_filename_file = model_args.get("ims_filename_file", None)
    im_folder = os.path.join(DIRS["input_images"])
    N = model_args["num_ims"]

    if ims_filename_file == None:

        seed = model_args.get(
            "ims_seed", np.random.SeedSequence().generate_state(1, dtype=np.uint32)[0]
        )

        print(f"Seed for the images is {seed}")

        rng = np.random.default_rng(seed)
        all_file_names = os.listdir(im_folder + "/mscoco/")
        selected_files = rng.choice(all_file_names, size=N, replace=False)

        save_im_filenames(selected_files, seed, N, im_folder)

    else:

        with open(os.path.join(im_folder, "im_filename_files", ims_filename_file)) as f:
            selected_files = [line.strip() for line in f]

        seed = get_seed_from_filename(ims_filename_file)

    ims = [
        PIL.Image.open(os.path.join(im_folder, "mscoco", f_name))
        for f_name in selected_files
    ]

    weights = get_model_weights(model_args["model_weights_name"])
    transforms = weights.transforms()
    transformed_ims = [transforms(im.convert("RGB")) for im in ims]
    act_ims = torch.stack(transformed_ims)

    return act_ims, seed


def load_models(model_args):
    """
    Loads the pretrained models (both self-trained and PyTorch pretrained).

    Parameters
    ----------
    model_args (dict): A dictionary consisting the parameters for the model name of the model to be
    loaded and its trained checkpoint directories.

    Returns
    -------
    models (list[nn.Module]): A list containing the loaded models in order.
    """

    if torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    print(f"Device is set as {device}")
    models = []

    for i, model_filename in enumerate(model_args["checkpoint_dirs"]):
        model_dir = os.path.join(
            DIRS["checkpoint_main_path"],
            model_args["model_name"],
            "checkpoints",
            "seed_" + model_args["seeds"][i],
            model_filename,
        )
        models.append(load_trained_model(model_args["model_name"], model_dir, device))

    weights = get_model_weights(model_args["model_weights_name"])
    models.append(
        torchvision.models.get_model(model_args["model_name"], weights=weights)
        .to(torch.device(device))
        .eval()
    )

    return models


def compute_cov(activations):

    if torch.is_tensor(list(activations.values())[0]):
        module = torch
        # x = activations.detach().clone() # we dont want the covs to be detached from the graph because we would like to use them for training
    elif isinstance(list(activations.values())[0], np.ndarray):
        module = np
    else:  # Also we can catch bad arguments (not mandatory)
        raise NotImplementedError(
            "Activations must be either a torch tensor or a numpy array."
        )

    covs = {}

    for layer_name, layer_acts in activations.items():
        # x = layer_acts - module.mean(layer_acts, 1, keepdims=True)
        layer_cov = module.matmul(layer_acts, layer_acts.T)
        covs[layer_name] = layer_cov

    return covs


def get_covs_from_activations(models_list, input_ims, im_seed, model_args):

    with open(
        os.path.join(DIRS["configs_path"], model_args["wanted_layers_dir"]),
        "r",
        encoding="utf-8",
    ) as f:
        wanted_layers = json.load(f)

    wanted_layer_names = list(wanted_layers.keys())
    wanted_layer_indices = list(wanted_layers.values())

    all_covs = []

    for model in tqdm.tqdm(models_list, desc="Models", position=1):

        model_activations = {}
        batch_activations = None

        for batch in tqdm.tqdm(
            torch.split(input_ims, model_args["im_batch_size"]),
            desc="Batches",
            position=2,
        ):

            new_batch = []

            model_history = tl.log_forward_pass(
                model,
                batch,
                layers_to_save="all",
                vis_opt="none",
                detach_saved_tensors=True,
                random_seed=100,
            )

            for i, idx in enumerate(wanted_layer_indices):
                activations = model_history[idx].tensor_contents
                new_batch.append(torch.reshape(activations, [activations.shape[0], -1]))

            if batch_activations is None:
                batch_activations = new_batch
            else:
                batch_activations = [
                    torch.cat((old, new), dim=0)
                    for old, new in zip(batch_activations, new_batch)
                ]

        model_activations = dict(zip(wanted_layer_names, batch_activations))
        model_activations = {k: v.detach().cpu() for k, v in model_activations.items()}
        model_covs = compute_cov(model_activations)

        all_covs.append(model_covs)

    # Save the models_covs_list which have all the wanted activations for all models
    cov_full_filename = (
        model_args["covs_filename"]
        + "_imseed_"
        + str(im_seed)
        + "_N_"
        + str(model_args["num_ims"])
        + ".pkl"
    )

    cov_dir = os.path.join(
        DIRS["result_path"], "covs", model_args["model_name"], cov_full_filename
    )

    Path(cov_dir).parent.mkdir(parents=True, exist_ok=True)

    print(f"Covariance filename is {cov_full_filename}")

    with open(cov_dir, "wb") as f:
        pickle.dump(all_covs, f, protocol=pickle.HIGHEST_PROTOCOL)


def normalize_covs(model_args, im_seed):
    """
    Loads the saved covariance matrices and trace-normalizes them with adding noise.
    Saves them with the addition of noise level in the original filename.

    Parameters
    ----------
    model_args (dict): A dictionary consisting the parameters for the noise levels,
    number of images used for obtaining the covariance matrices and filename of the covariance matrices to be saved.
    """

    cov_full_filename = (
        model_args["covs_filename"]
        + "_imseed_"
        + str(im_seed)
        + "_N_"
        + str(model_args["num_ims"])
    )

    with open(
        os.path.join(
            DIRS["result_path"],
            "covs",
            model_args["model_name"],
            cov_full_filename + ".pkl",
        ),
        "rb",
    ) as f:
        covs_dicts_list = pickle.load(f)

    covs = []

    for cov_dict in covs_dicts_list:
        covs.append(list(cov_dict.values()))

    covs = np.stack(covs)
    covs = covs.reshape(covs.shape[0] * covs.shape[1], covs.shape[2], covs.shape[3])

    for noise_b in tqdm.tqdm(
        model_args["noise_bs"], desc="Noise_Levels - Normalize Covs", position=1
    ):

        normed_cov_full_filename = cov_full_filename + "_bval_" + str(noise_b) + ".pkl"
        file_path = os.path.join(
            DIRS["result_path"],
            "covs",
            model_args["model_name"],
            normed_cov_full_filename,
        )

        if Path(file_path).exists():
            print(f"File at {file_path} already exists.")

        else:
            b = 1 / noise_b
            noise_level = model_args["num_ims"] * b / (1 + (model_args["num_ims"] * b))
            print(
                f"Normalized covariance file {normed_cov_full_filename} has the noise level = {noise_level}"
            )
            normalized_covs = bc.cov_utils.cov_trace_norm_sigma_N(
                covs, noise_var=noise_level
            )

            with open(file_path, "wb") as pkl_file:
                pickle.dump(normalized_covs, pkl_file)


def covs_from_activations(model_args):

    ims, ims_seed = load_ims(model_args)
    models_list = load_models(model_args)

    # directly saves the computed covs, so it doesn't return anything.
    get_covs_from_activations(models_list, ims, ims_seed, model_args)
    normalize_covs(model_args, ims_seed)
