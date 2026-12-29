import os
import re
import pickle
import numpy as np
from tqdm import tqdm
from pathlib import Path
from EvaluateBayesComp.system_dirs import get_dirs


DIRS = get_dirs()


def get_cov_filenames(covs_dir, cov_filename, imseed, N, bvals):

    dir_path = Path(covs_dir)
    cov_filenames = []

    if bvals:
        for bval in bvals:
            # normalized covariance filename pattern: covs_<something>_imseed_<number>_N_<number>_bval_<number>.npy
            pattern = re.compile(
                rf"^{cov_filename}_imseed_{imseed}_N_{N}_bval_{bval}.pkl$"
            )

            for file in dir_path.iterdir():
                if not file.is_file():
                    continue

                match = pattern.match(file.name)

                if match:
                    cov_filenames.append(covs_dir + "/" + file.name)

    else:
        # unnormalized covariance filename pattern: covs_<something>_imseed_<number>_N_<number>.npy
        pattern = re.compile(rf"^{cov_filename}_imseed_{imseed}_N_{N}.pkl$")

        for file in dir_path.iterdir():
            if not file.is_file():
                continue

            match = pattern.match(file.name)

            if match:
                cov_filenames.append(covs_dir + "/" + file.name)

    return cov_filenames


def merge_cov_files(model_args):

    covs_filename_list = []

    for i, model_name in tqdm(
        enumerate(model_args["model_names"]), desc="Models", position=1
    ):

        bvals = model_args.get("noise_bs", None)
        covs_filename_list += get_cov_filenames(
            os.path.join(DIRS["result_path"], "covs", model_name),
            model_args["cov_filenames"][i],
            model_args["ims_seed"],
            model_args["num_ims"],
            bvals,
        )

    collect_covs = []
    print("The following cov files are merging right now:")

    for filename in covs_filename_list:

        with open(filename, "rb") as f:
            covs_dicts = pickle.load(f)

        if bvals:
            print(filename)
            collect_covs.append(covs_dicts)

        else:
            covs = []
            print(filename)

            for cov_dict in covs_dicts:
                covs.append(list(cov_dict.values()))

            covs = np.stack(covs)
            covs = covs.reshape(
                covs.shape[0] * covs.shape[1], covs.shape[2], covs.shape[3]
            )

            collect_covs.append(covs)

    merged_covs = np.concatenate(collect_covs, axis=0)

    if bvals:
        merged_cov_full_filename = os.path.join(
            DIRS["merged_covs_path"],
            model_args["merged_covs_filename"]
            + "_imseed_"
            + str(model_args["ims_seed"])
            + "_N_"
            + str(model_args["num_ims"])
            + "_bval_"
            + str(model_args["noise_bs"][0])
            + ".pkl",
        )
    else:
        merged_cov_full_filename = os.path.join(
            DIRS["merged_covs_path"],
            model_args["merged_covs_filename"]
            + "_imseed_"
            + str(model_args["ims_seed"])
            + "_N_"
            + str(model_args["num_ims"])
            + ".pkl",
        )

    with open(merged_cov_full_filename, "wb") as pkl_file:
        pickle.dump(merged_covs, pkl_file)
