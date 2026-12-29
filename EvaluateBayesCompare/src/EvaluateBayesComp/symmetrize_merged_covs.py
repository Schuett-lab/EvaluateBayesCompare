import os
import pickle
import numpy as np
from EvaluateBayesComp.system_dirs import get_dirs

DIRS = get_dirs()


def symmetrize_covs(cov_list):
    symmetrized_list = []

    for cov in cov_list:
        symmetrized_list.append((cov + cov.T) / 2)

    return np.array(symmetrized_list)


def symmetrize_merged_covs(model_args):

    bvals = model_args.get("noise_bs", None)

    if bvals:

        cov_filename = os.path.join(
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

        if not os.path.exists(cov_filename):
            raise FileNotFoundError(f"File not found: {cov_filename}")

        with open(cov_filename, "rb") as f:
            covs_dicts = pickle.load(f)

        symmetrized_covs = symmetrize_covs(covs_dicts)

        with open(cov_filename, "wb") as pkl_file:
            pickle.dump(symmetrized_covs, pkl_file)

        print(f"Symmetrized and saved merged cov file: {cov_filename}")

    else:

        cov_filename = os.path.join(
            DIRS["merged_covs_path"],
            model_args["merged_covs_filename"]
            + "_imseed_"
            + str(model_args["ims_seed"])
            + "_N_"
            + str(model_args["num_ims"])
            + ".pkl",
        )

        if not os.path.exists(cov_filename):
            raise FileNotFoundError(f"File not found: {cov_filename}")

        with open(cov_filename, "rb") as f:
            covs_dicts = pickle.load(f)

        symmetrized_covs = symmetrize_covs(covs_dicts)

        with open(cov_filename, "wb") as pkl_file:
            pickle.dump(symmetrized_covs, pkl_file)

        print(f"Symmetrized and saved merged cov file: {cov_filename}")
