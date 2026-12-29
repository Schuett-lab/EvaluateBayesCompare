import os
import BayesCompare as bc
import numpy as np
from .system_dirs import get_dirs
from BayesCompare.distances import DISTANCES
from BayesCompare.dist_utils import simplify_string


DIRS = get_dirs()


def compute_dists(model_args):

    measure_name = simplify_string(model_args["measure"][0])

    if measure_name in DISTANCES["ours"]:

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

        try:
            print(f"Now computing {measure_name} for the cov file: {cov_filename}")

            bc.measure_dist_parallel(
                covs_dir=cov_filename,
                output_dir=os.path.join(DIRS["dist_path"], "dists", "merged_dists"),
                meas_name=model_args["measure"],
                normalize=False,  # because these cov matrices are already normalized and noise added, no need to normalize again, and the noise addition is False by default for this function
                samples_jsd_tvd=10000,
                generator=np.random.Generator(np.random.SFC64(100)),
            )

        except (OSError, BlockingIOError) as e:
            print("Distance is used by another job.")

    elif measure_name in DISTANCES["others"]:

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

        try:

            print(f"Now computing {measure_name} for the cov file: {cov_filename}")

            if measure_name != "procrustes" and measure_name != "nbs":
                bc.measure_dist_parallel(
                    covs_dir=cov_filename,
                    output_dir=os.path.join(DIRS["dist_path"], "dists", "merged_dists"),
                    meas_name=model_args["measure"],
                    normalize=True,  # because these cov matrices are neither normalize nor noise added, they should be normalized for the "other" distances, but no noise is added
                    lmbd=0.01,
                    k=10,
                )
            elif measure_name == "procrustes" or measure_name == "nbs":
                bc.measure_dist_parallel(
                    covs_dir=cov_filename,
                    output_dir=os.path.join(DIRS["dist_path"], "dists", "merged_dists"),
                    meas_name=model_args["measure"],
                    normalize=False,  # for procrustes, we need the covariance matrices to be unnormalized and no noise added!!
                )

        except (OSError, BlockingIOError) as e:
            print("Distance is used by another job.")

    else:
        raise NotImplementedError(f"Measure is not implemented: {measure_name}")
