import os
import h5py
import random
import numpy as np
from EvaluateBayesComp import create_configs
from EvaluateBayesComp import compute_distances
from EvaluateBayesComp.system_dirs import get_dirs
from BayesCompare.dist_utils import simplify_string
from BayesCompare.distances import DISTANCES
import argparse

"""
Creates random workers for computing distances for experiment 1 & 2.
"""

DIRS = get_dirs()


def worker(config):
    compute_distances.compute_dists(config)


def check_work_done(job_config):

    measure_name = simplify_string(job_config["measure"][0])

    print(f"Measure name is {measure_name}")

    if measure_name in DISTANCES["ours"]:

        hdf_filename = os.path.join(
            DIRS["dist_path"],
            "dists",
            "merged_dists",
            "dist_"
            + job_config["merged_covs_filename"]
            + "_imseed_"
            + str(job_config["ims_seed"])
            + "_N_"
            + str(job_config["num_ims"])
            + "_bval_"
            + str(job_config["noise_bs"][0])
            + "_"
            + measure_name
            + ".hdf5",
        )

    elif measure_name in DISTANCES["others"]:

        hdf_filename = os.path.join(
            DIRS["dist_path"],
            "dists",
            "merged_dists",
            "dist_"
            + job_config["merged_covs_filename"]
            + "_imseed_"
            + str(job_config["ims_seed"])
            + "_N_"
            + str(job_config["num_ims"])
            + "_"
            + measure_name
            + ".hdf5",
        )

    if os.path.exists(hdf_filename):

        print(f"File already exists: {hdf_filename}")

        try:
            with h5py.File(hdf_filename, "r") as f:

                dist = f["dist"][...]

                tril_idx = np.tril_indices(dist.shape[0], k=-1)
                nan_mask = np.isnan(dist[tril_idx])
                indices = [
                    [int(i), int(j)]
                    for i, j in zip(tril_idx[0][nan_mask], tril_idx[1][nan_mask])
                ]

            if len(indices) == 0:
                print("This distance is already computed.")
                return False
            elif len(indices) > 0:
                print("This distance is not fully computed. Continuing computation.")
                return True

        except (OSError, BlockingIOError) as e:
            print("Distance is used by another job.")
            return False
    else:
        return True


def random_worker_spawn(exp_no):
    # create a list of all configs corresponding to all jobs to be done & shuffle
    all_job_configs = create_configs.create_dist_config(exp_no)
    random.shuffle(all_job_configs)

    # iterate through all the jobs
    for job_config in all_job_configs:

        if check_work_done(job_config):
            worker(job_config)

        else:
            continue


def main(exp_num):
    random_worker_spawn(exp_num)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--exp_number", type=str, required=True, help="Experiment number to run."
    )
    args = parser.parse_args()
    main(args.exp_number)


## create a list of configs to run: use a function for this called from source
## this function creates dictionary/list for configs given its caller is EXP1 or EXP2

## randomize list and iterate through it, using the following:

# - check if dist file exists:
#   - if exists: (try & catch)
#       - you can open:
#           - if no-nans: continue
#           - if it has nans: compute distances
#       - you cannot open: continue (go to the next item because this is worked on by another process)

# - if it doesnt exist:
#   - start computation of distance with that config
