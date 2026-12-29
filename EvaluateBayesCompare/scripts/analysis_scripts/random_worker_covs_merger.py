import os
import random
from EvaluateBayesComp import merge_covs
from EvaluateBayesComp import create_configs
from EvaluateBayesComp.system_dirs import get_dirs
import argparse

"""
Creates random workers for merging covariance matrices of different models.
"""

DIRS = get_dirs()


def worker(config):
    merge_covs.merge_cov_files(config)


def check_work_done(job_config):

    bvals = job_config.get("noise_bs", None)

    if bvals:

        cov_full_filename = os.path.join(
            DIRS["merged_covs_path"],
            job_config["merged_covs_filename"]
            + "_imseed_"
            + str(job_config["ims_seed"])
            + "_N_"
            + str(job_config["num_ims"])
            + "_bval_"
            + str(job_config["noise_bs"][0])
            + ".pkl",
        )

    else:

        cov_full_filename = os.path.join(
            DIRS["merged_covs_path"],
            job_config["merged_covs_filename"]
            + "_imseed_"
            + str(job_config["ims_seed"])
            + "_N_"
            + str(job_config["num_ims"])
            + ".pkl",
        )

    if os.path.exists(cov_full_filename):
        print(f"This cov file is already merged: {cov_full_filename}")
        return False
    else:
        print(f"Now computing the covariance for {cov_full_filename}.")
        return True


def random_worker_spawn(exp_no):
    # create a list of all configs corresponding to all jobs to be done & shuffle
    all_job_configs = create_configs.create_merge_config(exp_no)
    print(f"total number of jobs is: {len(all_job_configs)}")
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
