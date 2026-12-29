import os
import random
import argparse
from EvaluateBayesComp import create_configs
from EvaluateBayesComp import compute_covs_from_acts
from EvaluateBayesComp.system_dirs import get_dirs

"""
Creates random workers for extracting and normalizing covariances from models.
"""

DIRS = get_dirs()


def worker(config):
    compute_covs_from_acts.covs_from_activations(config)


def check_work_done(job_config):

    output_dir = os.path.join(DIRS["result_path"], "covs", job_config["model_name"])

    cov_full_filename = os.path.join(
        output_dir,
        "",
        job_config["covs_filename"]
        + "_imseed_"
        + str(job_config["ims_seed"])
        + "_N_"
        + str(job_config["num_ims"])
        + ".pkl",
    )

    if os.path.exists(cov_full_filename):
        print(f"Covariance file at {cov_full_filename} already exists.")
        return False
    else:
        print(f"Now computing the covariance for {cov_full_filename}.")
        return True


def random_worker_spawn(exp_no):

    all_job_configs = create_configs.create_cov_from_act_config(exp_no)
    print(f"Total number of jobs is: {len(all_job_configs)}")
    if exp_no == 2:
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
