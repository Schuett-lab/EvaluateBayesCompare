from EvaluateBayesComp import symmetrize_merged_covs
from EvaluateBayesComp import create_configs
from EvaluateBayesComp.system_dirs import get_dirs
import argparse

"""
Creates random workers for merging covariance matrices of different models.
"""

DIRS = get_dirs()


def worker(config):
    symmetrize_merged_covs.symmetrize_merged_covs(config)


def random_worker_spawn(exp_no):

    all_job_configs = create_configs.create_merge_config(exp_no)

    for job_config in all_job_configs:
        worker(job_config)


def main(exp_num):
    random_worker_spawn(exp_num)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--exp_number", type=str, required=True, help="Experiment number to run."
    )
    args = parser.parse_args()
    main(args.exp_number)
