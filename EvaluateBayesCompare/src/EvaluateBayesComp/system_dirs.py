def get_dirs():

    dirs = {
        "checkpoint_main_path": "",  # path for the trained model checkpoints
        "input_images": "",  # path for the input images for activation/covariance extraction
        "configs_path": "",  # path for layer name (.json) files
        "result_path": "",  # path for saving the covariances
        "merged_covs_path": "",  # path for saving the merged covariances
        "dist_path": "",  # path for saving the distances
        "exp4_output_path": "",  # path for training probes and saving their results
    }

    return dirs
