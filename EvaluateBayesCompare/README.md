# Scripts for Evaluating BayesCompare

This folder contains the scripts to compare representational similarity metrics with 4 experiments as explained in our paper.

---

## Prerequisites


1. **Install BayesCompare:**  
   Ensure BayesCompare is installed in editable mode before running any scripts:
   ```bash
   pip install BayesCompare -e .
   ```
2. **Model Training & Checkpoints:**
    
    All relevant models should already be trained. Checkpoints must be present.
3. **Image Dataset:**

    MS COCO (or another image dataset for obtaining model representations) should be downloaded and placed in the appropriate directory.
4. **Edit Directory Paths:**

    Update `system_dirs.py` with the correct paths for:
    - Saved checkpoints ('checkpoint_main_path')
    - Image datasets (`input_images`)
    - Layer name files' (`configs_path`)
    - Output/results directories for saving model specific covariances (`result_path`)
    - Output/results directories for saving model specific covariances (`merged_covs_path`, can be the same directory as `result_path`)
    - Output/results directories for saving distances (`dist_path`)
    - Outputs/results for Exp 4 which may take up considerable space as it requires saving of intermediate activations (`exp4_output_path`)

## Structure

- `/config_files` — Layer name files for each model architecture.
- `/im_filename_files` — Randomly selected image filename files from MS COCO for each experiment. These filenames are saved for repeatability.
- `/scripts`  
  - `/scripts/analysis_scripts` — Scripts for the experiments (spawning workers), and some analysis that are required for Exp 1 statistics and Exp 3.
  - `/scripts/plotting_scripts` — Scripts for plotting the experiment results
- `/src` — Source code for the experiment and plotting functions.

## Covariance Matrix Extraction

To obtain neural network activations in the form of covariance matrices, the following scripts spawns workers for running the experiments. Depending on resources several workers can be spawned and work in parallel. 

- **`random_worker_covs_extractor.py`** calls **`/src/compute_covs.py`**: For **ResNet50** and **ViT-B/16** models.
- **`random_worker_act_extractor.py`** calls **`/src/compute_covs_from_acts.py`**: For **Swin Transformer Tiny**, **Swin Transformer V2 Small**, **ConvNeXt Tiny**, and **EfficientNet V2 Small**.
  
This separation is due to compatibility issues with TorchLens for certain models.

Random worker scrips should be run with the experiment number given as argument:

```bash
python ./random_worker_dists.py --exp_number 2
```

⚠️ **Important notice:** To obtain the covariance matrices for Exp 1 and Exp 2 in the paper, use argument `--exp_number 1` and to obtain the covariance matrices for Exp 3 in the paper, use `--exp_number 2`.

## Merging and Symmetrizing the Covariances

To compute the distances over all the models, covariance files obtained from different models should be merged with `random_worker_covs_merger.py` which calls `merge_covs.py`. Due to numerical errors, sometimes these convariance matrices are no exactly symmetric. For this reason, they should be symmetrized with `merged_cov_symmetrizer.py` which calls `symmetrize_merged_covs.py`. 

## Distance Computation

`random_worker_dists.py` computes the layer-wise distances using `BayesCompare` metrics and other metrics in the literature, calling `/src/compute_distances.py`.

## Exp 1 Analysis and Plots

Experiment 1's results and plotting are done using the scripts in `scripts/plotting_scripts` folder with the files whose names start with `exp1`. For the statistical analyses which are done using the covariance matrices obtained for Exp3, `analysis_scripts/exp1_statistics_avg_ss.py` should be run. Then, the plotting scripts with the name `exp1_silhouette_score_statistics` can be used./

## Exp 2 Analysis and Plots

All Experiment 2 analysis and plotting is done using the scipts in `scripts/plotting_scripts` folder that start with `exp2`.

## Exp 3 Analysis and Plots

For Experiment 3, first, ICC scores should be computed with `scripts/analysis_scripts/exp3_calculate_icc.py`. Then the plotting functions in `scripts/plotting_scripts` can be used.

## Exp 4 Analysis and Plots

Experiment 4 analysis consists of three steps, as follows:

1- Intermediate activations and their sparse random projections should be computed and saved to train and test probes with `scripts/analysis_scripts/exp4_get_sparse_random_projs.py`.

2- Then the probes should be trained and tested using `scripts/analysis_scripts/exp4_train_and_test_probes.py`. This scripts produces files that has the performances of the probes and the predictions of them on the test set. 

3- Correlations between the representational similarity and the functional similarity is computed and plotted with scripts that start with `exp4` inside the `scripts/plotting_scripts` directory.