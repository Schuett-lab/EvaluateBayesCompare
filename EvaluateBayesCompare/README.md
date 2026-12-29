# Scripts for Evaluating BayesCompare

This folder contains the scripts to compare representational similarity metrics with 3 experiments as explained in our paper.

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
    - Saved checkpoints
    - Image datasets
    - Output/results directories

## Structure

- `/config_files` — Layer name files for each model architecture.
- `/im_filename_files` — Selected image filename files from MS COCO for each experiment.
- `/scripts`  
  - `/scripts/analysis_scripts` — Scripts for the experiments (spawning workers)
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

## Merging and Symmetrizing the Covariances

To compute the distances over all the models, covariance files obtained from different models should be merged with `random_worker_covs_merger.py` which calls `merge_covs.py`. Due to numerical errors, sometimes these convariance matrices are no exactly symmetric. For this reason, they should be symmetrized with `merged_cov_symmetrizer.py` which calls `symmetrize_merged_covs.py`. 

## Distance Computation

`random_worker_dists.py` computes the layer-wise distances using `BayesCompare` metrics and other metrics in the literature, calling `/src/compute_distances.py`.

