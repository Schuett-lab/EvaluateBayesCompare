# Comparing Neural Network Representations with Bayesian Prior Predictive Distributions

This repository accompanies our research on evaluating BayesCompare a representational similarity measure.

## Repository Structure

- `/BayesCompare` — Source code for the BayesCompare toolbox. This project uses an earlier version of BayesCompare. The updated version can be found at `https://github.com/Schuett-lab/BayesCompare`.
- `/ModelTraining` — Scripts and configs for training vision models
- `/EvaluateBayesCompare`— Scripts for running and plotting the experiments in the paper

## Usage

1. **Install BayesCompare:**  
   Follow instructions in `/BayesCompare/README.md` to install the toolbox.

2. **Train Vision Models:**  
   Use scripts in `/ModelTraining` to obtain trained model instances.

3. **Evaluating Bayes Compare and Comparing It with the Existing Methods:**  
   After model training, run scripts in `EvalBayesCompare/scripts/analysis_scripts` to obtain distance matrices for different metrics and perform experiments over them.

*See individual folder READMEs for detailed instructions and options.*

## License

MIT License.