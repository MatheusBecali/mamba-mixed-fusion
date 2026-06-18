# An Approach with Visual and Tabular Mamba to Multimodal Medical Data Using Mixed Fusion
Official implementation of the paper:

> **"An Approach with Visual and Tabular Mamba to Multimodal Medical Data Using Mixed Fusion"**

For Bracis submission number 24438

## Description

This repository contains the code used in the experiments presented in the paper. Its purpose is to enable result reproduction and serve as a reference for future research.

--- 

## Project Structure

```text
.
├── dataset/           # Input data
├── src/               # Source code
├── results/           # Generated results
├── requirements.txt
├── run_optuna.sh      # Runs Mixed Fusion with hyperparameter optimization via Optuna
├── run.sh             # Runs Mixed Fusion and generates interpretability results using SHAP
└── README.md
```

---

## Requirements

* Python 3.11 (recommended)

Install the dependencies:

```bash
pip install -r requirements.txt
```

---

## Running the Experiments

To execute the complete experimental pipeline:

```bash
chmod 777 run_optuna.sh
./run_optuna.sh  # Hyperparameter search

chmod 777 run.sh
sh run.sh         # Run experiments with the best hyperparameters
```

### Available Flags

The following flags can be modified directly in the shell scripts:

```bash
# General flags
--dataset
--model-name
--model-type
--best-params-path
--k-folds
--seed
--num-epochs
--patience
--batch-size
--checkpoint-dir
--results-dir

# Exclusive to run_optuna.sh
--num-epochs-optuna
--n-trials

# Exclusive to run.sh
--generate-shap
```

### Notice
The presented shell files will try to run through all available combinations of datasets, if you wish to run only with selected ones, simply change the model_names, model_types and datasets fields in each file

---

## Dataset

If you wish to generate your own dataset, the data provided in this repository was obtained using the code available in the following repository:

```text
repository will be released soon
```

Simply generate the dataset and place it inside the `dataset/` directory.

---

## Results

All generated outputs will be stored in:

```text
results/
```

---

## Citation

If you use this code in academic research, please cite the corresponding paper:

```bibtex
@misc{MixedFusionMamba2026,
  title = {An Approach with Visual and Tabular Mamba to Multimodal Medical Data Using Mixed Fusion},
  author = {Matheus Becali Rocha and Gustavo Barcelos Dettogni and Renato A. Krohling},
  note = {Submitted to the 36th Brazilian Conference on Intelligent Systems},
  year = {2026}
}
```

---

## License

This project is made available for academic and research purposes.
