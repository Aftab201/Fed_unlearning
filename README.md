# Federated Unlearning with Per-Round Clipping and DP Noise

This repository contains the code for the experiments in our submission. It covers:

1. **Federated training** (FedAvg with dataset-size-weighted aggregation) of an *original* model on all clients and a *scratch* model trained without the target client. Gradients are clipped with a per-round clipping profile.
2. **Unlearning** of one client via gradient residuals, `w̃ = w − Σ p_i · δ_i`, followed by Gaussian noise calibrated to `(ε, β)` with sensitivity `d = 2 · η · Σ C_i`.
3. **Retraining** of the unlearned models on the remaining clients, which measures recovery toward the scratch model.
4. **Membership inference attack (MIA)** (Shokri et al., 2017; XGBoost attack model), which checks whether the unlearned client's data can still be identified.

Supported datasets are MNIST, CIFAR-10, USPS and SVHN. Supported model is CNN per dataset.

---

## Repository structure

| File | Purpose |
|---|---|
| `main.py` | Entry point. It runs training, unlearning, (optionally) distance ratios, and retraining. |
| `config.py` | **Active configuration**, which `main.py` and `run_mia_attack.py` read through `from config import *`. |
| `config_fedrecovery.py`, `configmax_grad_norm.py`, `confing_cifar.py` | Configurations used for other experiments. To use one, copy it over `config.py` (see below). |
| `clipping_profile.py` | Per-round clipping profile `C_i` (parameters `TFLIP`, `K1`, `K2`, `FRACTION`, total budget `C`). |
| `data_loader.py` | Dataset download, transforms and Dirichlet(α) split across clients. |
| `models.py` | CNN and ResNet-18 models for each dataset. |
| `trainer.py` | FL trainer with **weighted** aggregation (used by `main.py`). |
| `trainer_iid.py` | Variant of the trainer with **uniform** (unweighted) aggregation. |
| `unlearning_engine.py` | Unlearning algorithm and DP noise (used by `main.py`). |
| `unlearning_engine1.py` | Earlier version of the engine. It expects per-client gradient lists and is **not compatible** with the current `trainer.py`; it is kept for reference only. |
| `retrain_experiment.py` | Federated retraining with weighted aggregation (used by `main.py`). |
| `retrain_experiment_iid.py` | Retraining variant with uniform aggregation. |
| `distance_ratios.py` | Per-round distance ratio `d(unlearned, scratch) / d(original, scratch)`. |
| `membership_inference_attack.py` | MIA implementation (precision metric). |
| `run_mia_attack.py` | Runs the MIA on a finished experiment folder. |

---

## Setup

```bash
# 1. Create an environment (conda or venv)
conda create -n fu python=3.10 -y
conda activate fu
#   or:  python3 -m venv .venv && source .venv/bin/activate

# 2. (GPU only) install the PyTorch build that matches your CUDA version, e.g.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 3. Install the remaining dependencies
pip install -r requirements.txt
```

The code runs on CPU or GPU. A GPU is detected automatically. Datasets are downloaded to `./data/` on the first run.

---

## Running the experiments

### 1. Choose a configuration

All parameters live in `config.py`. To reproduce another setting, copy its config file over it:

```bash
cp confing_cifar.py config.py        # e.g. CIFAR-10, 200 rounds, non-IID (α = 1)
```

Main parameters:

| Parameter | Meaning |
|---|---|
| `DATASET`, `MODEL_TYPE` | `MNIST` / `CIFAR10` / `USPS`; `CNN` |
| `NUM_CLIENTS`, `UNLEARN_ID` | Number of clients; the client to unlearn |
| `DIRICHLET_ALPHA` | Non-IID level (small = more heterogeneous) |
| `TRAIN_ROUNDS`, `LOCAL_EPOCHS`, `LEARNING_RATE`, `BATCH_SIZE` | Federated training |
| `USE_PER_ROUND_CLIPPING`, `TOTAL_CLIPPING_BUDGET`, `TOTAL_BUDGET_ROUNDS`, `TFLIP`, `K1`, `K2`, `FRACTION` | Per-round clipping profile |
| `MAX_GRAD_NORM` | Constant clipping value (used when `USE_PER_ROUND_CLIPPING = False`) |
| `EPSILON_LIST`, `BETA` | Privacy budgets and failure probability for the unlearning noise |
| `WEIGHTING_SCHEME` | `uniform`, `FedRecovery`, `inverse_k`, `exp_decay`, or `all` |
| `RUN_RETRAIN_EXPERIMENT`, `RETRAIN_ROUNDS`, `NORMALIZE_BEFORE_RETRAIN_EPSILONS` | Retraining experiment |
| `RUN_DISTANCE_RATIOS` | Per-round distance ratios |
| `SAVE_DIR`, `RANDOM_SEED` | Output folder and seed |

The noise method is selected in `main.py` (`USE_LOSS_BASED_NOISE = False` gives the clipping-based sensitivity `d = 2 · η · Σ C_i`).

To use **uniform (IID-style) aggregation** instead of weighted aggregation, replace the imports in `main.py`:

```python
from trainer_iid import SimpleTrainer, calculate_gradient_norm
from retrain_experiment_iid import run_retraining_experiment
```

### 2. Train, unlearn and retrain

```bash
python main.py
# long runs on a server:
nohup python main.py > run.log 2>&1 &
```

Results are written to
`SAVE_DIR/<DATASET>_<MODEL>_<timestamp>_<norm>_<clip>_rounds_<T>_<noise>/`:

- `original_T.pt`, `scratch_T.pt`, `initial_model.pt`: trained models
- `unlearned_eps_<ε>_<scheme>.pt`, `unlearned_no_noise_eps_<ε>_<scheme>.pt`: unlearned models
- `retrained_eps_<ε>_round_<r>.pt`: retrained models at intermediate rounds
- `unlearning_results.csv`, `retraining_results.csv`, `model_losses.csv`, `config.csv`
- `training_clipping_profile.png`, `training_clipping_values.csv`, `noise_free_to_scratch_distances.png`

### 3. Membership inference attack

Run this after `main.py`, **with the same `config.py`**. The client split depends on `NUM_CLIENTS`, `DIRICHLET_ALPHA` and the fixed seed.

```bash
python run_mia_attack.py <path/to/experiment_folder> --dataset CIFAR10 --rounds 200
```

The script evaluates the original, scratch, unlearned (each ε) and retrained models, and writes `mia_precision_results_<DATASET>_<T>rounds.csv` into the experiment folder. A precision near 0.5 means the unlearned client's data can no longer be distinguished from non-member data.

`--latest` searches only folders named exactly `experiment_<dataset>_<T>_rounds`, so pass the experiment path explicitly when `SAVE_DIR` has a different name.

---
## Privacy-preserving FU benchmarks (`ppfu/`)

The `ppfu/` folder contains the code and benchmarks for **privacy-preserving federated unlearning (PPFU)**. They build on the fault-tolerant secure aggregation (FTSA) protocol of Mansouri et al. ("Learning from Failures: Secure and Fault-Tolerant Aggregation for Federated Learning", ACSAC 2022).

### Installation

Install this part by following the instructions in the FTSA repository: <https://github.com/MohamadMansouri/fault-tolerant-secure-agg>.

In short (Python > 3.8):

```bash
cd ppfu
virtualenv .venv                  # or: python3 -m venv .venv
source .venv/bin/activate
python setup.py build
python setup.py install
pip install notebook              # only needed for the Jupyter notebooks
```

Use a **separate virtual environment** from the one for the main experiments, so the two sets of dependencies don't conflict.

### Running

See the FTSA repository for how to run the notebooks (`ftsa/jupyter_nbs`) and the benchmarks (`ftsa/benchmarks`).
## Reproducibility

- Seeds: `RANDOM_SEED = 42` (torch / numpy). The data split always uses `np.random.seed(42)`.
- Results can differ slightly between CPU and GPU, and between PyTorch versions.
