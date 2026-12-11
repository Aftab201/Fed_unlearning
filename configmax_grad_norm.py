# -*- coding: utf-8 -*-
"""
CONFIGURATION FILE - MODIFIED FOR 25 ROUND TRAINING
All experiment parameters are defined here
"""

# ======================
# EXPERIMENT CONTROL
# ======================
import time


RUN_DISTANCE_RATIOS = False      # Set to True to compute per-round distance ratios
RUN_RETRAIN_EXPERIMENT = True    # Set to True to run retraining experiments######################
VERIFY_CLIPPING = False           # Set to True to verify gradient clipping is working
VERIFY_EQUATION = True           # Set to True to verify paper equation

# Debugging options
PRINT_GRADIENT_NORMS = False      # Print gradient norms each round
VERIFY_UPDATE = True             # Verify model is actually updating

# Model normalization before retraining (using L-infinity norm)
NORMALIZE_MODEL_BEFORE_RETRAIN = True  # Set to True to enable one-time normalization
#MODEL_MAX_NORM = 1.0  # Max L-infinity norm for model (used in min(1, max_norm/||w||∞) * w)


# Model normalization before retraining (for damaged models like epsilon=1)
NORMALIZE_BEFORE_RETRAIN_EPSILONS = [1, 2, 3, 4, 5]   # List of epsilon values that need normalization
MODEL_MAX_NORM = 1.0                      # Max L-infinity norm for model normalization
# ======================
# CLIPPING PROFILE PARAMETERS (TRAINING ONLY)
# ======================
USE_PER_ROUND_CLIPPING = False    # Set to True to use per-round clipping values
TOTAL_CLIPPING_BUDGET = 0.5       # Total clipping budget C (sum of all per-round clipping values for 100 rounds)
K1 = 10                          # Shape parameter for rounds after Tflip
K2 = 1                           # Shape parameter for rounds before Tflip
TFLIP = 30                       # Round where clipping pattern flips
FRACTION = 0.1                   # Fraction of mean that becomes Cmin (minimum clipping at Tmax)

# ======================
# TRAINING ROUNDS CONFIGURATION
# ======================
TRAIN_ROUNDS = 100                # ACTUAL TRAINING ROUNDS (perform unlearning at this round)
TOTAL_BUDGET_ROUNDS = 100        # Number of rounds used to calculate total clipping budget (100 for profile calculation)

# ======================
# RETRAINING PARAMETERS    
# ======================
RETRAIN_ROUNDS = [1, 12, 25, 50, 100]     # Rounds to evaluate during retraining (including round 25)
RETRAIN_LEARNING_RATE = 0.01     # Learning rate for retraining
RETRAIN_LOCAL_EPOCHS = 5         # Number of local epochs per retraining round
PRINT_GRADIENTS = True           # Whether to print gradient values during retraining
RETRAIN_CLIP_GRADIENTS = False            # Set to False to disable clipping during retraining
# ======================
# DISTANCE RATIO NORM TYPE
# ======================
DISTANCE_RATIO_NORM = "Linf"     # Options: "L2" or "Linf" for distance calculation

# ======================
# WEIGHTING SCHEME SELECTION
# ======================
WEIGHTING_SCHEME = "uniform"     # Options: "FedRecovery", "uniform", "inverse_k", "exp_decay", "all"

# ======================
# DATASET AND MODEL SELECTION
# ======================
DATASET = "CIFAR10"              # Options: "MNIST", "CIFAR10", "USPS", "SVHN"
MODEL_TYPE = "CNN"               # Options: "CNN" or "ResNet18"

# ======================
# FEDERATED LEARNING PARAMETERS (TRAINING)
# ======================
NUM_CLIENTS = 10                 # Number of clients in federated learning system
BATCH_SIZE = 128                 # Batch size for local training on each client
LEARNING_RATE = 0.01             # Learning rate for SGD optimizer
UNLEARN_ID = 9                   # ID of the client to be unlearned (0-9)
LOCAL_EPOCHS =5                # Number of local epochs per client per round

# ======================
# GRADIENT CLIPPING PARAMETERS (TRAINING ONLY)
# ======================
CLIPPING_NORM_TYPE = "Linf"      # Options: "L2" or "Linf" (L-infinity)
MAX_GRAD_NORM = 1               # Kept for backward compatibility
CLIP_GRADIENTS = True            # Whether to apply gradient clipping during training

# ======================
# UNLEARNING PARAMETERS
# ======================
EPSILON_LIST = [5, 4, 3, 2, 1]  # Privacy budgets to test
BETA = 0.00001                   # Failure probability for DP guarantee

# ======================
# DATA DISTRIBUTION PARAMETERS
# ======================
DIRICHLET_ALPHA = 10             # Dirichlet concentration parameter
PRINT_DATA_DISTRIBUTION = True   # Whether to print data distribution among clients

# ======================
# SYSTEM PARAMETERS
# ======================
SAVE_DIR = "experiment_cifar10_100_rounds_newcodewithclippingusingmaxgradnorm1withnormalization"    # Root directory for saving all results
RANDOM_SEED = 42                 # Random seed for reproducibility
#Generate a random seed based on current time
#RANDOM_SEED = int(time.time()) % 100000  # e.g., 1734567890 % 100000 = 567890
#

print(f" Using random seed: {RANDOM_SEED}")


#Run MIA Attack on retrained models for 25 rounds (uncomment to run)
#CUDA_VISIBLE_DEVICES=0 nohup python run_mia_attack.py --dataset USPS --rounds 25 --latest > mia_usps_25_s42.log 2>&1



#in main line 114    # Noise calculation method - set to True for loss-based, False for clipping-based
#   USE_LOSS_BASED_NOISE = False  # Change to False to use original clipping-based method########################################################################


#You can disable the normalization in several ways:

#Option 1: Change the config (Recommended) NORMALIZE_BEFORE_RETRAIN_EPSILONS = []   # Empty list = no normalization for any epsilon
#Option 2: Set normalize_before_retrain=False directly in the function call 
# """" Change this:
"""normalize_epsilon_list = config.get('NORMALIZE_BEFORE_RETRAIN_EPSILONS', [1])
normalize_before_retrain = (epsilon in normalize_epsilon_list)

# To this (always False):
normalize_before_retrain = False"""