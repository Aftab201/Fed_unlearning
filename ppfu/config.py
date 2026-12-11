# config.py
"""Configuration parameters for federated learning"""

import torch
from math import ceil

# Device configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Federated Learning Hyperparameters
NUM_CLIENTS = 10
NUM_ROUNDS = 5  # Reduced for testing
LOCAL_EPOCHS = 3
BATCH_SIZE = 128
LEARNING_RATE = 0.01

# Secure Aggregation Parameters
VALUESIZE = 32  # 32-bit values for model parameters
KEYSIZE = 2048  # Cryptographic key size
THRESHOLD = ceil(2 * NUM_CLIENTS / 3)  # 2/3 threshold for fault tolerance

# Quantization Parameters
CLIPPING_RANGE = 3.0
TARGET_RANGE = 2**31
SCALING_CLIPPING_RANGE = 0.001

# Dynamic Clipping Profile Configuration
TOTAL_BUDGET = 1.0  # Total privacy budget C
TFLIP = max(1, NUM_ROUNDS // 2)  # Round where clipping transitions
K1 = 2  # Decay parameter (1-3, higher = faster decay)
K2 = 2  # Growth parameter (1-3, higher = faster growth)
FRACTION = 0.5  # Minimum fraction of C/Tmax for clipping values (0-1)

# Differential Privacy Parameters
EPSILON = 5.0  # Privacy budget epsilon
BETA = 0.00001  # Delta parameter for DP
ETA = LEARNING_RATE  # Learning rate for sensitivity calculation

# Random Seeds for Reproducibility
SEED = 42

# Paths
DATA_DIR = './data'
MODEL_SAVE_PATH = 'secure_fedavg_mnist_cnn_model_dynamic_clipping.pth'
UNLEARNED_MODEL_SAVE_PATH = 'secure_fedavg_mnist_cnn_model_unlearned.pth'
CLIPPING_PLOT_PATH = 'clipping_profile.png'


#cd SAAFL/src/ppfu
#conda activate saafl
#CUDA_VISIBLE_DEVICES=0 nohup python main.py > outputcheckaftersubmit.log 2>&1 &