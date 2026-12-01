import os
import torch

# ==========================================
# REPRODUCIBILITY
# ==========================================

SEED = 42


# ==========================================
# PROJECT PATHS
# ==========================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

DATA_DIR = os.path.join(
    PROJECT_ROOT,
    "dataset"
)

MODEL_DIR = os.path.join(
    PROJECT_ROOT,
    "models"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "outputs"
)

PLOT_DIR = os.path.join(
    OUTPUT_DIR,
    "plots"
)

RESULT_DIR = os.path.join(
    OUTPUT_DIR,
    "results"
)

EXPLANATION_DIR = os.path.join(
    OUTPUT_DIR,
    "explanations"
)


# ==========================================
# IMAGE SETTINGS
# ==========================================

# ViT model requires 224 x 224
IMG_SIZE = 224

# Increased from 16 to 32 to reduce batches
BATCH_SIZE = 32


# ==========================================
# TRAINING SETTINGS
# ==========================================

# Reduced from 20 to 10 for CPU training
EPOCHS = 10

LEARNING_RATE = 1e-4

WEIGHT_DECAY = 1e-4

# Stop if validation loss does not improve
PATIENCE = 5


# ==========================================
# DEVICE
# ==========================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ==========================================
# DATA LOADER
# ==========================================

# 2 workers can improve image loading speed
NUM_WORKERS = 2