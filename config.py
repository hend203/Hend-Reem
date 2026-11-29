from pathlib import Path

# =========================
# Project paths
# =========================
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "outputs"

SAMPLES_DIR = OUTPUT_DIR / "samples"
CHECKPOINTS_DIR = OUTPUT_DIR / "checkpoints"
METRICS_DIR = OUTPUT_DIR / "metrics"
LOGS_DIR = ROOT_DIR / "logs"

# =========================
# Reproducibility
# =========================
SEED = 42
DETERMINISTIC = True

# =========================
# Dataset
# =========================
DATASET_NAME = "MNIST"
NUM_TRAIN_SAMPLES = 2000
IMAGE_SIZE = 28
CHANNELS = 1

# =========================
# Training
# =========================
EPOCHS = 1
BATCH_SIZE = 64
NUM_WORKERS = 0

# =========================
# DCGAN
# =========================
LATENT_DIM = 100
GENERATOR_FEATURES = 128
DISCRIMINATOR_FEATURES = 64

# =========================
# Optimizer
# =========================
LEARNING_RATE = 0.0002
BETA1 = 0.5
BETA2 = 0.999

# =========================
# Device
# =========================
DEVICE = "cpu"

# =========================
# Evaluation
# =========================
NUM_GENERATED_IMAGES = 64
FIXED_SAMPLE_COUNT = 64

# =========================
# Outputs
# =========================
SAMPLE_INTERVAL = 1
SAVE_CHECKPOINT = True

# =========================
# Create directories
# =========================
for directory in [
    DATA_DIR,
    SAMPLES_DIR,
    CHECKPOINTS_DIR,
    METRICS_DIR,
    LOGS_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)