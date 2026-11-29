import os
import random
import json
import logging

import numpy as np
import torch

from torchvision.utils import save_image

from config import (
    SEED,
    DETERMINISTIC,
    LOGS_DIR,
    SAMPLES_DIR,
    METRICS_DIR,
)


# =========================
# Reproducibility
# =========================
def set_seed(seed=SEED):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if DETERMINISTIC:

        torch.use_deterministic_algorithms(
            True,
            warn_only=False,
        )

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        # Avoid TF32 differences where supported
        if hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = False

        if hasattr(torch.backends.cudnn, "allow_tf32"):
            torch.backends.cudnn.allow_tf32 = False


# =========================
# Logging
# =========================
def setup_logger():

    log_file = LOGS_DIR / "training.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(
                log_file,
                mode="w",
                encoding="utf-8",
            ),
            logging.StreamHandler(),
        ],
        force=True,
    )

    return logging.getLogger("DCGAN")


# =========================
# Save generated images
# =========================
def save_generated_images(
    images,
    filename,
    directory=SAMPLES_DIR,
    nrow=8,
):

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = directory / filename

    save_image(
        images.detach().cpu(),
        path,
        nrow=nrow,
        normalize=True,
        value_range=(-1, 1),
        padding=2,
    )

    return path


# =========================
# Save metrics
# =========================
def save_metrics(metrics, filename="metrics.json"):

    path = METRICS_DIR / filename

    with open(path, "w", encoding="utf-8") as file:

        json.dump(
            metrics,
            file,
            indent=4,
            ensure_ascii=False,
        )

    return path


# =========================
# Save checkpoint
# =========================
def save_checkpoint(
    generator,
    discriminator,
    optimizer_g,
    optimizer_d,
    epoch,
    metrics,
    filename="dcgan_checkpoint.pth",
):

    checkpoint = {
        "epoch": epoch,
        "generator_state_dict": generator.state_dict(),
        "discriminator_state_dict": discriminator.state_dict(),
        "optimizer_g_state_dict": optimizer_g.state_dict(),
        "optimizer_d_state_dict": optimizer_d.state_dict(),
        "metrics": metrics,
        "seed": SEED,
    }

    path = directory_path(filename)

    torch.save(
        checkpoint,
        path,
    )

    return path


def directory_path(filename):

    from config import CHECKPOINTS_DIR

    return CHECKPOINTS_DIR / filename