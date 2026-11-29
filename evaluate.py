import torch
import json

from config import (
    DEVICE,
    LATENT_DIM,
    NUM_GENERATED_IMAGES,
    CHECKPOINTS_DIR,
    METRICS_DIR,
)

from model import Generator, Discriminator

from utils import (
    set_seed,
    save_generated_images,
)


def evaluate():

    set_seed()

    device = torch.device(DEVICE)

    checkpoint_path = (
        CHECKPOINTS_DIR / "dcgan_checkpoint.pth"
    )

    if not checkpoint_path.exists():

        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}\n"
            "Run train.py first."
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    # =========================
    # Load models
    # =========================
    generator = Generator().to(device)

    discriminator = Discriminator().to(device)

    generator.load_state_dict(
        checkpoint["generator_state_dict"]
    )

    discriminator.load_state_dict(
        checkpoint["discriminator_state_dict"]
    )

    generator.eval()
    discriminator.eval()

    # =========================
    # Generate images
    # =========================
    noise = torch.randn(
        NUM_GENERATED_IMAGES,
        LATENT_DIM,
        1,
        1,
        device=device,
    )

    with torch.no_grad():

        generated_images = generator(noise)

        discriminator_logits = discriminator(
            generated_images
        )

        discriminator_scores = torch.sigmoid(
            discriminator_logits
        )

    # =========================
    # Metrics
    # =========================
    metrics = {
        "checkpoint_epoch": checkpoint["epoch"],
        "num_generated_images": NUM_GENERATED_IMAGES,
        "generated_pixel_mean": float(
            generated_images.mean().item()
        ),
        "generated_pixel_std": float(
            generated_images.std().item()
        ),
        "mean_discriminator_score": float(
            discriminator_scores.mean().item()
        ),
        "std_discriminator_score": float(
            discriminator_scores.std().item()
        ),
    }

    # =========================
    # Save images
    # =========================
    save_generated_images(
        generated_images,
        filename="evaluation_samples.png",
        nrow=8,
    )

    # =========================
    # Save metrics
    # =========================
    metrics_path = (
        METRICS_DIR / "evaluation_metrics.json"
    )

    with open(
        metrics_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\n===== Evaluation Results =====")

    for key, value in metrics.items():

        print(f"{key}: {value}")

    print("\nGenerated images saved successfully.")
    print(f"Metrics saved to: {metrics_path}")


if __name__ == "__main__":
    evaluate()
    