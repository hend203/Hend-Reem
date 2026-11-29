import torch
import torch.nn as nn
import torch.optim as optim

from config import (
    DEVICE,
    LATENT_DIM,
    EPOCHS,
    LEARNING_RATE,
    BETA1,
    BETA2,
    SAMPLE_INTERVAL,
    FIXED_SAMPLE_COUNT,
    SAVE_CHECKPOINT,
)

from model import (
    Generator,
    Discriminator,
    initialize_weights,
)

from dataset import get_dataloader

from utils import (
    set_seed,
    setup_logger,
    save_generated_images,
    save_metrics,
    save_checkpoint,
)


def train():

    # =========================
    # Reproducibility
    # =========================
    set_seed()

    logger = setup_logger()

    device = torch.device(DEVICE)

    logger.info("Starting DCGAN training")
    logger.info("Device: %s", device)

    # =========================
    # Dataset
    # =========================
    dataloader = get_dataloader()

    logger.info(
        "Dataset samples: %d",
        len(dataloader.dataset),
    )

    # =========================
    # Models
    # =========================
    generator = Generator().to(device)

    discriminator = Discriminator().to(device)

    initialize_weights(generator)
    initialize_weights(discriminator)

    logger.info("Generator initialized")
    logger.info("Discriminator initialized")

    # =========================
    # Loss
    # =========================
    criterion = nn.BCEWithLogitsLoss()

    # =========================
    # Optimizers
    # =========================
    optimizer_g = optim.Adam(
        generator.parameters(),
        lr=LEARNING_RATE,
        betas=(BETA1, BETA2),
    )

    optimizer_d = optim.Adam(
        discriminator.parameters(),
        lr=LEARNING_RATE,
        betas=(BETA1, BETA2),
    )

    # =========================
    # Fixed noise
    # =========================
    fixed_noise = torch.randn(
        FIXED_SAMPLE_COUNT,
        LATENT_DIM,
        1,
        1,
        device=device,
    )

    # =========================
    # Metrics
    # =========================
    history = {
        "epoch": [],
        "loss_generator": [],
        "loss_discriminator": [],
        "samples_seen": [],
    }

    total_samples_seen = 0

    # =========================
    # Training loop
    # =========================
    for epoch in range(EPOCHS):

        generator.train()
        discriminator.train()

        running_loss_g = 0.0
        running_loss_d = 0.0

        for batch_index, (real_images, _) in enumerate(dataloader):

            real_images = real_images.to(device)

            batch_size = real_images.size(0)

            total_samples_seen += batch_size

            # Labels
            real_labels = torch.ones(
                batch_size,
                device=device,
            )

            fake_labels = torch.zeros(
                batch_size,
                device=device,
            )

            # =========================
            # Train Discriminator
            # =========================
            optimizer_d.zero_grad(set_to_none=True)

            # Real images
            real_output = discriminator(real_images)

            loss_real = criterion(
                real_output,
                real_labels,
            )

            # Fake images
            noise = torch.randn(
                batch_size,
                LATENT_DIM,
                1,
                1,
                device=device,
            )

            fake_images = generator(noise)

            fake_output = discriminator(
                fake_images.detach(),
            )

            loss_fake = criterion(
                fake_output,
                fake_labels,
            )

            loss_d = (loss_real + loss_fake) / 2

            loss_d.backward()

            optimizer_d.step()

            # =========================
            # Train Generator
            # =========================
            optimizer_g.zero_grad(set_to_none=True)

            noise = torch.randn(
                batch_size,
                LATENT_DIM,
                1,
                1,
                device=device,
            )

            generated_images = generator(noise)

            output = discriminator(
                generated_images,
            )

            # Generator wants fake images
            # to be classified as real
            loss_g = criterion(
                output,
                real_labels,
            )

            loss_g.backward()

            optimizer_g.step()

            # =========================
            # Accumulate metrics
            # =========================
            running_loss_d += loss_d.item()
            running_loss_g += loss_g.item()

            if batch_index % 10 == 0:

                logger.info(
                    "Epoch [%d/%d] Batch [%d/%d] "
                    "Loss_D: %.6f Loss_G: %.6f",
                    epoch + 1,
                    EPOCHS,
                    batch_index,
                    len(dataloader),
                    loss_d.item(),
                    loss_g.item(),
                )

        # =========================
        # Epoch metrics
        # =========================
        avg_loss_d = running_loss_d / len(dataloader)
        avg_loss_g = running_loss_g / len(dataloader)

        history["epoch"].append(epoch + 1)

        history["loss_generator"].append(
            avg_loss_g
        )

        history["loss_discriminator"].append(
            avg_loss_d
        )

        history["samples_seen"].append(
            total_samples_seen
        )

        logger.info(
            "Epoch %d completed | Avg D Loss: %.6f | Avg G Loss: %.6f",
            epoch + 1,
            avg_loss_d,
            avg_loss_g,
        )

        # =========================
        # Save generated samples
        # =========================
        if (epoch + 1) % SAMPLE_INTERVAL == 0:

            generator.eval()

            with torch.no_grad():

                samples = generator(
                    fixed_noise,
                )

            save_generated_images(
                samples,
                filename=f"epoch_{epoch + 1:03d}.png",
            )

            generator.train()

        # =========================
        # Save checkpoint
        # =========================
        if SAVE_CHECKPOINT:

            save_checkpoint(
                generator=generator,
                discriminator=discriminator,
                optimizer_g=optimizer_g,
                optimizer_d=optimizer_d,
                epoch=epoch + 1,
                metrics=history,
            )

    # =========================
    # Save metrics
    # =========================
    save_metrics(
        history,
        filename="training_metrics.json",
    )

    logger.info("Training finished successfully")


if __name__ == "__main__":
    train()