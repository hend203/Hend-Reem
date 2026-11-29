import torch

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from config import (
    DATA_DIR,
    NUM_TRAIN_SAMPLES,
    BATCH_SIZE,
    NUM_WORKERS,
    SEED,
)


def get_dataloader():

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.5,),
            std=(0.5,),
        ),
    ])

    dataset = datasets.MNIST(
        root=str(DATA_DIR),
        train=True,
        download=True,
        transform=transform,
    )

    # Reproducible subset selection
    subset_generator = torch.Generator()
    subset_generator.manual_seed(SEED)

    indices = torch.randperm(
        len(dataset),
        generator=subset_generator,
    )[:NUM_TRAIN_SAMPLES].tolist()

    subset = Subset(dataset, indices)

    # Reproducible DataLoader shuffle
    loader_generator = torch.Generator()
    loader_generator.manual_seed(SEED)

    loader = DataLoader(
        subset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        generator=loader_generator,
        pin_memory=False,
        drop_last=False,
    )

    return loader