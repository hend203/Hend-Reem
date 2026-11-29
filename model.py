import torch
import torch.nn as nn

from config import (
    LATENT_DIM,
    GENERATOR_FEATURES,
    DISCRIMINATOR_FEATURES,
    CHANNELS,
)


# =========================
# Generator
# =========================
class Generator(nn.Module):
    def __init__(self):
        super().__init__()

        self.fc = nn.Sequential(
            nn.Linear(
                LATENT_DIM,
                GENERATOR_FEATURES * 7 * 7
            ),
            nn.BatchNorm1d(GENERATOR_FEATURES * 7 * 7),
            nn.ReLU(True),
        )

        self.main = nn.Sequential(
            # 7x7 -> 14x14
            nn.ConvTranspose2d(
                GENERATOR_FEATURES,
                GENERATOR_FEATURES // 2,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(GENERATOR_FEATURES // 2),
            nn.ReLU(True),

            # 14x14 -> 28x28
            nn.ConvTranspose2d(
                GENERATOR_FEATURES // 2,
                CHANNELS,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False,
            ),
            nn.Tanh(),
        )

    def forward(self, noise):

        noise = noise.view(noise.size(0), -1)

        x = self.fc(noise)

        x = x.view(
            noise.size(0),
            GENERATOR_FEATURES,
            7,
            7,
        )

        return self.main(x)


# =========================
# Discriminator
# =========================
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()

        self.main = nn.Sequential(
            # 28x28 -> 14x14
            nn.Conv2d(
                CHANNELS,
                DISCRIMINATOR_FEATURES,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False,
            ),
            nn.LeakyReLU(0.2, inplace=True),

            # 14x14 -> 7x7
            nn.Conv2d(
                DISCRIMINATOR_FEATURES,
                DISCRIMINATOR_FEATURES * 2,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(DISCRIMINATOR_FEATURES * 2),
            nn.LeakyReLU(0.2, inplace=True),

            # 7x7 -> 7x7
            nn.Conv2d(
                DISCRIMINATOR_FEATURES * 2,
                DISCRIMINATOR_FEATURES * 4,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(DISCRIMINATOR_FEATURES * 4),
            nn.LeakyReLU(0.2, inplace=True),

            # 7x7 -> 1x1
            nn.Conv2d(
                DISCRIMINATOR_FEATURES * 4,
                1,
                kernel_size=7,
                stride=1,
                padding=0,
                bias=False,
            ),
        )

    def forward(self, image):
        return self.main(image).view(-1)


# =========================
# Weight initialization
# =========================
def initialize_weights(model):
    def init_function(module):
        classname = module.__class__.__name__

        if "Conv" in classname:
            nn.init.normal_(
                module.weight.data,
                mean=0.0,
                std=0.02,
            )

        elif "BatchNorm" in classname:
            nn.init.normal_(
                module.weight.data,
                mean=1.0,
                std=0.02,
            )
            nn.init.constant_(
                module.bias.data,
                0,
            )

        elif "Linear" in classname:
            nn.init.normal_(
                module.weight.data,
                mean=0.0,
                std=0.02,
            )
            if module.bias is not None:
                nn.init.constant_(module.bias.data, 0)

    model.apply(init_function)