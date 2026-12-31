"""Reconstruct the missing center of handwritten digits with a small U-Net-style CNN.

An 8x8 patch in the middle of every 28x28 MNIST image is blanked out. The network
sees the damaged image and learns to fill in the missing part.

Usage: python train.py [--epochs 40]
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import MNIST

HERE = Path(__file__).resolve().parent
PATCH = (slice(None), slice(None), slice(10, 18), slice(10, 18))  # the missing 8x8 area
N_VALIDATION = 5000


def conv_block(channels_in, channels_out):
    return nn.Sequential(
        nn.Conv2d(channels_in, channels_out, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(channels_out, channels_out, 3, padding=1),
        nn.ReLU(),
    )


class InpaintingNet(nn.Module):
    """Encoder-decoder with skip connections."""

    def __init__(self):
        super().__init__()
        self.enc1 = conv_block(1, 32)  # fine details, 28x28
        self.enc2 = conv_block(32, 64)  # larger shapes, 14x14
        self.bottleneck = conv_block(64, 128)  # global view of the digit, 7x7
        self.pool = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        # The decoder combines the upsampled global view with the encoder's details.
        self.dec2 = conv_block(128 + 64, 64)
        self.dec1 = conv_block(64 + 32, 32)
        self.out = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        b = self.bottleneck(self.pool(e2))
        d2 = self.dec2(torch.cat([self.up(b), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up(d2), e1], dim=1))
        return self.out(d1)


def load_images():
    """Return complete MNIST images scaled to [0, 1], split into training and validation."""
    images = MNIST(HERE / "data", train=True, download=True).data
    images = images.unsqueeze(1).float() / 255.0
    return images[:-N_VALIDATION], images[-N_VALIDATION:]


def mask(images):
    masked = images.clone()
    masked[PATCH] = 0
    return masked


def train(model, images, val_images, device, epochs):
    loader = DataLoader(TensorDataset(mask(images), images), batch_size=64, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            output = model(x)
            # Focus on the missing patch, but also penalize changes to the rest of the image.
            loss = F.mse_loss(output[PATCH], y[PATCH]) + 0.1 * F.mse_loss(output, y)
            loss.backward()
            optimizer.step()
            total += loss.item()
        val_rmse = patch_rmse(predict(model, val_images, device), val_images)
        print(f"epoch {epoch:2d}  loss {total / len(loader):.5f}  validation RMSE {val_rmse:.1f}", flush=True)


@torch.no_grad()
def predict(model, images, device):
    model.eval()
    batches = mask(images).split(256)
    return torch.cat([model(x.to(device)).cpu() for x in batches]).clamp(0, 1)


def patch_rmse(prediction, target):
    """RMSE inside the missing patch, on the 0-255 pixel scale."""
    return 255 * F.mse_loss(prediction[PATCH], target[PATCH]).sqrt().item()


def save_examples(images, prediction, path, n=8):
    # Keep the known pixels and only fill in the missing patch.
    filled = images.clone()
    filled[PATCH] = prediction[PATCH]
    rows = [("Input", mask(images)), ("Output", filled), ("Original", images)]

    fig, axes = plt.subplots(3, n, figsize=(n, 3.3))
    for row, (title, data) in zip(axes, rows):
        for ax, image in zip(row, data):
            ax.imshow(image.squeeze(), cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
        row[0].set_ylabel(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()

    torch.manual_seed(0)
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    )

    train_images, val_images = load_images()
    model = InpaintingNet().to(device)
    train(model, train_images, val_images, device, args.epochs)

    prediction = predict(model, val_images, device)
    average_patch = train_images.mean(dim=0, keepdim=True).expand_as(val_images)
    print(f"RMSE in the missing patch, {N_VALIDATION} unseen images (0-255 scale)")
    print(f"  average patch (baseline): {patch_rmse(average_patch, val_images):.1f}")
    print(f"  model:                    {patch_rmse(prediction, val_images):.1f}")
    save_examples(val_images, prediction, HERE / "examples.png")


if __name__ == "__main__":
    main()
