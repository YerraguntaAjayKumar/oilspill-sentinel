import sys
from pathlib import Path

import torch


# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.unet import UNet


print("=" * 70)
print("U-NET FORWARD PASS TEST")
print("=" * 70)

device = torch.device("cpu")

model = UNet().to(device)

print()
print("Model created successfully.")
print("Device:", device)

# Fake batch with the same shape as our real DataLoader
x = torch.randn(4, 1, 512, 512).to(device)

print()
print("Input shape:")
print(x.shape)

with torch.no_grad():
    output = model(x)

print()
print("Output shape:")
print(output.shape)

print()
print("Output dtype:")
print(output.dtype)

print()
print("Output minimum:")
print(output.min().item())

print()
print("Output maximum:")
print(output.max().item())

print()
print("Output mean:")
print(output.mean().item())

print()
print("=" * 70)
print("TEST COMPLETE")
print("=" * 70)