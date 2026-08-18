import matplotlib.pyplot as plt

from torchvision.datasets import MNIST

import torch
from torchvision.transforms import ToTensor
import torch.nn as nn
import torch.nn.functional as F

dataset = MNIST(
    root="./data",
    train=True,
    download=True,
    transform=ToTensor()
)
image, label = dataset[0] # (1, 28, 28)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = ManualConv(1, 16, 3)  # -> MaxPool happens in-between
        self.conv2 = ManualConv(16, 32, 3) # -> MaxPool happens in-between
        self.conv3 = ManualConv(32, 64, 3)

    @staticmethod
    def _MP(inp, patch_size):
        C, H, W = inp.shape
        k = patch_size  # e.g., 3, 4, etc.
        stride = k      # standard non-overlapping pooling

        out = []
        for c in range(C):
            rows = []
            for i in range(0, H - k + 1, stride):
                row = []
                for j in range(0, W - k + 1, stride):
                    # Slice the 2D window for channel c
                    patch = inp[c, i:i + k, j:j + k]
                    row.append(patch.max())
                rows.append(torch.stack(row))
            out.append(torch.stack(rows))

        out = torch.stack(out)  # Shape: (C, H // k, W // k)

        

    def forward(self, image):
        ### First conv
        res1 = self.conv1(image)
        mp1 = 


        return 

class ManualConv(nn.Module):
    def __init__(self, in_channels, num_kernels, kernel_size):
        super().__init__()

        self.in_channels = in_channels
        self.num_kernels = num_kernels
        self.kernel_size = kernel_size

        self.kernels = nn.Parameter(
            torch.randn(
                num_kernels,
                in_channels,
                kernel_size,
                kernel_size
            )
        )

    def forward(self, inp):
        output_size = inp.shape[1] - self.kernel_size + 1

        out = []

        for k in range(self.num_kernels):
            kernel = self.kernels[k]

            rows = []

            for i in range(output_size):
                row = []
                for j in range(output_size):
                    patch = inp[
                        :,
                        i:i + self.kernel_size,
                        j:j + self.kernel_size
                    ]
                    row.append(torch.sum(patch * kernel))
                rows.append(torch.stack(row))
            out.append(torch.stack(rows))

        return torch.stack(out)


vision = CNN()
padded_image = F.pad(image, (1, 1, 1, 1), mode="constant", value=0)
convol = CONV(padded_image, 16, 3)
print(convol.forward().shape)

# (1, 28, 28)
# (16, 28, 28) -> Maxpool
# (16, 14, 14)
# (32, 14, 14)
# (64, 7, 7) -> Flatten
# (3136, 1, 1)