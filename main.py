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

        # A 3x3 convolution with one pixel of zero-padding preserves H x W.
        self.conv1 = ManualConv(1, 16, 3, padding=1)
        self.conv2 = ManualConv(16, 32, 3, padding=1)
        self.conv3 = ManualConv(32, 64, 3, padding=1)

        self.ln1 = nn.Linear(3136, 1000)
        self.ln2 = nn.Linear(1000, 10)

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
        return out

    def forward(self, image):
        # 1 x 28 x 28 -> 16 x 28 x 28
        res1 = self.conv1(image)
        print(res1.shape)
        # 16 x 28 x 28 -> 16 x 14 x 14
        res1 = self._MP(res1, 2)

        # 16 x 14 x 14 -> 32 x 14 x 14
        res2 = self.conv2(res1)
        print(res2.shape)
        # 32 x 14 x 14 -> 32 x 7 x 7
        res2 = self._MP(res2, 2)

        # 32 x 7 x 7 -> 64 x 7 x 7 -> 3136 x 1 x 1
        res3 = self.conv3(res2)
        print(res3.shape)
        res4 = res3.reshape(3136, 1, 1).squeeze()

        # 3136 -> 10
        res5 = self.ln1(res4)

        res6 = self.ln2(res5)
        print(res6)
        # Softmax
        probs = torch.softmax(res6, dim=0)

        return probs

class ManualConv(nn.Module):
    def __init__(self, in_channels, num_kernels, kernel_size, padding=0):
        super().__init__()

        self.in_channels = in_channels
        self.num_kernels = num_kernels
        self.kernel_size = kernel_size
        self.padding = padding

        self.kernels = nn.Parameter(
            torch.randn(
                num_kernels,
                in_channels,
                kernel_size,
                kernel_size
            )
        )

    def forward(self, inp):
        if self.padding:
            inp = F.pad(inp, (self.padding,) * 4)

        output_height = inp.shape[1] - self.kernel_size + 1
        output_width = inp.shape[2] - self.kernel_size + 1

        out = []

        for k in range(self.num_kernels):
            kernel = self.kernels[k]

            rows = []

            for i in range(output_height):
                row = []
                for j in range(output_width):
                    patch = inp[
                        :,
                        i:i + self.kernel_size,
                        j:j + self.kernel_size
                    ]
                    row.append(torch.sum(patch * kernel))
                rows.append(torch.stack(row))
            out.append(torch.stack(rows))
    
        return torch.relu(torch.stack(out))


vision = CNN()
print(vision(image))

# (1, 28, 28)
# (16, 28, 28) -> Maxpool
# (16, 14, 14)
# (32, 14, 14)
# (64, 7, 7) -> Flatten
# (3136, 1, 1)
