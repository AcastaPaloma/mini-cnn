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

        self.conv1 = nn.Sequential(
            nn.Linear(16, 3, 3)
        )
        self.conv2 = nn.Sequential()
        self.conv3 = nn.Sequential()


    def forward(self, image):
        ### First conv
        s1 = [image for _ in range(16)]
        s1 = torch.cat(s1, dim=0)

        print(s1.shape)
        return s1

class CONV(nn.Module):
    def __init__(self, inp: torch.Tensor, num_kernels: int, kernel_size: int):
        super().__init__()
        self.inp = inp
        self.in_channels = inp.shape[0]
        self.num_kernels = num_kernels
        self.kernel_size = kernel_size

        self.kernels = nn.Parameter(
            torch.randn(
                num_kernels,
                self.in_channels,
                self.kernel_size,
                self.kernel_size
            )
        )

    def forward(self):
        output_size = self.inp.shape[1] - self.kernel_size + 1

        out = []
        for k in range(self.num_kernels):
            kernel = self.kernels[k]
            output = torch.zeros(output_size, output_size)
            for i in range(output_size):
                for j in range(output_size):
                    patch = self.inp[:, i: i + self.kernel_size, j: j + self.kernel_size]
                    output[i, j] = torch.sum(patch * kernel)
            out.append(output)
        res = torch.stack(out, dim=0)
        return res
        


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