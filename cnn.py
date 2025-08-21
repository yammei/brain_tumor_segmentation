import torch
import torch.nn as nn

# cnn model architecture
class CNN(nn.Module):
    """
    Simple CNN -> 1 feature map (stride=16). You can swap to your own.
    C_out should be modest (e.g., 256) for RPN/ROI heads.
    """
    def __init__(self, c_out=256):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 7, stride=2, padding=3), nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1)  # total stride so far: 4
        )
        self.block1 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2) # stride x2 -> total 8
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(128, c_out, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2) # stride x2 -> total 16
        )
        self.out_channels = c_out

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        return x  # [B, C, H/16, W/16]