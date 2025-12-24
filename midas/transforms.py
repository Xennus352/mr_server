import torch
import torch.nn as nn
import cv2
import numpy as np

class Resize(nn.Module):
    def __init__(self, height, width):
        super().__init__()
        self.height = height
        self.width = width

    def forward(self, x):
        img = cv2.resize(x, (self.width, self.height), interpolation=cv2.INTER_CUBIC)
        return img

class NormalizeImage(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.mean = np.array(mean, dtype=np.float32)
        self.std = np.array(std, dtype=np.float32)

    def forward(self, x):
        return (x / 255.0 - self.mean) / self.std

class PrepareForNet(nn.Module):
    def forward(self, x):
        # HWC -> CHW and to torch tensor
        x = torch.from_numpy(x.transpose(2,0,1)).float()
        return x
