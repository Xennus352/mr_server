# midas/midas_net.py
import torch
import torch.nn as nn
from torchvision.models import resnet34

class DPT_Hybrid(nn.Module):
    def __init__(self, backbone='resnet34', features=384):
        super().__init__()
        # simple example: replace with full MiDaS implementation if needed
        self.backbone = resnet34(pretrained=False)
        self.conv = nn.Conv2d(512, 1, kernel_size=1)

    def forward(self, x):
        x = self.backbone(x)
        x = self.conv(x)
        return x
