import torch
from torch import nn


class SualtiNet(nn.Module):
    """Küçük artık (residual) CNN: girdiye eklenecek düzeltmeyi öğrenir.
    Genel renk istatistikleri de girdiye verilir, böylece renk kaymasını görebilir."""

    def __init__(self, k=32):
        super().__init__()
        katman = [nn.Conv2d(9, k, 3, padding=1), nn.ReLU()]
        for d in (2, 4, 8, 2, 1):
            katman += [nn.Conv2d(k, k, 3, padding=d, dilation=d), nn.ReLU()]
        katman.append(nn.Conv2d(k, 3, 3, padding=1))
        self.ag = nn.Sequential(*katman)

    def forward(self, x):
        ort = x.mean((2, 3), keepdim=True).expand_as(x)
        sap = x.std((2, 3), keepdim=True).expand_as(x)
        return x + self.ag(torch.cat([x, ort, sap], 1))
