"""PyTorch architectures.

RainfallNet   - ConvLSTM encoder-decoder. Encoder ingests fused observations + NWP + terrain
                over the history window; decoder is driven by NWP guidance for each future step
                and emits rainfall (log1p mm/h) per lead time.
InundationUNet - small U-Net mapping rainfall accumulations + terrain to flood depth (m).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvLSTMCell(nn.Module):
    def __init__(self, in_ch: int, hid_ch: int, k: int = 3):
        super().__init__()
        self.hid_ch = hid_ch
        self.conv = nn.Conv2d(in_ch + hid_ch, 4 * hid_ch, k, padding=k // 2)

    def forward(self, x, state):
        h, c = state
        i, f, o, g = torch.chunk(self.conv(torch.cat([x, h], dim=1)), 4, dim=1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(c)
        return h, c

    def init_state(self, b: int, h: int, w: int, device):
        z = torch.zeros(b, self.hid_ch, h, w, device=device)
        return z, z.clone()


class RainfallNet(nn.Module):
    def __init__(self, in_ch: int = 10, fut_ch: int = 6, hidden=(16, 16)):
        super().__init__()
        ins_e = [in_ch, *hidden[:-1]]
        ins_d = [fut_ch, *hidden[:-1]]
        self.enc = nn.ModuleList(ConvLSTMCell(i, h) for i, h in zip(ins_e, hidden))
        self.dec = nn.ModuleList(ConvLSTMCell(i, h) for i, h in zip(ins_d, hidden))
        self.head = nn.Conv2d(hidden[-1], 1, 1)

    def forward(self, x_hist: torch.Tensor, x_fut: torch.Tensor) -> torch.Tensor:
        """x_hist (B,Th,C,H,W), x_fut (B,Tf,Cf,H,W) -> (B,Tf,H,W) in log1p(mm/h) space."""
        B, Th, _, H, W = x_hist.shape
        states = [c.init_state(B, H, W, x_hist.device) for c in self.enc]
        for t in range(Th):
            inp = x_hist[:, t]
            for l, cell in enumerate(self.enc):
                states[l] = cell(inp, states[l])
                inp = states[l][0]
        outs = []
        for t in range(x_fut.shape[1]):
            inp = x_fut[:, t]
            for l, cell in enumerate(self.dec):
                states[l] = cell(inp, states[l])
                inp = states[l][0]
            outs.append(self.head(inp))
        return F.softplus(torch.cat(outs, dim=1))


def _block(i: int, o: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
        nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
    )


class InundationUNet(nn.Module):
    def __init__(self, in_ch: int = 7, base: int = 16):
        super().__init__()
        self.e1, self.e2, self.mid = _block(in_ch, base), _block(base, 2 * base), _block(2 * base, 4 * base)
        self.pool = nn.MaxPool2d(2)
        self.up2 = nn.ConvTranspose2d(4 * base, 2 * base, 2, stride=2)
        self.d2 = _block(4 * base, 2 * base)
        self.up1 = nn.ConvTranspose2d(2 * base, base, 2, stride=2)
        self.d1 = _block(2 * base, base)
        self.out = nn.Conv2d(base, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x (B,7,H,W) -> flood depth (B,H,W) in metres. H, W divisible by 4."""
        x1 = self.e1(x)
        x2 = self.e2(self.pool(x1))
        m = self.mid(self.pool(x2))
        d = self.d2(torch.cat([self.up2(m), x2], dim=1))
        d = self.d1(torch.cat([self.up1(d), x1], dim=1))
        return F.relu(self.out(d)).squeeze(1)
