"""Train the ConvLSTM rainfall forecaster."""
from __future__ import annotations

import numpy as np
import torch

from ..config import load_config, resolve
from ..data.features import FUT_CH, HIST_CH, build_sample
from ..data.scenes import load_scenes
from ..models.networks import RainfallNet
from .common import batches, device, split_indices


def train(cfg: dict | None = None, scenes: list | None = None, verbose: bool = True) -> dict:
    cfg = cfg or load_config()
    tc = cfg["training"]["rainfall"]
    torch.manual_seed(cfg["training"]["seed"])
    scenes = scenes or load_scenes(cfg)
    S = [build_sample(s, cfg) for s in scenes]
    Xh = torch.from_numpy(np.stack([s["x_hist"] for s in S]))
    Xf = torch.from_numpy(np.stack([s["x_fut"] for s in S]))
    Y = torch.from_numpy(np.stack([s["y_rain"] for s in S]))  # mm/h
    tr, va = split_indices(len(S), cfg["training"]["val_fraction"], cfg["training"]["seed"])

    dev = device()
    net = RainfallNet(HIST_CH, FUT_CH, tuple(tc["hidden"])).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=tc["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tc["epochs"])

    def loss_fn(pred_log, y_mm):
        w = 1.0 + torch.clamp(y_mm / 10.0, max=6.0)  # emphasise heavy rain
        return (w * (pred_log - torch.log1p(y_mm)) ** 2).mean()

    best, best_state = np.inf, None
    for ep in range(tc["epochs"]):
        net.train()
        for b in batches(len(tr), tc["batch_size"], True, seed=ep):
            ids = tr[b]
            opt.zero_grad()
            loss = loss_fn(net(Xh[ids].to(dev), Xf[ids].to(dev)), Y[ids].to(dev))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            pred = torch.expm1(net(Xh[va].to(dev), Xf[va].to(dev))).cpu()
            vloss = loss_fn(torch.log1p(pred), Y[va]).item()
            rmse = torch.sqrt(((pred - Y[va]) ** 2).mean()).item()
        if vloss < best:
            best, best_state = vloss, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if verbose:
            print(f"[rainfall] epoch {ep + 1:02d}/{tc['epochs']} val_loss={vloss:.4f} val_rmse={rmse:.2f} mm/h")

    path = resolve(cfg, "rainfall_ckpt")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "in_ch": HIST_CH, "fut_ch": FUT_CH, "hidden": list(tc["hidden"])}, path)
    return {"best_val_loss": best, "path": str(path)}


if __name__ == "__main__":
    print(train())
