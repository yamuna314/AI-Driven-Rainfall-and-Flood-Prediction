"""Train the U-Net inundation model (teacher-forced on true forecast rainfall + noise augmentation)."""
from __future__ import annotations

import numpy as np
import torch

from ..config import load_config, resolve
from ..data.features import INUN_CH, build_sample, inundation_features
from ..data.scenes import load_scenes
from ..models.networks import InundationUNet
from .common import batches, device, split_indices


def train(cfg: dict | None = None, scenes: list | None = None, verbose: bool = True) -> dict:
    cfg = cfg or load_config()
    tc = cfg["training"]["inundation"]
    dt = cfg["time"]["step_minutes"] / 60.0
    rng = np.random.default_rng(cfg["training"]["seed"])
    torch.manual_seed(cfg["training"]["seed"])
    scenes = scenes or load_scenes(cfg)
    S = [build_sample(s, cfg) for s in scenes]
    tr, va = split_indices(len(S), cfg["training"]["val_fraction"], cfg["training"]["seed"])

    def feats(i, noisy):
        s = S[i]
        rain = s["y_rain"] * (rng.lognormal(0, 0.2) if noisy else 1.0)  # mimic forecast error
        return inundation_features(s["past_accum"], rain, s["static"], dt)

    Xv = torch.from_numpy(np.stack([feats(i, False) for i in va]))
    Yv = torch.from_numpy(np.stack([S[i]["y_flood"] for i in va]))
    Y = np.stack([s["y_flood"] for s in S])

    dev = device()
    net = InundationUNet(INUN_CH, tc["base_channels"]).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=tc["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tc["epochs"])

    def loss_fn(p, y):
        return ((1.0 + 5.0 * (y > 0.1).float()) * (p - y).abs()).mean()

    best, best_state = np.inf, None
    for ep in range(tc["epochs"]):
        net.train()
        for b in batches(len(tr), tc["batch_size"], True, seed=ep):
            ids = tr[b]
            x = torch.from_numpy(np.stack([feats(i, True) for i in ids])).to(dev)
            y = torch.from_numpy(Y[ids]).to(dev)
            opt.zero_grad()
            loss_fn(net(x), y).backward()
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            p = net(Xv.to(dev)).cpu()
            vloss = loss_fn(p, Yv).item()
            mae = (p - Yv).abs().mean().item()
        if vloss < best:
            best, best_state = vloss, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if verbose:
            print(f"[inundation] epoch {ep + 1:02d}/{tc['epochs']} val_loss={vloss:.4f} val_mae={mae:.3f} m")

    path = resolve(cfg, "inundation_ckpt")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "in_ch": INUN_CH, "base": tc["base_channels"]}, path)
    return {"best_val_loss": best, "path": str(path)}


if __name__ == "__main__":
    print(train())
