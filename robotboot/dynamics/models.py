"""Spec 08: three forward models f(s_t, a_t[, history]) -> Δs_t, all predicting RAW Δs.

1. ZeroChange: Δs_hat = 0 (next state = current state).
2. LinearLS: Δs = A s + B a (+ C a_{t-1} + D Δs_{t-1}) + c, ordinary least squares on normalized
   features (classical system identification). `coefficients_raw` maps back to raw units.
3. MLP: small fully connected net, sizes in `MLPConfig`, early stopping on VALIDATION loss.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from robotboot.dynamics.data import Normalizer, Transitions


class ZeroChange:
    name = "zero_change"
    history = 0

    def fit(self, *_args, **_kw) -> "ZeroChange":
        return self

    def predict(self, tr: Transitions) -> np.ndarray:
        return np.zeros_like(tr.ds)


class LinearLS:
    name = "linear"

    def __init__(self, norm: Normalizer, history: int = 0):
        self.norm, self.history = norm, history
        self.W: np.ndarray | None = None  # [F+1, S], last row = bias

    def fit(self, tr: Transitions, *_args, **_kw) -> "LinearLS":
        X = self.norm.features(tr, self.history)
        X1 = np.concatenate([X, np.ones((X.shape[0], 1))], axis=1)
        self.W, *_ = np.linalg.lstsq(X1, self.norm.target(tr), rcond=None)
        return self

    def predict(self, tr: Transitions) -> np.ndarray:
        X = self.norm.features(tr, self.history)
        return self.norm.to_raw(X @ self.W[:-1] + self.W[-1])

    def coefficients_raw(self) -> dict[str, np.ndarray]:
        """A [S,S], B [S,A], c [S] in raw units for history 0: Δs = A s + B a + c."""
        if self.history != 0:
            raise ValueError("raw coefficients only exposed for history 0")
        n, S = self.norm, self.norm.s_mean.shape[0]
        Wn = self.W[:-1]
        A = (Wn[:S] / n.s_std[:, None] * n.ds_std[None, :]).T
        B = (Wn[S:] / n.a_std[:, None] * n.ds_std[None, :]).T
        c = n.ds_mean + n.ds_std * self.W[-1] - A @ n.s_mean - B @ n.a_mean
        return {"A": A, "B": B, "c": c}


@dataclass(frozen=True)
class MLPConfig:
    hidden: tuple[int, ...] = (256, 256)  # 2 hidden layers, ReLU
    lr: float = 1e-3
    weight_decay: float = 0.0
    batch_size: int = 512
    max_epochs: int = 60
    patience: int = 8  # epochs without validation improvement before stopping
    seed: int = 0


class MLP:
    name = "mlp"

    def __init__(self, norm: Normalizer, history: int = 0, cfg: MLPConfig = MLPConfig()):
        self.norm, self.history, self.cfg = norm, history, cfg
        self.net: nn.Module | None = None
        self.log: list[dict] = []
        self.best_epoch: int | None = None

    def _build(self, n_in: int, n_out: int) -> nn.Module:
        layers, d = [], n_in
        for h in self.cfg.hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        layers.append(nn.Linear(d, n_out))
        return nn.Sequential(*layers)

    def fit(self, tr: Transitions, val: Transitions) -> "MLP":
        cfg = self.cfg
        torch.manual_seed(cfg.seed)
        g = torch.Generator().manual_seed(cfg.seed)
        X = torch.tensor(self.norm.features(tr, self.history), dtype=torch.float32)
        Y = torch.tensor(self.norm.target(tr), dtype=torch.float32)
        Xv = torch.tensor(self.norm.features(val, self.history), dtype=torch.float32)
        Yv = torch.tensor(self.norm.target(val), dtype=torch.float32)
        net = self._build(X.shape[1], Y.shape[1])
        opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        best, best_state, bad = float("inf"), None, 0
        for epoch in range(cfg.max_epochs):
            net.train()
            perm = torch.randperm(X.shape[0], generator=g)
            tot = 0.0
            for i in range(0, X.shape[0], cfg.batch_size):
                idx = perm[i:i + cfg.batch_size]
                loss = ((net(X[idx]) - Y[idx]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += float(loss.detach()) * len(idx)
            net.eval()
            with torch.no_grad():
                vl = float(((net(Xv) - Yv) ** 2).mean())
            self.log.append({"epoch": epoch, "train_mse": tot / X.shape[0], "val_mse": vl})
            if vl < best - 1e-6:
                best, bad, self.best_epoch = vl, 0, epoch
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= cfg.patience:
                    break
        net.load_state_dict(best_state)
        self.net = net.eval()
        return self

    def predict(self, tr: Transitions) -> np.ndarray:
        with torch.no_grad():
            out = self.net(torch.tensor(self.norm.features(tr, self.history), dtype=torch.float32)).numpy()
        return self.norm.to_raw(out.astype(np.float64))

    def describe(self) -> dict:
        n_params = sum(p.numel() for p in self.net.parameters()) if self.net is not None else None
        return {"config": asdict(self.cfg), "n_params": n_params, "best_epoch": self.best_epoch,
                "epochs_run": len(self.log)}
