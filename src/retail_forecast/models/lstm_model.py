"""PyTorch LSTM multi-horizon forecaster (predicts days o+1..o+H from a window ending at o)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from retail_forecast.logging_utils import get_logger
from retail_forecast.models.sequences import Windows, ratio_to_sales

log = get_logger(__name__)


def _torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("PyTorch is required for the LSTM model: pip install -r requirements/ml.txt") from exc
    return torch


def _build_net(input_size: int, n_cov: int, horizon: int, hidden: int, layers: int, dropout: float):
    torch = _torch()
    nn = torch.nn

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lstm = nn.LSTM(input_size, hidden, num_layers=layers, batch_first=True,
                                dropout=dropout if layers > 1 else 0.0)
            self.head = nn.Sequential(
                nn.Linear(hidden + horizon * n_cov, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, horizon))

        def forward(self, x_past, x_future):
            _, (h_n, _) = self.lstm(x_past)
            z = torch.cat([h_n[-1], x_future.flatten(1)], dim=1)
            return self.head(z)

    return Net()


class LSTMForecaster:
    FILENAME = "model.pt"

    def __init__(self, hp: dict[str, Any], input_size: int, n_cov: int, seed: int = 42):
        self.hp = dict(hp)
        self.input_size, self.n_cov = int(input_size), int(n_cov)
        self.horizon = int(hp["horizon_days"])
        self.seed = seed
        self.net = None
        self.best_epoch: int | None = None
        self.history: list[dict[str, float]] = []

    def _init(self):
        torch = _torch()
        torch.manual_seed(self.seed)
        self.net = _build_net(self.input_size, self.n_cov, self.horizon, int(self.hp["hidden_size"]),
                              int(self.hp["num_layers"]), float(self.hp["dropout"]))

    @staticmethod
    def _tensors(w: Windows):
        torch = _torch()
        y = np.nan_to_num(w.y, nan=0.0)
        return (torch.from_numpy(w.x_past), torch.from_numpy(w.x_future),
                torch.from_numpy(y.astype(np.float32)), torch.from_numpy(w.mask))

    def _loss(self, pred, y, mask):
        torch = _torch()
        err = torch.nn.functional.huber_loss(pred, y, reduction="none", delta=float(self.hp["huber_delta"]))
        return (err * mask).sum() / mask.sum().clamp(min=1.0)

    def fit(self, train: Windows, val: Windows | None = None, epochs: int | None = None) -> LSTMForecaster:
        """Train. With ``val`` -> early stopping and best-weights restore.
        With ``epochs`` and no ``val`` -> fixed-length refit."""
        torch = _torch()
        torch.set_num_threads(int(self.hp.get("num_threads", 2)))
        np.random.seed(self.seed)
        self._init()
        xp, xf, y, m = self._tensors(train)
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(xp, xf, y, m), batch_size=int(self.hp["batch_size"]),
            shuffle=True, generator=torch.Generator().manual_seed(self.seed))
        opt = torch.optim.AdamW(self.net.parameters(), lr=float(self.hp["learning_rate"]),
                                weight_decay=float(self.hp["weight_decay"]))
        max_epochs = int(epochs or self.hp["max_epochs"])
        patience = int(self.hp["patience"])
        v = self._tensors(val) if val is not None else None
        best, best_state, bad = float("inf"), None, 0
        self.history = []
        for epoch in range(1, max_epochs + 1):
            self.net.train()
            total = 0.0
            for bxp, bxf, by, bm in loader:
                opt.zero_grad()
                loss = self._loss(self.net(bxp, bxf), by, bm)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), float(self.hp["grad_clip"]))
                opt.step()
                total += float(loss.detach()) * len(bxp)
            rec = {"epoch": epoch, "train_loss": total / len(xp)}
            if v is not None:
                self.net.eval()
                with torch.no_grad():
                    rec["val_loss"] = float(self._loss(self.net(v[0], v[1]), v[2], v[3]))
                if rec["val_loss"] < best - 1e-6:
                    best, bad, self.best_epoch = rec["val_loss"], 0, epoch
                    best_state = {k: t.detach().clone() for k, t in self.net.state_dict().items()}
                else:
                    bad += 1
            self.history.append(rec)
            if v is not None and bad >= patience:
                break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        else:
            self.best_epoch = max_epochs
        log.info("lstm trained", extra={"best_epoch": self.best_epoch, "epochs_run": len(self.history)})
        return self

    def predict(self, w: Windows) -> np.ndarray:
        """Returns sales forecasts of shape (N, horizon)."""
        torch = _torch()
        self.net.eval()
        with torch.no_grad():
            ratio = self.net(torch.from_numpy(w.x_past), torch.from_numpy(w.x_future)).numpy()
        return ratio_to_sales(ratio, w.level)

    def save(self, directory: Path) -> None:
        torch = _torch()
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), directory / self.FILENAME)
        (directory / "config.json").write_text(json.dumps({
            "hp": self.hp, "input_size": self.input_size, "n_cov": self.n_cov,
            "seed": self.seed, "best_epoch": self.best_epoch}, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> LSTMForecaster:
        torch = _torch()
        cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        obj = cls(cfg["hp"], cfg["input_size"], cfg["n_cov"], cfg.get("seed", 42))
        obj._init()
        obj.net.load_state_dict(torch.load(directory / cls.FILENAME, map_location="cpu", weights_only=True))
        obj.net.eval()
        obj.best_epoch = cfg.get("best_epoch")
        return obj
