"""SGD-MLP and Replay baselines, ported from the SAGE repository's
experiments/forgetting_benchmark.py::SGDHead (torch). Imported lazily so the
rest of the package stays torch-free."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SGDHead:
    def __init__(self, dim, ncls, lr=0.1, hidden=128, replay=0, seed=0,
                 buf=200, epochs=8, batch=32):
        torch.manual_seed(seed)
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, ncls))
        self.opt = torch.optim.SGD(self.net.parameters(), lr=lr, momentum=0.9)
        self.replay = replay; self.BUF = buf; self.EPOCHS = epochs; self.BATCH = batch
        self.bx = np.zeros((buf, dim), np.float32); self.by = np.zeros(buf, np.int64)
        self.nbuf = 0; self.seen = 0; self.rng = np.random.default_rng(seed)

    def _reservoir(self, x, yy):
        if self.nbuf < self.BUF:
            self.bx[self.nbuf] = x; self.by[self.nbuf] = yy; self.nbuf += 1
        else:
            j = int(self.rng.integers(0, self.seen + 1))
            if j < self.BUF:
                self.bx[j] = x; self.by[j] = yy
        self.seen += 1

    def learn_task(self, X, y):
        Xf = X.astype(np.float32); yl = y.astype(np.int64)
        for _ in range(self.EPOCHS):
            idx = self.rng.permutation(len(yl))
            for s in range(0, len(yl), self.BATCH):
                b = idx[s:s + self.BATCH]
                xb = torch.tensor(Xf[b]); yb = torch.tensor(yl[b])
                if self.replay and self.nbuf > 0:
                    r = self.rng.integers(0, self.nbuf, min(self.BATCH, self.nbuf))
                    xb = torch.cat([xb, torch.tensor(self.bx[r])])
                    yb = torch.cat([yb, torch.tensor(self.by[r])])
                self.opt.zero_grad()
                F.cross_entropy(self.net(xb), yb).backward()
                self.opt.step()
        if self.replay:
            for i in range(len(yl)):
                self._reservoir(Xf[i], int(yl[i]))

    def predict(self, X):
        with torch.no_grad():
            return self.net(torch.tensor(X.astype(np.float32))).argmax(1).numpy()

    def bytes(self):
        n_par = sum(p.numel() for p in self.net.parameters())
        return int(n_par * 4 + (self.BUF * (self.bx.shape[1] * 4 + 8) if self.replay else 0))
