"""Neural-network-accelerated multi-objective optimisation (NMO), the search of Li et al., re-implemented from Note S3.3 as a baseline.

Each round trains two residual networks on everything simulated so far, runs the modified NSGA-II on the networks (200 generations of
100 designs) and simulates the ten best predicted designs that are new. The paper leaves open the strides, padding, target scaling and
first population; here: stride 2 where the width doubles (128, 256), periodic padding, standardised targets, the best known designs.
"""
import numpy as np
import torch
from torch import nn

from .designs import expand
from .evolution import Archive, best_first, offspring


def _conv(a, b, stride=1):
    return nn.Conv2d(a, b, 3, stride, 1, bias=False, padding_mode="circular")


class _Block(nn.Module):
    def __init__(self, a, b, stride):
        super().__init__()
        self.body = nn.Sequential(_conv(a, b, stride), nn.BatchNorm2d(b), nn.ReLU(), _conv(b, b), nn.BatchNorm2d(b))
        self.skip = nn.Identity() if a == b and stride == 1 else _conv(a, b, stride)

    def forward(self, x):
        return torch.relu(self.body(x) + self.skip(x))


def network(stem, widths, dropout):
    layers, a = [_conv(1, stem), nn.BatchNorm2d(stem), nn.ReLU()], stem
    for b in widths:
        layers.append(_Block(a, b, 2 if b > max(a, 64) else 1))
        a = b
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), *([nn.Dropout(dropout)] if dropout else []), nn.Linear(a, 1))


class Predictor:
    """The pair of networks: toughness (5 blocks, dropout 0.4, weight decay 1e-2) and stiffness (2 blocks, weight decay 1e-6)."""

    def __init__(self, device="cpu", seed=0, epochs=(100, 300)):
        torch.manual_seed(seed)
        self.device, self.epochs = device, epochs
        self.nets = [network(16, [32, 64], 0), network(32, [64, 128, 128, 256, 256], 0.4)]
        self.nets = [n.to(device, memory_format=torch.channels_last) for n in self.nets]
        self.optimisers = [torch.optim.Adam(n.parameters(), 1e-3, weight_decay=w) for n, w in zip(self.nets, (1e-6, 1e-2))]
        self.mean, self.sd = np.zeros(2), np.ones(2)
        self.amp = device != "cpu"
        self.scalers = [torch.amp.GradScaler("cuda", enabled=self.amp) for _ in self.nets]

    def _images(self, x):
        return (torch.as_tensor(expand(x)[:, None].astype(np.float32), device=self.device) * 2 - 1).to(memory_format=torch.channels_last)

    def fit(self, x, f):
        self.mean, self.sd = f.mean(0), f.std(0) + 1e-12
        images = self._images(x)
        target = torch.as_tensor((f - self.mean) / self.sd, dtype=torch.float32, device=self.device)
        for net, opt, scaler, epochs, t in zip(self.nets, self.optimisers, self.scalers, self.epochs, target.T):
            net.train()
            for _ in range(epochs):
                for part in torch.randperm(len(x), device=self.device).split(2048):
                    if len(part) < 2:
                        continue
                    with torch.autocast("cuda", enabled=self.amp):
                        loss = nn.functional.mse_loss(net(images[part])[:, 0], t[part])
                    opt.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()

    @torch.no_grad()
    def predict(self, x):
        images, out = self._images(x), []
        for net in self.nets:
            net.eval()
            with torch.autocast("cuda", enabled=self.amp):
                out.append(torch.cat([net(p)[:, 0].float() for p in images.split(4096)]))
        return torch.stack(out, 1).cpu().numpy() * self.sd + self.mean


def nmo(start, budget, batch=10, population=100, generations=200, seed=0, device="cpu", epochs=(100, 300)):
    """Generator: yields designs to simulate, receives (n, 2) stiffness and toughness. Returns the archive."""
    rng, archive, model = np.random.default_rng([seed, 1]), Archive(), Predictor(device, seed, epochs)
    archive.add(start, (yield start))
    while len(archive.x) < budget:
        model.fit(archive.x, archive.f)
        P = archive.x[best_first(archive.f)[:population]]
        F, seen = model.predict(P), {b.tobytes() for b in P}        # the inner search has its own hash table
        for _ in range(generations):
            new = offspring(P, F, population, seen, rng)
            P, F = np.concatenate([P, new]), np.concatenate([F, model.predict(new)])
            keep = best_first(F)[:population]
            P, F = P[keep], F[keep]
        new = [b for b in P[best_first(F)] if b.tobytes() not in archive.seen][:batch]
        if not new:
            new = offspring(P, F, batch, set(archive.seen), rng)
        archive.add(new, (yield np.array(new)))
    return archive
