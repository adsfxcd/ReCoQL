"""Compact conditional DDPM trained in the fixed shared residual space."""
import math
import torch
from torch import nn
from torch.nn import functional as F


def timestep_embedding(t, dim=64):
    freq = torch.exp(torch.arange(dim // 2, device=t.device, dtype=torch.float32) * (-math.log(10000) / (dim // 2 - 1)))
    angle = t.float()[:, None] * freq[None]
    return torch.cat([angle.sin(), angle.cos()], -1)


class Denoiser(nn.Module):
    def __init__(self, dim=128, hidden=256):
        super().__init__()
        self.modality = nn.Embedding(3, 16)
        self.input = nn.Linear(dim, hidden)
        self.condition = nn.Sequential(nn.Linear(2 * dim + 64 + 16, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.blocks = nn.ModuleList([nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden * 2), nn.SiLU(), nn.Linear(hidden * 2, hidden)) for _ in range(3)])
        self.output = nn.Sequential(nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, dim))

    def forward(self, x, t, context, coarse, modality):
        cond = self.condition(torch.cat([context, coarse, timestep_embedding(t), self.modality(modality)], -1))
        h = self.input(x)
        for block in self.blocks:
            h = h + block(h + cond)
        return self.output(h)


class ResidualDiffusion(nn.Module):
    def __init__(self, dim=128, hidden=256, steps=300):
        super().__init__()
        self.net = Denoiser(dim, hidden)
        self.steps = steps
        betas = torch.linspace(0.0001, 0.02, steps)
        self.register_buffer("alpha_bar", (1 - betas).cumprod(0))
        self.register_buffer("residual_mean", torch.zeros(3, dim))
        self.register_buffer("residual_std", torch.ones(3, dim))
        self.register_buffer("target_std", torch.ones(3, dim))

    def training_loss(self, residual, context, coarse, modality):
        normalized = (residual - self.residual_mean[modality]) / self.residual_std[modality]
        noise = torch.randn_like(normalized)
        t = torch.randint(self.steps, (len(residual),), device=residual.device)
        alpha = self.alpha_bar[t, None]
        noisy = alpha.sqrt() * normalized + (1 - alpha).sqrt() * noise
        pred = self.net(noisy, t, context, coarse, modality)
        return F.mse_loss(pred, noise)

    @torch.no_grad()
    def sample(self, context, coarse, modality, ddim_steps=20, samples=3, generator=None):
        if samples < 2:
            raise ValueError("At least two samples are required to estimate generation quality.")
        n, dim = coarse.shape
        c, z = context.repeat(samples, 1), coarse.repeat(samples, 1)
        m = modality.repeat(samples)
        x = torch.randn((samples * n, dim), device=coarse.device, dtype=coarse.dtype, generator=generator)
        schedule = torch.linspace(self.steps - 1, 0, min(ddim_steps, self.steps), device=x.device).long()
        for i, step in enumerate(schedule):
            t = step.expand(len(x))
            alpha = self.alpha_bar[step]
            noise = self.net(x, t, c, z, m)
            x0 = (x - (1 - alpha).sqrt() * noise) / alpha.sqrt()
            if i + 1 == len(schedule):
                x = x0
            else:
                previous = self.alpha_bar[schedule[i + 1]]
                x = previous.sqrt() * x0 + (1 - previous).sqrt() * noise
        candidates = x.reshape(samples, n, dim)
        variance = candidates.var(0, unbiased=False).mean(-1)
        residual = candidates.mean(0) * self.residual_std[modality] + self.residual_mean[modality]
        return residual, variance
