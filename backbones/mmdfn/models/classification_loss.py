"""The original MM-DFN class-weighted focal objective, including detached p_t."""
import torch
from torch import nn


class ClassificationLoss(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.register_buffer("weight", torch.tensor(args.class_weights, device=args.device))
        self.gamma = args.focal
        if args.loss != "FocalLoss":
            raise ValueError("This MM-DFN configuration uses FocalLoss.")

    def per_sample(self, log_prob, labels):
        logpt = log_prob.gather(1, labels[:, None]).reshape(-1)
        pt = logpt.detach().exp()
        logpt = logpt * self.weight[labels]
        return -1 * (1 - pt).pow(self.gamma) * logpt

    def forward(self, log_prob, labels):
        return self.per_sample(log_prob, labels).mean()
