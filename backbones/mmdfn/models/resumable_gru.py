"""Stacked GRU preserving MM-DFN weights with checkpointable layer dropout."""
import torch
from torch import nn
from torch.nn import functional as F


class ExplicitDropoutGRU(nn.Module):
    def __init__(self, original):
        super().__init__()
        if not isinstance(original, nn.GRU):
            raise TypeError("MM-DFN's recurrent encoders must be GRUs.")
        self.num_layers = original.num_layers
        self.bidirectional = original.bidirectional
        self.hidden_size = original.hidden_size
        self.dropout = original.dropout
        self.batch_first = original.batch_first
        self.layers = nn.ModuleList()
        reference = next(original.parameters())
        device = reference.device
        devices = [device.index or 0] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            state = original.state_dict()
            directions = 2 if original.bidirectional else 1
            for index in range(original.num_layers):
                input_size = original.input_size if index == 0 else original.hidden_size * directions
                layer = nn.GRU(input_size, original.hidden_size, num_layers=1,
                               bias=original.bias, batch_first=original.batch_first,
                               dropout=0, bidirectional=original.bidirectional,
                               device=device, dtype=reference.dtype)
                layer.load_state_dict({name: state[name.replace("_l0", f"_l{index}")]
                                       for name in layer.state_dict()})
                self.layers.append(layer)

    def forward(self, x, hx=None):
        states = []
        directions = 2 if self.bidirectional else 1
        for index, layer in enumerate(self.layers):
            state = None if hx is None else hx[index * directions:(index + 1) * directions]
            x, hidden = layer(x, state)
            states.append(hidden)
            if index + 1 < len(self.layers):
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x, torch.cat(states)
