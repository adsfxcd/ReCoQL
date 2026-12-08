"""Equivalent stacked LSTM with checkpointable inter-layer dropout.

cuDNN's fused multi-layer RNN keeps opaque dropout state outside state_dict.
Single-layer cuDNN LSTMs plus PyTorch dropout use the saved global RNG instead.
"""
import torch
from torch import nn
from torch.nn import functional as F


class ExplicitDropoutLSTM(nn.Module):
    def __init__(self, original):
        super().__init__()
        if original.proj_size:
            raise ValueError("Projected LSTMs are not used by this backbone.")
        self.num_layers = original.num_layers
        self.bidirectional = original.bidirectional
        self.hidden_size = original.hidden_size
        self.dropout = original.dropout
        self.batch_first = original.batch_first
        self.layers = nn.ModuleList()
        device = next(original.parameters()).device
        devices = [device.index or 0] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            state = original.state_dict()
            directions = 2 if original.bidirectional else 1
            for i in range(original.num_layers):
                input_size = original.input_size if i == 0 else original.hidden_size * directions
                layer = nn.LSTM(input_size, original.hidden_size, num_layers=1, bias=original.bias,
                                batch_first=original.batch_first, dropout=0, bidirectional=original.bidirectional)
                selected = {}
                for name in layer.state_dict():
                    selected[name] = state[name.replace("_l0", f"_l{i}")]
                layer.load_state_dict(selected)
                self.layers.append(layer)
        self.to(device=device, dtype=next(original.parameters()).dtype)

    def forward(self, x, hx=None):
        states_h, states_c = [], []
        directions = 2 if self.bidirectional else 1
        for i, layer in enumerate(self.layers):
            state = None if hx is None else tuple(v[i * directions:(i + 1) * directions] for v in hx)
            x, (h, c) = layer(x, state)
            states_h.append(h)
            states_c.append(c)
            if i + 1 < len(self.layers):
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x, (torch.cat(states_h), torch.cat(states_c))
