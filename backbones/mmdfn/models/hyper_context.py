import math
import torch
from torch import nn

MODALS = ("l", "a", "v")


def flatten(x, lengths):
    return torch.cat([x[:n, b] for b, n in enumerate(lengths)], 0)


def unflatten(x, lengths, total_length=None):
    result = x.new_zeros(total_length or max(lengths), len(lengths), *x.shape[1:])
    start = 0
    for b, n in enumerate(lengths):
        result[:n, b] = x[start:start + n]
        start += n
    return result


def segment_softmax(values, index, size):
    maximum = values.new_full((size,), -torch.inf)
    maximum.scatter_reduce_(0, index, values.detach(), reduce="amax", include_self=True)
    numerator = (values - maximum[index]).exp()
    denominator = values.new_zeros(size).index_add_(0, index, numerator)
    return numerator / denominator[index].clamp_min(1e-12)


def incidence(lengths, device):
    """Two hyperedge families; dialogue boundaries remain separate."""
    total = sum(lengths)
    nodes, edges, types = [], [], []
    start = edge = 0
    for n in lengths:
        for m in range(3):
            nodes.append(torch.arange(start, start + n, device=device) + m * total)
            edges.append(torch.full((n,), edge, device=device, dtype=torch.long))
            types.append(m)
            edge += 1
        utterance = torch.arange(start, start + n, device=device)
        nodes.append(torch.stack([utterance + m * total for m in range(3)], 1).reshape(-1))
        edges.append(torch.arange(edge, edge + n, device=device).repeat_interleave(3))
        types.extend([3] * n)
        start += n
        edge += n
    return torch.cat(nodes), torch.cat(edges), torch.tensor(types, device=device), edge


class HyperAttentionLayer(nn.Module):
    def __init__(self, dim, dropout):
        super().__init__()
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.type_query = nn.Embedding(4, dim)
        self.edge_key = nn.Linear(dim, dim)
        self.query = nn.Linear(dim, dim)
        self.output = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * 2, dim))
        self.norm2 = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, observed, graph):
        node, edge, relation, edge_count = graph
        donor = observed[node]
        src, dest = node[donor], edge[donor]
        score = (self.key(x[src]) * self.type_query(relation[dest])).sum(-1) / math.sqrt(x.shape[-1])
        weights = segment_softmax(score, dest, edge_count)
        edge_x = x.new_zeros(edge_count, x.shape[-1]).index_add_(0, dest, weights[:, None] * self.value(x[src]))
        count = x.new_zeros(edge_count).index_add_(0, dest, torch.ones_like(weights))
        active = count[edge] > 0
        receiver, source_edge = node[active], edge[active]
        receive_score = (self.query(x[receiver]) * self.edge_key(edge_x[source_edge])).sum(-1) / math.sqrt(x.shape[-1])
        receive_weight = segment_softmax(receive_score, receiver, x.shape[0])
        message = x.new_zeros(x.shape).index_add_(0, receiver, receive_weight[:, None] * edge_x[source_edge])
        x = self.norm(x + self.drop(self.output(message)))
        return self.norm2(x + self.drop(self.ff(x)))


class ConditionalHypergraph(nn.Module):
    def __init__(self, dim=128, layers=2, dropout=0.1):
        super().__init__()
        self.mask_embedding = nn.Embedding(2, dim)
        self.modal_embedding = nn.Embedding(3, dim)
        self.speaker_embedding = nn.Embedding(2, dim)
        self.layers = nn.ModuleList([HyperAttentionLayer(dim, dropout) for _ in range(layers)])

    def forward(self, shared, masks, qmask, lengths):
        speaker = flatten(qmask, lengths).argmax(-1)
        observed = torch.cat([flatten(masks[m], lengths).reshape(-1).bool() for m in MODALS])
        pieces = []
        for i, m in enumerate(MODALS):
            available = flatten(masks[m], lengths).reshape(-1).long()
            value = flatten(shared[m], lengths) * available[:, None]
            pieces.append(value + self.mask_embedding(available) + self.modal_embedding.weight[i]
                          + self.speaker_embedding(speaker))
        x = torch.cat(pieces)
        graph = incidence(lengths, x.device)
        for layer in self.layers:
            x = layer(x, observed, graph)
        total = sum(lengths)
        return {m: unflatten(x[i * total:(i + 1) * total], lengths, shared[m].shape[0])
                for i, m in enumerate(MODALS)}
