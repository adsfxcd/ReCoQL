import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
from torch.nn.utils.rnn import pad_sequence

from modules import FeatureAligner


try:
    from torch_geometric.nn import GraphConv, RGCNConv
    HAS_TORCH_GEOMETRIC = True
except ImportError:
    HAS_TORCH_GEOMETRIC = False

    class RGCNConv(nn.Module):
        """Small PyTorch fallback for the RGCNConv interface used by GCNet."""

        def __init__(self, in_channels, out_channels, num_relations):
            super().__init__()
            self.num_relations = num_relations
            self.rel_weight = nn.Parameter(
                torch.empty(num_relations, in_channels, out_channels)
            )
            self.root = nn.Linear(in_channels, out_channels, bias=False)
            self.bias = nn.Parameter(torch.zeros(out_channels))
            nn.init.xavier_uniform_(self.rel_weight)

        def forward(self, x, edge_index, edge_type):
            out = self.root(x)
            if edge_index.numel() == 0:
                return out + self.bias

            src, dst = edge_index[0].long(), edge_index[1].long()
            agg = torch.zeros_like(out)
            deg = torch.zeros(x.size(0), 1, device=x.device, dtype=x.dtype)

            for rel in range(self.num_relations):
                rel_mask = edge_type.long() == rel
                if not rel_mask.any():
                    continue
                rel_src = src[rel_mask]
                rel_dst = dst[rel_mask]
                msg = x[rel_src].matmul(self.rel_weight[rel])
                agg.index_add_(0, rel_dst, msg)
                deg.index_add_(0, rel_dst, torch.ones(msg.size(0), 1, device=x.device, dtype=x.dtype))

            return out + agg / deg.clamp_min(1.0) + self.bias

    class GraphConv(nn.Module):
        """Small PyTorch fallback for the GraphConv interface used by GCNet."""

        def __init__(self, in_channels, out_channels):
            super().__init__()
            self.lin_self = nn.Linear(in_channels, out_channels)
            self.lin_neigh = nn.Linear(in_channels, out_channels, bias=False)

        def forward(self, x, edge_index):
            out = self.lin_self(x)
            if edge_index.numel() == 0:
                return out

            src, dst = edge_index[0].long(), edge_index[1].long()
            msg = self.lin_neigh(x[src])
            agg = torch.zeros_like(out)
            deg = torch.zeros(x.size(0), 1, device=x.device, dtype=x.dtype)
            agg.index_add_(0, dst, msg)
            deg.index_add_(0, dst, torch.ones(msg.size(0), 1, device=x.device, dtype=x.dtype))
            return out + agg / deg.clamp_min(1.0)


class MatchingAttention(nn.Module):
    def __init__(self, mem_dim, cand_dim, alpha_dim=None, att_type="general"):
        super().__init__()
        assert att_type != "concat" or alpha_dim is not None
        assert att_type != "dot" or mem_dim == cand_dim
        self.mem_dim = mem_dim
        self.cand_dim = cand_dim
        self.att_type = att_type
        if att_type == "general":
            self.transform = nn.Linear(cand_dim, mem_dim, bias=False)
        if att_type == "general2":
            self.transform = nn.Linear(cand_dim, mem_dim, bias=True)
        elif att_type == "concat":
            self.transform = nn.Linear(cand_dim + mem_dim, alpha_dim, bias=False)
            self.vector_prod = nn.Linear(alpha_dim, 1, bias=False)

    def forward(self, M, x, mask=None):
        if mask is None:
            mask = torch.ones(M.size(1), M.size(0), device=M.device, dtype=M.dtype)

        if self.att_type == "dot":
            M_ = M.permute(1, 2, 0)
            x_ = x.unsqueeze(1)
            alpha = F.softmax(torch.bmm(x_, M_), dim=2)
        elif self.att_type == "general":
            M_ = M.permute(1, 2, 0)
            x_ = self.transform(x).unsqueeze(1)
            alpha = F.softmax(torch.bmm(x_, M_), dim=2)
        elif self.att_type == "general2":
            M_ = M.permute(1, 2, 0)
            x_ = self.transform(x).unsqueeze(1)
            mask_ = mask.unsqueeze(2).repeat(1, 1, self.mem_dim).transpose(1, 2)
            M_ = M_ * mask_
            alpha_ = torch.tanh(torch.bmm(x_, M_) * mask.unsqueeze(1))
            alpha_ = F.softmax(alpha_, dim=2)
            alpha_masked = alpha_ * mask.unsqueeze(1)
            alpha_sum = torch.sum(alpha_masked, dim=2, keepdim=True).clamp_min(1e-8)
            alpha = alpha_masked / alpha_sum
        else:
            M_ = M.transpose(0, 1)
            x_ = x.unsqueeze(1).expand(-1, M.size(0), -1)
            M_x_ = torch.cat([M_, x_], 2)
            mx_a = torch.tanh(self.transform(M_x_))
            alpha = F.softmax(self.vector_prod(mx_a), 1).transpose(1, 2)

        attn_pool = torch.bmm(alpha, M.transpose(0, 1))[:, 0, :]
        return attn_pool, alpha


def pad(tensor, length, no_cuda=True):
    if isinstance(tensor, Variable):
        var = tensor
        if length <= var.size(0):
            return var
        pad_tensor = torch.zeros(
            length - var.size(0), *var.size()[1:], device=var.device, dtype=var.dtype
        )
        return torch.cat([var, pad_tensor])

    if length <= tensor.size(0):
        return tensor
    pad_tensor = torch.zeros(
        length - tensor.size(0), *tensor.size()[1:], device=tensor.device, dtype=tensor.dtype
    )
    return torch.cat([tensor, pad_tensor])


def utterance_to_conversation(outputs, seq_lengths, umask, no_cuda=True):
    input_lengths = torch.as_tensor(seq_lengths, device=outputs.device, dtype=torch.long)
    start_zero = input_lengths.new_zeros(1)
    max_len = int(max(seq_lengths))
    start = torch.cumsum(torch.cat((start_zero, input_lengths[:-1])), 0)
    return torch.stack(
        [
            pad(outputs.narrow(0, int(s.item()), int(l.item())), max_len, no_cuda)
            for s, l in zip(start, input_lengths)
        ],
        0,
    ).transpose(0, 1)


def edge_perms(length, window_past, window_future):
    all_perms = set()
    array = np.arange(length)
    for j in range(length):
        if window_past == -1 and window_future == -1:
            eff_array = array
        elif window_past == -1:
            eff_array = array[: min(length, j + window_future + 1)]
        elif window_future == -1:
            eff_array = array[max(0, j - window_past) :]
        else:
            eff_array = array[max(0, j - window_past) : min(length, j + window_future + 1)]
        all_perms.update((j, int(item)) for item in eff_array)
    return list(all_perms)


def batch_graphify(features, qmask, lengths, n_speakers, window_past, window_future, graph_type, no_cuda=True):
    assert n_speakers <= 2, "GCNet graph builder supports up to 2 speakers."
    assert graph_type in ["temporal", "speaker"]

    order_types = ["past", "now", "future"]
    speaker_types = ["00"] if n_speakers == 1 else ["00", "01", "10", "11"]
    type_names = order_types if graph_type == "temporal" else speaker_types
    edge_type_mapping = {name: idx for idx, name in enumerate(type_names)}

    qmask_np = qmask.detach().cpu().numpy().astype(int)
    node_features = []
    edge_index, edge_type = [], []
    length_sum = 0
    batch_size = features.size(1)

    for batch_idx in range(batch_size):
        cur_len = int(lengths[batch_idx])
        node_feature = features[:cur_len, batch_idx, :, :].reshape(-1, features.size(-1))
        node_features.append(node_feature)

        perms_local = edge_perms(cur_len, window_past, window_future)
        perms_global = [(src + length_sum, dst + length_sum) for src, dst in perms_local]
        length_sum += cur_len

        for (src_local, dst_local), (src_global, dst_global) in zip(perms_local, perms_global):
            edge_index.append([src_global, dst_global])

            if dst_local > src_local:
                order_type = "past"
            elif dst_local == src_local:
                order_type = "now"
            else:
                order_type = "future"

            src_speaker = qmask_np[batch_idx, src_local]
            dst_speaker = qmask_np[batch_idx, dst_local]
            speaker_type = f"{dst_speaker}{src_speaker}"
            edge_type_name = speaker_type if graph_type == "speaker" else order_type
            edge_type.append(edge_type_mapping[edge_type_name])

    node_features = torch.cat(node_features, dim=0)
    if edge_index:
        edge_index = torch.tensor(edge_index, device=features.device, dtype=torch.long).transpose(0, 1)
        edge_type = torch.tensor(edge_type, device=features.device, dtype=torch.long)
    else:
        edge_index = torch.empty(2, 0, device=features.device, dtype=torch.long)
        edge_type = torch.empty(0, device=features.device, dtype=torch.long)
    return node_features, edge_index, edge_type, edge_type_mapping


class GraphNetwork(nn.Module):
    def __init__(self, num_features, num_relations, time_attn, hidden_size=64, dropout=0.5, no_cuda=False):
        super().__init__()
        self.no_cuda = no_cuda
        self.time_attn = time_attn
        self.hidden_size = hidden_size
        self.conv1 = RGCNConv(num_features, hidden_size, num_relations)
        self.conv2 = GraphConv(hidden_size, hidden_size)

        d_h = num_features + hidden_size
        self.grufusion = nn.LSTM(
            input_size=d_h,
            hidden_size=d_h,
            num_layers=2,
            bidirectional=True,
            dropout=dropout,
        )
        self.matchatt = MatchingAttention(2 * d_h, 2 * d_h, att_type="general2")
        self.linear = nn.Linear(2 * d_h, d_h)

    def forward(self, features, edge_index, edge_type, seq_lengths, umask):
        out = self.conv1(features, edge_index, edge_type)
        out = self.conv2(out, edge_index)
        outputs = torch.cat([features, out], dim=-1)
        outputs = utterance_to_conversation(outputs.reshape(-1, outputs.size(1)), seq_lengths, umask, self.no_cuda)
        outputs = outputs.reshape(outputs.size(0), outputs.size(1), -1)
        outputs = self.grufusion(outputs)[0]

        if self.time_attn:
            att_emotions = []
            for t in outputs:
                att_em, _ = self.matchatt(outputs, t, mask=umask)
                att_emotions.append(att_em.unsqueeze(0))
            att_emotions = torch.cat(att_emotions, dim=0)
            hidden = F.relu(self.linear(att_emotions))
        else:
            hidden = F.relu(self.linear(outputs))
        return hidden


class GraphModel(nn.Module):
    def __init__(
        self,
        base_model,
        adim,
        tdim,
        vdim,
        D_e,
        graph_hidden_size,
        n_speakers,
        window_past,
        window_future,
        n_classes,
        dropout=0.5,
        time_attn=True,
        no_cuda=False,
        dim_global=737,
        align_type="prompt",
        align_shared_dim=128,
        align_prompt_dim=16,
        align_n_proto=10,
        align_dropout=0.2,
        align_prompt_scale=0.02,
        align_missing_strategy="shared",
    ):
        super().__init__()
        self.no_cuda = no_cuda
        self.base_model = base_model
        self.n_speakers = n_speakers
        self.window_past = window_past
        self.window_future = window_future
        self.time_attn = time_attn
        self.n_classes = n_classes
        self.regression = n_classes == 1
        self.encoder_dim = 2 * D_e

        self.align = FeatureAligner(
            tdim,
            adim,
            vdim,
            dim_global=dim_global,
            align_type=align_type,
            align_shared_dim=align_shared_dim,
            align_prompt_dim=align_prompt_dim,
            align_n_proto=align_n_proto,
            align_dropout=align_dropout,
            align_prompt_scale=align_prompt_scale,
            align_missing_strategy=align_missing_strategy,
        )

        self.linear_a = nn.Linear(adim, self.encoder_dim)
        self.linear_l = nn.Linear(tdim, self.encoder_dim)
        self.linear_v = nn.Linear(vdim, self.encoder_dim)

        fused_dim = self.encoder_dim * 3
        self.lstm = nn.LSTM(
            input_size=fused_dim,
            hidden_size=D_e,
            num_layers=2,
            bidirectional=True,
            dropout=dropout,
        )
        self.gru = nn.GRU(
            input_size=fused_dim,
            hidden_size=D_e,
            num_layers=2,
            bidirectional=True,
            dropout=dropout,
        )

        self.graph_net_temporal = GraphNetwork(
            self.encoder_dim, 3, self.time_attn, graph_hidden_size, dropout, self.no_cuda
        )
        self.graph_net_speaker = GraphNetwork(
            self.encoder_dim, n_speakers ** 2, self.time_attn, graph_hidden_size, dropout, self.no_cuda
        )

        d_h = self.encoder_dim + graph_hidden_size
        self.dropout = nn.Dropout(dropout)
        self.smax_fc = nn.Linear(d_h, n_classes)
        self.linear_rec = nn.Linear(d_h, adim + tdim + vdim)

    def _valid_mask(self, seq_lengths, seqlen, batch, device):
        lengths = torch.as_tensor(seq_lengths, device=device, dtype=torch.long)
        steps = torch.arange(seqlen, device=device).unsqueeze(0)
        return (steps < lengths.unsqueeze(1)).float()

    def _default_modal_mask(self, ref, seq_lengths):
        mask = self._valid_mask(seq_lengths, ref.size(0), ref.size(1), ref.device)
        return mask.transpose(0, 1).unsqueeze(-1).to(dtype=ref.dtype)

    def _speaker_indices(self, qmask, seq_lengths, seqlen, batch):
        if qmask.dim() == 3:
            if qmask.size(0) == seqlen and qmask.size(1) == batch:
                return torch.argmax(qmask, dim=-1).transpose(0, 1).long()
            return torch.argmax(qmask, dim=-1).long()
        if qmask.dim() == 2:
            if qmask.size(0) == batch:
                return qmask.long()
            return qmask.transpose(0, 1).long()
        raise ValueError(f"Unsupported qmask shape: {tuple(qmask.shape)}")

    def _flatten_by_lengths(self, tensor, seq_lengths):
        chunks = []
        for batch_idx, length in enumerate(seq_lengths):
            chunks.append(tensor[: int(length), batch_idx])
        return torch.cat(chunks, dim=0)

    def forward(self, U, qmask, seq_lengths, U_a=None, U_v=None, amask=None, vmask=None, lmask=None):
        if U_a is None or U_v is None:
            raise ValueError("GCNet requires audio, text, and visual features.")

        if amask is None:
            amask = self._default_modal_mask(U_a, seq_lengths)
        if lmask is None:
            lmask = self._default_modal_mask(U, seq_lengths)
        if vmask is None:
            vmask = self._default_modal_mask(U_v, seq_lengths)

        U, U_a, U_v = self.align(U, U_a, U_v, lmask, amask, vmask)

        emotions_a = torch.tanh(self.linear_a(U_a))
        emotions_l = torch.tanh(self.linear_l(U))
        emotions_v = torch.tanh(self.linear_v(U_v))
        fused = torch.cat([emotions_a, emotions_l, emotions_v], dim=-1)

        if self.base_model.upper() == "LSTM":
            outputs, _ = self.lstm(fused)
        elif self.base_model.upper() == "GRU":
            outputs, _ = self.gru(fused)
        else:
            raise ValueError(f"Unsupported base_model: {self.base_model}")

        seqlen, batch = U.size(0), U.size(1)
        speaker_index = self._speaker_indices(qmask, seq_lengths, seqlen, batch)
        umask = self._valid_mask(seq_lengths, seqlen, batch, U.device)
        graph_inputs = outputs.unsqueeze(2)

        features, edge_index, edge_type, edge_type_mapping = batch_graphify(
            graph_inputs,
            speaker_index,
            seq_lengths,
            self.n_speakers,
            self.window_past,
            self.window_future,
            "temporal",
            self.no_cuda,
        )
        assert len(edge_type_mapping) == 3
        hidden_temporal = self.graph_net_temporal(features, edge_index, edge_type, seq_lengths, umask)

        features, edge_index, edge_type, edge_type_mapping = batch_graphify(
            graph_inputs,
            speaker_index,
            seq_lengths,
            self.n_speakers,
            self.window_past,
            self.window_future,
            "speaker",
            self.no_cuda,
        )
        assert len(edge_type_mapping) == self.n_speakers ** 2
        hidden_speaker = self.graph_net_speaker(features, edge_index, edge_type, seq_lengths, umask)
        hidden = self.dropout(hidden_temporal + hidden_speaker)

        logits = self.smax_fc(hidden)
        flat_logits = self._flatten_by_lengths(logits, seq_lengths)
        enc_l = self._flatten_by_lengths(emotions_l, seq_lengths)
        enc_a = self._flatten_by_lengths(emotions_a, seq_lengths)
        enc_v = self._flatten_by_lengths(emotions_v, seq_lengths)

        if self.regression:
            log_prob = flat_logits.squeeze(-1)
            smax_feat = flat_logits
        else:
            log_prob = F.log_softmax(flat_logits, dim=-1)
            smax_feat = torch.exp(log_prob)

        if self.training:
            return log_prob, smax_feat, [enc_l, enc_a, enc_v]
        return log_prob
