"""GCNet backbone with source embeddings at its 200-D encoders.

Teacher forwards use the unmodified vendor implementation. Final classifiers
add observed/generated embeddings after each modality projection/tanh, before
the fused LSTM and temporal/speaker graphs, including the GradCoordinator encoder outputs.
"""
import torch
from torch import nn
from torch.nn import functional as F
from model import GraphModel, batch_graphify
from .hyper_context import MODALS


class GCNetBackbone(GraphModel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.source_embedding = None

    def enable_source_embeddings(self, std=0.01):
        if self.source_embedding is not None:
            raise RuntimeError("Source embeddings are already initialized.")
        embeddings = nn.ModuleDict({m: nn.Embedding(2, self.encoder_dim) for m in MODALS})
        for embedding in embeddings.values():
            nn.init.normal_(embedding.weight, std=std)
        self.source_embedding = embeddings.to(self.linear_l.weight.device)

    def forward(self, U, qmask, seq_lengths, U_a=None, U_v=None, amask=None, vmask=None, lmask=None):
        if self.source_embedding is None:
            return super().forward(U, qmask, seq_lengths, U_a, U_v, amask, vmask, lmask)
        if U_a is None or U_v is None:
            raise ValueError("GCNet requires all three feature tensors.")
        if amask is None:
            amask = self._default_modal_mask(U_a, seq_lengths)
        if lmask is None:
            lmask = self._default_modal_mask(U, seq_lengths)
        if vmask is None:
            vmask = self._default_modal_mask(U_v, seq_lengths)
        U, U_a, U_v = self.align(U, U_a, U_v, lmask, amask, vmask)
        enc = {}
        for m, value, mask in (("l", U, lmask), ("a", U_a, amask), ("v", U_v, vmask)):
            encoded = torch.tanh(getattr(self, f"linear_{m}")(value))
            enc[m] = encoded + self.source_embedding[m](mask.squeeze(-1).long())
        fused = torch.cat([enc["a"], enc["l"], enc["v"]], dim=-1)
        if self.base_model.upper() == "LSTM":
            outputs, _ = self.lstm(fused)
        else:
            raise ValueError("The LSTM backbone configuration is fixed.")
        seqlen, batch = U.size(0), U.size(1)
        speaker_index = self._speaker_indices(qmask, seq_lengths, seqlen, batch)
        umask = self._valid_mask(seq_lengths, seqlen, batch, U.device)
        graph_inputs = outputs.unsqueeze(2)
        hidden = []
        for graph_type, network in (("temporal", self.graph_net_temporal), ("speaker", self.graph_net_speaker)):
            features, edges, relations, _ = batch_graphify(
                graph_inputs, speaker_index, seq_lengths, self.n_speakers,
                self.window_past, self.window_future, graph_type, self.no_cuda)
            hidden.append(network(features, edges, relations, seq_lengths, umask))
        logits = self.smax_fc(self.dropout(hidden[0] + hidden[1]))
        log_prob = F.log_softmax(self._flatten_by_lengths(logits, seq_lengths), dim=-1)
        if self.training:
            return log_prob, torch.exp(log_prob), [
                self._flatten_by_lengths(enc[m], seq_lengths) for m in MODALS]
        return log_prob
