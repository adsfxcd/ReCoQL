import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from min_norm_solvers import MinNormSolver


class GlobalContextAligner(nn.Module):
    def __init__(self, D_m, D_m_a, D_m_v, dim_global):
        super(GlobalContextAligner, self).__init__()
        self.cz = dim_global
        self.wg = nn.Linear(D_m + D_m_a + D_m_v, self.cz)
        self.wa = nn.Linear(self.cz, D_m_a)
        self.wv = nn.Linear(self.cz, D_m_v)
        self.wl = nn.Linear(self.cz, D_m)
        self.sigmoid = nn.Sigmoid()
        self.relu = nn.ReLU()
        self.last_disentangle_loss = None

    def global_avg_pool_with_lengths(self, x, mask):
        """
        Global average pooling that ignores padded values using sequence lengths
        x: (seq_length, batch_size, dim)
        mask: (seq_length, batch_size, dim) - binary mask indicating valid positions
        """
        batch_size = x.shape[1]
        dim = x.shape[2]

        avg_x = torch.zeros(batch_size, dim, device=x.device)
        for i in range(batch_size):
            avg_x[i] = (x[:, i, :] * mask[:, i, :]).sum(dim=0) / \
                (mask[:, i, :].sum(dim=0) + 1e-8)

        return avg_x

    def forward(self, l, a, v, lmask, amask, vmask):
        """
        Forward pass with sequence lengths
        l, a, v: (seq_length, batch_size, dim)
        length: list or tensor of actual sequence lengths for each batch
        """
        # Global average pooling using sequence lengths
        sa = self.global_avg_pool_with_lengths(a, amask)  # (batch_size, dim_a)
        sv = self.global_avg_pool_with_lengths(v, vmask)  # (batch_size, dim_v)
        sl = self.global_avg_pool_with_lengths(l, lmask)  # (batch_size, dim_l)

        # Concatenate and pass through FC + ReLU
        z = torch.cat((sl, sa, sv), dim=1)  # (batch_size, cl + ca + cv)
        z = self.wg(z)  # (batch_size, cz)
        z = self.relu(z)

        # Generate weights
        ea = self.wa(z)  # (batch_size, ca)
        ev = self.wv(z)  # (batch_size, cv)
        el = self.wl(z)  # (batch_size, cl)

        # Expand to match input dimensions: (batch_size, dim) -> (seq_length, batch_size, dim)
        ea_expanded = ea.unsqueeze(0).expand(a.shape[0], -1, -1)
        ev_expanded = ev.unsqueeze(0).expand(v.shape[0], -1, -1)
        el_expanded = el.unsqueeze(0).expand(l.shape[0], -1, -1)

        # Apply attention: 2 * sigmoid(e) * original
        a_new = 2 * self.sigmoid(ea_expanded) * a
        v_new = 2 * self.sigmoid(ev_expanded) * v
        l_new = 2 * self.sigmoid(el_expanded) * l

        a_new = a_new * amask
        v_new = v_new * vmask
        l_new = l_new * lmask
        self.last_disentangle_loss = torch.zeros((), device=l.device, dtype=l.dtype)

        return l_new, a_new, v_new


# Adapted from SDR-GNN model_SDRGNN.py Mlp/PromptFormer/CrossModalPromptFusion
# for the FeatureAligner(l, a, v, lmask, amask, vmask) interface.
class Mlp(nn.Module):
    """MLP block adapted from SDR-GNN prompt fusion modules."""

    def __init__(self, in_features, hidden_features=None, out_features=None, drop=0.0):
        super(Mlp, self).__init__()
        hidden_features = hidden_features or in_features
        out_features = out_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class PromptFormer(nn.Module):
    """Mask-aware prototype prompt generator inspired by SDR-GNN PromptFormer."""

    def __init__(self, n_proto, D_e, prompt_dim, dropout=0.1):
        super(PromptFormer, self).__init__()
        self.n_proto = n_proto
        self.D_e = D_e
        self.prompt_dim = prompt_dim
        self.adaptive_pool = nn.AdaptiveAvgPool1d(n_proto)
        self.proto_transform = nn.Sequential(
            nn.Linear(D_e, D_e),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(D_e, D_e),
        )
        self.proj_d = Mlp(D_e, prompt_dim, prompt_dim, drop=dropout)
        self.proj_prompt = nn.Linear(D_e, prompt_dim)

    def forward(self, x, mask):
        # x: [seq, batch, D_e], mask: [seq, batch, 1]
        seq_len, batch_size, _ = x.shape
        x_b = x.permute(1, 0, 2).contiguous()
        mask_b = mask.permute(1, 0, 2).contiguous().float()
        masked_x = x_b * mask_b

        pooled = self.adaptive_pool(masked_x.permute(0, 2, 1))
        prototype = pooled.permute(0, 2, 1).contiguous()
        prototype = self.proto_transform(prototype)

        q = F.normalize(masked_x, dim=-1)
        k = F.normalize(prototype, dim=-1)
        sim = torch.bmm(q, k.transpose(1, 2))
        sim = sim.masked_fill(mask_b <= 0, -10000.0)
        attn = F.softmax(sim, dim=-1)
        prompt = torch.bmm(attn, prototype)
        prompt = self.proj_d(prompt) + self.proj_prompt(masked_x)
        prompt = prompt * mask_b
        return prompt.permute(1, 0, 2).contiguous(), prototype


class PromptAligner(nn.Module):
    """Disentangled prompt calibration for IMR-aware multimodal features."""

    def __init__(
        self,
        D_m,
        D_m_a,
        D_m_v,
        dim_global,
        align_shared_dim=128,
        align_prompt_dim=16,
        align_n_proto=10,
        align_dropout=0.2,
        align_prompt_scale=0.02,
        align_missing_strategy="shared",
    ):
        super(PromptAligner, self).__init__()
        self.global_align = GlobalContextAligner(D_m, D_m_a, D_m_v, dim_global)
        self.shared_dim = align_shared_dim
        self.prompt_dim = align_prompt_dim
        self.prompt_scale = align_prompt_scale
        self.missing_strategy = align_missing_strategy
        assert self.missing_strategy in {"shared", "zero", "observed"}

        self.l_in_proj = nn.Sequential(nn.Linear(D_m, align_shared_dim), nn.Dropout(align_dropout))
        self.a_in_proj = nn.Sequential(nn.Linear(D_m_a, align_shared_dim), nn.Dropout(align_dropout))
        self.v_in_proj = nn.Sequential(nn.Linear(D_m_v, align_shared_dim), nn.Dropout(align_dropout))

        self.shared_enc_l = Mlp(align_shared_dim, align_shared_dim, align_shared_dim, drop=align_dropout)
        self.shared_enc_a = Mlp(align_shared_dim, align_shared_dim, align_shared_dim, drop=align_dropout)
        self.shared_enc_v = Mlp(align_shared_dim, align_shared_dim, align_shared_dim, drop=align_dropout)
        self.private_enc_l = Mlp(align_shared_dim, align_shared_dim, align_shared_dim, drop=align_dropout)
        self.private_enc_a = Mlp(align_shared_dim, align_shared_dim, align_shared_dim, drop=align_dropout)
        self.private_enc_v = Mlp(align_shared_dim, align_shared_dim, align_shared_dim, drop=align_dropout)

        self.prompt_former_l = PromptFormer(align_n_proto, align_shared_dim, align_prompt_dim, align_dropout)
        self.prompt_former_a = PromptFormer(align_n_proto, align_shared_dim, align_prompt_dim, align_dropout)
        self.prompt_former_v = PromptFormer(align_n_proto, align_shared_dim, align_prompt_dim, align_dropout)

        self.fusion_proj_l = nn.Linear(align_shared_dim + 2 * align_prompt_dim, align_shared_dim)
        self.fusion_proj_a = nn.Linear(align_shared_dim + 2 * align_prompt_dim, align_shared_dim)
        self.fusion_proj_v = nn.Linear(align_shared_dim + 2 * align_prompt_dim, align_shared_dim)
        self.l_out_proj = nn.Linear(align_shared_dim, D_m)
        self.a_out_proj = nn.Linear(align_shared_dim, D_m_a)
        self.v_out_proj = nn.Linear(align_shared_dim, D_m_v)
        self.last_disentangle_loss = None

    def _scalar_mask(self, mask):
        return (mask.float().mean(dim=-1, keepdim=True) > 0).float()

    def _project_and_split(self, x, mask, in_proj, shared_enc, private_enc):
        projected = in_proj(x) * mask
        shared = shared_enc(projected) * mask
        private = private_enc(projected) * mask
        return shared, private

    def _masked_abs_cos(self, x, y, mask):
        mask = mask.reshape(-1)
        if mask.sum() <= 1e-8:
            return (x.sum() + y.sum()) * 0.0
        x = x.reshape(-1, x.shape[-1])
        y = y.reshape(-1, y.shape[-1])
        sim = F.cosine_similarity(x, y, dim=-1).abs()
        return (sim * mask).sum() / (mask.sum() + 1e-8)

    def _masked_cos_distance(self, x, y, mask):
        mask = mask.reshape(-1)
        if mask.sum() <= 1e-8:
            return (x.sum() + y.sum()) * 0.0
        x = x.reshape(-1, x.shape[-1])
        y = y.reshape(-1, y.shape[-1])
        dist = 1.0 - F.cosine_similarity(x, y, dim=-1)
        return (dist * mask).sum() / (mask.sum() + 1e-8)

    def _disentangle_loss(self, shared, private, masks):
        shared_l, shared_a, shared_v = shared
        private_l, private_a, private_v = private
        lmask, amask, vmask = masks

        loss_private_ortho = (
            self._masked_abs_cos(private_l, private_a, lmask * amask) +
            self._masked_abs_cos(private_l, private_v, lmask * vmask) +
            self._masked_abs_cos(private_a, private_v, amask * vmask)
        ) / 3.0
        loss_private_shared = (
            self._masked_abs_cos(private_l, shared_l, lmask) +
            self._masked_abs_cos(private_a, shared_a, amask) +
            self._masked_abs_cos(private_v, shared_v, vmask)
        ) / 3.0
        loss_shared_align = (
            self._masked_cos_distance(shared_l, shared_a, lmask * amask) +
            self._masked_cos_distance(shared_l, shared_v, lmask * vmask) +
            self._masked_cos_distance(shared_a, shared_v, amask * vmask)
        ) / 3.0
        return loss_private_ortho + loss_private_shared + loss_shared_align

    def _merge_output(self, base, delta, mask, source_gate):
        observed = (base + self.prompt_scale * delta) * mask
        if self.missing_strategy == "shared":
            missing = self.prompt_scale * delta * (1.0 - mask) * source_gate
            return observed + missing
        return observed

    def forward(self, l, a, v, lmask, amask, vmask):
        base_l, base_a, base_v = self.global_align(l, a, v, lmask, amask, vmask)
        lmask_s = self._scalar_mask(lmask)
        amask_s = self._scalar_mask(amask)
        vmask_s = self._scalar_mask(vmask)

        shared_l, private_l = self._project_and_split(
            l, lmask_s, self.l_in_proj, self.shared_enc_l, self.private_enc_l)
        shared_a, private_a = self._project_and_split(
            a, amask_s, self.a_in_proj, self.shared_enc_a, self.private_enc_a)
        shared_v, private_v = self._project_and_split(
            v, vmask_s, self.v_in_proj, self.shared_enc_v, self.private_enc_v)

        prompt_l, _ = self.prompt_former_l(shared_l, lmask_s)
        prompt_a, _ = self.prompt_former_a(shared_a, amask_s)
        prompt_v, _ = self.prompt_former_v(shared_v, vmask_s)

        enhanced_l = self.fusion_proj_l(torch.cat([shared_l, prompt_a, prompt_v], dim=-1))
        enhanced_a = self.fusion_proj_a(torch.cat([shared_a, prompt_l, prompt_v], dim=-1))
        enhanced_v = self.fusion_proj_v(torch.cat([shared_v, prompt_l, prompt_a], dim=-1))

        delta_l = self.l_out_proj(enhanced_l + private_l)
        delta_a = self.a_out_proj(enhanced_a + private_a)
        delta_v = self.v_out_proj(enhanced_v + private_v)

        source_l = torch.clamp(amask_s + vmask_s, 0.0, 1.0)
        source_a = torch.clamp(lmask_s + vmask_s, 0.0, 1.0)
        source_v = torch.clamp(lmask_s + amask_s, 0.0, 1.0)
        l_new = self._merge_output(base_l, delta_l, lmask, source_l)
        a_new = self._merge_output(base_a, delta_a, amask, source_a)
        v_new = self._merge_output(base_v, delta_v, vmask, source_v)

        self.last_disentangle_loss = self._disentangle_loss(
            (shared_l, shared_a, shared_v),
            (private_l, private_a, private_v),
            (lmask_s, amask_s, vmask_s),
        )
        return l_new, a_new, v_new


class FeatureAligner(nn.Module):
    def __init__(
        self,
        D_m,
        D_m_a,
        D_m_v,
        dim_global,
        align_type="prompt",
        align_shared_dim=128,
        align_prompt_dim=16,
        align_n_proto=10,
        align_dropout=0.2,
        align_prompt_scale=0.02,
        align_missing_strategy="shared",
    ):
        super(FeatureAligner, self).__init__()
        self.align_type = align_type.lower()
        if self.align_type == "basic":
            self.module = GlobalContextAligner(D_m, D_m_a, D_m_v, dim_global)
        elif self.align_type == "prompt":
            self.module = PromptAligner(
                D_m,
                D_m_a,
                D_m_v,
                dim_global,
                align_shared_dim=align_shared_dim,
                align_prompt_dim=align_prompt_dim,
                align_n_proto=align_n_proto,
                align_dropout=align_dropout,
                align_prompt_scale=align_prompt_scale,
                align_missing_strategy=align_missing_strategy,
            )
        else:
            raise ValueError(f"Unsupported align_type: {align_type}")
        self.last_disentangle_loss = None

    def forward(self, l, a, v, lmask, amask, vmask):
        l_new, a_new, v_new = self.module(l, a, v, lmask, amask, vmask)
        self.last_disentangle_loss = self.module.last_disentangle_loss
        return l_new, a_new, v_new


class Classifier(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super(Classifier, self).__init__()
        self.proj1 = nn.Linear(in_dim, hidden_dim)
        self.out_layer = nn.Linear(hidden_dim, out_dim)
        self.regression = out_dim == 1  # for regression task, e.g. mosei

    def forward(self, x):
        x = F.relu(self.proj1(x))
        x = self.out_layer(x)
        if not self.regression:
            x = F.log_softmax(x, dim=-1)
        x = x.squeeze(-1)
        # for regression task return unprocessed output of FC, cls return log_softmax
        return x


class GradCoordinator(nn.Module):
    MODAL_ORDER = ("a", "v", "l")
    MODAL_PARAM_PREFIXES = {
        "a": ("linear_a", "lstm_a"),
        "v": ("linear_v", "lstm_v"),
        "l": ("linear_l", "lstm_l", "txtCNN"),
    }

    def __init__(
        self,
        hidden_dim,
        output_dim,
        modals,
        rho=1.3,
        enc_l=200,
        enc_a=200,
        enc_v=200,
        start_epoch=-1,
        end_epoch=100,
        normalize=False,
        modal_MR=None,
        coord_imr_alpha=1.0,
        coord_scale_min=0.1,
        coord_scale_max=3.0,
        coord_reliability_min=0.5,
        coord_reliability_max=1.5,
    ):
        """
            enc_l (int, optional): Lexical embedding dim of backbone.
            enc_a (int, optional): Audio embedding dim of backbone.
            enc_v (int, optional): Visual embedding dim of backbone.

            Gradient coordination with encoder/fusion gradient disentanglement
            and conflict-aware (minimum-norm) gradient mixing.
        """
        super(GradCoordinator, self).__init__()
        self.modals = modals
        self.active_modals = [m for m in self.MODAL_ORDER if m in modals]
        assert all(m in self.MODAL_ORDER for m in self.active_modals)
        self.rho = rho
        self.regression = output_dim == 1  # for regression task, e.g. mosei
        self.output_dim = output_dim

        self.classifier_l = Classifier(enc_l, hidden_dim, output_dim)
        self.classifier_a = Classifier(enc_a, hidden_dim, output_dim)
        self.classifier_v = Classifier(enc_v, hidden_dim, output_dim)

        self.uni_prob = list()
        self.prev_kl = None
        self.loss_gm = None

        self.start_epoch = start_epoch
        self.end_epoch = end_epoch
        self.normalize = normalize
        self.modal_MR = self._normalize_modal_mr(modal_MR)
        self.coord_imr_alpha = coord_imr_alpha
        self.coord_scale_min = coord_scale_min
        self.coord_scale_max = coord_scale_max
        self.coord_reliability_min = coord_reliability_min
        self.coord_reliability_max = coord_reliability_max

    def _normalize_modal_mr(self, modal_MR):
        if modal_MR is None:
            return None
        assert len(modal_MR) == 3, "modal_MR should be in A,L,V order."
        return {
            "a": float(modal_MR[0]),
            "l": float(modal_MR[1]),
            "v": float(modal_MR[2]),
        }

    def is_active(self, epoch):
        return self.start_epoch <= epoch <= self.end_epoch

    def cal_kl(self, smax_feat, uni_prob):
        # if cls -> smax_feat is softmax shape (sum(length), n_classes)
        # if regression -> smax_feat is unprocessed FC output shape (sum(length), 1)
        kl_fn = nn.KLDivLoss(reduction='batchmean')
        kl_list = list()
        smax_feat = smax_feat.clone().detach().squeeze(-1)

        if self.regression:
            smax_feat = torch.stack(
                [torch.sigmoid(-smax_feat), torch.sigmoid(smax_feat)], -1)
            assert smax_feat.shape[-1] == 2

        for pred in uni_prob:
            pred = pred.clone().detach()
            if self.regression:
                pred = torch.stack(
                    [F.logsigmoid(-pred), F.logsigmoid(pred)], -1)
            kl_list.append(kl_fn(pred, smax_feat).detach().cpu())

        return torch.stack(kl_list)  # a, v, l

    def forward(self, U, U_a, U_v, detach_features=True):
        if detach_features:
            U = U.detach()
            U_a = U_a.detach()
            U_v = U_v.detach()

        pred_l = self.classifier_l(U)
        pred_a = self.classifier_a(U_a)
        pred_v = self.classifier_v(U_v)
        self.uni_prob = [pred_a, pred_v, pred_l]

        return self.uni_prob

    def _is_modal_encoder_param(self, name, modal):
        return any(
            name == prefix or name.startswith(prefix + ".")
            for prefix in self.MODAL_PARAM_PREFIXES[modal]
        )

    def _collect_modal_named_params(self, model, modal):
        return [
            (name, param)
            for name, param in model.named_parameters()
            if param.requires_grad and self._is_modal_encoder_param(name, modal)
        ]

    def _clone_grads(self, named_params):
        grads = {}
        for name, param in named_params:
            if param.grad is None:
                grads[name] = torch.zeros_like(param)
            else:
                grads[name] = param.grad.detach().clone()
        return grads

    def _flatten_grads(self, grads):
        if len(grads) == 0:
            return torch.tensor(0.0)
        return torch.cat([g.detach().reshape(-1) for g in grads])

    def _pareto_weights(self, fusion_grads, uni_grads):
        flat_fusion = self._flatten_grads(fusion_grads)
        flat_uni = self._flatten_grads(uni_grads).to(flat_fusion.device)
        device = flat_fusion.device
        fusion_norm = flat_fusion.norm()
        uni_norm = flat_uni.norm()
        eps = torch.tensor(1e-12, device=device)

        if fusion_norm <= eps and uni_norm <= eps:
            return torch.tensor([0.5, 0.5], device=device), torch.tensor(0.0, device=device)
        if fusion_norm <= eps:
            return torch.tensor([0.0, 1.0], device=device), torch.tensor(0.0, device=device)
        if uni_norm <= eps:
            return torch.tensor([1.0, 0.0], device=device), torch.tensor(0.0, device=device)

        cos = F.cosine_similarity(flat_fusion, flat_uni, dim=0)
        if cos >= 0:
            return torch.tensor([0.5, 0.5], device=device), cos.detach()

        solver_vecs = [
            [g.detach().cpu() for g in fusion_grads],
            [g.detach().cpu() for g in uni_grads],
        ]
        weights, _ = MinNormSolver.find_min_norm_element(solver_vecs)
        return torch.as_tensor(weights, dtype=flat_fusion.dtype, device=device), cos.detach()

    def _fallback_missing_rates(self):
        if self.modal_MR is None:
            return {m: torch.tensor(0.0) for m in self.MODAL_ORDER}
        return {m: torch.tensor(self.modal_MR[m]) for m in self.MODAL_ORDER}

    def _missing_rates_from_masks(self, modal_masks):
        if modal_masks is None:
            return self._fallback_missing_rates()

        flat_masks = {}
        for modal in self.MODAL_ORDER:
            mask = modal_masks.get(modal) if modal_masks is not None else None
            if mask is not None:
                flat_masks[modal] = mask.detach().float().reshape(-1).cpu()

        if len(flat_masks) == 0:
            return self._fallback_missing_rates()

        valid = torch.zeros_like(next(iter(flat_masks.values())), dtype=torch.bool)
        for mask in flat_masks.values():
            valid = valid | (mask > 0)

        if not valid.any():
            return self._fallback_missing_rates()

        fallback = self._fallback_missing_rates()
        missing_rates = {}
        for modal in self.MODAL_ORDER:
            if modal in flat_masks:
                missing_rates[modal] = 1.0 - flat_masks[modal][valid].mean()
            else:
                missing_rates[modal] = fallback[modal]
        return missing_rates

    def _compute_progress_coeff(self, cur_kl):
        cur_kl = torch.as_tensor(cur_kl, dtype=torch.float32).detach().cpu()
        if self.prev_kl is None:
            diff_kl = cur_kl.clone()
        else:
            diff_kl = self.prev_kl.to(dtype=torch.float32) - cur_kl
        diff_kl = torch.clamp(diff_kl, min=0.0)
        diff_sum_kl = diff_kl.sum()
        if diff_sum_kl <= 1e-8:
            return torch.ones_like(cur_kl)
        coeff = (diff_sum_kl - diff_kl) / (diff_sum_kl + 1e-8)
        return torch.clamp(coeff, min=0.1)

    def _compute_modality_scales(self, cur_kl, modal_masks=None):
        cur_kl = torch.as_tensor(cur_kl, dtype=torch.float32).detach().cpu()
        progress_coeff = self._compute_progress_coeff(cur_kl)

        missing_rates = self._missing_rates_from_masks(modal_masks)
        missing_tensor = torch.tensor(
            [float(missing_rates[m]) for m in self.MODAL_ORDER],
            dtype=torch.float32,
        )
        imr_coeff = 1.0 + self.coord_imr_alpha * (missing_tensor - missing_tensor.mean())
        imr_coeff = torch.clamp(imr_coeff, min=0.1)

        mean_kl = cur_kl.mean()
        if mean_kl <= 1e-8:
            reliability_coeff = torch.ones_like(cur_kl)
        else:
            reliability_coeff = mean_kl / (cur_kl + 1e-8)
        reliability_coeff = torch.clamp(
            reliability_coeff,
            min=self.coord_reliability_min,
            max=self.coord_reliability_max,
        )

        scales = self.rho * progress_coeff * imr_coeff * reliability_coeff
        scales = torch.clamp(
            scales,
            min=self.coord_scale_min,
            max=self.coord_scale_max,
        )
        return {m: scales[i] for i, m in enumerate(self.MODAL_ORDER)}

    def _losses_by_modal(self, uni_prob, label, criterion):
        return {
            modal: criterion(uni_prob[i], label)
            for i, modal in enumerate(self.MODAL_ORDER)
        }

    def _compute_unimodal_grads(self, uni_losses, modal_named_params):
        unimodal_grads = {}
        for modal in self.active_modals:
            named_params = modal_named_params[modal]
            params = [param for _, param in named_params]
            if len(params) == 0:
                unimodal_grads[modal] = {}
                continue
            grads = torch.autograd.grad(
                uni_losses[modal],
                params,
                retain_graph=True,
                allow_unused=True,
            )
            unimodal_grads[modal] = {
                name: torch.zeros_like(param) if grad is None else grad.detach().clone()
                for (name, param), grad in zip(named_params, grads)
            }
        return unimodal_grads

    def get_loss(self, enc, smax_feat, label, criterion, model, epoch, modal_masks=None):
        U_l, U_a, U_v = enc
        active = self.is_active(epoch)

        modal_named_params = {
            modal: self._collect_modal_named_params(model, modal)
            for modal in self.active_modals
        }
        fusion_grads = {
            modal: self._clone_grads(named_params)
            for modal, named_params in modal_named_params.items()
        }

        if active:
            uni_prob_for_grads = self.forward(U_l, U_a, U_v, detach_features=False)
            uni_losses_for_grads = self._losses_by_modal(
                uni_prob_for_grads, label, criterion)
            unimodal_grads = self._compute_unimodal_grads(
                uni_losses_for_grads, modal_named_params)
        else:
            unimodal_grads = {modal: {} for modal in self.active_modals}

        uni_prob_detached = self.forward(U_l, U_a, U_v, detach_features=True)
        cls_loss = torch.stack(
            [criterion(prob, label) for prob in uni_prob_detached]).sum()
        cls_loss.backward()

        cur_kl = self.cal_kl(smax_feat, uni_prob_detached)
        scales = self._compute_modality_scales(cur_kl, modal_masks)

        cos_by_modal = {
            modal: torch.tensor(0.0, device=label.device)
            for modal in self.MODAL_ORDER
        }
        if active:
            for modal in self.active_modals:
                named_params = modal_named_params[modal]
                f_grads = [fusion_grads[modal][name] for name, _ in named_params]
                u_grads = [unimodal_grads[modal][name] for name, _ in named_params]
                weights, cos = self._pareto_weights(f_grads, u_grads)
                cos_by_modal[modal] = cos.to(label.device)
                scale = scales[modal].to(label.device)

                for name, param in named_params:
                    new_grad = 2.0 * (
                        weights[0].to(param.device) * fusion_grads[modal][name].to(param.device)
                        + weights[1].to(param.device) * unimodal_grads[modal][name].to(param.device)
                    ) * scale.to(param.device)
                    param.grad = new_grad.clone()
                    if self.normalize:
                        param.grad += torch.zeros_like(param.grad).normal_(
                            0, param.grad.std().item() + 1e-8)

        scale_tensor = torch.stack([scales[m] for m in self.MODAL_ORDER]).to(label.device)
        cos_tensor = torch.stack([cos_by_modal[m] for m in self.MODAL_ORDER]).to(label.device)
        loss_gm = torch.abs(scale_tensor * cos_tensor).mean()

        if active:
            self.loss_gm = loss_gm.detach()
        self.prev_kl = cur_kl.detach().cpu()

        llist = [cos_by_modal[m].detach().cpu() for m in self.MODAL_ORDER]
        coeff = scale_tensor.detach().cpu()
        return loss_gm, coeff, cur_kl.detach().cpu(), llist
