import vendor_setup
import torch
from torch.nn import functional as F
from modules import GradCoordinator


class QualityCoordinator(GradCoordinator):
    """Use source-quality weights in auxiliary losses, KL, and gradient scales."""
    def set_quality(self, masks, quality):
        self._weights_by_tensor = {}
        self.sample_weights = {m: masks[m].reshape(-1).float() + (1 - masks[m].reshape(-1).float()) * quality[m].reshape(-1).detach()
                               for m in self.MODAL_ORDER}

    def _losses_by_modal(self, uni_prob, label, criterion):
        result = {}
        for i, m in enumerate(self.MODAL_ORDER):
            loss = F.nll_loss(uni_prob[i], label, weight=criterion.weight, reduction="none")
            weights = self.sample_weights[m].to(loss)
            result[m] = (loss * weights).sum() / weights.sum().clamp_min(1e-8)
        return result

    def forward(self, U, U_a, U_v, detach_features=True):
        values = super().forward(U, U_a, U_v, detach_features)
        for modal, value in zip(self.MODAL_ORDER, values):
            self._weights_by_tensor[id(value)] = self.sample_weights[modal]
        return values

    def cal_kl(self, smax_feat, uni_prob):
        result = []
        for i, m in enumerate(self.MODAL_ORDER):
            divergence = F.kl_div(uni_prob[i].detach(), smax_feat.detach(), reduction="none").sum(-1)
            weights = self.sample_weights[m].to(divergence)
            result.append(((divergence * weights).sum() / weights.sum().clamp_min(1e-8)).cpu())
        return torch.stack(result)

    def _compute_modality_scales(self, cur_kl, modal_masks=None):
        scales = super()._compute_modality_scales(cur_kl, modal_masks)
        return {m: (scales[m] * self.sample_weights[m].detach().float().mean().cpu()).clamp(self.coord_scale_min, self.coord_scale_max)
                for m in self.MODAL_ORDER}

    def get_loss(self, enc, smax_feat, label, criterion, model, epoch, modal_masks=None):
        # The inherited get_loss trains detached heads with criterion as well.
        # A vector-weighted criterion applies the same weights in that pass.
        self._weights_by_tensor = {}

        def weighted_criterion(pred, gold):
            losses = F.nll_loss(pred, gold, weight=criterion.weight, reduction="none")
            weights = self._weights_by_tensor[id(pred)].to(losses)
            return (weights * losses).sum() / weights.sum().clamp_min(1e-8)

        weighted_criterion.weight = criterion.weight
        return super().get_loss(enc, smax_feat, label, weighted_criterion, model, epoch, modal_masks)
