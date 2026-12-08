import vendor_setup
import torch
from torch import nn
from torch.nn import functional as F
from modules import PromptAligner
from .hyper_context import MODALS, ConditionalHypergraph, flatten, unflatten
from .residual_diffusion import ResidualDiffusion


class HybridAligner(nn.Module):
    def __init__(self, core, settings):
        super().__init__()
        # Clone only architecture/weights, not transient graph tensors retained
        # by the last training forward (which cannot be deepcopy'ed).
        with torch.random.fork_rng(devices=[]):
            self.core = PromptAligner(
                core.l_in_proj[0].in_features, core.a_in_proj[0].in_features,
                core.v_in_proj[0].in_features, core.global_align.cz,
                align_shared_dim=core.shared_dim, align_prompt_dim=core.prompt_dim,
                align_n_proto=core.prompt_former_l.n_proto, align_dropout=core.l_in_proj[1].p,
                align_prompt_scale=core.prompt_scale, align_missing_strategy=core.missing_strategy)
        self.core.load_state_dict(core.state_dict())
        self.core.requires_grad_(False).eval()
        self.settings = dict(settings)
        self.register_buffer("quality_scale", torch.ones(3))
        dim = core.shared_dim
        self.context = ConditionalHypergraph(dim, settings["context_layers"], settings["context_dropout"])
        self.coarse_heads = nn.ModuleDict({m: nn.Sequential(nn.Linear(dim * 2, dim), nn.GELU(), nn.Linear(dim, dim)) for m in MODALS})
        for head in self.coarse_heads.values():
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
        self.condition_head = nn.Linear(dim * 3, 6)
        self.diffusion = ResidualDiffusion(dim, settings["denoiser_hidden"], settings["diffusion_steps"])
        self.last_disentangle_loss = None
        self._cached = None

    def train(self, mode=True):
        super().train(mode)
        self.core.eval()
        return self

    def set_cached(self, values):
        self._cached = values

    def forward(self, l, a, v, lmask, amask, vmask):
        if self._cached is None:
            raise RuntimeError("HybridAligner requires a prepared frozen-front batch.")
        self.last_disentangle_loss = l.new_zeros(())
        return tuple(self._cached[m] for m in MODALS)

    def encode(self, values, masks):
        shared, private = {}, {}
        for m in MODALS:
            x = values[m] * masks[m]
            shared[m], private[m] = self.core._project_and_split(
                x, masks[m], getattr(self.core, f"{m}_in_proj"),
                getattr(self.core, f"shared_enc_{m}"), getattr(self.core, f"private_enc_{m}"))
        return shared, private

    def estimate(self, values, masks, qmask, lengths):
        shared, private = self.encode(values, masks)
        prompts = {m: getattr(self.core, f"prompt_former_{m}")(shared[m], masks[m])[0] for m in MODALS}
        context = self.context(shared, masks, qmask, lengths)
        coarse = {}
        for m in MODALS:
            others = [n for n in MODALS if n != m]
            # Keep the per-target prompt concatenation order of the front end.
            if m == "v":
                others = ["l", "a"]
            old = getattr(self.core, f"fusion_proj_{m}")(torch.cat([shared[m], *(prompts[n] for n in others)], -1))
            coarse[m] = old + self.coarse_heads[m](torch.cat([old, context[m]], -1))
        return shared, private, context, coarse

    def hide_observed(self, masks, rate, generator):
        hidden, reduced = {}, {}
        for m in MODALS:
            selected = (torch.rand(masks[m].shape, device=masks[m].device, generator=generator) < rate) & masks[m].bool()
            if not selected.any() and masks[m].any():
                first = masks[m].reshape(-1).nonzero()[0, 0]
                selected.reshape(-1)[first] = True
            hidden[m] = selected.float()
            reduced[m] = masks[m] * (1 - hidden[m])
        return hidden, reduced

    @torch.no_grad()
    def teacher_targets(self, values, masks):
        return self.encode(values, masks)[0]

    def condition_loss(self, batch, generator, target=None):
        values, masks, qmask, lengths = batch["values"], batch["masks"], batch["qmask"], batch["lengths"]
        if target is None:
            target = self.teacher_targets(values, masks)
        hidden, reduced = self.hide_observed(masks, self.settings["artificial_hide_rate"], generator)
        _, _, context, coarse = self.estimate(values, reduced, qmask, lengths)
        errors = []
        for i, m in enumerate(MODALS):
            selection = flatten(hidden[m], lengths).reshape(-1).bool()
            if selection.any():
                prediction = flatten(coarse[m], lengths)[selection]
                truth = flatten(target[m], lengths)[selection]
                errors.append(((prediction - truth) / self.diffusion.target_std[i]).square().mean())
        if not errors:
            raise RuntimeError("No observed training targets in this batch.")
        reconstruction = torch.stack(errors).mean()
        logits = self.condition_head(torch.cat([flatten(context[m], lengths) for m in MODALS], -1))
        ce = F.cross_entropy(logits, batch["labels"])
        return reconstruction + self.settings["condition_ce_weight"] * ce, {"coarse_mse": float(reconstruction.detach()), "context_ce": float(ce.detach())}

    @torch.no_grad()
    def residual_training_batch(self, batch, generator):
        target = self.teacher_targets(batch["values"], batch["masks"])
        hidden, reduced = self.hide_observed(batch["masks"], self.settings["artificial_hide_rate"], generator)
        _, _, context, coarse = self.estimate(batch["values"], reduced, batch["qmask"], batch["lengths"])
        residuals, conditions, estimates, modalities = [], [], [], []
        for i, m in enumerate(MODALS):
            selected = flatten(hidden[m], batch["lengths"]).reshape(-1).bool()
            c = flatten(coarse[m], batch["lengths"])[selected]
            residuals.append(flatten(target[m], batch["lengths"])[selected] - c)
            estimates.append(c)
            conditions.append(flatten(context[m], batch["lengths"])[selected])
            modalities.append(torch.full((int(selected.sum()),), i, device=c.device, dtype=torch.long))
        return torch.cat(residuals), torch.cat(conditions), torch.cat(estimates), torch.cat(modalities)

    @torch.no_grad()
    def quality_from_variance(self, variance, modality):
        scale = self.quality_scale[modality].clamp_min(self.settings.get("quality_scale_floor", 1e-4))
        return torch.exp(-variance / (self.settings["quality_temperature"] * scale)).clamp(self.settings["quality_floor"], 1.0)

    @torch.no_grad()
    def prepare(self, batch, generator):
        values, masks, lengths = batch["values"], batch["masks"], batch["lengths"]
        _, private, context, coarse = self.estimate(values, masks, batch["qmask"], lengths)
        bases = self.core.global_align(*(values[m] for m in MODALS), *(masks[m] for m in MODALS))
        result, quality = {}, {}
        for i, m in enumerate(MODALS):
            mask = flatten(masks[m], lengths).reshape(-1)
            missing = (mask == 0).nonzero(as_tuple=True)[0]
            completed = flatten(coarse[m], lengths).clone()
            q = completed.new_ones(len(completed))
            if len(missing):
                residual, variance = self.diffusion.sample(
                    flatten(context[m], lengths)[missing], completed[missing],
                    torch.full((len(missing),), i, device=completed.device, dtype=torch.long),
                    self.settings["ddim_steps"], self.settings["generation_samples"], generator)
                completed[missing] += residual
                q[missing] = self.quality_from_variance(variance, i)
            decoded = getattr(self.core, f"{m}_out_proj")(completed + flatten(private[m], lengths))
            base = flatten(bases[i], lengths)
            merged = mask[:, None] * (base + self.core.prompt_scale * decoded)
            merged += (1 - mask[:, None]) * self.settings["missing_scale"] * decoded
            result[m] = unflatten(merged, lengths, values[m].shape[0])
            quality[m] = unflatten(q[:, None], lengths, values[m].shape[0])
        return result, quality


class SourceAwareGraph(nn.Module):
    def __init__(self, base, dim=200, std=0.01):
        super().__init__()
        self.base = base
        self.source_embedding = nn.ModuleDict({m: nn.Embedding(2, dim) for m in MODALS})
        for embedding in self.source_embedding.values():
            nn.init.normal_(embedding.weight, std=std)
        self.masks = None

    def forward(self, a, v, l, lengths, qmask):
        if self.masks is None:
            raise RuntimeError("Missing source masks for MM-DFN.")
        augmented = {m: x + self.source_embedding[m](self.masks[m].reshape(-1).long())
                     for m, x in (("l", l), ("a", a), ("v", v))}
        return self.base(augmented["a"], augmented["v"], augmented["l"], lengths, qmask)
