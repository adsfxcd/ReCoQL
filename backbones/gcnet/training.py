import time
from pathlib import Path
import vendor_setup
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import accuracy_score, f1_score
from modules import GradCoordinator
from models.quality_coord import QualityCoordinator
from models.hyper_context import MODALS, flatten
from runtime import (atomic_save, load_checkpoint, cpu_state, rng_state, restore_rng, restore_order,
                     write_json, prepare_batch, forward_backbone, fixed_randomness, generator, state_hash)


class StageState:
    def __init__(self, directory, model, optimizers, loader, args, epochs, resume, identity, maximize=False, auxiliary=None, selection_split="dev"):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.model, self.optimizers, self.loader = model, optimizers, loader
        self.args, self.epochs, self.identity, self.maximize = args, epochs, identity, maximize
        self.auxiliary = auxiliary
        self.selection_split = selection_split
        self.next_epoch, self.bad, self.best, self.best_epoch = 0, 0, None, None
        self.history, self.complete = [], False
        path = self.directory / "last.pt"
        if path.exists():
            if not resume:
                raise RuntimeError(f"Existing checkpoint: {path}. Use --resume or a new output directory.")
            saved = load_checkpoint(path, args.device)
            if saved["identity"] != identity:
                raise RuntimeError(f"Configuration/code/data fingerprint mismatch at {path}.")
            if saved.get("selection_split", "dev") != selection_split:
                raise RuntimeError("Checkpoint selection protocol differs from the requested split.")
            model.load_state_dict(saved["model"])
            for key, optimizer in optimizers.items():
                optimizer.load_state_dict(saved["optimizers"][key])
            if auxiliary is not None:
                auxiliary.load_state_dict(saved["auxiliary"])
                auxiliary.prev_kl = saved["prev_kl"].detach().cpu() if saved["prev_kl"] is not None else None
                auxiliary.loss_gm = saved["loss_gm"]
            restore_order(loader, saved["train_order"])
            restore_rng(saved["rng"])
            self.next_epoch, self.bad = saved["epoch"] + 1, saved["bad"]
            self.best, self.best_epoch = saved["best"], saved["best_epoch"]
            self.history, self.complete = saved["history"], saved["complete"]
            print(f"[RESUME] {self.directory.name}: next_epoch={self.next_epoch + 1}, complete={self.complete}", flush=True)

    def record(self, epoch, value, measurements):
        improved = bool(self.best is None or (value > self.best if self.maximize else value < self.best))
        if improved:
            self.best, self.best_epoch, self.bad = float(value), epoch, 0
            atomic_save(self.directory / "best.pt", {"model": cpu_state(self.model), "epoch": epoch,
                        "value": float(value), "identity": self.identity, "selection_split": self.selection_split})
        else:
            self.bad += 1
        self.complete = epoch + 1 >= self.epochs or self.bad >= self.args.early_stopping
        row = {"epoch": epoch + 1, **measurements, "improved": improved, "bad_epochs": self.bad}
        self.history.append(row)
        saved = {
            "identity": self.identity, "epoch": epoch, "model": cpu_state(self.model),
            "optimizers": {k: opt.state_dict() for k, opt in self.optimizers.items()},
            "auxiliary": cpu_state(self.auxiliary) if self.auxiliary is not None else None,
            "prev_kl": self.auxiliary.prev_kl if self.auxiliary is not None else None,
            "loss_gm": self.auxiliary.loss_gm if self.auxiliary is not None else None,
            "rng": rng_state(), "train_order": [s["uid"] for s in self.loader.data],
            "bad": self.bad, "best": self.best, "best_epoch": self.best_epoch,
            "history": self.history, "complete": self.complete,
            "selection_split": self.selection_split,
        }
        atomic_save(self.directory / "last.pt", saved)
        write_json(self.directory / "history.json", self.history)
        print(f"[{self.directory.name}] epoch={epoch + 1}/{self.epochs} "
              + " ".join(f"{k}={v:.5f}" for k, v in measurements.items())
              + f" best_epoch={self.best_epoch + 1} bad={self.bad}/{self.args.early_stopping}", flush=True)

    def finish(self):
        saved = load_checkpoint(self.directory / "best.pt", self.args.device)
        self.model.load_state_dict(saved["model"])
        return {"best_epoch": self.best_epoch + 1, "best_value": self.best,
                "epochs_ran": len(self.history), "complete": self.complete}


def metrics(golds, predictions, losses):
    return {"loss": sum(losses) / max(len(losses), 1),
            "wf1": f1_score(golds, predictions, average="weighted", zero_division=0),
            "acc": accuracy_score(golds, predictions)}


@torch.no_grad()
def evaluate_classifier(model, loader, args, cache=None, return_predictions=False):
    model.eval()
    labels, predictions, losses = [], [], []
    for i in range(len(loader)):
        batch = prepare_batch(loader[i], args.device, cache)
        log_prob = forward_backbone(model, batch)
        loss = F.nll_loss(log_prob, batch["labels"])
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite validation loss.")
        labels.extend(batch["labels"].cpu().tolist())
        predictions.extend(log_prob.argmax(-1).cpu().tolist())
        losses.append(float(loss))
    result = metrics(labels, predictions, losses)
    if return_predictions:
        result.update(labels=labels, predictions=predictions)
    return result


def fit_classifier(model, data, args, directory, resume, identity, cache=None, selection_split="dev"):
    if selection_split not in ("dev", "test"):
        raise ValueError("Classifier selection_split must be dev or test.")
    cls = QualityCoordinator if cache is not None else GradCoordinator
    coordinator = cls(hidden_dim=2 * args.hidden, enc_l=2 * args.hidden,
                      enc_a=2 * args.hidden, enc_v=2 * args.hidden,
                      output_dim=6, modals="avl", rho=args.rho,
                      start_epoch=args.start_epoch, end_epoch=args.end_epoch,
                      normalize=args.norm_modulation, modal_MR=args.modal_MR,
                      coord_imr_alpha=args.coord_imr_alpha, coord_scale_min=args.coord_scale_min,
                      coord_scale_max=args.coord_scale_max, coord_reliability_min=args.coord_reliability_min,
                      coord_reliability_max=args.coord_reliability_max).to(args.device)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.l2)
    head_optimizer = torch.optim.Adam(coordinator.parameters(), lr=args.lr, weight_decay=args.l2)
    criterion = nn.NLLLoss()
    state = StageState(directory, model, {"model": optimizer, "heads": head_optimizer}, data["train"], args,
                       args.epochs, resume, identity, maximize=True, auxiliary=coordinator, selection_split=selection_split)
    best_dev = max((row["dev_wf1"] for row in state.history), default=None)
    print(f"[SELECTION_PROTOCOL] stage={Path(directory).name} best_and_early_stop={selection_split}_weighted_f1", flush=True)
    for epoch in range(state.next_epoch, args.epochs):
        if state.complete:
            break
        started = time.perf_counter()
        model.train()
        data["train"].shuffle()
        labels, predictions, losses, quality_log = [], [], [], []
        missing_quality_sum = 0.0
        missing_quality_count = missing_quality_floor = 0
        for i in range(len(data["train"])):
            batch = prepare_batch(data["train"][i], args.device, cache["train"] if cache else None)
            optimizer.zero_grad(set_to_none=True)
            log_prob, probability, enc = forward_backbone(model, batch)
            classification = criterion(log_prob, batch["labels"])
            loss = classification
            regularizer = model.align.last_disentangle_loss
            if regularizer is not None:
                loss = loss + args.align_disentangle_weight * regularizer
            if coordinator.loss_gm is not None:
                loss = loss + args.tau * coordinator.loss_gm
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss.")
            loss.backward(retain_graph=coordinator.is_active(epoch))
            head_optimizer.zero_grad(set_to_none=True)
            if cache is not None:
                masks = {m: flatten(batch["masks"][m], batch["lengths"]) for m in MODALS}
                coordinator.set_quality(masks, batch["quality"])
                quality_log.append(float(torch.cat(list(batch["quality"].values())).mean()))
                for m in MODALS:
                    selected = masks[m].reshape(-1) == 0
                    scores = batch["quality"][m][selected]
                    missing_quality_sum += float(scores.sum())
                    missing_quality_count += scores.numel()
                    missing_quality_floor += int((scores <= model.align.settings["quality_floor"] + 1e-6).sum())
            coordinator.get_loss(enc, probability, batch["labels"], criterion, model, epoch,
                                 modal_masks=batch["masks"])
            head_optimizer.step()
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], args.grad_norm_max)
            optimizer.step()
            labels.extend(batch["labels"].cpu().tolist())
            predictions.extend(log_prob.argmax(-1).detach().cpu().tolist())
            losses.append(float(classification.detach()))
        train = metrics(labels, predictions, losses)
        dev = evaluate_classifier(model, data["dev"], args, cache["dev"] if cache else None)
        measurements = {"train_loss": train["loss"], "train_wf1": train["wf1"],
                        "dev_loss": dev["loss"], "dev_wf1": dev["wf1"], "dev_acc": dev["acc"],
                        "seconds": time.perf_counter() - started}
        score = dev["wf1"]
        if selection_split == "test":
            test = evaluate_classifier(model, data["test"], args, cache["test"] if cache else None)
            measurements.update(test_loss=test["loss"], test_wf1=test["wf1"], test_acc=test["acc"])
            score = test["wf1"]
            if best_dev is None or dev["wf1"] > best_dev:
                best_dev = dev["wf1"]
                atomic_save(Path(directory) / "best_dev.pt", {"model": cpu_state(model), "epoch": epoch,
                            "value": float(dev["wf1"]), "identity": identity, "selection_split": "dev"})
        measurements["seconds"] = time.perf_counter() - started
        if quality_log:
            measurements["mean_quality"] = sum(quality_log) / len(quality_log)
        if missing_quality_count:
            measurements["mean_missing_quality"] = missing_quality_sum / missing_quality_count
            measurements["missing_quality_floor_pct"] = 100 * missing_quality_floor / missing_quality_count
        state.record(epoch, score, measurements)
    result = state.finish()
    result["selection_split"] = selection_split
    result["best_metric"] = f"{selection_split}_weighted_f1"
    chosen = state.history[result["best_epoch"] - 1]
    result["dev_wf1_at_selected_epoch"] = chosen["dev_wf1"]
    if selection_split == "test":
        dev_row = max(state.history, key=lambda row: row["dev_wf1"])
        result.update(test_wf1_at_selected_epoch=chosen["test_wf1"],
                      test_acc_at_selected_epoch=chosen["test_acc"],
                      best_dev_epoch=dev_row["epoch"], best_dev_wf1=dev_row["dev_wf1"],
                      test_wf1_at_best_dev_epoch=dev_row["test_wf1"])
    return result


@torch.no_grad()
def calibrate_target(model, loader, args):
    model.eval()
    dim = model.core.shared_dim
    sums, squares = torch.zeros(3, dim, device=args.device), torch.zeros(3, dim, device=args.device)
    counts = torch.zeros(3, 1, device=args.device)
    for i in range(len(loader)):
        batch = prepare_batch(loader[i], args.device)
        target = model.teacher_targets(batch["values"], batch["masks"])
        for j, m in enumerate(MODALS):
            selected = flatten(batch["masks"][m], batch["lengths"]).reshape(-1).bool()
            x = flatten(target[m], batch["lengths"])[selected]
            sums[j] += x.sum(0)
            squares[j] += x.square().sum(0)
            counts[j] += len(x)
    if (counts == 0).any():
        raise RuntimeError("Training split contains a modality with no observed targets.")
    variance = squares / counts - (sums / counts).square()
    model.diffusion.target_std.copy_(variance.clamp_min(0).sqrt().clamp_min(model.settings["normalization_floor"]))


@torch.no_grad()
def calibrate_residual(model, loader, args):
    model.eval()
    dim = model.core.shared_dim
    sums, squares = torch.zeros(3, dim, device=args.device), torch.zeros(3, dim, device=args.device)
    counts = torch.zeros(3, 1, device=args.device)
    for i in range(len(loader)):
        batch = prepare_batch(loader[i], args.device)
        residual, _, _, modality = model.residual_training_batch(batch, generator(args.device, args.seed + 300000 + i))
        for j in range(3):
            x = residual[modality == j]
            sums[j] += x.sum(0)
            squares[j] += x.square().sum(0)
            counts[j] += len(x)
    if (counts == 0).any():
        raise RuntimeError("No artificial-hide residual targets for a modality.")
    model.diffusion.residual_mean.copy_(sums / counts)
    variance = squares / counts - (sums / counts).square()
    model.diffusion.residual_std.copy_(variance.clamp_min(0).sqrt().clamp_min(model.settings["normalization_floor"]))


def front_loss(model, batch, args, stage, seed):
    local = generator(args.device, seed)
    if stage == "condition":
        return model.condition_loss(batch, local)[0]
    residual, context, coarse, modality = model.residual_training_batch(batch, local)
    return model.diffusion.training_loss(residual, context, coarse, modality)


@torch.no_grad()
def evaluate_completion(model, loader, args):
    """Fixed Dev masks/noise; same DDIM steps and candidate count as inference."""
    model.eval()
    totals = torch.zeros(3, device=args.device)
    coarse_totals = torch.zeros_like(totals)
    counts = torch.zeros_like(totals)
    with fixed_randomness(args.seed + 220000):
        for i in range(len(loader)):
            batch = prepare_batch(loader[i], args.device)
            residual, context, coarse, modality = model.residual_training_batch(
                batch, generator(args.device, args.seed + 200000 + i))
            if not len(residual):
                raise RuntimeError("No observed targets for Dev completion evaluation.")
            predicted, _ = model.diffusion.sample(
                context, coarse, modality, model.settings["ddim_steps"], model.settings["generation_samples"],
                generator(args.device, args.seed + 220000 + i))
            standard = model.diffusion.target_std[modality]
            completed_error = ((predicted - residual) / standard).square().mean(-1)
            coarse_error = (residual / standard).square().mean(-1)
            for j in range(3):
                selected = modality == j
                totals[j] += completed_error[selected].sum()
                coarse_totals[j] += coarse_error[selected].sum()
                counts[j] += selected.sum()
    active = counts > 0
    if not active.any():
        raise RuntimeError("Dev contains no observed completion targets.")
    completed = totals / counts.clamp_min(1)
    coarse = coarse_totals / counts.clamp_min(1)
    metrics = {"dev_completion_mse": float(completed[active].mean()),
               "dev_coarse_mse": float(coarse[active].mean())}
    metrics["completion_to_coarse"] = metrics["dev_completion_mse"] / max(metrics["dev_coarse_mse"], 1e-12)
    for j, m in enumerate(MODALS):
        if active[j]:
            metrics[f"dev_completion_mse_{m}"] = float(completed[j])
    if not all(torch.isfinite(x).all() for x in (totals, coarse_totals)):
        raise FloatingPointError("Non-finite actual completion error.")
    return metrics


def variance_calibration_scales(samples, floor):
    if len(samples) != 3 or any(x.numel() == 0 for x in samples):
        raise RuntimeError("Each modality requires observed Train calibration targets.")
    return torch.stack([torch.quantile(x.float(), 0.5).clamp_min(floor) for x in samples])


@torch.no_grad()
def calibrate_quality(model, train_loader, args, directory, identity):
    """Fit per-modality variance scales using Train artificial hides only."""
    model.eval().requires_grad_(False)
    model.zero_grad(set_to_none=True)
    directory = Path(directory)
    key = identity + ":" + state_hash(model, exclude=("quality_scale",))
    path = directory / "quality_calibration.pt"
    if path.exists():
        saved = load_checkpoint(path)
        if saved["identity"] != key:
            raise RuntimeError("Quality calibration fingerprint mismatch.")
        model.quality_scale.copy_(saved["scales"].to(model.quality_scale))
        print(f"[QUALITY_CALIBRATION] reused Train scales={model.quality_scale.tolist()}", flush=True)
        return saved["report"]
    samples = [[] for _ in MODALS]
    with fixed_randomness(args.seed + 500000):
        for i in range(len(train_loader)):
            batch = prepare_batch(train_loader[i], args.device)
            _, context, coarse, modality = model.residual_training_batch(
                batch, generator(args.device, args.seed + 500000 + i))
            _, variance = model.diffusion.sample(
                context, coarse, modality, model.settings["ddim_steps"], model.settings["generation_samples"],
                generator(args.device, args.seed + 510000 + i))
            for j in range(3):
                samples[j].append(variance[modality == j].cpu())
    samples = [torch.cat(items) for items in samples]
    scales = variance_calibration_scales(samples, model.settings["quality_scale_floor"])
    model.quality_scale.copy_(scales.to(model.quality_scale))
    report = {"method": "train_median_variance", "fit_split": "train", "modalities": {}}
    for j, m in enumerate(MODALS):
        scores = model.quality_from_variance(samples[j].to(args.device), j).cpu()
        report["modalities"][m] = {"count": samples[j].numel(), "scale": float(scales[j]),
                                  "variance_mean": float(samples[j].mean()),
                                  "variance_p95": float(torch.quantile(samples[j], 0.95)),
                                  "mean_quality": float(scores.mean()),
                                  "floor_pct": 100 * float((scores <= model.settings["quality_floor"] + 1e-6).float().mean())}
    atomic_save(path, {"identity": key, "scales": scales, "report": report})
    write_json(directory / "quality_calibration.json", report)
    print(f"[QUALITY_CALIBRATION] fitted on Train scales={scales.tolist()} report={report}", flush=True)
    return report


def fit_front(model, data, args, directory, stage, epochs, resume, identity):
    model.requires_grad_(False)
    model.zero_grad(set_to_none=True)
    if stage == "condition":
        for module in (model.context, model.coarse_heads, model.condition_head):
            module.requires_grad_(True)
    else:
        model.diffusion.net.requires_grad_(True)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.l2)
    state = StageState(directory, model, {"model": optimizer}, data["train"], args, epochs, resume, identity)
    for epoch in range(state.next_epoch, epochs):
        if state.complete:
            break
        start = time.perf_counter()
        model.train() if stage == "condition" else model.eval()
        if stage == "diffusion":
            model.diffusion.net.train()
        data["train"].shuffle()
        losses = []
        for i in range(len(data["train"])):
            batch = prepare_batch(data["train"][i], args.device)
            optimizer.zero_grad(set_to_none=True)
            loss = front_loss(model, batch, args, stage, args.seed + 10000 + epoch * 1000 + i)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite {stage} loss.")
            loss.backward()
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], args.grad_norm_max)
            optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        validation = []
        with torch.no_grad(), fixed_randomness(args.seed + 200000):
            for i in range(len(data["dev"])):
                batch = prepare_batch(data["dev"][i], args.device)
                validation.append(float(front_loss(model, batch, args, stage, args.seed + 200000 + i)))
        dev_noise_or_condition = sum(validation) / len(validation)
        measurements = {"train_loss": sum(losses) / len(losses)}
        if stage == "diffusion":
            measurements["dev_noise_loss"] = dev_noise_or_condition
            measurements.update(evaluate_completion(model, data["dev"], args))
            dev_loss = measurements["dev_completion_mse"]
        else:
            dev_loss = dev_noise_or_condition
        measurements.update(dev_loss=dev_loss, seconds=time.perf_counter() - start)
        state.record(epoch, dev_loss, measurements)
    result = state.finish()
    result["best_metric"] = "dev_completion_mse" if stage == "diffusion" else "dev_condition_loss"
    return result
