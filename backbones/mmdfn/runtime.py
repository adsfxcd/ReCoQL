import vendor_setup
import contextlib
import hashlib
import json
import os
import random
from pathlib import Path
from types import SimpleNamespace
import torch
import numpy as np
from model import DialogueGNNModel
from utils.dataloader import Dataloader, load_iemocap
from utils.others import set_seed
from models.hyper_context import MODALS, flatten
from models.resumable_gru import ExplicitDropoutGRU
from atomic_io import atomic_path_write, atomic_write_json

ROOT = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, data):
    atomic_write_json(path, data)


def atomic_save(path, data):
    atomic_path_write(path, lambda temporary: torch.save(data, temporary))


def load_checkpoint(path, device="cpu"):
    return torch.load(path, map_location=device, weights_only=False)


def cpu_state(module):
    return {name: value.detach().cpu().clone() for name, value in module.state_dict().items()}


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda"]])


@contextlib.contextmanager
def fixed_randomness(seed):
    previous = rng_state()
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        yield
    finally:
        restore_rng(previous)


def generator(device, seed):
    return torch.Generator(device=device).manual_seed(seed)


def state_hash(module, exclude=()):
    digest = hashlib.sha256()
    for name, value in module.state_dict().items():
        if name in exclude:
            continue
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def settings(config, device, seed):
    args = SimpleNamespace(**config["core"])
    args.device, args.seed = device, seed
    args.dataset_speaker_dict = {"iemocap": 2}
    args.embedding_dim = {"iemocap": {"a": 1582, "l": 1024, "v": 342}}
    return args


def build_backbone(args):
    model = DialogueGNNModel(
        1024, 100, 100, n_speakers=2,
        n_classes=6, dropout=args.dropout, no_cuda=args.device == "cpu", alpha=args.alpha,
        use_residue=args.use_residue, D_m_v=342, D_m_a=1582, modals="avl",
        att_type=args.mm_fusion_mthd, av_using_lstm=args.av_using_lstm,
        dataset="iemocap", use_speaker=args.use_speaker, use_modal=args.use_modal,
        multi_modal=True, dim_global=args.d_global, align_type=args.align_type,
        lamda=args.lamda, Deep_GCN_nlayers=args.Deep_GCN_nlayers,
        reason_flag=args.reason_flag, use_crn_speaker=args.use_crn_speaker,
        speaker_weights=args.speaker_weights, modal_weight=args.modal_weight,
        align_shared_dim=args.align_shared_dim, align_prompt_dim=args.align_prompt_dim,
        align_n_proto=args.align_n_proto, align_dropout=args.align_dropout,
        align_prompt_scale=args.align_prompt_scale, align_missing_strategy=args.align_missing_strategy,
    ).to(args.device)
    # MM-DFN uses GRUs, including a shared speaker GRU. Explicit inter-layer
    # dropout has checkpointable global RNG instead of cuDNN's opaque state.
    for name in ("lstm_l", "lstm_a", "lstm_v", "rnn_parties"):
        if hasattr(model, name):
            setattr(model, name, ExplicitDropoutGRU(getattr(model, name)))
    return model


def load_data(config, args, smoke=False):
    set_seed(args.seed)
    data = load_iemocap(config["data_file"], ratio=args.devset_ratio, modal_MR=args.modal_MR)
    if smoke:
        # A separate output/config identity; never used in formal experiments.
        for split in data:
            data[split] = data[split][:2]
            for sample in data[split]:
                for key in ("text", "audio", "visual", "speakers", "labels", "speaker_mask", "sentence"):
                    sample[key] = sample[key][:6]
                sample["modal_mask"] = {k: v[:6] for k, v in sample["modal_mask"].items()}
    return {split: Dataloader(items, args) for split, items in data.items()}


def data_manifest(data):
    result = {}
    for split, loader in data.items():
        digest = hashlib.sha256()
        observed = {m: 0 for m in MODALS}
        count = 0
        for item in loader.data:
            digest.update(item["uid"].encode())
            count += len(item["labels"])
            for m, name in (("l", "text"), ("a", "audio"), ("v", "visual")):
                mask = np.asarray(item["modal_mask"][name], dtype=np.uint8)
                digest.update(mask.tobytes())
                observed[m] += int(mask.sum())
        result[split] = {"dialogues": len(loader.data), "utterances": count,
                         "uids": [s["uid"] for s in loader.data], "mask_sha256": digest.hexdigest(),
                         "actual_missing_rates": {m: 1 - observed[m] / count for m in MODALS}}
    return result


def restore_order(loader, uids):
    samples = {sample["uid"]: sample for sample in loader.data}
    if set(samples) != set(uids) or len(samples) != len(uids):
        raise RuntimeError("Checkpoint data membership differs from the current split.")
    loader.data[:] = [samples[uid] for uid in uids]


def prepare_batch(raw, device, cache=None):
    names = {"l": "t", "a": "a", "v": "v"}
    batch = {
        "values": {m: raw["tensor"][names[m]].transpose(0, 1).to(device) for m in MODALS},
        "masks": {m: raw["modal_mask_tensor"][names[m]].transpose(0, 1).float().to(device) for m in MODALS},
        "qmask": raw["speaker_mask_tensor"].transpose(0, 1).to(device),
        "lengths": raw["length"].tolist(), "labels": raw["label_tensor"].to(device), "uids": raw["uid"],
    }
    if cache is not None:
        batch["cached"], batch["quality"] = {}, {}
        for m in MODALS:
            filled = torch.zeros_like(batch["values"][m], device="cpu")
            quality = torch.zeros((*filled.shape[:2], 1))
            for b, (uid, n) in enumerate(zip(batch["uids"], batch["lengths"])):
                filled[:n, b] = cache[uid]["features"][m]
                quality[:n, b] = cache[uid]["quality"][m]
            batch["cached"][m] = filled.to(device)
            batch["quality"][m] = flatten(quality.to(device), batch["lengths"]).reshape(-1)
    return batch


def forward_backbone(model, batch):
    if "cached" in batch:
        model.align.set_cached(batch["cached"])
        model.graph_model.masks = {m: flatten(batch["masks"][m], batch["lengths"]) for m in MODALS}
    return model(batch["values"]["l"], batch["qmask"], batch["lengths"],
                 batch["values"]["a"], batch["values"]["v"],
                 amask=batch["masks"]["a"], vmask=batch["masks"]["v"], lmask=batch["masks"]["l"])
