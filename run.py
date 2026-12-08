"""Train and evaluate ReCoQL on IEMOCAP with the MM-DFN backbone.

Missing rates (audio, text, visual) = (0.5, 0.3, 0.7), seed 26.
Stages: feature calibration -> coarse estimator -> residual diffusion -> quality calibration
        -> completion cache -> backbone with QGC.
Every stage selects its checkpoint on the validation split; the test split is evaluated once at the end.

    python run.py --data /path/to/iemocap.pkl
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "backbones" / "mmdfn"))

import vendor_setup  # noqa: E402,F401  (adds the vendored backbone to sys.path)
import torch  # noqa: E402

SEED = 26
CPU_THREADS = 4
FRONT_LR = 6e-05
CLASSIFIER_LR = 1.8e-05

CORE = {
    "dataset": "iemocap", "modalities": "avl", "modal_MR": [0.5, 0.3, 0.7], "devset_ratio": 0.1,
    "batch_size": 16, "epochs": 120, "early_stopping": 25, "lr": 0.00018, "l2": 3e-05, "dropout": 0.4,
    "tau": 0.2, "rho": 1.1, "d_global": 737, "start_epoch": 0, "end_epoch": 100, "norm_modulation": False,
    "coord_imr_alpha": 0.3, "coord_scale_min": 0.2, "coord_scale_max": 1.2,
    "coord_reliability_min": 0.8, "coord_reliability_max": 1.2,
    "align_shared_dim": 128, "align_prompt_dim": 16, "align_n_proto": 10, "align_dropout": 0.2,
    "align_prompt_scale": 0.02, "align_missing_strategy": "shared", "align_disentangle_weight": 0.0003,
    "grad_norm_max": 2.0, "use_residue": True, "use_speaker": False, "use_modal": False,
    "av_using_lstm": False, "align_type": "prompt", "alpha": 0.2, "lamda": 0.5, "Deep_GCN_nlayers": 16,
    "use_crn_speaker": True, "speaker_weights": "3-0-1", "modal_weight": 1.0,
    "mm_fusion_mthd": "concat_subsequently", "reason_flag": False, "loss": "FocalLoss", "focal": 0.5,
    "class_weights": [11.527776176697753, 6.924920017173801, 4.388216760355094,
                      6.227231684154809, 7.830179076195473, 3.957762755869362],
}
NEW_MODEL = {
    "condition_epochs": 200, "diffusion_epochs": 400, "context_layers": 4, "context_dropout": 0.1,
    "artificial_hide_rate": 0.4, "condition_ce_weight": 1.0, "diffusion_steps": 300, "ddim_steps": 30,
    "generation_samples": 3, "denoiser_hidden": 512, "missing_scale": 1.0, "quality_temperature": 0.5,
    "quality_floor": 0.1, "normalization_floor": 0.05, "source_embedding_std": 0.01,
    "diffusion_selection": "dev_completion_mse", "quality_calibration": "train_median_variance",
    "quality_scale_floor": 0.0001,
}
# Fingerprints of the split and the fixed missing masks used for the reported run.
EXPECTED_MASKS = {
    "train": "15a9a75bc5fb8fb477c5a87c5849ac0f060a5d68aa7c1e4264459e7c0b698e4c",
    "dev": "7c581ca3e043c3447f5d289b0c2845e68a4bb292cfdfc2e55a3e6aca8b4ff4fb",
    "test": "07a71d594f53f8c9cecccd51ec93bc67df7cc2a2b752b62bb3a2376b536edb46",
}
TAG = "recoql-iemocap-mmdfn-a0.5-l0.3-v0.7-seed26"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, type=Path, help="IEMOCAP feature pickle (iemocap.pkl)")
    parser.add_argument("--out", default=ROOT / "outputs", type=Path, help="output directory")
    cli = parser.parse_args()

    from models.hybrid_align import HybridAligner, SourceAwareGraph
    from models.hyper_context import MODALS
    from runtime import (atomic_save, build_backbone, data_manifest, fixed_randomness, generator,
                         load_checkpoint, load_data, prepare_batch, restore_order, settings, write_json)
    from training import (calibrate_quality, calibrate_residual, calibrate_target,
                          evaluate_classifier, fit_classifier, fit_front)
    from utils.others import set_seed

    if not torch.cuda.is_available():
        raise SystemExit("A CUDA GPU is required.")
    torch.set_num_threads(CPU_THREADS)
    config = {"data_file": str(cli.data), "core": CORE, "new_model": NEW_MODEL}
    args = settings(config, "cuda", SEED)
    front_args = copy.copy(args)
    front_args.lr = FRONT_LR
    classifier_args = copy.copy(args)
    classifier_args.lr = CLASSIFIER_LR
    out = cli.out
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    data = load_data(config, args)
    profile = data_manifest(data)
    for split, digest in EXPECTED_MASKS.items():
        if profile[split]["mask_sha256"] != digest:
            print(f"[WARNING] {split} split/mask fingerprint differs from the reported run; "
                  f"results will not match exactly.", flush=True)
    canonical = profile["train"]["uids"]

    # Teacher: MM-DFN with the feature-alignment front end, selected on Dev w-F1.
    set_seed(args.seed)
    model = build_backbone(args)
    restore_order(data["train"], canonical)
    fit_classifier(model, data, args, out / "teacher", True, TAG + ":teacher", selection_split="dev")

    # CRC, condition stage (conditional hypergraph), selected on Dev condition loss.
    restore_order(data["train"], canonical)
    set_seed(args.seed + 1000)
    front = HybridAligner(model.align.module, NEW_MODEL).to(args.device)
    if not (out / "condition" / "last.pt").exists():
        calibrate_target(front, data["train"], front_args)
    fit_front(front, data, front_args, out / "condition", "condition",
              NEW_MODEL["condition_epochs"], True, TAG + ":condition")

    # CRC, residual diffusion stage, selected on Dev completion MSE.
    restore_order(data["train"], canonical)
    set_seed(args.seed + 2000)
    if not (out / "diffusion" / "last.pt").exists():
        calibrate_residual(front, data["train"], front_args)
    fit_front(front, data, front_args, out / "diffusion", "diffusion",
              NEW_MODEL["diffusion_epochs"], True, TAG + ":diffusion")

    # Quality proxy: per-modality variance scales fitted on Train only.
    restore_order(data["train"], canonical)
    (out / "quality").mkdir(parents=True, exist_ok=True)
    quality_report = calibrate_quality(front, data["train"], args, out / "quality", TAG + ":quality")

    # Frozen completion cache (completed features + quality for every utterance).
    restore_order(data["train"], canonical)
    cache_file = out / "cache" / "front_cache.pt"
    if cache_file.exists():
        cache = load_checkpoint(cache_file)["data"]
    else:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache = {}
        front.eval().requires_grad_(False)
        with torch.no_grad(), fixed_randomness(args.seed + 700000):
            for split_index, (split, loader) in enumerate(data.items()):
                cache[split] = {}
                for index in range(len(loader)):
                    batch = prepare_batch(loader[index], args.device)
                    features, quality = front.prepare(
                        batch, generator(args.device, args.seed + 700000 + split_index * 1000 + index))
                    for b, (uid, length) in enumerate(zip(batch["uids"], batch["lengths"])):
                        cache[split][uid] = {
                            "features": {m: features[m][:length, b].cpu().contiguous() for m in MODALS},
                            "quality": {m: quality[m][:length, b].cpu().contiguous() for m in MODALS}}
                print(f"[CACHE] {split}", flush=True)
        atomic_save(cache_file, {"data": cache})

    # Classifier with QGC (quality-weighted gradient coordination), selected on Dev w-F1.
    restore_order(data["train"], canonical)
    set_seed(args.seed + 4000)
    model.requires_grad_(True)
    model.align = front.eval().requires_grad_(False)
    model.graph_model = SourceAwareGraph(model.graph_model, std=NEW_MODEL["source_embedding_std"]).to(args.device)
    stage = fit_classifier(model, data, classifier_args, out / "classifier", True, TAG + ":classifier",
                           cache, selection_split="dev")
    dev = evaluate_classifier(model, data["dev"], classifier_args, cache["dev"])
    test = evaluate_classifier(model, data["test"], classifier_args, cache["test"])

    result = {
        "dataset": "IEMOCAP", "backbone": "MM-DFN", "missing_rates_avl": CORE["modal_MR"], "seed": SEED,
        "selected_epoch": stage["best_epoch"], "epochs_ran": stage["epochs_ran"],
        "dev_wf1": dev["wf1"], "dev_acc": dev["acc"], "test_wf1": test["wf1"], "test_acc": test["acc"],
        "selection": "validation (Dev w-F1) for every stage; Test evaluated once",
        "quality_calibration": quality_report,
        "seconds": time.perf_counter() - started,
    }
    write_json(out / "result.json", result)
    print(json.dumps({k: result[k] for k in ("selected_epoch", "dev_wf1", "test_wf1", "test_acc")}), flush=True)
    print(f"[RESULT] Test w-F1 = {100 * test['wf1']:.2f}%  Acc = {100 * test['acc']:.2f}%", flush=True)


if __name__ == "__main__":
    main()
