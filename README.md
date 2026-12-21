# ReCoQL

**ReCoQL: Residual Completion and Quality-Weighted Learning for Incomplete Multimodal Affect Recognition**

<p align="center">
  <img src="assets/teaser.png" width="720" alt="ReCoQL idea">
</p>

## Overview

In real conversations, the language, audio and visual streams are often only partly available, and some modalities go missing much more often than others. Two families of methods address this setting. Recovery methods fill in the absent features but then use every imputed value as if it were as trustworthy as an observed one. Gradient-balancing methods rebalance learning according to missing rates, regardless of how reliable each completed feature is.

ReCoQL is a plug-in for existing conversational emotion recognition backbones. It ties these two steps together. Instead of a binary observed/missing mask, every utterance–modality entry gets a continuous weight that reflects how reliable its completed representation is. This weight then sets how much that entry contributes to the unimodal auxiliary supervision that guides encoder training.

- **CRC: Context-Guided Residual Completion.** CRC forms a coarse estimate of each missing representation from cross-modal prompts and a conditional dialogue hypergraph that gathers cues within an utterance and across turns. A conditional diffusion model then samples several residual corrections. Their mean refines the estimate, and their spread serves as a per-entry quality proxy, without a separate scoring network.
- **QGC: Quality-Weighted Gradient Coordination.** QGC calibrates the candidate spread per modality on the training split and turns it into continuous quality weights. Together with modality availability, these weights reweight the auxiliary unimodal losses and coordinate the encoder gradients of the fused and unimodal objectives. QGC is used only during training and adds no cost at inference.

<p align="center">
  <img src="assets/framework.png" width="900" alt="ReCoQL framework">
</p>

## Method in brief

1. **Feature calibration.** Observed features are gated by dialogue-level context and split into shared and private parts. The observation mask is applied after every projection, so missing entries stay at zero.
2. **Contextual coarse estimate.** Prototype attention over shared features produces cross-modal prompts. A dialogue hypergraph links the modalities of one utterance (cross-modal hyperedges) and the same modality across turns (contextual hyperedges). Only observed nodes send messages, and no hyperedge crosses a dialogue boundary.
3. **Residual diffusion.** Some observed training entries are hidden artificially. A conditional denoiser learns the residual between the true shared representation and the coarse estimate. At inference, DDIM sampling draws *K* residual candidates. Their mean completes the entry, and their disagreement *v* measures how uncertain the completion is.
4. **Quality weights.** The disagreement is normalized by a per-modality scale fitted on the training split and mapped to a quality score *q* in [q_min, 1]. Observed entries keep weight 1, and completed entries receive *q*.
5. **Gradient coordination.** For each modality encoder, the gradients of the fused loss and the quality-weighted auxiliary loss are mixed. They are averaged when they agree, and combined by a minimum-norm rule when they conflict. The mixed gradient is multiplied by a modality-specific modulation factor computed from modality availability, prediction discrepancy, recent optimization progress and the mean quality weight, and is then passed to the optimizer.

Training is staged: feature calibration → coarse estimator → residual denoiser → quality calibration → downstream backbone with QGC. The completion module stays frozen during downstream training.

## Repository structure

```
run.py                  training / evaluation entry point
backbones/
  mmdfn/                ReCoQL on MM-DFN
  mmgcn/                ReCoQL on MMGCN
  gcnet/                ReCoQL on GCNet
    models/             hypergraph context, residual diffusion, completion front end, QGC
    training.py         staged training (completion stages, quality calibration, classifier)
    runtime.py          data loading, backbone construction, batching
    vendor/core/        backbone networks and feature alignment layers
assets/                 figures
```

## Requirements

- Python 3.10
- PyTorch ≥ 2.6 with CUDA (tested with 2.11.0 + CUDA 12.8 on a single 16 GB GPU)
- `torch_geometric` is needed only for the GCNet backbone

```
pip install -r requirements.txt
```

## Data

Experiments use [IEMOCAP](https://sail.usc.edu/iemocap/) (six classes) and [CMU-MOSEI](http://multicomp.cs.cmu.edu/resources/cmu-mosei-dataset/) ([CMU Multimodal SDK](https://github.com/CMU-MultiComp-Lab/CMU-MultimodalSDK)) with pre-extracted, aligned utterance-level features. Feature files are not redistributed in this repository. Obtain the datasets from their official sources, and the features from the upstream releases below or by running the listed extractors.

| Dataset | Modality | Dim. | Feature extractor | Upstream source |
| --- | --- | --- | --- | --- |
| IEMOCAP | Audio | 1582 | openSMILE, IS10 paralinguistic configuration | [MMGCN](https://github.com/hujingwen6666/MMGCN) |
| IEMOCAP | Text | 1024 | RoBERTa-large fine-tuned for emotion recognition in conversation ([CLS] features) | [COSMIC](https://github.com/declare-lab/conv-emotion) |
| IEMOCAP | Visual | 342 | DenseNet pre-trained on FER+ (facial expression features) | [MMGCN](https://github.com/hujingwen6666/MMGCN) |
| CMU-MOSEI | Audio | 512 | wav2vec-large (fairseq), utterance level | [GCNet](https://github.com/zeroQiaoba/GCNet) |
| CMU-MOSEI | Text | 1024 | DeBERTa-large, utterance level | [GCNet](https://github.com/zeroQiaoba/GCNet) |
| CMU-MOSEI | Visual | 1024 | MA-Net facial expression features, utterance level | [GCNet](https://github.com/zeroQiaoba/GCNet) |

Pass the path of the assembled feature file with `--data`. Use of the data is subject to the IEMOCAP and CMU-MOSEI license terms.

Imbalanced missingness is simulated with modality-specific missing rates (r_A, r_L, r_V), using the six permutations of (0.3, 0.5, 0.7). Every utterance keeps at least one observed modality. Within a run, the masks are fixed and the missing inputs are zeroed.

## Quick start

Train and evaluate ReCoQL with the MM-DFN backbone on IEMOCAP under (r_A, r_L, r_V) = (0.5, 0.3, 0.7):

```
python run.py --data /path/to/iemocap.pkl
```

All stages are trained in sequence, and each stage keeps the checkpoint that scores best on the validation split. The test split is evaluated once at the end. Checkpoints and `result.json` are written to `outputs/` (change with `--out`). If a run is interrupted, restarting it with the same `--out` resumes it.

## Citation

The citation will be added once the paper is published.

## Acknowledgements

Parts of `backbones/*/vendor/core/` are adapted from MIT-licensed code; the copyright notice is kept in the `LICENSE` file in each of those folders.
