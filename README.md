# CTC Prior Transfer

Code and per-image result ledgers for the manuscript

> Z. Zheng, H. Kong, *Training-Free Text Prior Replacement via CTC Forced
> Alignment for Scene Text Image Super-Resolution*, Pattern Recognition Letters
> (under review).

This repository contains the CTC path alignment, the comparison prompt encodings,
the two position-matching baselines (substitution and edit-distance matching), and
small adapters for feeding prompts to externally installed scene-text
super-resolution models. It does not contain third-party model source, checkpoints,
or image data.

## Environment

- Python 3.8
- PyTorch 1.8.1 with CUDA 11.1 for the validated TATT runtime
- NumPy 1.19–1.x
- CUDA-capable GPU for model inference. Prompt construction and the unit tests can run on CPU.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

For the tested GPU environment, install the PyTorch wheel matching the local CUDA
driver from the official PyTorch previous-versions page, then install this package.
Keep each upstream model in its own checkout at the pinned commit listed below.

## Download weights

Weights are not included. Download each official checkpoint from its release page
or model card and verify its SHA256 against [`data/weights_manifest.csv`](data/weights_manifest.csv)
or [`data/weights.sha256`](data/weights.sha256). The manifest records the filenames
and digests used in all experiments. Store checkpoints outside this repository and
pass their paths through configuration or CLI arguments. For PARSeq model-zoo
checkpoints, use the official v1.0.0 release assets from the PARSeq repository.

The validation-selected checkpoints T' and T'-last (Supplementary Table S1 and
Section 5.4) were trained in this work and are not distributed; their file names
and SHA256 digests are listed in [`data/weights_phase27_tprime.csv`](data/weights_phase27_tprime.csv)
so that the released runs can be traced.

## Data preparation

Place TextZoom in a user-selected data directory with its original `train`,
`test/easy`, `test/medium`, and `test/hard` folders. Set `TEXTZOOM_ROOT` to that
directory; no absolute path is hard-coded here. `data/dev900.csv` records the 900
development identifiers only (300 per difficulty level). The independent-set
selection and degradation parameter files are in `data/independent/`; they contain
dataset identifiers and numeric degradation settings, not image pixels.

The independent set samples identifiers from five public sources: IIIT5K, SVT,
SVTP, ICDAR 2015 (`IC15_1811`), and CUTE80 (520 / 20 / 139 / 352 / 3 images,
1,034 in total). The selected identifier list and deterministic per-image
degradation parameters are provided. L0 uses the recorded bicubic 64×16 resize;
L1 and L2 add the recorded blur/noise settings, with L2 also applying JPEG
quality 50. The CSVs preserve the per-image seed and quantization parameters
needed to reproduce each degraded input.

## Manuscript tables and where they come from

`results/final/` contains the per-image ledgers and the aggregate tables behind the
final numbers of the manuscript; see [`results/final/README.md`](results/final/README.md)
for the full mapping. In short:

| Manuscript item | Source |
| --- | --- |
| Table 1, Table 2, Section 5.1 (incl. the T' sentence), Section 5.5, PSNR/SSIM | `results/textzoom/`, `results/independent/` (TATT main ledgers) |
| Table S1 (8 checkpoints incl. T'/T'-last) | `results/final/manuscript_tableS1_cross_model.csv`, per-image `results/final/per_image/{tprime,tprime-last,cross_model}/` |
| Table S2 (1,034 images, L0–L2) | `results/final/manuscript_tableS2_independent.csv`, per-image `results/final/per_image/independent/` |
| Table S3 (four external recognizers) | `results/final/manuscript_tableS3_external_recognizers.csv` |
| Table 3 (fine-tuning) | `results/final/manuscript_table3_finetune.csv`, per-image `results/final/per_image/finetune_main/` |
| Section 5.4 T' robustness (67.73 vs 66.61) | `results/final/per_image/tprime/E3.csv` and `results/final/per_image/finetune_tprime/G5/` |
| C3-STISR full test set (69.72 %) | `results/final/aggregates/phase27_tableC3_full_test.csv` |
| Runtime (19.2 → 35.5 ms, 0.8 ms alignment) | `results/runtime/repeated_benchmark.csv`, `results/runtime/cost_benchmark.json` |

The final cross-model, T'/T'-last and independent-set ledgers use a strict scoring
convention in which an empty prediction is always wrong; the TATT main ledgers and
the fine-tuning runs follow the standard TextZoom convention, in which an empty
prediction matches an empty normalized label (four test labels are empty). The two
conventions differ on at most three held-out images (≤ 0.06 percentage points) and
do not change any conclusion. Both conventions are described in
`results/final/README.md`.

## Reproduce the analysis tables

The per-image result ledgers behind the earlier analysis tables are included under
`results/` (plain CSV/JSON; no images or model weights). Rebuilding the eleven
analysis tables, with paired 95% bootstrap confidence intervals (10,000 resamples,
seed 1234), needs only NumPy and takes a few seconds on a CPU:

```bash
bash scripts/reproduce_main.sh results paper_assets
```

The released tables were produced with NumPy 1.x. Under NumPy 2.x we observed
identical sample sizes, counts and point estimates; 24 bootstrap CI endpoints (out
of several thousand) differ by at most 0.19 percentage points.

Condition codes in the ledgers and in the manuscript:

| Code | Meaning | Manuscript label |
| --- | --- | --- |
| `D1` | native prior of the model | Exp 1 (Fig. 2, Table 1) |
| `E3` | aligned prior, 0/1 encoding (ours) | Exp 2 |
| `E7` | positions borrowed from another image | Exp 3 |
| `E1` | uniform placement, blank padding | Exp 4 |
| `E9` | blank redistribution ("gaps shuffled") | Exp 5 |
| `E4` | per-cell argmax of the native prior | Exp 6 |
| `E0` | alignment of the ground-truth string | Exp 7 |
| `E6_k1/k2/k3` | aligned prior shifted right by 1/2/3 cells | Fig. 2(c) |
| `E8` | soft aligned prior (PARSeq probabilities) | soft-posterior comparison |
| `E2`, `E5` | uniform zero-filled / equal segments | extra placements, not reported in the letter |
| `A`, `B` | substitution / edit-distance matching | Table 2 baselines |

Accuracy follows the official TextZoom convention in the TATT main ledgers: the
lower-cased prediction and label are compared after keeping only `0-9a-z`, so an
empty prediction is wrong unless the normalized label is also empty (four test
labels are empty after normalization). See the note on scoring conventions above
and in `results/final/README.md`.

To regenerate the per-image ledgers themselves, install the official model
repositories and checkpoints described below and prepare TextZoom. Build the
prompts with `ctc_prior_transfer.align` and feed them to each model through
`KeyedPromptProvider` and the matching adapter in `ctc_prior_transfer/hooks/`;
the caller supplies the external model, data loader, checkpoint, and image scorer.
No official code or weights are copied into this repository.

## Randomness and numerical behavior

All prompt-generation and bootstrap code uses seed 1234. The validated inference
setup sets `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `torch.backends.cudnn.deterministic=True`,
`torch.backends.cudnn.benchmark=False`, and `torch.use_deterministic_algorithms(True)`,
and fixes the CUDA device and batch size in the run configuration. Repeated GPU
inference can still produce a small number of per-image prediction differences
because kernels and hardware runtimes can vary. Report those differences rather
than silently replacing them.

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests cover CTC decode validity, blank separation between adjacent identical
characters, the 26-frame fallback, the fixed edit-distance tie order, and the
empty-prediction scoring rules.

## Third-party dependencies and licenses

Only the small prompt-replacement adapters in this repository are ours. Upstream
implementations remain separate and must be installed from the official sources at
the pinned commits below. License status was checked against each repository's
license file or repository page on 2026-10-28.

| Component | Official source and commit | License recorded upstream | Use here |
|---|---|---|---|
| TATT | [mjq11302010044/TATT](https://github.com/mjq11302010044/TATT), `693c664269c8dababab5e6a0cd7d6d7ec37858b9` | MIT | SR model and native prompt interface |
| DPMN | [jdfxzzy/DPMN](https://github.com/jdfxzzy/DPMN), `0b594463bf1957bb4cbd69017ae5716d9fd29903` | MIT | Strong baseline integration |
| C3-STISR | [zhaominyiz/C3-STISR](https://github.com/zhaominyiz/C3-STISR), `2e3bbecd1d989136ffd963392b2aecec4b302257` | Apache-2.0 | Cross-model integration |
| PARSeq model hub | [baudm/parseq](https://github.com/baudm/parseq), `315d19be8ef473a864950ab497a649a69e37c6a4` | Apache-2.0 repository license; bundled model implementations have separate notices | Low-resolution prompt recognizer and TRBA / ViTSTR / ABINet checkpoint sources |
| ASTER | [ayumiymk/aster.pytorch](https://github.com/ayumiymk/aster.pytorch), `be670046c775b54de79766208f0c59321ae1eccf` | No SPDX license was identified in the inspected checkout; verify the repository's current license file before reuse | Scoring recognizer |
| MORAN | [Canjie-Luo/MORAN_v2](https://github.com/Canjie-Luo/MORAN_v2), `410596fda22a4746ef83301928de1e91e7d012f7` | MIT license file; README also says academic research use only | Scoring recognizer; do not assume commercial-use permission |
| CRNN | [meijieru/crnn.pytorch](https://github.com/meijieru/crnn.pytorch), `3cc7904c5ba20b18fcdc2d02ac2b24a9be9eafaf` | MIT | Standard scoring recognizer |
| MGP-STR | [AlibabaResearch/AdvancedLiterateMachinery](https://github.com/AlibabaResearch/AdvancedLiterateMachinery/tree/main/OCR/MGP-STR), `fb6187ebe5374d5682ac0bc05f31e3639ab6fb15` | Repository-level license was not resolved for the MGP-STR subdirectory; check its current notice before redistribution | Fourth scoring recognizer |

The checkpoint source, filename, and SHA256 list is maintained in
`data/weights.sha256`. PARSeq's model hub notes that most code is Apache-2.0,
while some bundled recognizer implementations have distinct BSD or MIT notices;
follow the notice for the specific checkpoint and source you install.

## Source layout

```text
ctc_prior_transfer/   CTC aligners, comparison encodings, baselines, metrics, and hooks
scripts/              Table export and metric helpers
data/                 Identifier lists, degradation parameters, and checkpoint hashes
results/              Per-image result ledgers (TATT main experiments and analysis tables)
results/final/        Final per-image ledgers and aggregate tables of the manuscript
tests/                Focused alignment and baseline tests
README.md
LICENSE
requirements.txt
```

## Citation

If you use this implementation, please cite the accompanying manuscript:

```bibtex
@article{zheng2026ctcprior,
  title   = {Training-Free Text Prior Replacement via {CTC} Forced Alignment for
             Scene Text Image Super-Resolution},
  author  = {Zheng, Zibo and Kong, Hoiio},
  journal = {Pattern Recognition Letters},
  year    = {2026},
  note    = {Under review}
}
```

and cite the upstream TATT, DPMN, C3-STISR, PARSeq and recognition-model papers
listed in their official repositories.
