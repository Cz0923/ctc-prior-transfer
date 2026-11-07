# CTC Prior Transfer

This repository contains the CTC path alignment, the comparison prompt encodings, the two position-matching baselines (substitution and edit-distance matching), and small adapters for feeding prompts to externally installed scene-text super-resolution models. It does not contain third-party model source, checkpoints, or image data.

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

For the tested GPU environment, install the PyTorch wheel matching the local CUDA driver from the official PyTorch previous-versions page, then install this package. Keep each upstream model in its own checkout at the pinned commit listed below.

## Download weights

Weights are not included. Download each checkpoint from its official release page or model card and verify its SHA256 against [`data/weights_manifest.csv`](data/weights_manifest.csv) or [`data/weights.sha256`](data/weights.sha256). The manifest records the filenames and digests used in all experiments. Store checkpoints outside this repository and pass their paths through configuration or CLI arguments. For PARSeq model-zoo checkpoints, use the official v1.0.0 release assets from the PARSeq repository.

## Data preparation

Place TextZoom in a user-selected data directory with its original `train`, `test/easy`, `test/medium`, and `test/hard` folders. Set `TEXTZOOM_ROOT` to that directory; no absolute path is hard-coded here. `data/dev900.csv` records the 900 development identifiers only. The independent-set selection and degradation parameter files are in `data/independent/`; they contain dataset identifiers and numeric degradation settings, not image pixels.

The independent set samples identifiers from five public sources: IIIT5K, SVT, SVTP, ICDAR 2015 (`IC15_1811`), and CUTE80. The selected identifier list and deterministic per-image degradation parameters are provided. L0 uses the recorded bicubic 64×16 resize; L1 and L2 add the recorded blur/noise settings, with L2 also applying JPEG quality 50. The CSVs preserve the per-image seed and quantization parameters needed to reproduce each degraded input.

## Reproduce the paper tables

The per-image result ledgers behind every table in the paper are included under `results/` (plain CSV/JSON; no images or model weights). Rebuilding all eleven tables, with paired 95% bootstrap confidence intervals (10,000 resamples, seed 1234), needs only NumPy and takes a few seconds on a CPU:

```bash
bash scripts/reproduce_main.sh results paper_assets
```

The released tables were produced with NumPy 1.x. Under NumPy 2.x we observed identical sample sizes, counts and point estimates; 24 bootstrap CI endpoints (out of several thousand) differ by at most 0.19 percentage points.

Condition codes in the ledgers and exported tables map to the paper as follows: `D1` Native, `E4` Greedy one-hot, `E1` Uniform, `E2` Uniform-zero, `E5` Equal segments, `E3` Aligned (ours), `E6` k=1/2/3 Shift-1/2/3, `E7` Borrowed path, `E8` Soft aligned, `E9` Gap-shuffled, `E0` GT aligned, `A` Substitution, `B` Edit-distance matching.

Accuracy follows the official TextZoom convention: the lower-cased prediction and label are compared after keeping only `0-9a-z`, so an empty prediction is wrong unless the normalized label is also empty (four test labels are empty after normalization).

To regenerate the per-image ledgers themselves, install the official model repositories and checkpoints described below and prepare TextZoom. Build the prompts with `ctc_prior_transfer.align` and feed them to each model through `KeyedPromptProvider` and the matching adapter in `ctc_prior_transfer/hooks/`; the caller supplies the external model, data loader, checkpoint, and image scorer. No official code or weights are copied into this repository.

## Randomness and numerical behavior

All prompt-generation and bootstrap code uses seed 1234. The validated inference setup sets `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `torch.backends.cudnn.deterministic=True`, `torch.backends.cudnn.benchmark=False`, and `torch.use_deterministic_algorithms(True)`, and fixes the CUDA device and batch size in the run configuration. Repeated GPU inference can still produce a small number of per-image prediction differences because kernels and hardware runtimes can vary. Report those differences rather than silently replacing them.

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests cover CTC decode validity, blank separation between adjacent identical characters, the 26-frame fallback, the fixed edit-distance tie order, and the empty-prediction scoring rules.

## Third-party dependencies and licenses

Only the small prompt-replacement adapters in this repository are ours. Upstream implementations remain separate and must be installed from the official sources at the pinned commits below. License status was checked against each repository's license file or repository page on 2026-10-28.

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

The checkpoint source, filename, and SHA256 list is maintained in `data/weights.sha256`. PARSeq's model hub notes that most code is Apache-2.0, while some bundled recognizer implementations have distinct BSD or MIT notices; follow the notice for the specific checkpoint and source you install.

## Source layout

```text
ctc_prior_transfer/   CTC aligners, comparison encodings, baselines, metrics, and hooks
scripts/              Table export and metric helpers
data/                 Identifier lists, degradation parameters, and checkpoint hashes
results/              Per-image result ledgers used to build the paper tables
tests/                Focused alignment and baseline tests
README.md
LICENSE
requirements.txt
```

## Citation

If you use this implementation, cite the accompanying manuscript and cite the upstream TATT, DPMN, C3-STISR, PARSeq, and recognition-model papers listed in their official repositories.
