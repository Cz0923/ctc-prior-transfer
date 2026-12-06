# Final results behind the manuscript

This directory contains the per-image ledgers and the aggregate tables behind the
final numbers reported in the manuscript:

> Z. Zheng, H. Kong, *Training-Free Text Prior Replacement via CTC Forced
> Alignment for Scene Text Image Super-Resolution*, Pattern Recognition Letters
> (under review).

The earlier `results/` directories (`results/textzoom/`, `results/independent/`)
hold the ledgers of the TATT main experiments that are also used by
`scripts/export_tables.py`.  The final cross-model, validation-selected (T'/T'-last)
and fine-tuning runs were regenerated after those ledgers were released and are
collected here instead of being merged into the older files.

## Aggregate tables (numbers printed in the manuscript)

| File | Manuscript item |
| --- | --- |
| `manuscript_tableS1_cross_model.csv` | Table S1: 8 checkpoints of TATT (incl. T'/T'-last), DPMN, C3-STISR |
| `manuscript_tableS2_independent.csv` | Table S2: 1,034 independent images, L0/L1/L2 |
| `manuscript_tableS3_external_recognizers.csv` | Table S3: PARSeq / ABINet / TRBA / ViTSTR (C3-STISR rows re-run on 2026-12-05 with the final verification pipeline) |
| `manuscript_table3_finetune.csv` | Table 3: training-free alignment versus TATT fine-tuning |
| `aggregates/the final run_partA_placement.csv` | all conditions of the T', T'-last and historical TATT runs (every recognizer, both scopes) |
| `aggregates/the final run_partB_textzoom.csv` | all conditions of the cross-model TextZoom runs |
| `aggregates/the final run_partB_independent.csv` | all conditions of the independent-set runs |
| `aggregates/the final run_partA_finetune.csv` | T' fine-tuning versus training-free alignment (Section 5.4) |
| `aggregates/the final run_tableC3_full_test.csv` | C3-STISR full-test result (69.72 %) |
| `aggregates/the fine-tuning round_finetune_main_metrics.csv` | main-TATT fine-tuning, three seeds (Table 3 rows) |

## Per-image ledgers (raw runs)

* `per_image/tprime/`, `per_image/tprime-last/` — conditions D1, E1, E3, E7, E0
  of the validation-selected checkpoints.  Long format: one row per
  (split, subset, index, method); columns `gt, PARSeq, method, eligible, ASTER,
  MORAN, CRNN, MGP-STR`.
* `per_image/cross_model/` — DPMN-author TATT (CRNN/MORAN versions), DPMN full
  (CRNN/MORAN versions) and C3-STISR TextZoom runs.  Same long format.
* `per_image/cross_model/C3_STISR_donor_recognizers.csv` — the C3-STISR donor
  re-run (ABINet / TRBA / ViTSTR, four evaluators, together with the shared D1
  columns); all four C3-STISR rows of Table S3 use the same 64.50% original-prior
  baseline from this run.
* `per_image/independent/` — TATT, DPMN-author TATT and DPMN full on L0/L1/L2,
  plus C3-STISR and DPMN full in wide format.
* `per_image/finetune_main/G2..G5/` — main-TATT fine-tuning, three seeds each
  (`seed{1234,2026,3407}_per_image.csv`); G2 = uniform, transfer module only,
  G3 = uniform, transfer + prior module, G4 = uniform, entire network,
  G5 = aligned, transfer + prior module.
* `per_image/finetune_tprime/G3,G5/` — T' fine-tuning under the same two
  configurations (Section 5.4: aligned configuration, three-seed mean 66.61 %).

## Scoring conventions

Two conventions appear in the literature and in this repository:

* **Standard TextZoom convention** (TATT main ledgers, Table 1, Table 2,
  Table 3, Section 5.5, PSNR/SSIM): the lower-cased prediction and label are
  compared after keeping only `0-9a-z`; an empty prediction is correct when the
  normalized label is also empty (four test labels are empty after
  normalization).  `scripts/export_tables.py` and the main-TATT fine-tuning
  summary use this convention.
* **Strict convention** (final cross-model, T'/T'-last, independent-set and
  external-recognizer runs behind Tables S1–S3): an empty prediction is always
  wrong.

The two conventions differ on at most three held-out images (≤ 0.06 percentage
points; for the fine-tuning runs ≤ 0.05, i.e. one to two images per seed) and do
not change any conclusion.  `manuscript_tableS1/S2/S3` and the aggregate
tables state the strict values; `manuscript_table3_finetune.csv` states the
standard-convention values.

## Recomputing a table

```python
import csv, re
def norm(s): return re.sub(r'[^0-9a-z]', '', s.lower())
rows = list(csv.DictReader(open('results/final/per_image/cross_model/DPMN_author_TATT_CRNN.csv', encoding='utf-8-sig')))
rows = [r for r in rows if r['method'] == 'E3']          # aligned prior (0/1 encoding)
correct = sum(1 for r in rows if norm(r['ASTER']) == norm(r['gt']) and norm(r['ASTER']))
print(correct, len(rows), 100.0 * correct / len(rows))
```

Dev images (`data/dev900.csv`) are removed when a held-out scope is reported.
