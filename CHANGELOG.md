# Changelog

## 2026-12-05 (second update) — C3-STISR donor rows re-run

- Re-ran the ABINet / TRBA / ViTSTR rows of Supplementary Table S3 with the final
  the final C3-STISR verification pipeline (same cached donor prompts, four evaluators).  The
  three rows and the PARSeq row now share one original-prior baseline (64.50% on
  the 3,473 held-out images), removing the 64.50 vs 64.47 inconsistency that came
  from mixing two earlier C3-STISR inference runs.
- New held-out ASTER results: ABINet 68.79% (+4.29, 95% CI [3.40, 5.21]), TRBA
  68.33% (+3.83, [2.97, 4.75]), ViTSTR 68.47% (+3.97, [3.08, 4.90]); all CI
  lower bounds are positive.
- Added `results/final/per_image/cross_model/C3_STISR_donor_recognizers.csv` and
  `results/final/aggregates/c3_donor_rerun_metrics.json`; updated
  `results/final/manuscript_tableS3_external_recognizers.csv`.

## 2026-12-05 — final results sync (manuscript tables)

- Added `results/final/` with the per-image ledgers and aggregate tables behind the
  final numbers of the manuscript:
  - Supplementary Table S1 (8 checkpoints incl. T'/T'-last),
  - Supplementary Table S2 (independent set, L0/L1/L2),
  - Supplementary Table S3 (four external recognizers),
  - Table 3 (TATT fine-tuning) and Section 5.4 (T' robustness, 67.73 vs 66.61).
- Added per-image ledgers of the final runs that post-date the first release:
  T'/T'-last inference, the corrected DPMN and C3-STISR runs, the independent-set
  runs, and the fine-tuning runs (main TATT and T').
- Added `data/weights_tprime.csv` with the SHA256 digests of the T'/T'-last
  checkpoints (trained in this work, not distributed) and appended them to
  `data/weights.sha256`.
- Updated `results/runtime/` with the repeated timing benchmark behind the
  manuscript's 19.2 ms / 35.5 ms / 0.8 ms numbers; the earlier single-run
  benchmark is kept as `cost_benchmark_single_run_2026-11-07.json`.
- Documented the two scoring conventions (empty prediction handling) in the README
  and in `results/final/README.md`.
- Added `.gitignore`; refreshed `README.md` (manuscript reference, table mapping,
  condition-code ↔ manuscript-label map, citation block).

No changes were made to the released code (`ctc_prior_transfer/`, `scripts/`,
`tests/`), the original TATT main ledgers, the dev-split list, the independent-set
selection/degradation parameters, or the third-party license notes.
