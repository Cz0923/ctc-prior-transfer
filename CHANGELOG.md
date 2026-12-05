# Changelog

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
- Added `data/weights_phase27_tprime.csv` with the SHA256 digests of the T'/T'-last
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
