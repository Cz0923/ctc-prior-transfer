#!/usr/bin/env python3
"""Build accuracy and paired-difference CSVs from per-image predictions."""
import argparse
import csv
from pathlib import Path

from ctc_prior_transfer.eval.metrics import accuracy_ci, paired_bootstrap


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--ground-truth", default="gt")
    parser.add_argument("--condition", action="append", required=True,
                        help="CONDITION=prediction-column; repeat for each condition")
    parser.add_argument("--output", required=True)
    parser.add_argument("--source-label", default="per-image prediction CSV")
    args = parser.parse_args()
    with Path(args.input).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    conditions = dict(item.split("=", 1) for item in args.condition)
    summaries = {}
    for condition, column in conditions.items():
        correct = [row[column].strip().lower() == row[args.ground_truth].strip().lower()
                   for row in rows if row.get(column, "").strip()]
        summaries[condition] = correct
    output = []
    for condition, correct in summaries.items():
        stats = accuracy_ci(correct)
        output.append({"row_type": "accuracy", "condition": condition, "N": stats["N"],
                       "value_pp": stats["accuracy_percent"],
                       "ci95_lower_pp": stats["ci95_lower_percent"],
                       "ci95_upper_pp": stats["ci95_upper_percent"],
                       "source_file": args.source_label})
    for left, left_values in summaries.items():
        for right, right_values in summaries.items():
            if left >= right or len(left_values) != len(right_values):
                continue
            stats = paired_bootstrap(left_values, right_values)
            output.append({"row_type": "paired_difference", "condition": left + "-" + right,
                           "N": stats["N"], "value_pp": stats["delta_pp"],
                           "ci95_lower_pp": stats["ci95_lower_pp"],
                           "ci95_upper_pp": stats["ci95_upper_pp"],
                           "source_file": args.source_label})
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["row_type", "condition", "N", "value_pp",
                                                    "ci95_lower_pp", "ci95_upper_pp", "source_file"])
        writer.writeheader()
        writer.writerows(output)


if __name__ == "__main__":
    main()
