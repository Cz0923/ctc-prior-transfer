#!/usr/bin/env python3
"""Rebuild the paper tables from the saved per-image result ledgers."""
import argparse
import csv
import json
import math
import re
from pathlib import Path

import numpy as np

EXAMINERS = ("ASTER", "MORAN", "CRNN", "MGP-STR")
DEV_SOURCE = "dev/per_image_dev.csv"
BOOTSTRAPS = 10000
SEED = 1234
_NON_ALNUM = re.compile(r"[^0-9a-z]")


def normalize_text(value):
    """Apply the paper's scoring rule: lowercase, then keep only 0-9a-z."""
    return _NON_ALNUM.sub("", str(value or "").lower())


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("\n", encoding="utf-8")
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def mean_ci(values, seed=SEED):
    x = np.asarray(values, dtype=np.float64)
    n = len(x)
    if not n:
        return {"N": 0, "mean": None, "lower": None, "upper": None, "ci_method": "no observations"}
    rng = np.random.default_rng(seed)
    unique, counts = np.unique(x, return_counts=True)
    if len(unique) == 2 and set(unique.tolist()).issubset({0.0, 1.0}):
        probability = float(counts[np.where(unique == 1.0)[0][0]]) / n
        boot = rng.binomial(n, probability, size=BOOTSTRAPS).astype(np.float64) / n
        method = "nonparametric bootstrap, 10000 resamples"
    elif len(unique) <= 3 and set(unique.tolist()).issubset({-1.0, 0.0, 1.0}):
        probabilities = counts.astype(np.float64) / n
        sampled = rng.multinomial(n, probabilities, size=BOOTSTRAPS)
        boot = sampled @ unique.astype(np.float64) / n
        method = "paired nonparametric bootstrap, 10000 resamples"
    else:
        # Continuous image-quality metrics are summarized with a normal CI;
        # Only the aggregate batch mean was retained, not batch-level values.
        standard_error = float(x.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
        center = float(x.mean())
        boot = np.asarray([center - 1.959963984540054 * standard_error,
                           center + 1.959963984540054 * standard_error])
        method = "normal approximation from per-image sample standard error"
    return {"N": n, "mean": float(x.mean()),
            "lower": float(np.percentile(boot, 2.5)),
            "upper": float(np.percentile(boot, 97.5)), "ci_method": method}


def accuracy(rows, pred_col, gt_col="gt", valid_col=None, seed=SEED):
    # An empty decoded string is a real prediction failure. Keep that image in N.
    selected = [r for r in rows
                if not valid_col or r.get(valid_col, "1").strip() not in ("0", "False", "false")]
    correct = [normalize_text(r.get(pred_col, "")) == normalize_text(r.get(gt_col, ""))
               for r in selected]
    stats = mean_ci(correct, seed)
    return {"N": stats["N"], "correct": int(sum(correct)),
            "accuracy_percent": stats["mean"] * 100 if stats["mean"] is not None else None,
            "ci95_lower_percent": stats["lower"] * 100 if stats["lower"] is not None else None,
            "ci95_upper_percent": stats["upper"] * 100 if stats["upper"] is not None else None,
            "ci_method": stats["ci_method"],
            "rows": selected, "correct_flags": correct}


def paired(left_rows, left_col, right_rows, right_col, gt_col="gt", seed=SEED,
           left_valid=None, right_valid=None):
    def row_key(r):
        return (r.get("dataset", ""), r.get("subset", r.get("level", "")), int(r["index"]))
    right = {row_key(r): r for r in right_rows}
    diffs = []
    for row in left_rows:
        if left_valid and row.get(left_valid, "1").strip() in ("0", "False", "false"):
            continue
        other = right.get(row_key(row))
        if other is None:
            continue
        if right_valid and other.get(right_valid, "1").strip() in ("0", "False", "false"):
            continue
        gt = normalize_text(row.get(gt_col, ""))
        left_pred = normalize_text(row.get(left_col, ""))
        right_pred = normalize_text(other.get(right_col, ""))
        left_correct = left_pred == gt
        right_correct = right_pred == gt
        diffs.append(float(left_correct) - float(right_correct))
    stats = mean_ci(diffs, seed)
    return {"paired_N": stats["N"], "delta_pp": stats["mean"] * 100 if stats["mean"] is not None else None,
            "delta_ci95_lower_pp": stats["lower"] * 100 if stats["lower"] is not None else None,
            "delta_ci95_upper_pp": stats["upper"] * 100 if stats["upper"] is not None else None,
            "ci_method": stats["ci_method"]}


def dev_keys(root):
    rows = read_csv(root / DEV_SOURCE)
    return {(r.get("subset", r.get("level", "")), int(r["index"])) for r in rows}


def heldout(rows, excluded):
    return [r for r in rows if (r.get("subset", r.get("level", "")), int(r["index"])) not in excluded]


def main_table(root, output, excluded):
    source = "textzoom/tatt/tatt_per_image.csv"
    rows = heldout(read_csv(root / source), excluded)
    conditions = {
        "Bicubic": ("Bicubic", "valid_Bicubic"),
        "D1": ("D1_TATT_LR", "valid_D1_TATT_LR"),
        "E1": ("E1_uniform_blank", "valid_E1_uniform_blank"),
        "E3": ("E3_same_image_CTC", "valid_E3_same_image_CTC"),
        "E0": ("E0_GT_same_image_CTC", "valid_E0_GT_same_image_CTC"),
    }
    out = []
    condition_acc = {}
    for condition, (prefix, valid) in conditions.items():
        condition_acc[condition] = {}
        for examiner in EXAMINERS:
            col = prefix + "_" + examiner
            stats = accuracy(rows, col, valid_col=valid)
            condition_acc[condition][examiner] = stats
            out.append({"row_type": "read_accuracy", "condition": condition, "examiner": examiner,
                        **{k: stats[k] for k in ("N", "correct", "accuracy_percent", "ci95_lower_percent", "ci95_upper_percent")},
                        "ci_method": stats["ci_method"],
                        "source_file": source})
    for examiner in EXAMINERS:
        diff = paired(rows, "E3_same_image_CTC_" + examiner, rows, "D1_TATT_LR_" + examiner,
                      left_valid="valid_E3_same_image_CTC", right_valid="valid_D1_TATT_LR")
        out.append({"row_type": "paired_difference", "condition": "E3-D1", "examiner": examiner,
                    "N": diff["paired_N"], "delta_pp": diff["delta_pp"],
                    "ci95_lower_pp": diff["delta_ci95_lower_pp"],
                    "ci95_upper_pp": diff["delta_ci95_upper_pp"],
                    "ci_method": diff["ci_method"],
                    "source_file": source})
    quality_source = "textzoom/tatt/quality_per_image.csv"
    quality_rows = read_csv(root / quality_source)
    quality_metrics = read_json(root / "textzoom/tatt/quality_metrics.json")
    for condition, prefix in (("D1", "D1_TATT_LR"), ("E3", "E3_same_image_CTC"), ("Bicubic", "Bicubic")):
        for metric in ("psnr", "ssim"):
            vals = [float(r[prefix + "_" + metric]) for r in quality_rows if r.get(prefix + "_" + metric, "").strip()]
            stats = mean_ci(vals)
            out.append({"row_type": "quality_per_image", "condition": condition, "metric": metric.upper(),
                        "aggregation": "per_image_mean", "N": stats["N"], "value": stats["mean"],
                        "ci95_lower": stats["lower"], "ci95_upper": stats["upper"],
                        "ci_method": stats["ci_method"],
                        "source_file": quality_source})
            full = quality_metrics["conditions"].get(condition, quality_metrics.get(condition)) if "conditions" in quality_metrics else quality_metrics.get(condition)
            if full is None:
                full = quality_metrics.get({"D1": "D1_TATT_LR", "E3": "E3_same_image_CTC", "Bicubic": "Bicubic"}[condition], {})
            key = "TATT_original_batch_mean_" + metric
            if metric == "psnr":
                key = "TATT_original_batch_mean_psnr"
            else:
                key = "TATT_original_batch_mean_ssim"
            # Only the aggregate batch mean was retained, not per-batch values.
            source_key = {"D1": "D1_TATT_LR", "E3": "E3_same_image_CTC", "Bicubic": "Bicubic"}[condition]
            batch = quality_metrics.get(source_key, {})
            value = batch.get(key)
            out.append({"row_type": "quality_batch_mean", "condition": condition, "metric": metric.upper(),
                        "aggregation": "arithmetic_mean_of_batches", "N": batch.get("batches"), "value": value,
                        "ci95_lower": "", "ci95_upper": "", "ci_status": "raw batch values not retained",
                        "source_file": "textzoom/tatt/quality_metrics.json"})
    write_csv(output, out)


def mechanism_table(root, output, excluded):
    source = "textzoom/tatt/tatt_per_image.csv"
    rows = heldout(read_csv(root / source), excluded)
    conditions = ["E4_TATT_argmax_onehot", "E1_uniform_blank", "E2_uniform_zero", "E5_equal_segments",
                  "E3_same_image_CTC", "E6_right_k1", "E6_right_k2", "E6_right_k3",
                  "E7_other_image_path", "E8_CTC_posterior", "E9_blank_redistribution", "E0_GT_same_image_CTC"]
    out = []
    for condition in conditions:
        valid_condition = "valid_" + condition
        for examiner in EXAMINERS:
            col = condition + "_" + examiner
            stat = accuracy(rows, col, valid_col=valid_condition)
            d1_col = "D1_TATT_LR_" + examiner
            delta_d1 = paired(rows, col, rows, d1_col,
                              left_valid=valid_condition, right_valid="valid_D1_TATT_LR")
            e3_col = "E3_same_image_CTC_" + examiner
            e3_delta = paired(rows, e3_col, rows, col,
                              left_valid="valid_E3_same_image_CTC", right_valid=valid_condition)
            out.append({"condition": condition, "examiner": examiner,
                        **{k: stat[k] for k in ("N", "correct", "accuracy_percent", "ci95_lower_percent", "ci95_upper_percent")},
                        "delta_vs_D1_pp": delta_d1["delta_pp"], "D1_paired_N": delta_d1["paired_N"],
                        "delta_vs_D1_ci95_lower_pp": delta_d1["delta_ci95_lower_pp"],
                        "delta_vs_D1_ci95_upper_pp": delta_d1["delta_ci95_upper_pp"],
                        "delta_vs_D1_ci_method": delta_d1["ci_method"],
                        "E3_minus_condition_pp": e3_delta["delta_pp"], "E3_paired_N": e3_delta["paired_N"],
                        "E3_minus_condition_ci95_lower_pp": e3_delta["delta_ci95_lower_pp"],
                        "E3_minus_condition_ci95_upper_pp": e3_delta["delta_ci95_upper_pp"],
                        "E3_minus_condition_ci_method": e3_delta["ci_method"],
                        "accuracy_ci_method": stat["ci_method"],
                        "source_file": source})
    write_csv(output, out)


def baseline_table(root, output, excluded):
    source = "textzoom/baselines/per_image_baselines.csv"
    rows = heldout(read_csv(root / source), excluded)
    groups = {
        "all_heldout": lambda r: True,
        "s_n_equals_s_p": lambda r: normalize_text(r["s_n"]) == normalize_text(r["s_p"]),
        "same_length_different_text": lambda r: len(normalize_text(r["s_n"])) == len(normalize_text(r["s_p"])) and normalize_text(r["s_n"]) != normalize_text(r["s_p"]),
        "different_length": lambda r: len(normalize_text(r["s_n"])) != len(normalize_text(r["s_p"])),
    }
    methods = {"D1": "D1_TATT_LR", "E1": "E1_uniform_blank", "E3": "E3_same_image_CTC", "A": "A", "B": "B"}
    out = []
    for group, selector in groups.items():
        selected = [r for r in rows if selector(r)]
        for method, prefix in methods.items():
            for examiner in EXAMINERS:
                stats = accuracy(selected, prefix + "_" + examiner)
                out.append({"subset": group, "method": method, "examiner": examiner,
                            **{k: stats[k] for k in ("N", "correct", "accuracy_percent", "ci95_lower_percent", "ci95_upper_percent")},
                            "ci_method": stats["ci_method"],
                            "source_file": source})
        for baseline in ("A", "B"):
            for examiner in EXAMINERS:
                diff = paired(selected, "E3_same_image_CTC_" + examiner,
                              selected, baseline + "_" + examiner)
                out.append({"subset": group, "method": "E3-" + baseline, "examiner": examiner,
                            **diff, "source_file": source})
    write_csv(output, out)


def baseline_fallback_table(root, output, excluded):
    source = "textzoom/baselines/per_image_baselines.csv"
    rows = heldout(read_csv(root / source), excluded)
    length_diff = [r for r in rows if len(normalize_text(r["s_n"])) != len(normalize_text(r["s_p"]))]
    out = []
    fallback_groups = {
        "B_no_fallback": [r for r in length_diff if not r.get("B_fallback", "").strip()],
        "B_fallback": [r for r in length_diff if r.get("B_fallback", "").strip()],
    }
    for group, selected in fallback_groups.items():
        for examiner in EXAMINERS:
            for method, col in (("B", "B_" + examiner), ("E3", "E3_same_image_CTC_" + examiner)):
                stats = accuracy(selected, col)
                out.append({"row_type": "accuracy", "subset": "different_length", "B_fallback_group": group,
                            "method": method, "examiner": examiner,
                            **{k: stats[k] for k in ("N", "correct", "accuracy_percent", "ci95_lower_percent", "ci95_upper_percent")},
                            "ci_method": stats["ci_method"], "source_file": source})
            diff = paired(selected, "E3_same_image_CTC_" + examiner, selected, "B_" + examiner)
            out.append({"row_type": "paired_difference", "subset": "different_length", "B_fallback_group": group,
                        "method": "E3-B", "examiner": examiner,
                        "N": diff["paired_N"], "delta_pp": diff["delta_pp"],
                        "ci95_lower_pp": diff["delta_ci95_lower_pp"],
                        "ci95_upper_pp": diff["delta_ci95_upper_pp"], "ci_method": diff["ci_method"],
                        "source_file": source})
    a_fallback = sum(bool(r.get("A_fallback", "").strip()) for r in length_diff)
    out.append({"row_type": "fallback_count", "subset": "different_length", "B_fallback_group": "all",
                "method": "A", "examiner": "", "N": len(length_diff), "A_fallback_count": a_fallback,
                "A_fallback_percent": 100.0 * a_fallback / len(length_diff) if length_diff else None,
                "A_all_fallback": int(a_fallback == len(length_diff)),
                "ci_status": "not applicable: deterministic coverage count", "source_file": source})
    write_csv(output, out)


def shift_common_table(root, output, excluded):
    source = "textzoom/tatt/tatt_per_image.csv"
    rows = heldout(read_csv(root / source), excluded)
    shift_flags = ["valid_E6_right_k1", "valid_E6_right_k2", "valid_E6_right_k3"]
    base_flags = shift_flags + ["valid_D1_TATT_LR", "valid_E3_same_image_CTC"]
    subset_specs = [("k1_k2_k3_common", base_flags, ["D1", "E3", "k1", "k2", "k3"]),
                    ("k1_k2_k3_E7_common", base_flags + ["valid_E7_other_image_path"],
                     ["D1", "E3", "k1", "k2", "k3", "E7"])]
    columns = {"D1": "D1_TATT_LR", "E3": "E3_same_image_CTC",
               "k1": "E6_right_k1", "k2": "E6_right_k2", "k3": "E6_right_k3",
               "E7": "E7_other_image_path"}
    out = []
    for subset_name, flags, conditions in subset_specs:
        for examiner in EXAMINERS:
            common = [r for r in rows
                      if all(r.get(flag, "0").strip() not in ("0", "False", "false") for flag in flags)]
            for condition in conditions:
                col = columns[condition] + "_" + examiner
                stats = accuracy(common, col)
                out.append({"row_type": "accuracy", "common_subset": subset_name, "condition": condition,
                            "examiner": examiner,
                            **{k: stats[k] for k in ("N", "correct", "accuracy_percent", "ci95_lower_percent", "ci95_upper_percent")},
                            "ci_method": stats["ci_method"], "source_file": source})
                if condition != "D1":
                    diff = paired(common, col, common, columns["D1"] + "_" + examiner)
                    out.append({"row_type": "paired_difference", "common_subset": subset_name,
                                "condition": condition + "-D1", "examiner": examiner,
                                "N": diff["paired_N"], "delta_pp": diff["delta_pp"],
                                "ci95_lower_pp": diff["delta_ci95_lower_pp"],
                                "ci95_upper_pp": diff["delta_ci95_upper_pp"],
                                "ci_method": diff["ci_method"], "source_file": source})
    write_csv(output, out)


def independent_by_source_table(root, output):
    source = "independent/per_image_TATT_DPMN_author.csv"
    rows = read_csv(root / source)
    source_names = {"IIIT5k": "IIIT5k", "SVT": "SVT", "SVTP": "SVTP",
                    "IC15_1811": "IC15", "CUTE80": "CUTE80"}
    out = []
    for level in ("L0", "L1", "L2"):
        for dataset in ("IIIT5k", "SVT", "SVTP", "IC15_1811", "CUTE80"):
            selected = [r for r in rows if r.get("level") == level and r.get("dataset") == dataset]
            for examiner in EXAMINERS:
                for condition, prefix in (("D1", "TATT_D1"), ("E3", "TATT_E3"), ("Bicubic", "Bicubic")):
                    stats = accuracy(selected, prefix + "_" + examiner)
                    out.append({"source_dataset": source_names[dataset], "level": level,
                                "condition": condition, "examiner": examiner,
                                **{k: stats[k] for k in ("N", "correct", "accuracy_percent", "ci95_lower_percent", "ci95_upper_percent")},
                                "ci_method": stats["ci_method"], "source_file": source})
    write_csv(output, out)


def _reindex(rows):
    return {(r.get("subset", r.get("level", "")), int(r["index"])): r for r in rows}


def cross_model_table(root, output, excluded):
    source_map = {
        "TATT": ("textzoom/tatt/tatt_per_image.csv", "D1_TATT_LR", "E3_same_image_CTC", "Bicubic"),
        "C3-STISR": ("textzoom/c3stisr/per_image_C3_TextZoom.csv", "D1", "E3", "Bicubic"),
        "DPMN-author-TATT-CRNN": ("textzoom/dpmn_author/per_image_CRNN_test_minus_dev.csv", "D1", "E3", None),
        "DPMN-author-TATT-MORAN": ("textzoom/dpmn_author/per_image_MORAN_test_minus_dev.csv", "D1", "E3", None),
    }
    loaded = {name: read_csv(root / spec[0]) for name, spec in source_map.items()}
    # DPMN full outputs were saved as paired condition ledgers.
    for branch in ("CRNN", "MORAN"):
        d1_path = "textzoom/dpmn_full/per_image_%s_D1.csv" % branch
        e3_path = "textzoom/dpmn_full/per_image_%s_E3.csv" % branch
        d1_rows, e3_rows = read_csv(root / d1_path), read_csv(root / e3_path)
        right = _reindex(e3_rows)
        merged = []
        for d1 in d1_rows:
            key = (d1["subset"], int(d1["index"]))
            e3 = right.get(key, {})
            merged.append({**d1, **{"E3_" + rec: e3.get(rec, "") for rec in EXAMINERS},
                           **{"D1_" + rec: d1.get(rec, "") for rec in EXAMINERS}})
        name = "DPMN-full-%s" % branch
        source_map[name] = (d1_path + "; " + e3_path, "D1", "E3", None)
        loaded[name] = merged
    papers = read_json(root / "textzoom/dpmn_author/paper_reported_gaps.json").get("records", [])
    paper_rows = {(r.get("model"), r.get("examiner")): r for r in papers
                  if r.get("metric") == "absolute_paper_difference_pp" and r.get("condition") == "D1" and r.get("scope") == "full"}
    out = []
    for model, (source, d1_prefix, e3_prefix, bicubic_prefix) in source_map.items():
        rows = heldout(loaded[model], excluded)
        for examiner in EXAMINERS:
            d1_col, e3_col = d1_prefix + "_" + examiner, e3_prefix + "_" + examiner
            for condition, col in (("D1", d1_col), ("E3", e3_col)):
                stats = accuracy(rows, col)
                out.append({"model_weight": model, "condition": condition, "examiner": examiner,
                            **{k: stats[k] for k in ("N", "correct", "accuracy_percent", "ci95_lower_percent", "ci95_upper_percent")},
                            "ci_method": stats["ci_method"],
                            "source_file": source})
            diff = paired(rows, e3_col, rows, d1_col)
            out.append({"model_weight": model, "condition": "E3-D1", "examiner": examiner,
                        **diff, "source_file": source})
            if bicubic_prefix:
                stats = accuracy(rows, bicubic_prefix + "_" + examiner)
                out.append({"model_weight": model, "condition": "Bicubic", "examiner": examiner,
                            **{k: stats[k] for k in ("N", "correct", "accuracy_percent", "ci95_lower_percent", "ci95_upper_percent")},
                            "ci_method": stats["ci_method"],
                            "source_file": source})
            p = paper_rows.get((model, examiner))
            out.append({"model_weight": model, "condition": "paper_gap", "examiner": examiner,
                        "absolute_paper_difference_pp": p.get("value") if p else "",
                        "paper_reference_source": p.get("source") if p else "",
                        "paper_gap_status": "ledger value" if p else "not reported",
                        "N": p.get("N", "") if p else "", "ci95_lower": "", "ci95_upper": "",
                        "ci_status": "paper gap stored as a point estimate only" if p else "not reported",
                        "source_file": p.get("source") if p else source})
    write_csv(output, out)


def recognizers_table(root, output, excluded):
    lowres_source = "textzoom/donor_recognizers/lowres_predictions.csv"
    lowres = _reindex(heldout(read_csv(root / lowres_source), excluded))
    tatt_rows = heldout(read_csv(root / "textzoom/donor_recognizers/tatt_per_image_predictions.csv"), excluded)
    c3_rows = heldout(read_csv(root / "textzoom/donor_recognizers/c3stisr_per_image_predictions.csv"), excluded)
    parseq_rows = heldout(read_csv(root / "textzoom/tatt/tatt_per_image.csv"), excluded)
    parseq = _reindex(parseq_rows)
    out = []
    for recognizer in ("PARSeq", "TRBA", "ViTSTR", "ABINet"):
        low_col = "PARSeq_LR" if recognizer == "PARSeq" else recognizer
        low_rows = parseq if recognizer == "PARSeq" else lowres
        fake = [{**row, "_low": row.get(low_col, "")} for row in low_rows.values()]
        stats = accuracy(fake, "_low")
        out.append({"row_type": "low_resolution_accuracy", "prompt_recognizer": recognizer,
                    "N": stats["N"], "correct": stats["correct"], "accuracy_percent": stats["accuracy_percent"],
                    "ci95_lower_percent": stats["ci95_lower_percent"], "ci95_upper_percent": stats["ci95_upper_percent"],
                    "ci_method": stats["ci_method"],
                    "source_file": "textzoom/tatt/tatt_per_image.csv" if recognizer == "PARSeq" else lowres_source})
        for sr_model, rows, source in (("TATT", tatt_rows, "textzoom/donor_recognizers/tatt_per_image_predictions.csv"),
                                       ("C3-STISR", c3_rows, "textzoom/donor_recognizers/c3stisr_per_image_predictions.csv")):
            for condition in (("D1",) if recognizer == "PARSeq" else ("E1", "E3")):
                prefix = "D1" if condition == "D1" else recognizer + "_" + condition
                for examiner in ("ASTER", "MORAN", "CRNN"):
                    stats = accuracy(rows, prefix + "_" + examiner)
                    out.append({"row_type": "sr_accuracy", "prompt_recognizer": recognizer,
                                "sr_model": sr_model, "condition": condition, "examiner": examiner,
                                **{k: stats[k] for k in ("N", "correct", "accuracy_percent", "ci95_lower_percent", "ci95_upper_percent")},
                                "ci_method": stats["ci_method"],
                                "source_file": source})
            if recognizer != "PARSeq":
                for examiner in ("ASTER", "MORAN", "CRNN"):
                    e3_col, d1_col = recognizer + "_E3_" + examiner, "D1_" + examiner
                    diff = paired(rows, e3_col, rows, d1_col)
                    out.append({"row_type": "paired_difference", "prompt_recognizer": recognizer,
                                "sr_model": sr_model, "condition": "E3-D1", "examiner": examiner,
                                **diff, "source_file": source})
    write_csv(output, out)


def independent_table(root, output):
    source_specs = [
        ("TATT", "independent/per_image_TATT_DPMN_author.csv", "TATT_D1", "TATT_E3", "Bicubic"),
        ("C3-STISR", "independent/per_image_C3_Independent.csv", "D1", "E3", "Bicubic"),
        ("DPMN-author-TATT-CRNN", "independent/per_image_TATT_DPMN_author.csv", "DPMN-CRNN_D1", "DPMN-CRNN_E3", "Bicubic"),
        ("DPMN-author-TATT-MORAN", "independent/per_image_TATT_DPMN_author.csv", "DPMN-MORAN_D1", "DPMN-MORAN_E3", "Bicubic"),
    ]
    full_dpmn = {}
    for branch in ("CRNN", "MORAN"):
        full_dpmn[branch] = read_csv(root / ("independent/per_image_DPMN_full.csv"))
    loaded = {name: read_csv(root / source) for name, source, *_ in source_specs}
    for branch, rows in full_dpmn.items():
        loaded["DPMN-full-" + branch] = rows
        source_specs.append(("DPMN-full-" + branch, "independent/per_image_DPMN_full.csv",
                             branch + "_D1", branch + "_E3", "Bicubic"))
    out = []
    for name, source, d1_prefix, e3_prefix, bicubic_prefix in source_specs:
        rows = loaded[name]
        for level in ("L0", "L1", "L2"):
            level_rows = [r for r in rows if r.get("level") == level]
            for examiner in EXAMINERS:
                for condition, prefix in (("D1", d1_prefix), ("E3", e3_prefix), ("Bicubic", bicubic_prefix)):
                    col = prefix + "_" + examiner
                    stats = accuracy(level_rows, col)
                    out.append({"model": name, "level": level, "condition": condition,
                                "examiner": examiner,
                                **{k: stats[k] for k in ("N", "correct", "accuracy_percent", "ci95_lower_percent", "ci95_upper_percent")},
                                "ci_method": stats["ci_method"],
                                "source_file": source})
                diff = paired(level_rows, e3_prefix + "_" + examiner,
                              level_rows, d1_prefix + "_" + examiner)
                out.append({"model": name, "level": level, "condition": "E3-D1", "examiner": examiner,
                            **diff, "source_file": source})
    write_csv(output, out)


def error_propagation_table(root, output, excluded):
    source = "textzoom/tatt/tatt_per_image.csv"
    rows = heldout(read_csv(root / source), excluded)
    # The group split compares normalized strings. Recognition accuracy below
    # still treats every empty decoded SR prediction as incorrect.
    groups = {"PARSeq_correct": [r for r in rows if normalize_text(r["PARSeq_LR"]) == normalize_text(r["gt"])],
              "PARSeq_wrong": [r for r in rows if normalize_text(r["PARSeq_LR"]) != normalize_text(r["gt"])]}
    out = []
    for group, selected in groups.items():
        for condition, prefix in (("D1", "D1_TATT_LR"), ("E3", "E3_same_image_CTC")):
            valid_col = "valid_D1_TATT_LR" if condition == "D1" else "valid_E3_same_image_CTC"
            for examiner in EXAMINERS:
                stats = accuracy(selected, prefix + "_" + examiner, valid_col=valid_col)
                out.append({"row_type": "read_accuracy", "parseq_group": group, "condition": condition,
                            "examiner": examiner,
                            **{k: stats[k] for k in ("N", "correct", "accuracy_percent", "ci95_lower_percent", "ci95_upper_percent")},
                            "ci_method": stats["ci_method"],
                            "source_file": source})
    wrong = groups["PARSeq_wrong"]
    for condition, prefix in (("D1", "D1_TATT_LR"), ("E3", "E3_same_image_CTC")):
        valid_col = "valid_D1_TATT_LR" if condition == "D1" else "valid_E3_same_image_CTC"
        for examiner in EXAMINERS:
            col = prefix + "_" + examiner
            # Apply the same normalized string identity used by the paper's OCR
            # scoring rule, while still excluding empty outputs from literal-copy
            # matches.
            matching = [bool(normalize_text(r.get(col, "")))
                        and normalize_text(r.get(col, "")) == normalize_text(r["PARSeq_LR"])
                        for r in wrong
                        if r.get(valid_col, "1").strip() not in ("0", "False", "false")]
            stats = mean_ci(matching)
            out.append({"row_type": "wrong_word_propagation", "parseq_group": "PARSeq_wrong",
                        "condition": condition, "examiner": examiner, "N": stats["N"],
                        "fraction_read_as_parseq_wrong_percent": stats["mean"] * 100 if stats["mean"] is not None else None,
                        "ci95_lower_percent": stats["lower"] * 100 if stats["lower"] is not None else None,
                        "ci95_upper_percent": stats["upper"] * 100 if stats["upper"] is not None else None,
                            "ci_method": stats["ci_method"],
                        "source_file": source})
    write_csv(output, out)


def runtime_table(root, output):
    source = "runtime/cost_benchmark.json"
    data = read_json(root / source)
    out = []
    def descend(value, keys=()):
        if isinstance(value, dict):
            for key, item in value.items():
                yield from descend(item, keys + (str(key),))
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            yield keys, value
    for keys, value in descend(data):
        if len(keys) >= 2 or keys == ("input_read_and_collate_seconds",):
            metric = keys[-1]
            measurement = "/".join(keys[:-1]) if len(keys) >= 2 else "input_pipeline"
            if measurement.endswith("batch1"):
                n = data.get("batch1_images", "")
            elif measurement.endswith("batch64"):
                n = 64
            elif measurement == "input_pipeline":
                n = data.get("input_images", "")
            else:
                n = ""
            if measurement.endswith("batch1"):
                setting = "64-image benchmark; inference batch size 1"
            elif measurement.endswith("batch64"):
                setting = "64-image benchmark; inference batch size 64"
            else:
                setting = "64-image input pipeline benchmark"
            out.append({"measurement": measurement, "metric": metric, "value": value,
                        "N": n, "ci95_lower": "", "ci95_upper": "",
                        "ci_status": "only aggregate measurement retained",
                        "ci_method": "unavailable: raw repeated timings were not retained",
                        "setting": setting + "; hardware details unavailable in source benchmark record",
                        "source_file": source})
    write_csv(output, out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--output", default="")
    args = parser.parse_args()
    root = Path(args.results_root)
    output = Path(args.output) if args.output else root.parent / "paper_assets"
    excluded = dev_keys(root)
    builders = {
        "main_tatt.csv": lambda p: main_table(root, p, excluded),
        "mechanism.csv": lambda p: mechanism_table(root, p, excluded),
        "baselines.csv": lambda p: baseline_table(root, p, excluded),
        "baselines_by_fallback.csv": lambda p: baseline_fallback_table(root, p, excluded),
        "shift_common_subset.csv": lambda p: shift_common_table(root, p, excluded),
        "independent_by_source.csv": lambda p: independent_by_source_table(root, p),
        "cross_model.csv": lambda p: cross_model_table(root, p, excluded),
        "recognizers.csv": lambda p: recognizers_table(root, p, excluded),
        "independent.csv": lambda p: independent_table(root, p),
        "error_propagation.csv": lambda p: error_propagation_table(root, p, excluded),
        "runtime.csv": lambda p: runtime_table(root, p),
    }
    for name, build in builders.items():
        build(output / name)
        print("wrote", output / name)


if __name__ == "__main__":
    main()
