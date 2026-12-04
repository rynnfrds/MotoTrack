#!/usr/bin/env python
"""Group K-Fold Cross-Validation for MotoTrack verdict calibration & detector comparison.

Why group CV instead of a random per-frame split?
Adjacent frames from the same ride share identical roads, lighting and nearby
vehicles. Splitting frames randomly leaks temporal context between train and
test and inflates accuracy. Grouping folds by ``video_id`` (or by ``video`` clip
when no manifest is supplied) keeps every ride whole inside a single fold.

Each fold:
  1. Fits ``(safe_ratio, tight_ratio)`` on the training rides only, maximising
     3-class accuracy while enforcing ``unsafe_safe == 0`` (never calling a
     human-labelled BLOCKED frame SAFE). Plateau ties prefer the shipped anchor
     ``(1.8, 0.4)``.
  2. Evaluates both the fold-fitted thresholds and the shipped fixed thresholds
     on the held-out test rides using production ``verdict.decide()`` rules,
     including ``UNKNOWN`` handling when detections collapse.

Usage:
    python scripts/cross_validate.py --gold data/gold/motor_gold.csv
    python scripts/cross_validate.py --gold data/gold/motor_gold.csv --folds 5 --json out/cv_report.json
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
from dataclasses import dataclass

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from mototrack import config  # noqa: E402
from mototrack.detectors import build_detector  # noqa: E402
from mototrack.evaluate import ConfusionMatrix, VALID_LABELS, _frame_at, fmt_pct, load_gold  # noqa: E402
from mototrack.geometry import CorridorGap, compute_gap, corridor_center_covered  # noqa: E402
from mototrack.verdict import decide  # noqa: E402

SAFE = config.VERDICT_SAFE
TIGHT = config.VERDICT_TIGHT
BLOCKED = config.VERDICT_BLOCKED
UNKNOWN = config.VERDICT_UNKNOWN


@dataclass(frozen=True)
class MeasuredFrame:
    """Cached per-frame detector geometry so CV folds sweep without re-inferring."""

    video: str
    frame: int
    group: str
    truth: str
    gap: CorridorGap
    detection_count: int
    center_covered: bool


def _norm_path(path: str) -> str:
    return os.path.normcase(os.path.normpath(os.path.abspath(path)))


def load_group_map(manifest_path: str | None) -> dict[str, str]:
    """Load video -> ride group (video_id) mapping from manifest.csv if present."""
    if not manifest_path or not os.path.exists(manifest_path):
        return {}
    mapping: dict[str, str] = {}
    with open(manifest_path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            video = (row.get("video") or "").strip()
            video_id = (row.get("video_id") or "").strip()
            if not video or not video_id:
                continue
            group = f"ride_{video_id}"
            mapping[_norm_path(os.path.join(PROJECT_ROOT, video))] = group
            mapping[_norm_path(video)] = group
            mapping[os.path.basename(video).lower()] = group
    return mapping


def resolve_group(video_path: str, group_map: dict[str, str]) -> str:
    """Resolve group ID from manifest, falling back to clip path."""
    for key in (
        _norm_path(video_path),
        _norm_path(os.path.join(PROJECT_ROOT, video_path)),
        os.path.basename(video_path).lower(),
    ):
        if key in group_map:
            return group_map[key]
    return os.path.normpath(video_path).replace("\\", "/")


def measure_frames(
    gold_path: str,
    detector_kind: str,
    group_map: dict[str, str] | None = None,
) -> list[MeasuredFrame]:
    """Run detector + geometry once per labelled frame."""
    rows = load_gold(gold_path)
    if not rows:
        return []
    detector = build_detector(detector_kind)
    gmap = group_map or {}
    measured: list[MeasuredFrame] = []
    checked_videos: set[str] = set()

    for row in rows:
        video_path = row.video
        if not os.path.exists(video_path):
            alt = os.path.join(PROJECT_ROOT, video_path)
            if os.path.exists(alt):
                video_path = alt
        if video_path not in checked_videos:
            if not os.path.exists(video_path):
                raise FileNotFoundError(f"gold row references missing video: {row.video}")
            checked_videos.add(video_path)

        still = _frame_at(video_path, row.frame)
        height, width = still.shape[:2]
        detections = detector.infer(still, persist=False)
        gap = compute_gap(detections, width, height)
        measured.append(
            MeasuredFrame(
                video=row.video,
                frame=row.frame,
                group=resolve_group(row.video, gmap),
                truth=row.verdict,
                gap=gap,
                detection_count=len(detections),
                center_covered=corridor_center_covered(detections, width, height),
            )
        )
    return measured


def make_group_folds(
    records: list[MeasuredFrame], n_folds: int = 5
) -> list[tuple[list[MeasuredFrame], list[MeasuredFrame], list[str]]]:
    """Split records into K disjoint group folds with balanced class counts.

    Every group stays whole inside a single test fold so no frames from the
    same ride ever appear in both train and test.
    """
    if not records:
        return []
    by_group: dict[str, list[MeasuredFrame]] = {}
    for rec in records:
        by_group.setdefault(rec.group, []).append(rec)

    unique_groups = sorted(by_group)
    if len(unique_groups) < 2:
        raise ValueError(
            f"need at least 2 distinct groups (videos/rides) for cross-validation, "
            f"found {len(unique_groups)} ({unique_groups!r})"
        )

    k = min(max(2, n_folds), len(unique_groups))
    fold_groups: list[list[str]] = [[] for _ in range(k)]
    fold_class_counts: list[dict[str, int]] = [
        {label: 0 for label in VALID_LABELS} for _ in range(k)
    ]
    fold_totals: list[int] = [0 for _ in range(k)]

    # Greedy bin-packing: place larger groups first into the least-loaded fold
    # weighted toward balancing rare classes as well as total size.
    ordered_groups = sorted(
        unique_groups,
        key=lambda g: (-len(by_group[g]), g),
    )
    for group in ordered_groups:
        items = by_group[group]
        group_labels = {
            label: sum(1 for item in items if item.truth == label)
            for label in VALID_LABELS
        }
        best_fold = min(
            range(k),
            key=lambda idx: (
                fold_totals[idx],
                sum(fold_class_counts[idx][lbl] * group_labels[lbl] for lbl in VALID_LABELS),
                idx,
            ),
        )
        fold_groups[best_fold].append(group)
        fold_totals[best_fold] += len(items)
        for label in VALID_LABELS:
            fold_class_counts[best_fold][label] += group_labels[label]

    splits = []
    for test_g_list in fold_groups:
        test_set = set(test_g_list)
        train = [r for r in records if r.group not in test_set]
        test = [r for r in records if r.group in test_set]
        splits.append((train, test, sorted(test_g_list)))
    return splits


def evaluate_records(
    records: list[MeasuredFrame],
    safe_ratio: float,
    tight_ratio: float,
) -> dict:
    """Evaluate threshold pair using production verdict.decide() semantics."""
    matrix = ConfusionMatrix()
    binary_correct = 0
    scored = 0
    unknown = 0
    unsafe_safe = 0

    for rec in records:
        verdict = decide(
            rec.gap,
            detection_count=rec.detection_count,
            closing_fast=False,
            center_covered=rec.center_covered,
            empty_corridor_confirmed=(rec.gap.n_candidates == 0),
            safe_ratio=safe_ratio,
            tight_ratio=tight_ratio,
        ).verdict
        if verdict == UNKNOWN:
            unknown += 1
            continue
        matrix.add(rec.truth, verdict)
        scored += 1
        if (rec.truth == SAFE) == (verdict == SAFE):
            binary_correct += 1
        if rec.truth == BLOCKED and verdict == SAFE:
            unsafe_safe += 1

    return {
        "safe_ratio": round(safe_ratio, 3),
        "tight_ratio": round(tight_ratio, 3),
        "total": len(records),
        "scored": scored,
        "unknown": unknown,
        "binary_accuracy": (binary_correct / scored) if scored else None,
        "three_class_accuracy": matrix.accuracy(),
        "tight_recall": matrix.recall(TIGHT),
        "unsafe_safe": unsafe_safe,
        "matrix": matrix,
    }


def fit_thresholds(train_records: list[MeasuredFrame]) -> dict:
    """Fit (safe_ratio, tight_ratio) on train fold with zero-unsafe-SAFE priority."""
    candidates: list[dict] = []
    for i in range(26):
        safe_ratio = round(1.0 + 0.1 * i, 2)
        for j in range(30):
            tight_ratio = round(0.4 + 0.1 * j, 2)
            if tight_ratio >= safe_ratio:
                continue
            candidates.append(evaluate_records(train_records, safe_ratio, tight_ratio))

    def score_key(res: dict) -> tuple:
        three = res["three_class_accuracy"] if res["three_class_accuracy"] is not None else -1.0
        binary = res["binary_accuracy"] if res["binary_accuracy"] is not None else -1.0
        anchor_dist = abs(res["safe_ratio"] - config.VERDICT_SAFE_RATIO) + abs(
            res["tight_ratio"] - config.VERDICT_TIGHT_RATIO
        )
        return (
            -res["unsafe_safe"],
            three,
            binary,
            -anchor_dist,
        )

    return max(candidates, key=score_key)


def _mean_std(values: list[float | None]) -> tuple[float | None, float | None]:
    valid = [v for v in values if v is not None]
    if not valid:
        return None, None
    mean_v = statistics.mean(valid)
    std_v = statistics.stdev(valid) if len(valid) >= 2 else 0.0
    return mean_v, std_v


def _summarize_matrix(matrix: ConfusionMatrix) -> dict:
    return {
        "confusion": {
            truth: {pred: matrix.get(truth, pred) for pred in VALID_LABELS}
            for truth in VALID_LABELS
        },
        "per_class": {
            label: {
                "precision": matrix.precision(label),
                "recall": matrix.recall(label),
                "f1": matrix.f1(label),
                "support": sum(matrix.get(label, p) for p in VALID_LABELS),
            }
            for label in VALID_LABELS
        },
    }


def cross_validate_records(
    records: list[MeasuredFrame],
    n_folds: int = 5,
) -> dict:
    """Run Group K-Fold CV over already-measured records."""
    splits = make_group_folds(records, n_folds=n_folds)
    fold_reports: list[dict] = []

    pooled_fitted = ConfusionMatrix()
    pooled_fixed = ConfusionMatrix()

    for fold_idx, (train_recs, test_recs, test_groups) in enumerate(splits, start=1):
        fitted_train = fit_thresholds(train_recs)
        sr = fitted_train["safe_ratio"]
        tr = fitted_train["tight_ratio"]

        fitted_test = evaluate_records(test_recs, sr, tr)
        fixed_test = evaluate_records(
            test_recs, config.VERDICT_SAFE_RATIO, config.VERDICT_TIGHT_RATIO
        )

        for truth in VALID_LABELS:
            for pred in VALID_LABELS:
                for _ in range(fitted_test["matrix"].get(truth, pred)):
                    pooled_fitted.add(truth, pred)
                for _ in range(fixed_test["matrix"].get(truth, pred)):
                    pooled_fixed.add(truth, pred)

        fold_reports.append(
            {
                "fold": fold_idx,
                "test_groups": test_groups,
                "train_frames": len(train_recs),
                "test_frames": len(test_recs),
                "fitted_safe_ratio": sr,
                "fitted_tight_ratio": tr,
                "fitted_test": {k: v for k, v in fitted_test.items() if k != "matrix"},
                "fixed_test": {k: v for k, v in fixed_test.items() if k != "matrix"},
            }
        )

    def agg_stats(key: str) -> dict:
        bin_m, bin_s = _mean_std([f[key]["binary_accuracy"] for f in fold_reports])
        three_m, three_s = _mean_std([f[key]["three_class_accuracy"] for f in fold_reports])
        tight_m, tight_s = _mean_std([f[key]["tight_recall"] for f in fold_reports])
        total_scored = sum(f[key]["scored"] for f in fold_reports)
        total_unknown = sum(f[key]["unknown"] for f in fold_reports)
        total_frames = sum(f[key]["total"] for f in fold_reports)
        total_unsafe = sum(f[key]["unsafe_safe"] for f in fold_reports)
        matrix = pooled_fitted if key == "fitted_test" else pooled_fixed
        return {
            "fold_binary_mean": bin_m,
            "fold_binary_std": bin_s,
            "fold_three_class_mean": three_m,
            "fold_three_class_std": three_s,
            "fold_tight_recall_mean": tight_m,
            "fold_tight_recall_std": tight_s,
            "pooled_binary_accuracy": None,
            "pooled_three_class_accuracy": matrix.accuracy(),
            "scored": total_scored,
            "unknown": total_unknown,
            "total": total_frames,
            "unsafe_safe": total_unsafe,
            **_summarize_matrix(matrix),
        }

    fitted_summary = agg_stats("fitted_test")
    fixed_summary = agg_stats("fixed_test")
    for summary, mat in ((fitted_summary, pooled_fitted), (fixed_summary, pooled_fixed)):
        scored = summary["scored"]
        safe_correct = mat.get(SAFE, SAFE)
        non_safe_correct = sum(
            mat.get(t, p)
            for t in (TIGHT, BLOCKED)
            for p in (TIGHT, BLOCKED)
        )
        summary["pooled_binary_accuracy"] = (
            (safe_correct + non_safe_correct) / scored if scored else None
        )

    return {
        "n_folds": len(splits),
        "n_groups": len({r.group for r in records}),
        "total_frames": len(records),
        "folds": fold_reports,
        "fitted_oof": fitted_summary,
        "fixed_oof": fixed_summary,
    }


def _fmt_ms(mean_v: float | None, std_v: float | None) -> str:
    if mean_v is None:
        return "n/a"
    return f"{100.0 * mean_v:5.1f}% ± {100.0 * (std_v or 0.0):4.1f}%"


def format_cv_report(detector_results: dict[str, dict]) -> str:
    lines: list[str] = []
    for detector_kind, res in detector_results.items():
        lines.append(f"=== Detector: {detector_kind} ===")
        lines.append(
            f"folds={res['n_folds']}  groups={res['n_groups']}  frames={res['total_frames']}"
        )
        lines.append("")
        lines.append(
            f"{'fold':<6}{'thr(s/t)':<11}{'scored':>7}{'unk':>5}"
            f"{'bin_acc':>9}{'3cls_acc':>10}{'unsafe':>8}  test_groups"
        )
        for fold in res["folds"]:
            ft = fold["fitted_test"]
            thr = f"{fold['fitted_safe_ratio']:.1f}/{fold['fitted_tight_ratio']:.1f}"
            lines.append(
                f"{fold['fold']:<6}{thr:<11}{ft['scored']:>7}{ft['unknown']:>5}"
                f"{fmt_pct(ft['binary_accuracy']):>9}{fmt_pct(ft['three_class_accuracy']):>10}"
                f"{ft['unsafe_safe']:>8}  {', '.join(fold['test_groups'])}"
            )
        lines.append("")
        for label, key in (
            ("Out-of-fold (per-fold fitted thresholds)", "fitted_oof"),
            ("Out-of-fold (fixed shipped 1.8 / 0.4)   ", "fixed_oof"),
        ):
            s = res[key]
            lines.append(
                f"{label}: "
                f"fold binary={_fmt_ms(s['fold_binary_mean'], s['fold_binary_std'])} | "
                f"fold 3-class={_fmt_ms(s['fold_three_class_mean'], s['fold_three_class_std'])} | "
                f"pooled binary={fmt_pct(s['pooled_binary_accuracy'])} | "
                f"pooled 3-class={fmt_pct(s['pooled_three_class_accuracy'])} | "
                f"unsafe_SAFE={s['unsafe_safe']} | UNKNOWN={s['unknown']}/{s['total']}"
            )
        lines.append("")
        lines.append("Pooled OOF confusion matrix (fitted thresholds; rows=truth, cols=pred):")
        lines.append(" " * 14 + "".join(f"{lbl:>10}" for lbl in VALID_LABELS))
        conf = res["fitted_oof"]["confusion"]
        for truth in VALID_LABELS:
            cells = "".join(f"{conf[truth][pred]:>10}" for pred in VALID_LABELS)
            lines.append(f"{truth:<14}{cells}")
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    default_motor_gold = os.path.join(config.DATA_DIR, "gold", "motor_gold.csv")
    default_gold = (
        default_motor_gold
        if os.path.exists(default_motor_gold)
        else os.path.join(config.DATA_DIR, "gold", "gold.csv")
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", default=default_gold, help="path to labelled gold CSV")
    parser.add_argument(
        "--manifest",
        default=os.path.join(config.DATA_DIR, "raw", "motor", "manifest.csv"),
        help="optional manifest.csv mapping video -> ride video_id",
    )
    parser.add_argument(
        "--detectors",
        nargs="+",
        choices=sorted(config.MODEL_FILES),
        default=sorted(config.MODEL_FILES),
        help="detectors to evaluate (default: both coco and mixed)",
    )
    parser.add_argument("--folds", type=int, default=5, help="number of group folds (default: 5)")
    parser.add_argument("--json", default=None, help="optional output path for JSON report")
    args = parser.parse_args(argv)

    rows = load_gold(args.gold)
    if not rows:
        print(
            f"no labelled rows found in {args.gold}.\n"
            "Open the contact sheets in data/gold/ and fill the 'verdict' column "
            "with SAFE, TIGHT, or BLOCKED first.",
            file=sys.stderr,
        )
        return 1

    group_map = load_group_map(args.manifest)
    results: dict[str, dict] = {}
    for det_kind in args.detectors:
        records = measure_frames(args.gold, det_kind, group_map=group_map)
        results[det_kind] = cross_validate_records(records, n_folds=args.folds)

    print(format_cv_report(results))

    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)) or ".", exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "gold": os.path.abspath(args.gold),
                    "manifest": os.path.abspath(args.manifest)
                    if os.path.exists(args.manifest)
                    else None,
                    "results": results,
                },
                fh,
                indent=2,
            )
        print(f"JSON report written to {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
