"""Tests for MOTOR clip curation and Group K-Fold cross-validation."""

from __future__ import annotations

import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import cross_validate as cv  # noqa: E402
import fetch_motor_clips as fmc  # noqa: E402
from mototrack.geometry import CorridorGap  # noqa: E402


def _gap(ratio: float | None, n_candidates: int = 1, distance: float = 6.0) -> CorridorGap:
    if n_candidates == 0 or ratio is None:
        return CorridorGap(
            gap_px=200.0,
            corridor_width_px=200.0,
            reference_width_px=100.0,
            scanline_y_px=500.0,
            band=None,
            near_distance_m=None,
            blocking_ids=(),
            n_candidates=0,
            gap_m=None,
        )
    return CorridorGap(
        gap_px=ratio * 100.0,
        corridor_width_px=400.0,
        reference_width_px=100.0,
        scanline_y_px=500.0,
        band="mid",
        near_distance_m=distance,
        blocking_ids=(1,),
        n_candidates=n_candidates,
        gap_m=2.5,
    )


def _rec(
    video: str,
    frame: int,
    group: str,
    truth: str,
    ratio: float | None,
    n_candidates: int = 1,
    det_count: int = 2,
    center_covered: bool = False,
) -> cv.MeasuredFrame:
    return cv.MeasuredFrame(
        video=video,
        frame=frame,
        group=group,
        truth=truth,
        gap=_gap(ratio, n_candidates=n_candidates),
        detection_count=det_count,
        center_covered=center_covered,
    )


def test_fetch_filters_only_front_camera_and_balances_rides():
    samples = {
        "samples": [
            {
                "filepath": "data/01_001.mp4",
                "clip_id": "01_001",
                "video_id": 1,
                "camera": "front",
                "duration_s": 8.0,
                "metadata": {"size_bytes": 1_000_000},
                "event": {"detections": [{"label": "overtake"}]},
                "traffic_density": {"detections": [{"label": "High"}]},
                "legality": {"detections": [{"label": "legal"}]},
            },
            {
                "filepath": "data/01_001-3.mp4",
                "clip_id": "01_001",
                "video_id": 1,
                "camera": "rear",
                "duration_s": 8.0,
                "metadata": {"size_bytes": 1_000_000},
                "event": {"detections": [{"label": "overtake"}]},
                "traffic_density": {"detections": [{"label": "High"}]},
                "legality": {"detections": [{"label": "legal"}]},
            },
            {
                "filepath": "data/02_001.mp4",
                "clip_id": "02_001",
                "video_id": 2,
                "camera": "front",
                "duration_s": 6.0,
                "metadata": {"size_bytes": 900_000},
                "event": {"detections": [{"label": "weaving through traffic"}]},
                "traffic_density": {"detections": [{"label": "Medium"}]},
                "legality": {"detections": [{"label": "illegal"}]},
            },
        ]
    }
    front = fmc.load_front_clips(samples)
    assert len(front) == 2
    assert all(c.filepath.endswith(("01_001.mp4", "02_001.mp4")) for c in front)

    picked = fmc.select_balanced_clips(front, count=2)
    assert {c.video_id for c in picked} == {"1", "2"}


def test_group_folds_never_leak_same_ride_across_train_and_test():
    records = []
    for ride in range(1, 7):
        for f_idx, (truth, ratio) in enumerate(
            [("SAFE", 2.2), ("TIGHT", 1.0), ("BLOCKED", 0.2)]
        ):
            records.append(_rec(f"clip_{ride}.mp4", f_idx, f"ride_{ride}", truth, ratio))

    splits = cv.make_group_folds(records, n_folds=3)
    assert len(splits) == 3
    seen_test_groups: set[str] = set()
    for train, test, test_groups in splits:
        train_groups = {r.group for r in train}
        actual_test_groups = {r.group for r in test}
        assert actual_test_groups == set(test_groups)
        assert train_groups.isdisjoint(actual_test_groups)
        seen_test_groups.update(actual_test_groups)
    assert seen_test_groups == {f"ride_{r}" for r in range(1, 7)}


def test_group_folds_require_at_least_two_groups():
    records = [_rec("single.mp4", 0, "ride_1", "SAFE", 2.5)]
    with pytest.raises(ValueError, match="at least 2 distinct groups"):
        cv.make_group_folds(records, n_folds=3)


def test_cross_validation_fits_and_scores_out_of_fold_cleanly():
    records = []
    # Four distinct rides with separable SAFE / TIGHT / BLOCKED ratios plus one
    # low-detection UNKNOWN frame to ensure abstention matches evaluate.py.
    for ride in range(1, 5):
        records.extend(
            [
                _rec(f"r{ride}.mp4", 0, f"ride_{ride}", "SAFE", 2.1),
                _rec(f"r{ride}.mp4", 1, f"ride_{ride}", "TIGHT", 0.9),
                _rec(f"r{ride}.mp4", 2, f"ride_{ride}", "BLOCKED", 0.2),
                _rec(f"r{ride}.mp4", 3, f"ride_{ride}", "BLOCKED", None, n_candidates=0, det_count=0),
            ]
        )

    out = cv.cross_validate_records(records, n_folds=4)
    assert out["n_folds"] == 4
    assert out["n_groups"] == 4
    assert out["fitted_oof"]["unknown"] == 4
    assert out["fitted_oof"]["scored"] == 12
    assert out["fitted_oof"]["unsafe_safe"] == 0
    assert out["fitted_oof"]["pooled_three_class_accuracy"] == pytest.approx(1.0)
    assert out["fitted_oof"]["pooled_binary_accuracy"] == pytest.approx(1.0)


def test_load_group_map_resolves_video_id_from_manifest(tmp_path):
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "video,clip_id,video_id,event,traffic_density,legality,duration_s,size_bytes\n"
        "data/raw/motor/01_012.mp4,01_012,1,overtake,High,legal,7.0,1000\n",
        encoding="utf-8",
    )
    gmap = cv.load_group_map(str(manifest))
    assert cv.resolve_group("data/raw/motor/01_012.mp4", gmap) == "ride_1"
    assert cv.resolve_group("other_clip.mp4", gmap) == "other_clip.mp4"
