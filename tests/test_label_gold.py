"""Tests for the interactive gold-set keyboard labeller."""

from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import label_gold as lg  # noqa: E402


def test_load_and_save_entries_sort_frames_numerically(tmp_path):
    gold = tmp_path / "gold.csv"
    gold.write_text(
        "video,frame,verdict\n"
        "clip_b.mp4,100,\n"
        "clip_a.mp4,125,SAFE\n"
        "clip_a.mp4,25,BLOCKED\n"
        "clip_a.mp4,0,bad_label\n",
        encoding="utf-8",
    )
    entries = lg.load_entries(str(gold))
    assert [(e.video, e.frame, e.verdict) for e in entries] == [
        ("clip_a.mp4", 0, ""),
        ("clip_a.mp4", 25, "BLOCKED"),
        ("clip_a.mp4", 125, "SAFE"),
        ("clip_b.mp4", 100, ""),
    ]

    entries[0].verdict = "TIGHT"
    lg.save_entries(str(gold), entries)
    reloaded = lg.load_entries(str(gold))
    assert reloaded[0].verdict == "TIGHT"


def test_first_unlabelled_index_skips_completed_rows():
    entries = [
        lg.GoldEntry("a.mp4", 0, "SAFE"),
        lg.GoldEntry("a.mp4", 10, "TIGHT"),
        lg.GoldEntry("a.mp4", 20, ""),
        lg.GoldEntry("b.mp4", 0, ""),
    ]
    assert lg.first_unlabelled_index(entries, 0) == 2
    assert lg.first_unlabelled_index(entries, 3) == 3
    all_done = [lg.GoldEntry("a.mp4", 0, "SAFE")]
    assert lg.first_unlabelled_index(all_done, 0) == 0


def test_render_labeller_canvas_produces_valid_bgr_image():
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    entry = lg.GoldEntry("data/raw/motor/01_036.mp4", 10, "TIGHT")
    canvas = lg.render_labeller_canvas(
        frame,
        entry,
        index=1,
        total=168,
        labelled_count=12,
        show_corridor=True,
        clip_meta={"video_id": "1", "traffic_density": "High", "event": "near collision"},
    )
    assert canvas.ndim == 3 and canvas.shape[2] == 3
    assert canvas.shape[1] <= 1180
    assert canvas.shape[0] > 400
