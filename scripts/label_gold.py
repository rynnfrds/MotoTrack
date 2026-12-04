#!/usr/bin/env python
"""Fast single-key interactive labeller for MotoTrack gold CSV files.

Displays each sampled frame cleanly and saves directly to ``gold.csv`` after
every keypress, so closing mid-session never loses work and re-running resumes
at the first unlabelled row.

Controls:
    1        -> SAFE    (clear enough to pass)
    2        -> TIGHT   (space exists, but narrow)
    3        -> BLOCKED (closed or vehicle occupies the line)
    0 / Backspace -> clear verdict on current frame
    D / Right / Space -> next frame
    A / Left -> previous frame
    N        -> jump to next unlabelled frame
    C        -> toggle subtle ego-corridor reference lines (no model bias)
    Q / Esc  -> save and quit

Usage:
    python scripts/label_gold.py --gold data/gold/motor_gold.csv
    python scripts/label_gold.py --gold data/gold/motor_gold.csv --all
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from dataclasses import dataclass

import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from mototrack import config  # noqa: E402
from mototrack.evaluate import GOLD_COLUMNS, VALID_LABELS, _frame_at  # noqa: E402
from mototrack.geometry import corridor_polygon_relative  # noqa: E402

WINDOW_NAME = "MotoTrack Gold Labeller"

KEY_VERDICTS = {
    ord("1"): config.VERDICT_SAFE,
    ord("2"): config.VERDICT_TIGHT,
    ord("3"): config.VERDICT_BLOCKED,
}

# BGR colours matching overlay.py
VERDICT_BGR = {
    config.VERDICT_SAFE: (80, 190, 80),
    config.VERDICT_TIGHT: (40, 180, 230),
    config.VERDICT_BLOCKED: (60, 60, 220),
}


@dataclass
class GoldEntry:
    video: str
    frame: int
    verdict: str = ""


def load_entries(gold_path: str) -> list[GoldEntry]:
    """Load all gold CSV rows (including unlabelled ones), sorted numerically by frame."""
    if not os.path.exists(gold_path):
        raise FileNotFoundError(
            f"gold CSV not found: {gold_path}\n"
            "generate it first with scripts/make_gold.py"
        )
    entries: list[GoldEntry] = []
    with open(gold_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in GOLD_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"gold CSV missing columns: {missing}")
        for line_no, raw in enumerate(reader, start=2):
            video = (raw.get("video") or "").strip()
            if not video:
                continue
            try:
                frame = int(raw["frame"])
            except (TypeError, ValueError):
                raise ValueError(f"{gold_path}:{line_no}: invalid frame {raw.get('frame')!r}") from None
            verdict = (raw.get("verdict") or "").strip().upper()
            if verdict and verdict not in VALID_LABELS:
                verdict = ""
            entries.append(GoldEntry(video=video, frame=frame, verdict=verdict))

    entries.sort(key=lambda e: (e.video, e.frame))
    return entries


def save_entries(gold_path: str, entries: list[GoldEntry]) -> None:
    """Atomically write gold entries back to CSV sorted by (video, frame)."""
    ordered = sorted(entries, key=lambda e: (e.video, e.frame))
    os.makedirs(os.path.dirname(os.path.abspath(gold_path)) or ".", exist_ok=True)
    tmp_path = gold_path + ".tmp"
    with open(tmp_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(GOLD_COLUMNS)
        for item in ordered:
            writer.writerow([item.video, item.frame, item.verdict])
    os.replace(tmp_path, gold_path)


def first_unlabelled_index(entries: list[GoldEntry], start: int = 0) -> int:
    """Return index of next unlabelled row from start (wrapping once), or 0."""
    if not entries:
        return 0
    n = len(entries)
    for offset in range(n):
        idx = (start + offset) % n
        if not entries[idx].verdict:
            return idx
    return min(max(0, start), n - 1)


def load_manifest_meta(manifest_path: str | None) -> dict[str, dict[str, str]]:
    """Optional clip metadata (ride, manoeuvre, density) for display context."""
    if not manifest_path or not os.path.exists(manifest_path):
        return {}
    meta: dict[str, dict[str, str]] = {}
    with open(manifest_path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            video = (row.get("video") or "").strip()
            if not video:
                continue
            info = {
                "video_id": (row.get("video_id") or "").strip(),
                "event": (row.get("event") or "").strip(),
                "traffic_density": (row.get("traffic_density") or "").strip(),
            }
            meta[os.path.normpath(video).replace("\\", "/")] = info
            meta[os.path.basename(video).lower()] = info
    return meta


def resolve_video_path(video: str) -> str:
    if os.path.exists(video):
        return video
    alt = os.path.join(PROJECT_ROOT, video)
    if os.path.exists(alt):
        return alt
    raise FileNotFoundError(f"cannot find video file: {video}")


def draw_corridor_guide(frame: np.ndarray) -> np.ndarray:
    """Draw a subtle neutral reference trapezoid without any model verdict."""
    out = frame.copy()
    h, w = out.shape[:2]
    poly = np.array(
        [[(int(x * w), int(y * h)) for x, y in corridor_polygon_relative()]],
        dtype=np.int32,
    )
    cv2.polylines(out, poly, True, (240, 210, 70), 2, cv2.LINE_AA)
    return out


def render_labeller_canvas(
    frame: np.ndarray,
    entry: GoldEntry,
    index: int,
    total: int,
    labelled_count: int,
    show_corridor: bool = True,
    clip_meta: dict[str, str] | None = None,
    max_width: int = 1180,
    max_height: int = 720,
) -> np.ndarray:
    """Compose the frame preview with a clean status & hotkey bar underneath."""
    view = draw_corridor_guide(frame) if show_corridor else frame.copy()
    h, w = view.shape[:2]
    scale = min(max_width / max(1, w), max_height / max(1, h), 1.0)
    disp_w = max(640, int(round(w * scale)))
    disp_h = max(320, int(round(h * scale)))
    if disp_w != w or disp_h != h:
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        # Preserve aspect ratio while ensuring footer fits neatly.
        fit_w = int(round(w * scale))
        fit_h = int(round(h * scale))
        resized = cv2.resize(view, (fit_w, fit_h), interpolation=interp)
        if fit_w < disp_w:
            pad_x = (disp_w - fit_w) // 2
            canvas_top = np.full((fit_h, disp_w, 3), 24, dtype=np.uint8)
            canvas_top[:, pad_x : pad_x + fit_w] = resized
        else:
            canvas_top = resized
            disp_w = fit_w
        disp_h = fit_h
    else:
        canvas_top = view

    footer_h = 108
    canvas = np.full((disp_h + footer_h, disp_w, 3), 24, dtype=np.uint8)
    canvas[:disp_h, :] = canvas_top

    font = cv2.FONT_HERSHEY_SIMPLEX
    y0 = disp_h + 28
    clip_name = os.path.basename(entry.video)
    info = f"[{index + 1}/{total}]  {clip_name}  frame {entry.frame}   |   labelled {labelled_count}/{total}"
    if clip_meta:
        parts = []
        if clip_meta.get("video_id"):
            parts.append(f"ride {clip_meta['video_id']}")
        if clip_meta.get("traffic_density"):
            parts.append(f"density: {clip_meta['traffic_density']}")
        if clip_meta.get("event"):
            parts.append(clip_meta["event"])
        if parts:
            info += "   (" + ", ".join(parts) + ")"
    cv2.putText(canvas, info, (16, y0), font, 0.56, (235, 235, 235), 1, cv2.LINE_AA)

    badge = entry.verdict if entry.verdict else "UNLABELLED"
    badge_color = VERDICT_BGR.get(entry.verdict, (145, 145, 145))
    cv2.rectangle(canvas, (16, y0 + 12), (176, y0 + 44), badge_color, -1)
    cv2.putText(canvas, badge, (28, y0 + 34), font, 0.62, (15, 15, 15), 2, cv2.LINE_AA)

    corridor_state = "ON" if show_corridor else "OFF"
    status = f"Corridor guide [C]: {corridor_state}"
    cv2.putText(canvas, status, (196, y0 + 34), font, 0.52, (185, 185, 185), 1, cv2.LINE_AA)

    keys_help = (
        "[1] SAFE   [2] TIGHT   [3] BLOCKED   [0] Clear   "
        "[A / Left] Prev   [D / Right] Next   [N] Next Unlabelled   [Q / Esc] Save & Quit"
    )
    help_scale = 0.46
    while help_scale > 0.25:
        (tw, _), _ = cv2.getTextSize(keys_help, font, help_scale, 1)
        if tw <= disp_w - 32:
            break
        help_scale *= 0.92
    cv2.putText(canvas, keys_help, (16, y0 + 68), font, help_scale, (175, 195, 225), 1, cv2.LINE_AA)
    return canvas


def run_labeller(
    gold_path: str,
    manifest_path: str | None = None,
    review_all: bool = False,
) -> int:
    entries = load_entries(gold_path)
    if not entries:
        print(f"no rows found in {gold_path}", file=sys.stderr)
        return 1

    clip_meta_map = load_manifest_meta(manifest_path)
    idx = 0 if review_all else first_unlabelled_index(entries, 0)
    show_corridor = True
    frame_cache: dict[tuple[str, int], np.ndarray] = {}

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    try:
        while True:
            entry = entries[idx]
            key_cache = (entry.video, entry.frame)
            if key_cache not in frame_cache:
                frame_cache[key_cache] = _frame_at(
                    resolve_video_path(entry.video), entry.frame
                )
            frame = frame_cache[key_cache]

            norm_v = os.path.normpath(entry.video).replace("\\", "/")
            cmeta = clip_meta_map.get(norm_v) or clip_meta_map.get(
                os.path.basename(entry.video).lower()
            )
            labelled_count = sum(1 for e in entries if e.verdict in VALID_LABELS)
            canvas = render_labeller_canvas(
                frame,
                entry,
                idx,
                len(entries),
                labelled_count,
                show_corridor=show_corridor,
                clip_meta=cmeta,
            )
            cv2.imshow(WINDOW_NAME, canvas)

            # Poll periodically so clicking the window close button exits cleanly.
            key = cv2.waitKeyEx(50)
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == -1:
                continue

            low = key & 0xFF
            if low in (ord("q"), ord("Q"), 27):  # q or Esc
                break
            if low in KEY_VERDICTS:
                entry.verdict = KEY_VERDICTS[low]
                save_entries(gold_path, entries)
                if idx + 1 < len(entries):
                    idx += 1
                continue
            if low in (ord("0"), 8, 127):  # 0 / Backspace / Delete
                entry.verdict = ""
                save_entries(gold_path, entries)
                continue
            if low in (ord("c"), ord("C")):
                show_corridor = not show_corridor
                continue
            if low in (ord("n"), ord("N")):
                idx = first_unlabelled_index(entries, (idx + 1) % len(entries))
                continue
            # Right / D / Space (arrow keys vary by platform in waitKeyEx)
            if low in (ord("d"), ord("D"), 32) or key in (2555904, 65363):
                idx = min(len(entries) - 1, idx + 1)
                continue
            # Left / A
            if low in (ord("a"), ord("A")) or key in (2424832, 65361):
                idx = max(0, idx - 1)
                continue
    finally:
        save_entries(gold_path, entries)
        cv2.destroyAllWindows()

    labelled_count = sum(1 for e in entries if e.verdict in VALID_LABELS)
    print(f"saved {labelled_count}/{len(entries)} labelled frames to {gold_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    default_motor = os.path.join(config.DATA_DIR, "gold", "motor_gold.csv")
    default_gold = (
        default_motor
        if os.path.exists(default_motor)
        else os.path.join(config.DATA_DIR, "gold", "gold.csv")
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", default=default_gold, help="path to gold CSV to label")
    parser.add_argument(
        "--manifest",
        default=os.path.join(config.DATA_DIR, "raw", "motor", "manifest.csv"),
        help="optional manifest.csv for ride/event display",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="start from the first frame instead of resuming at first unlabelled",
    )
    args = parser.parse_args(argv)
    return run_labeller(args.gold, manifest_path=args.manifest, review_all=args.all)


if __name__ == "__main__":
    raise SystemExit(main())
