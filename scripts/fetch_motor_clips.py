#!/usr/bin/env python
"""Fetch a curated subset of front-camera clips from Voxel51/motor_two_wheel_rider.

Why not ``datasets.load_dataset("Voxel51/motor_two_wheel_rider")``?
Hugging Face's ``datasets`` library loads this repo as a raw ``videofolder``,
which drops all FiftyOne labels (``camera``, ``event``, ``video_id``,
``traffic_density``) and downloads all 1,296 clips including rear-facing and
eye-tracker videos with burned-in red gaze markers.

This script inspects ``samples.json`` directly, keeps only ``camera == "front"``
clips, picks a balanced subset across all ``video_id`` rides and manoeuvres,
downloads them atomically into ``data/raw/motor/``, and writes ``manifest.csv``
so ``scripts/cross_validate.py`` can group folds by ride (``video_id``) without
temporal data leakage.

Usage:
    python scripts/fetch_motor_clips.py --count 28
    python scripts/fetch_motor_clips.py --count 28 --dry-run
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import urllib.request
from dataclasses import dataclass

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from mototrack import config  # noqa: E402

SAMPLES_URL = (
    "https://huggingface.co/datasets/Voxel51/motor_two_wheel_rider/"
    "resolve/main/samples.json"
)
BASE_FILE_URL = (
    "https://huggingface.co/datasets/Voxel51/motor_two_wheel_rider/resolve/main/"
)

# Manoeuvres most relevant to MotoTrack's "can I pass here?" question, plus
# "going straight" so SAFE corridors are represented alongside tight/blocked ones.
PRIMARY_EVENTS = (
    "overtake",
    "weaving through traffic",
    "lane change",
    "obstruction avoidance",
    "near collision",
    "going straight",
)
SECONDARY_EVENTS = ("stop",)

MANIFEST_COLUMNS = (
    "video",
    "clip_id",
    "video_id",
    "event",
    "traffic_density",
    "legality",
    "duration_s",
    "size_bytes",
)


@dataclass(frozen=True)
class MotorClip:
    """Metadata for one front-camera clip from the MOTOR FiftyOne subset."""

    filepath: str
    clip_id: str
    video_id: str
    event: str
    traffic_density: str
    legality: str
    duration_s: float
    size_bytes: int


def _first_label(sample: dict, field_name: str) -> str:
    field = sample.get(field_name)
    if not isinstance(field, dict):
        return ""
    detections = field.get("detections") or []
    if not detections:
        return ""
    return str(detections[0].get("label") or "").strip()


def load_front_clips(samples_data: dict) -> list[MotorClip]:
    """Extract front-camera clips with clean metadata from FiftyOne samples.json."""
    clips: list[MotorClip] = []
    for sample in samples_data.get("samples", []):
        if sample.get("camera") != "front":
            continue
        meta = sample.get("metadata") or {}
        clips.append(
            MotorClip(
                filepath=str(sample.get("filepath") or ""),
                clip_id=str(sample.get("clip_id") or ""),
                video_id=str(sample.get("video_id") or ""),
                event=_first_label(sample, "event"),
                traffic_density=_first_label(sample, "traffic_density"),
                legality=_first_label(sample, "legality"),
                duration_s=float(sample.get("duration_s") or 0.0),
                size_bytes=int(meta.get("size_bytes") or 0),
            )
        )
    return clips


def _event_tier(event: str) -> int:
    if event in PRIMARY_EVENTS:
        return 0
    if event in SECONDARY_EVENTS:
        return 1
    if event == "High" or not event:
        return 3
    return 2


def select_balanced_clips(
    clips: list[MotorClip],
    count: int = 28,
    min_duration_s: float = 3.0,
    max_duration_s: float = 20.0,
) -> list[MotorClip]:
    """Select clips round-robin across video_id, favouring diverse manoeuvres & density."""
    if count <= 0 or not clips:
        return []

    by_ride: dict[str, list[MotorClip]] = {}
    for clip in clips:
        by_ride.setdefault(clip.video_id, []).append(clip)

    def base_score(c: MotorClip) -> tuple:
        in_window = min_duration_s <= c.duration_s <= max_duration_s
        return (
            _event_tier(c.event),
            0 if in_window else 1,
            c.size_bytes,
            c.clip_id,
        )

    for ride_clips in by_ride.values():
        ride_clips.sort(key=base_score)

    ride_ids = sorted(by_ride, key=lambda r: (int(r) if r.isdigit() else 9999, r))
    selected: list[MotorClip] = []
    chosen_ids: set[str] = set()
    event_counts: dict[str, int] = {}
    density_counts: dict[str, int] = {}

    while len(selected) < count:
        progressed = False
        for ride_id in ride_ids:
            if len(selected) >= count:
                break
            candidates = [c for c in by_ride[ride_id] if c.clip_id not in chosen_ids]
            if not candidates:
                continue
            # Prefer clips inside the duration window with underrepresented
            # manoeuvre & traffic density while respecting priority tiers.
            best = min(
                candidates,
                key=lambda c: (
                    _event_tier(c.event),
                    0 if min_duration_s <= c.duration_s <= max_duration_s else 1,
                    event_counts.get(c.event, 0),
                    density_counts.get(c.traffic_density, 0),
                    c.size_bytes,
                    c.clip_id,
                ),
            )
            selected.append(best)
            chosen_ids.add(best.clip_id)
            event_counts[best.event] = event_counts.get(best.event, 0) + 1
            density_counts[best.traffic_density] = (
                density_counts.get(best.traffic_density, 0) + 1
            )
            progressed = True
        if not progressed:
            break

    return selected


def download_file(url: str, dest: str, expected_bytes: int | None = None) -> str:
    """Download a file atomically, reusing valid cached files."""
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    if os.path.exists(dest):
        size = os.path.getsize(dest)
        if expected_bytes is None or expected_bytes <= 0 or size == expected_bytes:
            return dest

    tmp = dest + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "MotoTrack-fetch/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as fh:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)

    size = os.path.getsize(tmp)
    if expected_bytes and size != expected_bytes:
        os.remove(tmp)
        raise RuntimeError(
            f"size mismatch for {dest}: got {size:,} bytes, expected {expected_bytes:,}"
        )
    os.replace(tmp, dest)
    return dest


def load_or_fetch_samples(cache_path: str, refresh: bool = False) -> dict:
    if refresh or not os.path.exists(cache_path):
        print(f"fetching metadata: {SAMPLES_URL}")
        download_file(SAMPLES_URL, cache_path)
    with open(cache_path, encoding="utf-8") as fh:
        return json.load(fh)


def write_manifest(manifest_path: str, rows: list[tuple[str, MotorClip]]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(manifest_path)), exist_ok=True)
    with open(manifest_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(MANIFEST_COLUMNS)
        for rel_video, clip in rows:
            writer.writerow(
                [
                    rel_video,
                    clip.clip_id,
                    clip.video_id,
                    clip.event,
                    clip.traffic_density,
                    clip.legality,
                    f"{clip.duration_s:.2f}",
                    clip.size_bytes,
                ]
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--count", type=int, default=28, help="number of front clips to fetch (default: 28)"
    )
    parser.add_argument(
        "--out-dir",
        default=os.path.join(config.DATA_DIR, "raw", "motor"),
        help="destination folder for downloaded clips and manifest.csv",
    )
    parser.add_argument("--refresh-meta", action="store_true", help="re-download samples.json")
    parser.add_argument("--dry-run", action="store_true", help="show selection without downloading")
    args = parser.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    samples_cache = os.path.join(args.out_dir, "samples.json")
    samples_data = load_or_fetch_samples(samples_cache, refresh=args.refresh_meta)
    front_clips = load_front_clips(samples_data)
    chosen = select_balanced_clips(front_clips, count=args.count)

    total_mb = sum(c.size_bytes for c in chosen) / (1024 * 1024)
    rides = sorted({c.video_id for c in chosen}, key=lambda r: (int(r) if r.isdigit() else 9999, r))
    print(
        f"selected {len(chosen)} front clips across {len(rides)} rides (video_ids={rides}), "
        f"total {total_mb:.1f} MB"
    )
    for idx, clip in enumerate(chosen, start=1):
        print(
            f"  {idx:2d}. {clip.clip_id:<8} ride={clip.video_id:<2} "
            f"density={clip.traffic_density:<6} dur={clip.duration_s:4.1f}s "
            f"({clip.size_bytes / (1024 * 1024):4.1f} MB)  event={clip.event}"
        )

    if args.dry_run:
        return 0

    manifest_rows: list[tuple[str, MotorClip]] = []
    for idx, clip in enumerate(chosen, start=1):
        filename = os.path.basename(clip.filepath)
        dest = os.path.join(args.out_dir, filename)
        existed = os.path.exists(dest) and os.path.getsize(dest) == clip.size_bytes
        url = BASE_FILE_URL + clip.filepath.lstrip("/")
        download_file(url, dest, expected_bytes=clip.size_bytes or None)
        rel_video = os.path.relpath(dest, PROJECT_ROOT).replace("\\", "/")
        manifest_rows.append((rel_video, clip))
        tag = "cached" if existed else "saved "
        print(f"[{idx:2d}/{len(chosen)}] {tag} {rel_video}")

    manifest_path = os.path.join(args.out_dir, "manifest.csv")
    write_manifest(manifest_path, manifest_rows)
    print(f"\nmanifest written: {manifest_path}")
    print("next step:")
    print(
        f"  .venv/Scripts/python.exe scripts/make_gold.py {args.out_dir}/*.mp4 "
        "--count 8 --gold data/gold/motor_gold.csv"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
