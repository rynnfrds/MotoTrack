#!/usr/bin/env python
"""Create a blank verdict gold set from an exported YOLO test split."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, help="Folder test/images dari ekspor dataset")
    parser.add_argument("--output", type=Path, default=Path("data/gold/motorcycle_dashcam"))
    args = parser.parse_args()
    images = sorted(p.resolve() for p in args.images.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not images:
        raise SystemExit(f"Tidak ada gambar di {args.images}")
    args.output.mkdir(parents=True, exist_ok=True)
    csv_path = args.output / "gold.csv"
    if csv_path.exists():
        raise SystemExit(f"{csv_path} sudah ada; tidak menimpa label yang telah diisi")
    with csv_path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("video", "frame", "verdict"))
        writer.writerows((str(path), 0, "") for path in images)
    cols, width, height = 4, 320, 212
    sheet = Image.new("RGB", (cols * width, ((len(images) + cols - 1) // cols) * height), "#202020")
    draw = ImageDraw.Draw(sheet)
    for i, path in enumerate(images):
        with Image.open(path) as image:
            thumb = ImageOps.contain(ImageOps.exif_transpose(image).convert("RGB"), (width, height - 25))
        x, y = (i % cols) * width, (i // cols) * height
        sheet.paste(thumb, (x + (width - thumb.width) // 2, y))
        draw.text((x + 5, y + height - 21), f"{i + 1}: {path.name[:34]}", fill="white")
    sheet.save(args.output / "contact_sheet.jpg", quality=90)
    print(f"{len(images)} gambar; isi verdict secara manual di {csv_path}")
    print("Gunakan SAFE / TIGHT / BLOCKED; kosongkan jika tidak yakin.")


if __name__ == "__main__":
    main()
