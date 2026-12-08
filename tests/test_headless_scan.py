"""Tests for the upstream-friendly JSON-first headless film scanning CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import piexif
import tifffile
from PIL import Image


def test_headless_scan_cli_help_and_orient_and_export(tmp_path: Path):
    # Create two synthetic 16-bit linear stitched TIFFs with imprint metadata.
    rng = np.random.default_rng(7)
    in_dir = tmp_path / "roll"
    in_dir.mkdir()
    meta = {}
    for idx in (1, 2):
        h, w = 240, 380
        img = np.full((h, w, 3), 0.72, dtype=np.float32)
        yy, xx = np.mgrid[12 : h - 12, 32 : w - 10].astype(np.float32)
        tex = 0.28 + 0.14 * np.sin(xx / 8.0) * np.cos(yy / 10.0) + rng.uniform(-0.02, 0.02, (h - 24, w - 42))
        img[12 : h - 12, 32 : w - 10] = np.clip(tex[..., None], 0.08, 0.55)
        u16 = np.round(img * 65535.0).astype(np.uint16)
        fname = f"TestRoll_Frame{idx:03d}_imprint.tif"
        tifffile.imwrite(in_dir / fname, u16, photometric="rgb", compression="zlib")
        meta[fname] = {
            "crop_rect": [0.02, 0.05, 0.98, 0.95],
            "picture_rect": [0.10, 0.05, 0.98, 0.95],
            "imprint_data": {
                "shutter": "1/125s",
                "aperture": 2.8,
                "ev_comp": -0.7 if idx == 2 else 0.0,
                "focal_length_mm": 35.0,
                "exposure_override": "1/125s f/2.8 -0.7ev" if idx == 2 else "1/125s f/2.8 +0ev",
                "raw_text": "125 F2.8 -0.7 35mm" if idx == 2 else "125 F2.8 0.0 35mm",
            },
        }
    (in_dir / "imprint_metadata.json").write_text(json.dumps(meta), encoding="utf-8")

    script = Path(__file__).resolve().parents[1] / "scripts" / "headless_scan.py"

    # 1. orient-sheet
    orient_jpg = tmp_path / "orient.jpg"
    p_or = subprocess.run(
        [sys.executable, str(script), "orient-sheet", "--in", str(in_dir), "--out", str(orient_jpg), "--frames", "2", "--test-rotations"],
        capture_output=True,
        text=True,
        check=True,
    )
    or_data = json.loads(p_or.stdout)
    assert or_data["ok"] is True
    assert or_data["frame_count"] == 1
    assert orient_jpg.exists()

    # 2. export with portrait CCW90 on F02 + EXIF stamping + contact sheet
    exp_dir = tmp_path / "exports"
    p_ex = subprocess.run(
        [
            sys.executable,
            str(script),
            "export",
            "--in",
            str(in_dir),
            "--out",
            str(exp_dir),
            "--prefix",
            "TestRoll",
            "--mp",
            "0.2",
            "--camera-make",
            "Nikon",
            "--camera-model",
            "F6",
            "--lens-model",
            "35mm",
            "--focal",
            "35",
            "--film",
            "Kodak Gold 400",
            "--iso",
            "400",
            "--portraits",
            "2",
            "--contact-sheet",
            "auto",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    ex_data = json.loads(p_ex.stdout)
    assert ex_data["ok"] is True
    assert ex_data["count"] == 2
    assert Path(ex_data["contact_sheet"]).exists()

    f1 = exp_dir / "TestRoll_Frame001.jpg"
    f2 = exp_dir / "TestRoll_Frame002.jpg"
    with Image.open(f1) as im1, Image.open(f2) as im2:
        assert im1.width > im1.height  # landscape
        assert im2.height > im2.width  # rotated portrait CCW90

    exif2 = piexif.load(str(f2))
    assert exif2["0th"][piexif.ImageIFD.Make] == b"Nikon"
    assert exif2["0th"][piexif.ImageIFD.Model] == b"F6"
    assert exif2["Exif"][piexif.ExifIFD.ISOSpeedRatings] == 400
    assert exif2["Exif"][piexif.ExifIFD.ExposureTime] == (1, 125)
    assert exif2["Exif"][piexif.ExifIFD.FNumber] == (28, 10)
    assert exif2["Exif"][piexif.ExifIFD.ExposureBiasValue] == (-7, 10)
