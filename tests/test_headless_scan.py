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


def test_headless_scan_bw_mode_and_mixed_lens_per_frame_focal_length(tmp_path: Path):
    rng = np.random.default_rng(11)
    in_dir = tmp_path / "bw_roll"
    in_dir.mkdir()
    meta = {}
    for idx, fl in ((1, 35.0), (2, 50.0)):
        h, w = 240, 360
        img = np.full((h, w, 3), 0.70, dtype=np.float32)
        yy, xx = np.mgrid[12 : h - 12, 20 : w - 10].astype(np.float32)
        tex = 0.30 + 0.12 * np.sin(xx / 7.0) * np.cos(yy / 9.0) + rng.uniform(-0.02, 0.02, (h - 24, w - 30))
        img[12 : h - 12, 20 : w - 10] = np.clip(tex[..., None], 0.08, 0.55)
        fname = f"HP5_Frame{idx:03d}_imprint.tif"
        tifffile.imwrite(in_dir / fname, np.round(img * 65535.0).astype(np.uint16), photometric="rgb", compression="zlib")
        meta[fname] = {
            "crop_rect": [0.02, 0.05, 0.98, 0.95],
            "picture_rect": [0.10, 0.05, 0.98, 0.95],
            "imprint_data": {
                "shutter": "1/250s",
                "aperture": 4.0,
                "ev_comp": 0.0,
                "focal_length_mm": fl,
                "exposure_override": "1/250s f/4 +0ev",
                "raw_text": f"250 F4 0.0 {int(fl)}mm",
            },
        }
    (in_dir / "imprint_metadata.json").write_text(json.dumps(meta), encoding="utf-8")

    script = Path(__file__).resolve().parents[1] / "scripts" / "headless_scan.py"
    exp_dir = tmp_path / "bw_exports"
    p_ex = subprocess.run(
        [
            sys.executable,
            str(script),
            "export",
            "--in",
            str(in_dir),
            "--out",
            str(exp_dir),
            "--mode",
            "bw",
            "--prefix",
            "HP5",
            "--mp",
            "0.2",
            "--camera-make",
            "Nikon",
            "--camera-model",
            "F6",
            "--film",
            "Ilford HP5 Plus 400",
            "--iso",
            "400",
            "--contact-sheet",
            "",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(p_ex.stdout)
    assert data["ok"] is True
    assert data["count"] == 2

    ex1 = piexif.load(str(exp_dir / "HP5_Frame001.jpg"))
    ex2 = piexif.load(str(exp_dir / "HP5_Frame002.jpg"))
    assert ex1["Exif"][piexif.ExifIFD.LensModel] == b"35mm"
    assert ex2["Exif"][piexif.ExifIFD.LensModel] == b"50mm"
    assert ex1["Exif"][piexif.ExifIFD.FocalLength] == (35, 1)
    assert ex2["Exif"][piexif.ExifIFD.FocalLength] == (50, 1)


def test_headless_scan_calibration_preset_library_roundtrip(tmp_path: Path):
    script = Path(__file__).resolve().parents[1] / "scripts" / "headless_scan.py"
    lib_path = tmp_path / "capture_calibrations.json"

    # Save two presets with distinct stock/camera/light metadata
    p1 = subprocess.run(
        [
            sys.executable,
            str(script),
            "presets",
            "--library",
            str(lib_path),
            "save",
            "--stock",
            "Kodak Portra 800",
            "--mode",
            "c41",
            "--camera",
            "Sony ILCE-7CR",
            "--light",
            "Lento Dock 35",
            "--light-fw",
            "1.0.264",
            "--r",
            "201",
            "--g",
            "249",
            "--b",
            "80",
            "--shutter",
            "1/4",
            "--iso",
            "100",
            "--aperture",
            "8",
            "--notes",
            "Test Portra 800",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    d1 = json.loads(p1.stdout)
    assert d1["ok"] is True
    assert d1["name"] == "Kodak Portra 800 (Sony ILCE-7CR + Lento Dock 35)"
    assert d1["preset"]["camera"] == "Sony ILCE-7CR"
    assert d1["preset"]["light"] == "Lento Dock 35"
    assert d1["preset"]["light_firmware"] == "1.0.264"

    subprocess.run(
        [
            sys.executable,
            str(script),
            "presets",
            "--library",
            str(lib_path),
            "save",
            "--stock",
            "Ilford HP5 Plus 400",
            "--mode",
            "bw",
            "--camera",
            "Fujifilm X-T5",
            "--light",
            "Scanlight v4",
            "--w",
            "180",
            "--shutter",
            "1/15",
            "--iso",
            "125",
            "--aperture",
            "8",
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    # Filter list by stock, camera, light
    ls_portra = json.loads(
        subprocess.run(
            [sys.executable, str(script), "presets", "--library", str(lib_path), "list", "--stock", "portra", "--light", "lento"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    assert ls_portra["count"] == 1
    assert ls_portra["presets"][0]["r"] == 201

    # Case-insensitive show lookup
    sh = json.loads(
        subprocess.run(
            [sys.executable, str(script), "presets", "--library", str(lib_path), "show", "--name", "kodak portra 800 (sony ilce-7cr + lento dock 35)"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    assert sh["ok"] is True
    assert sh["preset"]["shutter_r"] == "1/4"

    # Delete preset
    dl = json.loads(
        subprocess.run(
            [sys.executable, str(script), "presets", "--library", str(lib_path), "delete", "--name", d1["name"]],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    assert dl["ok"] is True
    ls_all = json.loads(
        subprocess.run(
            [sys.executable, str(script), "presets", "--library", str(lib_path), "list"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    assert ls_all["count"] == 1

