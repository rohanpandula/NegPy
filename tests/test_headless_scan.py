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


def test_station_flat_build_list_and_vignette_removal(tmp_path: Path):
    script = Path(__file__).resolve().parents[1] / "scripts" / "headless_scan.py"
    sys.path.insert(0, str(script.parent))
    import headless_pipeline as hp

    # Create a synthetic empty-gate flat with strong radial vignetting + subtle R/B tilt.
    h, w = 240, 360
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ny = (yy - h / 2.0) / (h / 2.0)
    nx = (xx - w / 2.0) / (w / 2.0)
    vignette = np.clip(1.0 - 0.28 * (nx**2 + ny**2), 0.45, 1.0)
    flat_rgb = np.stack([0.82 * vignette * (1.0 - 0.05 * nx), 0.85 * vignette, 0.78 * vignette * (1.0 + 0.04 * ny)], axis=-1)
    flat_tif = tmp_path / "empty_gate.tif"
    tifffile.imwrite(flat_tif, np.round(flat_rgb * 65535.0).astype(np.uint16), photometric="rgb", compression="zlib")

    flat_lib = tmp_path / "station_flats.json"
    p_bld = subprocess.run(
        [
            sys.executable,
            str(script),
            "flat",
            "--flat-library",
            str(flat_lib),
            "build",
            "--from-tiff",
            str(flat_tif),
            "--camera",
            "Sony ILCE-7CR",
            "--aperture",
            "8",
            "--dock",
            "Lento Dock 35",
            "--dock-fw",
            "1.0.264",
            "--no-ui-sync",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    res = json.loads(p_bld.stdout)
    assert res["ok"] is True
    assert res["station_key"] == "Sony ILCE-7CR | f/8 | Lento Dock 35"
    assert res["black_subtracted_verified"] is True
    assert Path(res["gain_path"]).exists()
    assert res["evenness"]["clipped"] is False
    assert res["evenness"]["spread"] < 0.04

    p_ls = subprocess.run(
        [sys.executable, str(script), "flat", "--flat-library", str(flat_lib), "list", "--camera", "7CR", "--aperture", "f/8"],
        capture_output=True,
        text=True,
        check=True,
    )
    ls = json.loads(p_ls.stdout)
    assert ls["count"] == 1

    # Verify flat application removes radial vignetting on a uniform subject under the same illumination.
    gain, gp, sk = hp.resolve_station_flat("auto", camera="Sony ILCE-7CR", aperture="8", dock="Lento Dock 35", library_path=str(flat_lib))
    assert gain is not None and gp == res["gain_path"] and sk == res["station_key"]
    subject_trans = np.array([0.45, 0.38, 0.30], dtype=np.float32)
    vignetted_scan = flat_rgb * subject_trans[None, None, :]
    corrected = hp.apply_station_flat(vignetted_scan, gain)
    # Corner-to-center ratio should recover tightly to ~1.0 across all 3 channels.
    center = corrected[h // 2 - 10 : h // 2 + 10, w // 2 - 10 : w // 2 + 10].mean(axis=(0, 1))
    corner = corrected[10:25, 10:25].mean(axis=(0, 1))
    assert np.all(np.abs(corner / center - 1.0) < 0.03)


def test_roll_dmin_uniformity_filtering_and_damped_balance():
    script = Path(__file__).resolve().parents[1] / "scripts" / "headless_scan.py"
    sys.path.insert(0, str(script.parent))
    import headless_pipeline as hp
    from negpy.features.exposure.normalization import LogNegativeBounds

    rng = np.random.default_rng(42)
    h, w = 240, 400
    pic_rect = (0.12, 0.04, 0.96, 0.96)
    base_rgb = np.array([0.78, 0.72, 0.65], dtype=np.float32)

    samples = []
    for fnum in (1, 2, 3):
        img = np.broadcast_to(base_rgb, (h, w, 3)).copy() + rng.normal(0.0, 0.004, (h, w, 3)).astype(np.float32)
        # Picture area darker than clear base
        img[10 : h - 10, 48 : w - 16] = np.clip(0.32 + rng.uniform(-0.12, 0.12, (h - 20, w - 64, 3)), 0.06, 0.58)
        # Inject synthetic Nikon F6 red LED imprint ticks (cyan dye -> R drops) inside the left rebate!
        img[40:180:8, 18:26, 0] *= 0.38
        s = hp.sample_frame_rebate_dmin(np.clip(img, 1e-4, 1.0), pic_rect, frame=fnum, side="left")
        assert s.accepted is True, f"Clean frame {fnum} unexpectedly rejected: {s}"
        samples.append(s)

    # Frame 4: strong vertical light leak across the left rebate -> must be rejected automatically!
    leaked = np.broadcast_to(base_rgb, (h, w, 3)).copy()
    leaked[10 : h - 10, 48 : w - 16] = 0.28
    grad = np.linspace(1.0, 0.35, h, dtype=np.float32)[:, None, None]
    leaked[:, :48, :] *= grad
    s_leak = hp.sample_frame_rebate_dmin(leaked, pic_rect, frame=4, side="left")
    assert s_leak.accepted is False
    samples.append(s_leak)

    pooled, summary = hp.pool_roll_dmin(samples)
    assert pooled is not None
    assert summary["accepted_count"] == 3
    assert summary["rejected_count"] == 1
    expected_log = np.log10(base_rgb)
    assert np.allclose(pooled, expected_log, atol=0.015)

    # Verify damped bounds pull an outlier frame tightly toward the roll baseline.
    normal_b = LogNegativeBounds((-1.20, -1.25, -1.30), (-0.11, -0.14, -0.19))
    outlier_b = LogNegativeBounds((-1.50, -1.20, -0.95), (0.20, -0.14, -0.45))
    roll_b, damped = hp.compute_damped_roll_bounds([normal_b, normal_b, normal_b, outlier_b], roll_base_log=pooled, damp=0.35)
    # Outlier's thin-end WB drift must be clamped well within max_wb_drift (0.12) of roll_b.ceils
    assert max(abs(damped[3].ceils[c] - roll_b.ceils[c]) for c in range(3)) <= 0.1201


def test_zone_tint_endpoint_preservation_cube_lut_and_export_with_grade_manifest(tmp_path: Path):
    script = Path(__file__).resolve().parents[1] / "scripts" / "headless_scan.py"
    sys.path.insert(0, str(script.parent))
    import headless_pipeline as hp

    # 1. Pre-curve density zone tinting: strictly 0 shift at pure black (Dmax) and paper white (Dmin)!
    ramp = np.logspace(-1.8, -0.05, 200, dtype=np.float32)
    img_ramp = np.repeat(ramp[:, None, None], 16, axis=1).repeat(3, axis=2)
    tinted = hp.apply_density_zone_tint(
        img_ramp,
        {"shadows": [0.06, -0.04, 0.02], "midtones": [-0.05, 0.05, 0.0], "highlights": [0.04, 0.0, -0.06]},
    )
    # Endpoints (row 0 = Dmax, row -1 = Dmin) stay identical; midtones shift visibly.
    assert np.allclose(tinted[0], img_ramp[0], rtol=1e-4, atol=1e-5)
    assert np.allclose(tinted[-1], img_ramp[-1], rtol=1e-4, atol=1e-5)
    assert float(np.max(np.abs(tinted[100] - img_ramp[100]))) > 0.005

    # 2. Adobe .cube 3D LUT parsing & trilinear interpolation
    cube_path = tmp_path / "warm_test.cube"
    n = 3
    lines = ['TITLE "Warm Test"', f"LUT_3D_SIZE {n}", "DOMAIN_MIN 0.0 0.0 0.0", "DOMAIN_MAX 1.0 1.0 1.0"]
    for bi in range(n):
        for gi in range(n):
            for ri in range(n):
                r, g, b = ri / (n - 1), gi / (n - 1), bi / (n - 1)
                lines.append(f"{min(1.0, r * 1.1):.6f} {g:.6f} {b * 0.85:.6f}")
    cube_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    lut = hp.load_cube_lut(str(cube_path))
    assert lut.size == 3
    mid_px = np.full((4, 4, 3), 0.5, dtype=np.float32)
    mapped = hp.apply_cube_lut(mid_px, lut, strength=1.0)
    assert np.isclose(mapped[0, 0, 0], 0.55, atol=1e-4)
    assert np.isclose(mapped[0, 0, 1], 0.50, atol=1e-4)
    assert np.isclose(mapped[0, 0, 2], 0.425, atol=1e-4)

    # 3. Stock crosstalk lookup (fuzzy match against bundled profiles)
    xname, xmat = hp.resolve_crosstalk_preset("Portra 800")
    assert xname is not None and "Portra 800" in xname and xmat is not None and len(xmat) == 9

    # 4. End-to-end export with roll_grade.json, roll_manifest.json (rotated_180), roll-Dmin, and .cube LUT
    rng = np.random.default_rng(99)
    in_dir = tmp_path / "graded_roll"
    in_dir.mkdir()
    meta = {}
    for idx in (1, 2):
        h, w = 220, 360
        arr = np.full((h, w, 3), 0.74, dtype=np.float32)
        yy, xx = np.mgrid[10 : h - 10, 44 : w - 12].astype(np.float32)
        tex = 0.28 + 0.12 * np.sin(xx / 9.0) * np.cos(yy / 11.0) + rng.uniform(-0.015, 0.015, (h - 20, w - 56))
        arr[10 : h - 10, 44 : w - 12] = np.clip(tex[..., None], 0.08, 0.52)
        fname = f"Portra_Frame{idx:03d}_imprint.tif"
        tifffile.imwrite(in_dir / fname, np.round(arr * 65535.0).astype(np.uint16), photometric="rgb", compression="zlib")
        meta[fname] = {
            "crop_rect": [0.02, 0.04, 0.98, 0.96],
            "picture_rect": [0.12, 0.04, 0.96, 0.96],
            "side": "left",
            "imprint_data": {"shutter": "1/60s", "aperture": 2.0, "ev_comp": 0.0, "focal_length_mm": 35.0, "exposure_override": "1/60s f/2 +0ev"},
        }
    (in_dir / "imprint_metadata.json").write_text(json.dumps(meta), encoding="utf-8")

    # Resumable manifest roundtrip
    man = {"roll": "Portra", "mode": "c41", "rotated_180": True, "imprint": True, "imprint_side": "left", "completed_frames": []}
    hp.record_manifest_frame(str(in_dir), man, frame_num=1, files=["Portra_Frame001_imprint.tif"], pos_mm=38.0)
    hp.record_manifest_frame(str(in_dir), man, frame_num=2, files=["Portra_Frame002_imprint.tif"], pos_mm=76.0)
    reloaded = hp.load_roll_manifest(str(in_dir))
    assert reloaded is not None and reloaded["last_frame"] == 2 and reloaded["last_pos_mm"] == 76.0

    # Two-tier roll_grade.json
    grade = {
        "version": 1,
        "roll": {
            "D": 0.05,
            "R_C": 0.02,
            "G_M": -0.01,
            "B_Y": 0.03,
            "tone_mode": "soft",
            "crosstalk_profile": "Portra 800",
            "crosstalk_strength": 0.5,
            "zone_tint": {"shadows": [0.01, 0.0, -0.01], "midtones": [0.0, 0.0, 0.0], "highlights": [0.0, 0.0, 0.0]},
            "lut_cube": str(cube_path),
            "lut_strength": 0.6,
        },
        "frames": {"2": {"dD": -0.1, "dY": -0.02}},
    }
    (in_dir / "roll_grade.json").write_text(json.dumps(grade), encoding="utf-8")

    exp_dir = tmp_path / "graded_exports"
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
            "Portra",
            "--mp",
            "0.15",
            "--flat",
            "none",
            "--contact-sheet",
            "",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(p_ex.stdout)
    assert out["ok"] is True
    assert out["count"] == 2
    assert out["roll_dmin"] is not None and out["roll_dmin"]["accepted_count"] == 2
    assert out["grade_path"].endswith("roll_grade.json")
    assert np.isclose(out["frames"][0]["grade"]["D"], 0.05)
    assert np.isclose(out["frames"][1]["grade"]["D"], -0.05)
    assert out["frames"][0]["grade"]["tone_mode"] == "soft"


def test_face_weighted_metering_deltas():
    script = Path(__file__).resolve().parents[1] / "scripts" / "headless_scan.py"
    sys.path.insert(0, str(script.parent))
    import headless_pipeline as hp

    # Underexposed greenish face -> should brighten (negative dD) and reduce cyan / add warmth
    dark_green_face = np.full((200, 200, 3), [55, 78, 52], dtype=np.uint8)
    res = hp.evaluate_face_metering(
        lambda: dark_green_face,
        weight=0.5,
        detector_fn=lambda _img: [(50, 40, 100, 120, 0.95)],
    )
    assert res["faces"] == 1
    assert res["dD"] < -0.05  # negative density = brighter print
    assert res["dC"] < 0.0  # negative wb_cyan adds red to counteract green/cyan cast
    assert res["dM"] > 0.0  # positive wb_magenta counteracts green cast

    # No faces detected -> strictly zero deltas
    none_res = hp.compute_face_metering_deltas(dark_green_face, [], weight=0.5)
    assert none_res == {"faces": 0, "dD": 0.0, "dC": 0.0, "dM": 0.0, "dY": 0.0}


