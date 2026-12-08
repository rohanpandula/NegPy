"""Tests for optional inter-frame data imprint stitching, F6 OCR-to-EXIF, and imprint-aware crop/analysis."""

from __future__ import annotations

import numpy as np
import piexif
import pytest

from negpy.domain.models import WorkspaceConfig
from negpy.features.exposure.normalization import analyze_log_exposure_bounds, resolve_analysis_region
from negpy.features.metadata.writer import _parse_exposure_str
from negpy.services.capture.imprint import (
    ImprintData,
    _SEVEN_SEG_TEMPLATES,
    decode_f6_seven_segment,
    locate_red_imprint_band,
    parse_f6_imprint_text,
    read_f6_imprint,
    stitch_frame_with_imprint,
)


def test_parse_f6_imprint_text_handles_shutter_aperture_ev_focal_and_date():
    # Classic Nikon F6 inter-frame exposure print: shutter, aperture, EV bias, focal length, date.
    parsed = parse_f6_imprint_text("250 5.6 +0.3 50mm '26 12 08")
    assert parsed.shutter == "1/250s"
    assert parsed.aperture == pytest.approx(5.6)
    assert parsed.ev_comp == pytest.approx(0.3)
    assert parsed.focal_length_mm == pytest.approx(50.0)
    assert parsed.capture_date == "2026-12-08"

    override = parsed.exposure_override()
    assert override == "1/250s f/5.6 +0.3ev"
    # Verify NegPy's EXIF writer parses the generated exposure_override into standard EXIF tags.
    exif = _parse_exposure_str(override)
    assert exif[piexif.ExifIFD.ExposureTime] == (1, 250)
    assert exif[piexif.ExifIFD.FNumber] == (56, 10)
    assert exif[piexif.ExifIFD.ExposureBiasValue] == (3, 10)


def test_parse_f6_imprint_text_handles_explicit_formats_long_exposures_and_ocr_typos():
    long_exp = parse_f6_imprint_text('2" F16 -0.7 35mm')
    assert long_exp.shutter == "2s"
    assert long_exp.aperture == pytest.approx(16.0)
    assert long_exp.ev_comp == pytest.approx(-0.7)
    assert long_exp.focal_length_mm == pytest.approx(35.0)

    noisy = parse_f6_imprint_text("1/1OOO f/2.8")
    assert noisy.aperture == pytest.approx(2.8)
    bare_noisy = parse_f6_imprint_text("5OO 4.O")
    assert bare_noisy.shutter == "1/500s"
    assert bare_noisy.aperture == pytest.approx(4.0)


def test_read_f6_imprint_selects_best_rotation_and_returns_structured_data():
    strip = np.full((300, 48, 3), 0.85, dtype=np.float32)
    strip[80:220, 12:36] = 0.15  # dark imprint characters on clear base

    def fake_ocr(gray_u8: np.ndarray) -> str:
        # Only horizontal (landscape) rotation reads cleanly, mimicking vertical F6 print.
        if gray_u8.shape[1] > gray_u8.shape[0]:
            return "1000 2.8 -0.3 85mm"
        return "junk"

    data = read_f6_imprint(strip, ocr_runner=fake_ocr)
    assert isinstance(data, ImprintData)
    assert data.shutter == "1/1000s"
    assert data.aperture == pytest.approx(2.8)
    assert data.ev_comp == pytest.approx(-0.3)
    assert data.focal_length_mm == pytest.approx(85.0)


def test_stitch_frame_with_imprint_builds_wider_negative_and_isolates_color_analysis():
    # Build a synthetic film strip: [opaque holder top/bottom] + [Frame 1 (textured)] + [clear gap w/ F6 print] + [Frame 2]
    rng = np.random.default_rng(123)
    h, w = 480, 720
    strip_w = w + 180
    strip = np.full((h, strip_w, 3), 0.88, dtype=np.float32)
    # Opaque holder bars at top and bottom (would corrupt color analysis if included)
    strip[:10, :] = 0.002
    strip[-10:, :] = 0.002
    # Frame 1 textured picture: x = 10..710
    yy, xx = np.mgrid[12 : h - 12, 10 : w - 10].astype(np.float32)
    tex = 0.25 + 0.15 * np.sin(xx / 9.0) * np.cos(yy / 11.0) + rng.uniform(-0.04, 0.04, (h - 24, w - 20))
    strip[12 : h - 12, 10 : w - 10] = np.clip(tex[..., None], 0.08, 0.55)
    # Inter-frame clear gap: x = 710..752 (42 px) with dark F6 imprint characters inside
    strip[12 : h - 12, 710:752] = 0.90
    strip[140:340, 720:742] = 0.05  # dark Nikon F6 data imprint
    # Frame 2 (neighbor) starts at x = 752
    strip[12 : h - 12, 752:] = 0.22

    main_rgb = strip[:, :w].copy()
    shift_px = 70
    imprint_rgb = strip[:, shift_px : shift_px + w].copy()

    res = stitch_frame_with_imprint(
        main_rgb,
        imprint_rgb,
        side="right",
        ocr_runner=lambda g: "500 4.0 +0.3" if g.shape[1] > g.shape[0] else "",
    )
    out_h, out_w = res.stitched_rgb.shape[:2]
    assert out_h == h
    # Stitched image is wider than the original 35mm frame, stopping near the neighbor frame edge (~752 px).
    assert w + 25 <= out_w <= 765
    # Crop keeps BOTH picture and imprint strip; picture_rect covers ONLY the picture.
    px1, py1, px2, py2 = res.picture_rect
    cx1, cy1, cx2, cy2 = res.crop_rect
    assert cx1 == pytest.approx(px1)
    assert cy1 == pytest.approx(py1)
    assert cy2 == pytest.approx(py2)
    assert cx2 > px2 + 0.02  # imprint strip is retained in crop_rect
    # Color analysis using analysis_rect=picture_rect reads ONLY the picture (excludes clear gap & dark imprint/holder).
    an_roi, an_buf = resolve_analysis_region(res.stitched_rgb.shape, None, 0.05, res.picture_rect)
    assert an_roi is not None and an_buf == 0.0
    bounds = analyze_log_exposure_bounds(res.stitched_rgb, roi=an_roi, analysis_buffer=an_buf)
    assert min(bounds.floors) > -1.35
    assert max(bounds.ceils) < -0.18
    # OCR parsed F6 exposure into EXIF-ready override.
    assert res.imprint_data.exposure_override() == "1/500s f/4 +0.3ev"


def test_with_capture_import_applies_imprint_rects_and_exif_with_view_orientation():
    from negpy.desktop.controller import _PendingCaptureImport, _with_capture_import

    pending = _PendingCaptureImport(
        capture_roll="Gold400",
        capture_frame=7,
        view_turns=2,  # 180 deg live-view rotation
        view_mirror=False,
        imprint_crop_rect=(0.02, 0.03, 0.99, 0.97),
        imprint_analysis_rect=(0.02, 0.03, 0.92, 0.97),
        imprint_exposure="1/250s f/5.6 +0.3ev",
        imprint_focal_length_mm=50.0,
        imprint_capture_date="2026-12-08",
    )
    cfg = _with_capture_import(WorkspaceConfig(), pending)
    # 180-deg rotation mirrors both x and y: right-side imprint moves cleanly to the left side!
    assert cfg.geometry.crop_from_auto is False
    assert cfg.geometry.crop_rect == pytest.approx((0.01, 0.03, 0.98, 0.97), abs=1e-4)
    assert cfg.process.analysis_rect == pytest.approx((0.08, 0.03, 0.98, 0.97), abs=1e-4)
    assert cfg.metadata.exposure_override == "1/250s f/5.6 +0.3ev"
    assert cfg.metadata.focal_length_mm == pytest.approx(50.0)
    assert cfg.metadata.capture_date == "2026-12-08"
    assert cfg.metadata.capture_frame == 7


def _render_synthetic_f6_strip(
    shutter_slots: tuple[str, str, str, str],
    f_prefix: str,
    ap_slots: tuple[str, str],
    ev_sign: str,
    ev_slots: tuple[str, str],
    fl_slots: tuple[str, str, str] = (" ", "3", "5"),
    char_h: int = 80,
) -> np.ndarray:
    """Render a synthetic dark-on-light Nikon F6 7-segment LED strip with exact mask geometry."""
    u = float(char_h)
    w = int(round(u * 26.0))
    h = int(round(u * 1.8))
    y0 = int(round(u * 0.4))
    ev_right = u * 10.5
    fl_right = ev_right + u * 13.34
    cell_w = 0.74 * u
    slant = 0.14
    canvas = np.full((h, w), 255, dtype=np.uint8)

    boxes = (
        (0.28, 0.74, 0.00, 0.16),  # a
        (0.75, 0.98, 0.12, 0.46),  # b
        (0.75, 0.98, 0.54, 0.88),  # c
        (0.28, 0.74, 0.84, 1.00),  # d
        (0.02, 0.25, 0.54, 0.88),  # e
        (0.02, 0.25, 0.12, 0.46),  # f
        (0.28, 0.74, 0.42, 0.58),  # g
    )

    def draw_char(r_end: float, ch: str) -> None:
        if ch == " ":
            return
        x1 = r_end
        x0 = x1 - cell_w
        bits = _SEVEN_SEG_TEMPLATES[ch]
        for bit, (u0, u1, v0, v1) in zip(bits, boxes):
            if not bit:
                continue
            vc = 0.5 * (v0 + v1)
            su = slant * (0.5 - vc)
            px0 = max(0, int(round(x0 + (u0 + su) * cell_w)))
            px1 = min(w, int(round(x0 + (u1 + su) * cell_w)))
            py0 = max(0, int(round(y0 + v0 * char_h)))
            py1 = min(h, int(round(y0 + v1 * char_h)))
            canvas[py0:py1, px0:px1] = 18

    for off, ch in zip((-8.35, -7.57, -6.79, -6.01), shutter_slots):
        draw_char(ev_right + off * u, ch)
    draw_char(ev_right - 4.32 * u, f_prefix)
    draw_char(ev_right - 3.55 * u, ap_slots[0])
    draw_char(ev_right - 2.77 * u, ap_slots[1])
    if ev_sign in ("+", "-"):
        sx0, sx1 = ev_right - 2.35 * u, ev_right - 1.56 * u
        sw = sx1 - sx0
        canvas[int(y0 + 0.43 * char_h) : int(y0 + 0.57 * char_h), int(sx0 + 0.16 * sw) : int(sx0 + 0.84 * sw)] = 18
        if ev_sign == "+":
            canvas[int(y0 + 0.18 * char_h) : int(y0 + 0.82 * char_h), int(sx0 + 0.40 * sw) : int(sx0 + 0.64 * sw)] = 18
    draw_char(ev_right - 0.78 * u, ev_slots[0])
    draw_char(ev_right, ev_slots[1])
    for off, ch in zip((-1.56, -0.78, 0.00), fl_slots):
        draw_char(fl_right + off * u, ch)
    return canvas


def test_decode_f6_seven_segment_handles_shutter_aperture_ev_lo_and_focal_length():
    # 1/125s f/2.8 -2.3ev 35mm
    strip = _render_synthetic_f6_strip(("1", "2", "5", " "), "F", ("2", "8"), "-", ("2", "3"), (" ", "3", "5"))
    data, err = decode_f6_seven_segment(strip)
    assert err < 0.05
    assert data.shutter == "1/125s"
    assert data.aperture == pytest.approx(2.8)
    assert data.ev_comp == pytest.approx(-2.3)
    assert data.focal_length_mm == pytest.approx(35.0)
    assert data.exposure_override() == "1/125s f/2.8 -2.3ev"

    # Nikon F6 style topless 6 + lower 'o' trailing zero + 'Lo' underexposure + +1.0 EV
    strip_lo = _render_synthetic_f6_strip(("1", "6", "o", " "), " ", ("L", "o"), "+", ("1", "0"), (" ", "3", "5"))
    data_lo, err_lo = decode_f6_seven_segment(strip_lo)
    assert err_lo < 0.05
    assert data_lo.shutter == "1/160s"
    assert data_lo.aperture is None
    assert data_lo.ev_comp == pytest.approx(1.0)
    assert data_lo.focal_length_mm == pytest.approx(35.0)
    assert data_lo.exposure_override() == "1/160s +1ev"


def test_locate_red_imprint_band_isolates_red_led_on_clear_c41_base():
    # Simulate a vertical C-41 strip: picture on left (dark), clear base gap in middle with red LED digits.
    h, w = 800, 300
    rgb = np.full((h, w, 3), [0.85, 0.88, 0.90], dtype=np.float32)
    rgb[:, :80, :] = 0.25  # neighboring picture frame
    # Red LED imprint dips ONLY red channel on sparse vertical rows at x = 140..180
    for y in range(180, 620, 40):
        rgb[y : y + 12, 145:175, 0] = 0.12
    band = locate_red_imprint_band(rgb)
    assert band is not None
    x_lo, x_hi = band
    assert 138 <= x_lo <= 148
    assert 172 <= x_hi <= 182
