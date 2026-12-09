"""Clean-room headless film scanning pipeline helpers for `scripts/headless_scan.py`.

Reuses NegPy's flat-field, density normalization, crosstalk, and chart-fitting primitives
without touching core `negpy/` modules (keeping upstream PRs #1791/#1792 isolated).

Provides:
1. Station flat-field gain profiles keyed by `(camera, aperture, dock)` with black-level checks.
2. Uniformity-filtered roll-wide film-base (`Dmin`) pooling + damped per-frame balance.
3. Two-tier printer grading (`roll_grade.json`), pre-curve density-space zone tinting,
   stock dye-crosstalk lookup, and Adobe `.cube` 3D LUT application.
4. Atomic resumable roll manifests (`roll_manifest.json`).
5. Optional YuNet ONNX (`face_detection_yunet_2023mar`) face-weighted portrait metering.
"""

from __future__ import annotations

import datetime
import json
import math
import os
import re
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import negpy_core
import numpy as np

from negpy.features.exposure.normalization import (
    LogNegativeBounds,
    pool_frame_bounds,
)
from negpy.features.flatfield.logic import (
    Evenness,
    check_copy,
    check_reference,
    compute_gain,
    gain_token,
)

# ---------------------------------------------------------------------------
# 1. Station Flat-Field Profiles (camera + aperture + dock)
# ---------------------------------------------------------------------------

YUNET_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)


def _negpy_user_dir() -> str:
    try:
        from negpy.kernel.system.config import APP_CONFIG

        return os.path.dirname(os.path.abspath(APP_CONFIG.settings_db_path))
    except Exception:
        return os.path.expanduser("~/Documents/NegPy")


def default_station_flats_path() -> str:
    env_path = os.environ.get("NEGPY_STATION_FLATS_PATH")
    if env_path:
        return os.path.abspath(os.path.expanduser(env_path))
    return os.path.join(_negpy_user_dir(), "station_flats.json")


def default_station_flats_dir(library_path: Optional[str] = None) -> str:
    if library_path:
        return os.path.join(os.path.dirname(os.path.abspath(library_path)), "station_flats")
    if os.environ.get("NEGPY_STATION_FLATS_PATH"):
        return os.path.join(os.path.dirname(default_station_flats_path()), "station_flats")
    try:
        from negpy.kernel.system.config import APP_CONFIG

        return os.path.abspath(APP_CONFIG.flatfield_dir)
    except Exception:
        return os.path.join(_negpy_user_dir(), "flatfield")


def normalize_aperture_label(aperture: str) -> str:
    s = str(aperture or "").strip()
    if not s:
        return ""
    if s.lower().startswith("f/"):
        s = s[2:].strip()
    try:
        v = float(s)
        return f"f/{v:g}"
    except ValueError:
        return f"f/{s}"


def station_profile_key(camera: str, aperture: str, dock: str) -> str:
    cam = str(camera or "").strip() or "Unknown Camera"
    ap = normalize_aperture_label(aperture) or "f/?"
    dk = str(dock or "").strip() or "Unknown Light"
    return f"{cam} | {ap} | {dk}"


def _slug(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return s or "station"


def verify_raw_black_level(raw_path: str) -> dict[str, Any]:
    """Verify raw file black-level metadata so flat division operates on black-subtracted counts."""
    import rawpy

    with rawpy.imread(raw_path) as raw:
        bl = [int(v) for v in (raw.black_level_per_channel or [])]
        wl = int(raw.white_level or 0)
        cwl = [int(v) for v in (raw.camera_white_level_per_channel or [])]
        vis = raw.raw_image_visible
        p01 = float(np.percentile(vis, 1)) if vis.size else 0.0
        p99 = float(np.percentile(vis, 99)) if vis.size else 0.0
        bl_min = min(bl) if bl else 0
        # LibRaw's `postprocess()` subtracts `black_level_per_channel` from every photosite and
        # `_user_sat(raw)` adjusts the white ceiling by the same black offset.
        verified = bool(wl > bl_min and p99 > bl_min)
        return {
            "path": os.path.abspath(raw_path),
            "black_level_per_channel": bl,
            "white_level": wl,
            "camera_white_level_per_channel": cwl,
            "raw_p01": round(p01, 1),
            "raw_p99": round(p99, 1),
            "black_subtracted_verified": verified,
        }


def load_station_flats(library_path: Optional[str] = None) -> dict[str, dict[str, Any]]:
    path = library_path or default_station_flats_path()
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, dict) and isinstance(raw.get("stations"), dict):
        return {str(k): dict(v) for k, v in raw["stations"].items() if isinstance(v, dict)}
    return {}


def save_station_flats(entries: dict[str, dict[str, Any]], library_path: Optional[str] = None) -> str:
    path = os.path.abspath(library_path or default_station_flats_path())
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "version": 1,
        "updated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "stations": dict(sorted(entries.items(), key=lambda kv: kv[0].lower())),
    }
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)
    return path


def bake_station_flat(
    flat_rgb: np.ndarray,
    *,
    camera: str,
    aperture: str,
    dock: str,
    dock_firmware: str = "",
    mode: str = "c41",
    levels: Sequence[int] = (0, 0, 0),
    shutter: str = "",
    iso: str = "",
    black_level_checks: Optional[list[dict[str, Any]]] = None,
    station_name: Optional[str] = None,
    out_flat_path: Optional[str] = None,
    library_path: Optional[str] = None,
    notes: str = "",
    sync_ui_profile: bool = True,
) -> dict[str, Any]:
    """Compute per-band flat-field gain map via NegPy's `compute_gain` and save a station profile."""
    arr = np.asarray(flat_rgb, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 linear flat image, got shape {arr.shape}")
    if float(arr.max()) > 2.0:
        arr = arr / 65535.0
    arr = np.ascontiguousarray(np.clip(arr, 0.0, None), dtype=np.float32)

    gain = np.ascontiguousarray(compute_gain(arr), dtype=np.float32)
    ev: Evenness = check_reference(arr, gain)
    tok = gain_token(gain)
    ref_small = check_copy(arr)

    key = station_name or station_profile_key(camera, aperture, dock)
    if out_flat_path:
        gain_path = os.path.abspath(out_flat_path)
    else:
        gain_dir = default_station_flats_dir(library_path)
        os.makedirs(gain_dir, exist_ok=True)
        gain_path = os.path.join(gain_dir, f"station_{_slug(key)}.npz")
    os.makedirs(os.path.dirname(gain_path), exist_ok=True)

    np.savez_compressed(
        gain_path,
        gain=gain.astype(np.float32),
        token=tok,
        name=key,
        layout="sensor",
        reference=ref_small.astype(np.float16),
        check=np.array([ev.low, ev.high, ev.color, float(ev.clipped)], dtype=np.float64),
    )

    ui_profile_id = ""
    if sync_ui_profile and library_path is None and not os.environ.get("NEGPY_STATION_FLATS_PATH"):
        try:
            from negpy.services.assets.flatfield import FlatFieldProfiles

            ui_profile_id = FlatFieldProfiles.import_gain(gain, name=key, source=gain_path)
        except Exception:
            ui_profile_id = ""

    bl_verified = (
        all(bool(c.get("black_subtracted_verified", False)) for c in black_level_checks)
        if black_level_checks
        else True
    )
    entry: dict[str, Any] = {
        "station_key": key,
        "camera": str(camera or ""),
        "aperture": normalize_aperture_label(aperture),
        "dock": str(dock or ""),
        "dock_firmware": str(dock_firmware or ""),
        "mode": str(mode or "c41"),
        "levels": [int(v) for v in levels],
        "shutter": str(shutter or ""),
        "iso": str(iso or ""),
        "gain_path": gain_path,
        "gain_shape": list(gain.shape),
        "token": tok,
        "ui_profile_id": ui_profile_id,
        "black_subtracted_verified": bl_verified,
        "black_level_checks": black_level_checks or [],
        "evenness": {
            "low": round(float(ev.low), 5),
            "high": round(float(ev.high), 5),
            "color": round(float(ev.color), 5),
            "spread": round(float(ev.spread), 5),
            "clipped": bool(ev.clipped),
        },
        "created_at": datetime.date.today().isoformat(),
        "notes": str(notes or ""),
    }
    entries = load_station_flats(library_path)
    entries[key] = entry
    lib_saved = save_station_flats(entries, library_path)
    return {**entry, "library": lib_saved}


def load_gain_map(path: str) -> tuple[np.ndarray, str]:
    """Load a baked `.npz` flat-field gain map or bake one on the fly from a linear TIFF."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Flat-field file not found: {path}")
    if path.lower().endswith(".npz"):
        with np.load(path, allow_pickle=False) as data:
            gain = np.ascontiguousarray(data["gain"], dtype=np.float32)
            tok = str(data["token"]) if "token" in data.files else gain_token(gain)
            return gain, tok
    import tifffile

    arr = tifffile.imread(path).astype(np.float32)
    if float(arr.max()) > 2.0:
        arr /= 65535.0
    gain = np.ascontiguousarray(compute_gain(arr), dtype=np.float32)
    return gain, gain_token(gain)


def resolve_station_flat(
    flat_arg: Optional[str],
    *,
    camera: str = "",
    aperture: str = "",
    dock: str = "",
    manifest_flat: Optional[str] = None,
    library_path: Optional[str] = None,
) -> tuple[Optional[np.ndarray], Optional[str], Optional[str]]:
    """Resolve a flat-field gain map from explicit path, station key, manifest, or `auto` lookup.

    Returns `(gain_array, gain_path, station_key)` or `(None, None, None)`.
    """
    if not flat_arg or str(flat_arg).strip().lower() in ("none", "off", "false"):
        return None, None, None

    arg = str(flat_arg).strip()
    if arg.lower() != "auto":
        if os.path.exists(arg):
            gain, _tok = load_gain_map(arg)
            return gain, os.path.abspath(arg), None
        entries = load_station_flats(library_path)
        for k, v in entries.items():
            if k == arg or k.lower() == arg.lower():
                gp = str(v.get("gain_path") or "")
                if gp and os.path.exists(gp):
                    gain, _tok = load_gain_map(gp)
                    return gain, gp, k
        raise FileNotFoundError(f"Flat-field profile or file not found: {arg}")

    # `auto` mode: prefer manifest's explicit flat path first, then (camera, aperture, dock) match.
    if manifest_flat and os.path.exists(manifest_flat):
        gain, _tok = load_gain_map(manifest_flat)
        return gain, os.path.abspath(manifest_flat), None

    entries = load_station_flats(library_path)
    if not entries:
        return None, None, None
    key = station_profile_key(camera, aperture, dock)
    if key in entries:
        gp = str(entries[key].get("gain_path") or "")
        if gp and os.path.exists(gp):
            gain, _tok = load_gain_map(gp)
            return gain, gp, key

    # Relaxed match on camera + dock + normalized aperture
    cam_l = camera.strip().lower()
    ap_l = normalize_aperture_label(aperture).lower()
    dk_l = dock.strip().lower()
    for k, v in entries.items():
        if cam_l and cam_l not in str(v.get("camera", "")).lower():
            continue
        if ap_l and ap_l != normalize_aperture_label(str(v.get("aperture", ""))).lower():
            continue
        if dk_l and dk_l not in str(v.get("dock", "")).lower():
            continue
        gp = str(v.get("gain_path") or "")
        if gp and os.path.exists(gp):
            gain, _tok = load_gain_map(gp)
            return gain, gp, k
    return None, None, None


def apply_station_flat(rgb_f32: np.ndarray, gain: Optional[np.ndarray]) -> np.ndarray:
    """Apply a smooth per-band flat-field gain map to linear float32 RGB image."""
    if gain is None:
        return rgb_f32
    img = np.ascontiguousarray(rgb_f32, dtype=np.float32)
    g = np.ascontiguousarray(gain, dtype=np.float32)
    if g.shape[:2] != img.shape[:2]:
        g = negpy_core.resize_linear(g, (img.shape[1], img.shape[0]))
    out = negpy_core.multiply(img, np.ascontiguousarray(g, dtype=np.float32))
    return np.ascontiguousarray(np.maximum(out, 1e-6), dtype=np.float32)


# ---------------------------------------------------------------------------
# 2. Uniformity-Filtered Roll-Wide Film Base (Dmin) Pooling + Damped Balance
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RebateSample:
    frame: int
    base_log: Optional[tuple[float, float, float]]
    accepted: bool
    reason: str
    spatial_std_log: float
    iqr_log: float
    pixel_count: int


def sample_frame_rebate_dmin(
    rgb_f32: np.ndarray,
    picture_rect: Optional[tuple[float, float, float, float]],
    *,
    frame: int = 0,
    side: str = "auto",
    max_spatial_std_log: float = 0.035,
    max_iqr_log: float = 0.085,
    min_pixels: int = 120,
) -> RebateSample:
    """Sample clear film base from the inter-frame rebate outside `picture_rect`.

    Masks out Nikon F6 red LED imprints (via red-band localization + chroma outlier rejection)
    and rejects non-uniform, light-leaked, or holder-clipped rebates automatically.
    """
    h, w = rgb_f32.shape[:2]
    if h < 16 or w < 16:
        return RebateSample(frame, None, False, "image_too_small", 0.0, 0.0, 0)

    if picture_rect is not None:
        px1 = max(0, min(w, int(round(picture_rect[0] * w))))
        py1 = max(0, min(h, int(round(picture_rect[1] * h))))
        px2 = max(0, min(w, int(round(picture_rect[2] * w))))
        py2 = max(0, min(h, int(round(picture_rect[3] * h))))
    else:
        px1, py1, px2, py2 = int(round(w * 0.06)), int(round(h * 0.04)), int(round(w * 0.94)), int(round(h * 0.96))

    # Avoid outer 1% holder edge and top/bottom 6% sprocket-hole zone.
    y0 = max(int(round(h * 0.06)), py1 + int(round((py2 - py1) * 0.04)))
    y1 = min(int(round(h * 0.94)), py2 - int(round((py2 - py1) * 0.04)))
    if y1 - y0 < 12:
        return RebateSample(frame, None, False, "rebate_too_short", 0.0, 0.0, 0)

    outer_pad = max(2, int(round(w * 0.008)))
    inner_pad = max(2, int(round(w * 0.004)))
    left_w = max(0, (px1 - inner_pad) - outer_pad)
    right_w = max(0, (w - outer_pad) - (px2 + inner_pad))

    if side == "left":
        chosen = "left" if left_w >= 6 else None
    elif side == "right":
        chosen = "right" if right_w >= 6 else None
    else:
        if max(left_w, right_w) < 6:
            chosen = None
        else:
            chosen = "left" if left_w >= right_w else "right"

    if chosen is None:
        return RebateSample(frame, None, False, "no_rebate_margin", 0.0, 0.0, 0)

    if chosen == "left":
        rx0, rx1 = outer_pad, max(outer_pad + 1, px1 - inner_pad)
    else:
        rx0, rx1 = min(w - outer_pad - 1, px2 + inner_pad), w - outer_pad

    strip = np.asarray(rgb_f32[y0:y1, rx0:rx1], dtype=np.float32)
    if strip.size == 0 or strip.shape[1] < 4:
        return RebateSample(frame, None, False, "empty_rebate", 0.0, 0.0, 0)

    # Mask out red F6 LED imprint columns if detected inside the rebate strip.
    col_mask = np.ones(strip.shape[1], dtype=bool)
    try:
        from negpy.services.capture.imprint import locate_red_imprint_band

        band = locate_red_imprint_band(strip)
        if band is not None:
            bx0, bx1 = band
            pad_b = max(2, int(round((bx1 - bx0) * 0.2)))
            col_mask[max(0, bx0 - pad_b) : min(strip.shape[1], bx1 + pad_b)] = False
    except Exception:
        pass

    # If the LED band covered most of the narrow strip, keep all columns and rely on pixel-level LED masking.
    if int(col_mask.sum()) >= max(3, strip.shape[1] // 4):
        work = strip[:, col_mask, :]
    else:
        work = strip

    log_strip = np.log10(np.maximum(work, 1e-6))
    # Reject red F6 LED pixels (cyan dye drop -> R dips sharply below G/B) and dark dust specks via MAD.
    r_minus_g = log_strip[..., 0] - log_strip[..., 1]
    luma_log = 0.299 * log_strip[..., 0] + 0.587 * log_strip[..., 1] + 0.114 * log_strip[..., 2]

    rg_med = float(np.median(r_minus_g))
    rg_mad = max(0.008, 1.4826 * float(np.median(np.abs(r_minus_g - rg_med))))
    l_med = float(np.median(luma_log))
    l_mad = max(0.012, 1.4826 * float(np.median(np.abs(luma_log - l_med))))

    # Keep pixels close to the rebate's clear-base core (masks out red LEDs, dust, dark holder slivers).
    good_mask = (np.abs(r_minus_g - rg_med) <= 2.5 * rg_mad) & (luma_log >= l_med - 2.5 * l_mad) & (luma_log <= l_med + 3.0 * l_mad)
    n_good = int(good_mask.sum())
    if n_good < min_pixels:
        return RebateSample(frame, None, False, "too_few_clean_pixels", 0.0, 0.0, n_good)

    clean_pts = log_strip[good_mask]
    base_med: tuple[float, float, float] = (
        float(np.median(clean_pts[:, 0])),
        float(np.median(clean_pts[:, 1])),
        float(np.median(clean_pts[:, 2])),
    )
    iqr_per_ch = [float(np.percentile(clean_pts[:, c], 90) - np.percentile(clean_pts[:, c], 10)) for c in range(3)]
    iqr_log = max(iqr_per_ch)

    # Spatial uniformity check across 4 vertical quarters (catches directional light leaks & gradients).
    n_segs = 4
    seg_h = log_strip.shape[0] // n_segs
    seg_meds = []
    for s in range(n_segs):
        sy0, sy1 = s * seg_h, (s + 1) * seg_h if s < n_segs - 1 else log_strip.shape[0]
        sm = good_mask[sy0:sy1]
        if int(sm.sum()) >= max(16, min_pixels // 8):
            seg_pts = log_strip[sy0:sy1][sm]
            seg_meds.append([float(np.median(seg_pts[:, c])) for c in range(3)])
    if len(seg_meds) < 3:
        return RebateSample(frame, None, False, "incomplete_vertical_coverage", 0.0, round(iqr_log, 5), n_good)
    seg_arr = np.asarray(seg_meds, dtype=np.float64)
    spatial_std_log = float(np.max(np.std(seg_arr, axis=0)))

    # Sanity check: clear negative base must not be darker than the picture's median density.
    pic_patch = rgb_f32[py1:py2, px1:px2]
    if pic_patch.size > 0:
        # Subsample picture patch for fast check
        step_y = max(1, pic_patch.shape[0] // 64)
        step_x = max(1, pic_patch.shape[1] // 64)
        pic_log = np.log10(np.maximum(pic_patch[::step_y, ::step_x], 1e-6))
        pic_luma_med = float(np.median(0.299 * pic_log[..., 0] + 0.587 * pic_log[..., 1] + 0.114 * pic_log[..., 2]))
        rebate_luma = 0.299 * base_med[0] + 0.587 * base_med[1] + 0.114 * base_med[2]
        if rebate_luma < pic_luma_med - 0.02:
            return RebateSample(frame, base_med, False, "darker_than_picture", round(spatial_std_log, 5), round(iqr_log, 5), n_good)

    if spatial_std_log > max_spatial_std_log:
        return RebateSample(frame, base_med, False, "non_uniform_rebate", round(spatial_std_log, 5), round(iqr_log, 5), n_good)
    if iqr_log > max_iqr_log:
        return RebateSample(frame, base_med, False, "noisy_or_leaked_rebate", round(spatial_std_log, 5), round(iqr_log, 5), n_good)

    return RebateSample(frame, base_med, True, "ok", round(spatial_std_log, 5), round(iqr_log, 5), n_good)


def pool_roll_dmin(
    samples: Sequence[RebateSample],
    *,
    outlier_tol_log: float = 0.08,
) -> tuple[Optional[tuple[float, float, float]], dict[str, Any]]:
    """Pool one roll-median `Dmin` (per-channel log10 transmittance) from uniformity-accepted rebates."""
    accepted = [s for s in samples if s.accepted and s.base_log is not None]
    rejected = [s for s in samples if not s.accepted]
    if not accepted:
        return None, {
            "accepted_count": 0,
            "rejected_count": len(rejected),
            "rejected_frames": [{"frame": s.frame, "reason": s.reason, "spatial_std_log": s.spatial_std_log, "iqr_log": s.iqr_log} for s in rejected],
        }

    arr = np.asarray([s.base_log for s in accepted], dtype=np.float64)
    med = np.median(arr, axis=0)
    if len(arr) >= 3:
        dists = np.max(np.abs(arr - med[None, :]), axis=1)
        inlier_mask = dists <= outlier_tol_log
        if not inlier_mask.any():
            inlier_mask = np.ones(len(arr), dtype=bool)
    else:
        inlier_mask = np.ones(len(arr), dtype=bool)

    inliers = arr[inlier_mask]
    pooled: tuple[float, float, float] = (
        float(np.median(inliers[:, 0])),
        float(np.median(inliers[:, 1])),
        float(np.median(inliers[:, 2])),
    )
    extra_rejected = [
        {"frame": accepted[i].frame, "reason": "roll_dmin_outlier", "spatial_std_log": accepted[i].spatial_std_log, "iqr_log": accepted[i].iqr_log}
        for i in range(len(accepted))
        if not inlier_mask[i]
    ]
    return pooled, {
        "roll_base_log": [round(v, 5) for v in pooled],
        "accepted_count": int(inlier_mask.sum()),
        "rejected_count": len(rejected) + len(extra_rejected),
        "accepted_frames": [accepted[i].frame for i in range(len(accepted)) if inlier_mask[i]],
        "rejected_frames": [
            {"frame": s.frame, "reason": s.reason, "spatial_std_log": s.spatial_std_log, "iqr_log": s.iqr_log}
            for s in rejected
        ]
        + extra_rejected,
    }


def compute_damped_roll_bounds(
    per_frame_bounds: Sequence[LogNegativeBounds],
    roll_base_log: Optional[tuple[float, float, float]] = None,
    *,
    damp: float = 0.35,
    max_wb_drift: float = 0.12,
    max_floor_drift: float = 0.30,
) -> tuple[LogNegativeBounds, list[LogNegativeBounds]]:
    """Pool roll bounds via NegPy's `pool_frame_bounds`, anchor to `roll_base_log`, and damp per-frame deltas."""
    if not per_frame_bounds:
        raise ValueError("per_frame_bounds must be non-empty")

    floors_arr = np.asarray([b.floors for b in per_frame_bounds], dtype=np.float64)
    ceils_arr = np.asarray([b.ceils for b in per_frame_bounds], dtype=np.float64)
    roll_bounds, _outliers = pool_frame_bounds(floors_arr, ceils_arr)

    # Anchor the roll's thin-end color balance to the measured clear-base Dmin while preserving
    # the roll's thin-end luma offset above Dmin (so shadows never lift/crush).
    rc = np.asarray(roll_bounds.ceils, dtype=np.float64)
    rf = np.asarray(roll_bounds.floors, dtype=np.float64)
    if roll_base_log is not None:
        base = np.asarray(roll_base_log, dtype=np.float64)
        w = np.array([0.299, 0.587, 0.114], dtype=np.float64)
        # Preserve each channel's physical base color; keep luma headroom matching pooled ceils.
        luma_delta = float(np.dot(w, rc - base))
        anchored_ceils = base + min(0.0, luma_delta)
        # Keep the roll's per-channel density span anchored cleanly above base.
        span = np.maximum(0.15, rc - rf)
        rc = anchored_ceils
        rf = rc - span
        roll_bounds = LogNegativeBounds(
            (float(rf[0]), float(rf[1]), float(rf[2])),
            (float(rc[0]), float(rc[1]), float(rc[2])),
        )

    alpha = float(np.clip(damp, 0.0, 1.0))
    out: list[LogNegativeBounds] = []
    for b in per_frame_bounds:
        fc = np.asarray(b.ceils, dtype=np.float64)
        ff = np.asarray(b.floors, dtype=np.float64)
        dc = np.clip(alpha * (fc - rc), -max_wb_drift, max_wb_drift)
        df = np.clip(alpha * (ff - rf), -max_floor_drift, max_floor_drift)
        new_c = rc + dc
        new_f = np.minimum(rf + df, new_c - 0.10)
        out.append(
            LogNegativeBounds(
                (float(new_f[0]), float(new_f[1]), float(new_f[2])),
                (float(new_c[0]), float(new_c[1]), float(new_c[2])),
            )
        )
    return roll_bounds, out


# ---------------------------------------------------------------------------
# 3. Two-Tier Printer Grading (`roll_grade.json`), Density Zone Tinting,
#    Stock Dye-Crosstalk Presets, and Adobe `.cube` 3D LUT
# ---------------------------------------------------------------------------


def load_roll_grade(path: Optional[str], input_dir: Optional[str] = None) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """Load `roll_grade.json` from an explicit path or auto-discover `<input_dir>/roll_grade.json`."""
    candidate = path
    if not candidate and input_dir:
        auto_p = os.path.join(input_dir, "roll_grade.json")
        if os.path.exists(auto_p):
            candidate = auto_p
    if not candidate:
        return None, None
    if not os.path.exists(candidate):
        raise FileNotFoundError(f"roll_grade.json not found: {candidate}")
    with open(candidate, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid roll_grade.json format in {candidate}")
    return data, os.path.abspath(candidate)


def _merge_zone_tint(base_zt: Any, frame_zt: Any) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for band in ("shadows", "midtones", "highlights"):
        bv = base_zt.get(band, [0.0, 0.0, 0.0]) if isinstance(base_zt, dict) else [0.0, 0.0, 0.0]
        fv = frame_zt.get(band, [0.0, 0.0, 0.0]) if isinstance(frame_zt, dict) else [0.0, 0.0, 0.0]
        out[band] = [float(bv[i]) + float(fv[i]) for i in range(3)]
    return out


def resolve_frame_grade(grade_doc: Optional[dict[str, Any]], frame_num: int) -> dict[str, Any]:
    """Combine roll-wide printer defaults with optional per-frame deltas (`dD/dC/dM/dY`)."""
    roll = grade_doc.get("roll", {}) if isinstance(grade_doc, dict) else {}
    if not isinstance(roll, dict):
        roll = {}
    frames = grade_doc.get("frames", {}) if isinstance(grade_doc, dict) else {}
    f_ov: dict[str, Any] = {}
    if isinstance(frames, dict):
        for key in (str(frame_num), f"{frame_num:02d}", f"{frame_num:03d}", f"F{frame_num:02d}", f"F{frame_num:03d}"):
            if key in frames and isinstance(frames[key], dict):
                f_ov = frames[key]
                break

    eff_d = float(roll.get("D", 0.0)) + float(f_ov.get("dD", f_ov.get("D", 0.0)))
    eff_c = float(roll.get("R_C", roll.get("C", 0.0))) + float(f_ov.get("dC", f_ov.get("dR_C", 0.0)))
    eff_m = float(roll.get("G_M", roll.get("M", 0.0))) + float(f_ov.get("dM", f_ov.get("dG_M", 0.0)))
    eff_y = float(roll.get("B_Y", roll.get("Y", 0.0))) + float(f_ov.get("dY", f_ov.get("dB_Y", 0.0)))

    tone_mode = str(f_ov.get("tone_mode") or roll.get("tone_mode") or "normal").strip().lower()
    grey_point = f_ov.get("grey_point") if "grey_point" in f_ov else roll.get("grey_point")
    zone_tint = _merge_zone_tint(roll.get("zone_tint"), f_ov.get("zone_tint"))
    lut_cube = f_ov.get("lut_cube") if "lut_cube" in f_ov else roll.get("lut_cube")
    lut_strength = float(f_ov.get("lut_strength", roll.get("lut_strength", 1.0)))

    return {
        "D": eff_d,
        "R_C": eff_c,
        "G_M": eff_m,
        "B_Y": eff_y,
        "tone_mode": tone_mode if tone_mode in ("normal", "soft") else "normal",
        "grey_point": grey_point,
        "paper_profile": str(f_ov.get("paper_profile") or roll.get("paper_profile") or "neutral"),
        "cast_removal": float(f_ov.get("cast_removal", roll.get("cast_removal", 0.5))),
        "crosstalk_profile": f_ov.get("crosstalk_profile", roll.get("crosstalk_profile")),
        "crosstalk_strength": float(f_ov.get("crosstalk_strength", roll.get("crosstalk_strength", 0.0))),
        "crosstalk_matrix": f_ov.get("crosstalk_matrix", roll.get("crosstalk_matrix")),
        "zone_tint": zone_tint,
        "lut_cube": lut_cube,
        "lut_strength": float(np.clip(lut_strength, 0.0, 1.0)),
    }


def resolve_crosstalk_preset(
    profile_name: Optional[str],
    explicit_matrix: Optional[Sequence[float]] = None,
) -> tuple[Optional[str], Optional[tuple[float, ...]]]:
    """Resolve a stock-specific 3x3 density dye-crosstalk matrix from NegPy's `CrosstalkProfiles`."""
    if explicit_matrix is not None:
        flat = [float(v) for v in explicit_matrix]
        if len(flat) != 9:
            raise ValueError(f"crosstalk_matrix must have 9 floats, got {len(flat)}")
        return (profile_name or "Custom"), tuple(flat)
    if not profile_name:
        return None, None
    from negpy.services.assets.crosstalk import CrosstalkProfiles

    all_profiles = CrosstalkProfiles._scan()
    if profile_name in all_profiles:
        return profile_name, tuple(float(v) for v in all_profiles[profile_name])
    q = profile_name.strip().lower()
    for name, mat in all_profiles.items():
        if name.strip().lower() == q:
            return name, tuple(float(v) for v in mat)
    for name, mat in all_profiles.items():
        if q in name.strip().lower():
            return name, tuple(float(v) for v in mat)
    raise ValueError(f"Crosstalk profile not found: {profile_name!r}. Available: {sorted(all_profiles.keys())}")


def grey_point_cmy_offsets(
    rgb_f32: np.ndarray,
    grey_point: Any,
    *,
    cmy_scale: float = 0.2,
) -> tuple[float, float, float]:
    """Convert a `grey_point` override (normalized `[x, y]` patch or `[r, g, b]` sample) into CMY printer offsets."""
    if grey_point is None:
        return (0.0, 0.0, 0.0)
    if isinstance(grey_point, (list, tuple)) and len(grey_point) == 2:
        h, w = rgb_f32.shape[:2]
        cx = int(round(float(np.clip(grey_point[0], 0.02, 0.98)) * w))
        cy = int(round(float(np.clip(grey_point[1], 0.02, 0.98)) * h))
        r = max(4, int(round(min(h, w) * 0.015)))
        patch = rgb_f32[max(0, cy - r) : min(h, cy + r + 1), max(0, cx - r) : min(w, cx + r + 1)]
        if patch.size == 0:
            return (0.0, 0.0, 0.0)
        sample = np.array([float(np.median(patch[..., c])) for c in range(3)], dtype=np.float64)
    elif isinstance(grey_point, (list, tuple)) and len(grey_point) == 3:
        sample = np.asarray(grey_point, dtype=np.float64)
    else:
        return (0.0, 0.0, 0.0)

    d = -np.log10(np.maximum(sample, 1e-6))
    mean_d = float(np.mean(d))
    # Delta in density needed to neutralize the grey point; divide by NegPy's `cmy_max_density`.
    delta = (d - mean_d) / max(1e-6, cmy_scale)
    return (float(np.clip(delta[0], -1.0, 1.0)), float(np.clip(delta[1], -1.0, 1.0)), float(np.clip(delta[2], -1.0, 1.0)))


def apply_density_zone_tint(
    rgb_f32: np.ndarray,
    zone_tint: Optional[dict[str, Sequence[float]]],
    *,
    picture_rect: Optional[tuple[float, float, float, float]] = None,
) -> np.ndarray:
    """Apply pre-curve optical-density zone tinting: `d' = d + zone_offset(mean(d))`.

    Zone weights taper smoothly to strictly 0 at both `u=0` (paper white / Dmin) and `u=1`
    (pure black / Dmax) so highlight and shadow endpoints stay completely clean.
    """
    if not zone_tint:
        return rgb_f32
    sh = np.asarray(zone_tint.get("shadows", [0.0, 0.0, 0.0]), dtype=np.float32)
    mid = np.asarray(zone_tint.get("midtones", [0.0, 0.0, 0.0]), dtype=np.float32)
    hi = np.asarray(zone_tint.get("highlights", [0.0, 0.0, 0.0]), dtype=np.float32)
    if not (np.any(np.abs(sh) > 1e-7) or np.any(np.abs(mid) > 1e-7) or np.any(np.abs(hi) > 1e-7)):
        return rgb_f32

    img = np.ascontiguousarray(rgb_f32, dtype=np.float32)
    d = -np.log10(np.maximum(img, 1e-6))
    d_mean = np.mean(d, axis=2)

    if picture_rect is not None:
        h, w = img.shape[:2]
        x1, y1, x2, y2 = (
            max(0, int(round(picture_rect[0] * w))),
            max(0, int(round(picture_rect[1] * h))),
            min(w, int(round(picture_rect[2] * w))),
            min(h, int(round(picture_rect[3] * h))),
        )
        ref = d_mean[y1:y2, x1:x2] if (y2 > y1 + 4 and x2 > x1 + 4) else d_mean
    else:
        ref = d_mean

    # In a negative: thin density (low d) = shadows, dense (high d) = highlights.
    # Normalize u in [0, 1] with u=0 at Dmin (shadows/thin end) and u=1 at Dmax (highlights/dense end).
    d_lo, d_hi = float(np.percentile(ref, 1.0)), float(np.percentile(ref, 99.0))
    span = max(0.05, d_hi - d_lo)
    u = np.clip((d_mean - d_lo) / span, 0.0, 1.0).astype(np.float32)
    one_m = 1.0 - u

    # All three basis weights vanish identically at u=0 and u=1!
    # Low negative density (u near 0) prints as shadows; high negative density (u near 1) prints as highlights.
    w_sh = (4.0 * u * (one_m**3))[..., None]
    w_mid = (16.0 * (u**2) * (one_m**2))[..., None]
    w_hi = (4.0 * (u**3) * one_m)[..., None]

    d_tinted = d + w_sh * sh[None, None, :] + w_mid * mid[None, None, :] + w_hi * hi[None, None, :]
    out = np.power(10.0, -d_tinted, dtype=np.float32)
    return np.ascontiguousarray(np.maximum(out, 1e-6), dtype=np.float32)


@dataclass(frozen=True)
class CubeLut:
    title: str
    size: int
    domain_min: tuple[float, float, float]
    domain_max: tuple[float, float, float]
    table: np.ndarray  # shape (N, N, N, 3) indexed as [r, g, b, ch]


def load_cube_lut(path: str) -> CubeLut:
    """Parse a standard Adobe `.cube` 3D LUT file."""
    if not os.path.exists(path):
        raise FileNotFoundError(f".cube LUT file not found: {path}")
    title = os.path.basename(path)
    size: Optional[int] = None
    dmin = (0.0, 0.0, 0.0)
    dmax = (1.0, 1.0, 1.0)
    rows: list[tuple[float, float, float]] = []

    with open(path, encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            upper = line.upper()
            if upper.startswith("TITLE"):
                m = re.search(r'"([^"]*)"', line)
                title = m.group(1) if m else line[5:].strip()
                continue
            if upper.startswith("LUT_3D_SIZE"):
                size = int(line.split()[1])
                continue
            if upper.startswith("DOMAIN_MIN"):
                parts = line.split()
                dmin = (float(parts[1]), float(parts[2]), float(parts[3]))
                continue
            if upper.startswith("DOMAIN_MAX"):
                parts = line.split()
                dmax = (float(parts[1]), float(parts[2]), float(parts[3]))
                continue
            if upper.startswith("LUT_1D_SIZE"):
                raise ValueError(f"1D .cube LUTs are not supported (expected LUT_3D_SIZE): {path}")
            parts = line.split()
            if len(parts) >= 3:
                rows.append((float(parts[0]), float(parts[1]), float(parts[2])))

    if size is None or size < 2:
        raise ValueError(f"Missing or invalid LUT_3D_SIZE in {path}")
    expected = size**3
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} RGB entries for size {size} LUT, found {len(rows)} in {path}")

    # Adobe .cube ordering: R varies fastest, then G, then B -> reshape (B, G, R, 3) and transpose to (R, G, B, 3).
    arr = np.asarray(rows, dtype=np.float32).reshape((size, size, size, 3))
    table = np.ascontiguousarray(np.transpose(arr, (2, 1, 0, 3)), dtype=np.float32)
    return CubeLut(title=title, size=size, domain_min=dmin, domain_max=dmax, table=table)


def apply_cube_lut(rgb_f32: np.ndarray, lut: CubeLut, strength: float = 1.0) -> np.ndarray:
    """Apply a 3D `.cube` LUT to `[0, 1]` sRGB float32 image via vectorized trilinear interpolation."""
    alpha = float(np.clip(strength, 0.0, 1.0))
    if alpha <= 0.0:
        return rgb_f32
    img = np.ascontiguousarray(rgb_f32, dtype=np.float32)
    dmin = np.asarray(lut.domain_min, dtype=np.float32)[None, None, :]
    dmax = np.asarray(lut.domain_max, dtype=np.float32)[None, None, :]
    span = np.maximum(dmax - dmin, 1e-6)
    norm = np.clip((img - dmin) / span, 0.0, 1.0)

    n = lut.size
    coords = norm * float(n - 1)
    i0 = np.floor(coords).astype(np.int32)
    i1 = np.minimum(i0 + 1, n - 1)
    f = (coords - i0).astype(np.float32)

    r0, g0, b0 = i0[..., 0], i0[..., 1], i0[..., 2]
    r1, g1, b1 = i1[..., 0], i1[..., 1], i1[..., 2]
    fr, fg, fb = f[..., 0:1], f[..., 1:2], f[..., 2:3]

    t = lut.table
    c000 = t[r0, g0, b0]
    c100 = t[r1, g0, b0]
    c010 = t[r0, g1, b0]
    c110 = t[r1, g1, b0]
    c001 = t[r0, g0, b1]
    c101 = t[r1, g0, b1]
    c011 = t[r0, g1, b1]
    c111 = t[r1, g1, b1]

    c00 = c000 * (1.0 - fr) + c100 * fr
    c10 = c010 * (1.0 - fr) + c110 * fr
    c01 = c001 * (1.0 - fr) + c101 * fr
    c11 = c011 * (1.0 - fr) + c111 * fr

    c0 = c00 * (1.0 - fg) + c10 * fg
    c1 = c01 * (1.0 - fg) + c11 * fg
    mapped = c0 * (1.0 - fb) + c1 * fb

    if alpha < 1.0:
        mapped = img * (1.0 - alpha) + mapped * alpha
    return np.ascontiguousarray(np.clip(mapped, 0.0, 1.0), dtype=np.float32)


# ---------------------------------------------------------------------------
# 4. Resumable Roll Manifest (`roll_manifest.json`)
# ---------------------------------------------------------------------------


def manifest_path_for(out_dir: str) -> str:
    return os.path.join(os.path.abspath(out_dir), "roll_manifest.json")


def load_roll_manifest(out_dir: str) -> Optional[dict[str, Any]]:
    path = manifest_path_for(out_dir)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else None


def save_roll_manifest(out_dir: str, manifest: dict[str, Any]) -> str:
    path = manifest_path_for(out_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    doc = dict(manifest)
    doc["version"] = 1
    doc["updated_at"] = datetime.datetime.now().isoformat(timespec="seconds")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
    os.replace(tmp, path)
    return path


def record_manifest_frame(
    out_dir: str,
    manifest: dict[str, Any],
    *,
    frame_num: int,
    files: Sequence[str],
    pos_mm: Optional[float] = None,
    exposure: str = "",
    focal_length_mm: Optional[float] = None,
) -> str:
    """Append or update one completed frame in `roll_manifest.json` atomically."""
    completed: list[dict[str, Any]] = [
        e for e in manifest.get("completed_frames", []) if isinstance(e, dict) and int(e.get("frame", -1)) != int(frame_num)
    ]
    completed.append(
        {
            "frame": int(frame_num),
            "files": [os.path.basename(p) for p in files],
            "pos_mm": None if pos_mm is None else round(float(pos_mm), 2),
            "exposure": exposure,
            "focal_length_mm": focal_length_mm,
        }
    )
    completed.sort(key=lambda e: int(e["frame"]))
    manifest["completed_frames"] = completed
    manifest["last_frame"] = int(completed[-1]["frame"]) if completed else 0
    if pos_mm is not None:
        manifest["last_pos_mm"] = round(float(pos_mm), 2)
    return save_roll_manifest(out_dir, manifest)


# ---------------------------------------------------------------------------
# 5. Optional Face-Weighted Portrait Metering (OpenCV Zoo YuNet ONNX)
# ---------------------------------------------------------------------------


def default_yunet_model_path() -> str:
    env_p = os.environ.get("NEGPY_YUNET_MODEL")
    if env_p:
        return os.path.abspath(os.path.expanduser(env_p))
    return os.path.join(_negpy_user_dir(), "models", "face_detection_yunet_2023mar.onnx")


def detect_faces_yunet(
    rgb_u8: np.ndarray,
    model_path: Optional[str] = None,
    *,
    score_threshold: float = 0.65,
    min_area_fraction: float = 0.004,
) -> list[tuple[int, int, int, int, float]]:
    """Run OpenCV Zoo YuNet (`face_detection_yunet_2023mar.onnx`) on an upright RGB uint8 image.

    Returns list of `(x, y, w, h, confidence)` boxes meeting `min_area_fraction`.
    """
    import cv2

    mpath = os.path.abspath(model_path or default_yunet_model_path())
    if not os.path.exists(mpath):
        raise FileNotFoundError(
            f"YuNet ONNX model not found at {mpath}. Download MIT-licensed face_detection_yunet_2023mar.onnx from:\n"
            f"  {YUNET_MODEL_URL}"
        )
    h, w = rgb_u8.shape[:2]
    bgr = np.ascontiguousarray(rgb_u8[..., ::-1], dtype=np.uint8)
    det = cv2.FaceDetectorYN.create(mpath, "", (w, h), score_threshold, 0.3, 20)
    _ok, faces = det.detect(bgr)
    if faces is None or len(faces) == 0:
        return []
    min_area = float(h * w) * min_area_fraction
    boxes: list[tuple[int, int, int, int, float]] = []
    for row in faces:
        fx, fy, fw, fh = int(round(row[0])), int(round(row[1])), int(round(row[2])), int(round(row[3]))
        conf = float(row[-1])
        x0 = max(0, fx)
        y0 = max(0, fy)
        x1 = min(w, fx + fw)
        y1 = min(h, fy + fh)
        bw, bh = max(0, x1 - x0), max(0, y1 - y0)
        if bw * bh >= min_area:
            boxes.append((x0, y0, bw, bh, conf))
    return boxes


def compute_face_metering_deltas(
    rgb_u8: np.ndarray,
    boxes: Sequence[tuple[int, int, int, int, float]],
    *,
    weight: float = 0.45,
    target_face_luma: float = 0.56,
    max_density_delta: float = 0.25,
    max_cmy_delta: float = 0.12,
) -> dict[str, Any]:
    """Compute gentle, clamped exposure (`dD`) and skin-tone balance (`dC, dM, dY`) printer nudges."""
    if not boxes or weight <= 0.0:
        return {"faces": 0, "dD": 0.0, "dC": 0.0, "dM": 0.0, "dY": 0.0}

    h, w = rgb_u8.shape[:2]
    rgb_f = rgb_u8.astype(np.float32) / 255.0
    total_w = 0.0
    acc_rgb = np.zeros(3, dtype=np.float64)

    for bx, by, bw, bh, conf in boxes:
        # Shrink 15% inward to sample cheeks/forehead and avoid hair/background collar.
        ix0 = max(0, bx + int(round(bw * 0.15)))
        iy0 = max(0, by + int(round(bh * 0.15)))
        ix1 = min(w, bx + int(round(bw * 0.85)))
        iy1 = min(h, by + int(round(bh * 0.85)))
        if ix1 <= ix0 + 2 or iy1 <= iy0 + 2:
            continue
        patch = rgb_f[iy0:iy1, ix0:ix1]
        med = np.array([float(np.median(patch[..., c])) for c in range(3)], dtype=np.float64)
        area_w = math.sqrt(float(bw * bh)) * max(0.1, float(conf))
        acc_rgb += med * area_w
        total_w += area_w

    if total_w <= 0.0:
        return {"faces": 0, "dD": 0.0, "dC": 0.0, "dM": 0.0, "dY": 0.0}

    skin = acc_rgb / total_w
    face_luma = float(0.2126 * skin[0] + 0.7152 * skin[1] + 0.0722 * skin[2])
    wt = float(np.clip(weight, 0.0, 1.0))

    # In NegPy `ExposureConfig.density`: higher density = darker print; lower = brighter print.
    # If face_luma < target_face_luma (too dark), negative dD brightens the print gently.
    luma_ratio = math.log2(max(0.05, face_luma) / max(0.05, target_face_luma))
    dD = float(np.clip(wt * 0.45 * luma_ratio, -max_density_delta, max_density_delta))

    # Healthy warm-neutral skin reference ratios (R slightly > G > B in display sRGB).
    # Only gently pull away from unnatural green/cyan casts on skin while respecting lighting mood.
    skin_safe = np.maximum(skin, 0.03)
    log_rg = math.log10(skin_safe[0] / skin_safe[1])
    log_gb = math.log10(skin_safe[1] / skin_safe[2])
    target_rg = 0.09  # R ~ 1.23 * G
    target_gb = 0.06  # G ~ 1.15 * B

    # Positive wb_cyan increases cyan (reduces R); negative wb_cyan adds red.
    err_rg = log_rg - target_rg  # negative when face is too green/cyan
    err_gb = log_gb - target_gb  # negative when face is too blue
    dC = float(np.clip(wt * 0.40 * err_rg, -max_cmy_delta, max_cmy_delta))
    dM = float(np.clip(wt * -0.25 * err_rg, -max_cmy_delta, max_cmy_delta))
    dY = float(np.clip(wt * -0.35 * err_gb, -max_cmy_delta, max_cmy_delta))

    return {
        "faces": len(boxes),
        "face_luma": round(face_luma, 4),
        "dD": round(dD, 4),
        "dC": round(dC, 4),
        "dM": round(dM, 4),
        "dY": round(dY, 4),
    }


def evaluate_face_metering(
    render_proxy_fn: Callable[[], np.ndarray],
    *,
    model_path: Optional[str] = None,
    weight: float = 0.45,
    detector_fn: Optional[Callable[[np.ndarray], list[tuple[int, int, int, int, float]]]] = None,
) -> dict[str, Any]:
    """Render a fast upright sRGB proxy, run YuNet face detection, and compute printer nudges."""
    proxy_u8 = render_proxy_fn()
    boxes = detector_fn(proxy_u8) if detector_fn is not None else detect_faces_yunet(proxy_u8, model_path=model_path)
    return compute_face_metering_deltas(proxy_u8, boxes, weight=weight)
