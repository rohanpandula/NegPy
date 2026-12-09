#!/usr/bin/env python3
"""Headless, JSON-first film scanning CLI built on NegPy's public capture & rendering APIs.

Designed for hybrid scanning: fast deterministic local CV runs the inner motor/calibration/decode
loop, while structured JSON output, live-view snapshots, uncertain-frame flags, and review sheets
let an AI/VLM agent (or operator) supervise preflight, rescue anomalies, pick portrait rotations,
and QA final contact sheets.

Works cleanly on both upstream NegPy (`main`) and forks with optional camera alignment / imprint
modules (`negpy.services.capture.align`, `negpy.services.capture.imprint`).
"""

from __future__ import annotations

import argparse
import datetime
import glob
import io
import json
import math
import os
import re
import sys
import tempfile
import time
from typing import Any, Optional

import numpy as np
import tifffile
from PIL import Image, ImageCms, ImageDraw, ImageFont

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import headless_pipeline as hp  # noqa: E402


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _emit(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2), flush=True)


def _open_light(port: Optional[str] = None):
    """Open the attached light via upstream `lights.open_light` (or fork `factory.open_light`)."""
    try:
        from negpy.infrastructure.capture import lights

        return lights.open_light(port)
    except Exception:
        from negpy.infrastructure.capture import factory

        return factory.open_light(port)


def _open_camera():
    import subprocess as _sp
    from negpy.infrastructure.capture.gphoto import GphotoCamera

    cam = GphotoCamera()
    try:
        cam.open()
    except Exception as exc:
        if sys.platform == "darwin" and "-53" in str(exc):
            _sp.run(["killall", "-9", "ptpcamerad"], capture_output=True)
            time.sleep(0.25)
            cam = GphotoCamera()
            cam.open()
        else:
            raise
    return cam


def _analyze_preview_bgr(bgr: np.ndarray) -> dict[str, Any]:
    """Run optional local CV preview metrics if `negpy.services.capture.align` is available."""
    metrics: dict[str, Any] = {"width": int(bgr.shape[1]), "height": int(bgr.shape[0])}
    try:
        from negpy.services.capture import align as _align
    except ImportError:
        return metrics

    for name, fn_name in (
        ("tilt_deg", "measure_preview_tilt_deg"),
        ("is_clear_film", "is_clear_film"),
        ("is_dense_film", "is_dense_film"),
    ):
        fn = getattr(_align, fn_name, None)
        if fn is not None:
            try:
                val = fn(bgr)
                metrics[name] = round(float(val), 3) if isinstance(val, (int, float)) and not isinstance(val, bool) else bool(val)
            except Exception:
                pass

    find_roi = getattr(_align, "find_clear_base_roi", None)
    if find_roi is not None:
        try:
            roi = find_roi(bgr)
            if roi is not None:
                metrics["clear_base_roi"] = [round(float(v), 4) for v in roi]
        except Exception:
            pass

    find_f6 = getattr(_align, "find_f6_imprint_in_band", None)
    if find_f6 is not None:
        try:
            x_f6 = find_f6(bgr, 0, bgr.shape[1])
            if x_f6 is not None:
                metrics["f6_imprint_x_px"] = round(float(x_f6), 1)
                metrics["f6_imprint_x_norm"] = round(float(x_f6) / max(1, bgr.shape[1]), 4)
        except Exception:
            pass
    return metrics


def _save_preview_jpeg(bgr: np.ndarray, out_path: str, roi_norm: Optional[tuple[float, float, float, float]] = None) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    rgb = bgr[..., ::-1] if bgr.ndim == 3 and bgr.shape[2] >= 3 else bgr
    im = Image.fromarray(np.ascontiguousarray(rgb, dtype=np.uint8))
    if roi_norm is not None:
        draw = ImageDraw.Draw(im)
        w, h = im.size
        x, y, rw, rh = roi_norm
        draw.rectangle([x * w, y * h, (x + rw) * w, (y + rh) * h], outline=(0, 255, 128), width=3)
    im.save(out_path, format="JPEG", quality=90)


def _grab_preview(cam, light, levels: tuple[int, int, int], out_path: Optional[str] = None) -> tuple[np.ndarray, dict[str, Any]]:
    light.set_color(*levels)
    time.sleep(0.25)
    cam.start_preview()
    bgr, _seq = cam.wait_preview_frame(after_seq=-1, timeout=4.0)
    if bgr is None:
        raise RuntimeError("Timed out waiting for camera live-view preview frame")
    metrics = _analyze_preview_bgr(bgr)
    if out_path:
        roi = tuple(metrics["clear_base_roi"]) if "clear_base_roi" in metrics else None
        _save_preview_jpeg(bgr, out_path, roi_norm=roi)
        metrics["preview_path"] = os.path.abspath(out_path)
    return bgr, metrics


# ---------------------------------------------------------------------------
# Subcommand: status
# ---------------------------------------------------------------------------


def cmd_status(args: argparse.Namespace) -> int:
    info: dict[str, Any] = {"ok": True, "camera": None, "dock": None}

    try:
        cam = _open_camera()
        try:
            settings = cam.read_settings()
            info["camera"] = {
                "connected": True,
                "model": getattr(cam, "model", lambda: "unknown")() if callable(getattr(cam, "model", None)) else str(getattr(cam, "model", "")),
                "iso": settings.get("iso"),
                "aperture": settings.get("aperture"),
                "shutter": settings.get("shutter"),
            }
        finally:
            cam.close()
    except Exception as exc:
        info["camera"] = {"connected": False, "error": str(exc)}

    try:
        light = _open_light(args.port)
        try:
            name, has_rgb, has_ir = light.describe()
            dock_info: dict[str, Any] = {
                "connected": True,
                "name": name,
                "port": getattr(light, "port", ""),
                "has_rgb": bool(has_rgb),
                "has_ir": bool(has_ir),
                "moves_film": hasattr(light, "advance_frame"),
                "supports_jog": bool(getattr(light, "supports_jog", False)),
                "temp_c": getattr(light, "last_temp_c", None),
            }
            if hasattr(light, "film_present"):
                dock_info["film_present"] = bool(light.film_present())
            if hasattr(light, "dock_format"):
                dock_info["format"] = str(light.dock_format())
            if hasattr(light, "strip_waiting"):
                dock_info["strip_waiting"] = bool(light.strip_waiting())
            if hasattr(light, "position_mm"):
                dock_info["position_mm"] = light.position_mm()
            info["dock"] = dock_info
        finally:
            light.close()
    except Exception as exc:
        info["dock"] = {"connected": False, "error": str(exc)}

    info["ok"] = bool((info["camera"] or {}).get("connected")) and bool((info["dock"] or {}).get("connected"))
    _emit(info)
    return 0 if info["ok"] else 1


# ---------------------------------------------------------------------------
# Subcommand: preview
# ---------------------------------------------------------------------------


def cmd_preview(args: argparse.Namespace) -> int:
    light = _open_light(args.port)
    cam = _open_camera()
    try:
        _bgr, metrics = _grab_preview(cam, light, (args.r, args.g, args.b), out_path=args.out)
        _emit({"ok": True, **metrics})
        return 0
    finally:
        try:
            light.off()
        except Exception:
            pass
        cam.close()
        light.close()


# ---------------------------------------------------------------------------
# Subcommand: jog
# ---------------------------------------------------------------------------


def cmd_jog(args: argparse.Namespace) -> int:
    light = _open_light(args.port)
    cam = None
    try:
        nudge = getattr(light, "nudge_mm", None)
        if nudge is None:
            raise RuntimeError("Attached light does not support JOG (nudge_mm)")
        nudge(args.mm)
        out: dict[str, Any] = {"ok": True, "moved_mm": args.mm}
        if hasattr(light, "film_present"):
            out["film_present"] = bool(light.film_present())
        if args.preview:
            cam = _open_camera()
            _bgr, metrics = _grab_preview(cam, light, (args.r, args.g, args.b), out_path=args.preview)
            out["preview"] = metrics
        _emit(out)
        return 0
    finally:
        if cam is not None:
            cam.close()
        try:
            light.off()
        except Exception:
            pass
        light.close()


# ---------------------------------------------------------------------------
# Subcommand: eject
# ---------------------------------------------------------------------------


def cmd_eject(args: argparse.Namespace) -> int:
    light = _open_light(args.port)
    try:
        eject = getattr(light, "eject", None)
        if eject is None:
            raise RuntimeError("Attached light does not support eject")
        eject()
        _emit({"ok": True, "ejected": True})
        return 0
    finally:
        light.close()


def cmd_goto(args: argparse.Namespace) -> int:
    """Jump to a target frame (1-indexed), feeding a waiting strip first if needed."""
    light = _open_light(args.port)
    cam = None
    try:
        if hasattr(light, "take_control"):
            light.take_control()
        if getattr(light, "strip_waiting", lambda: False)() and not getattr(light, "film_present", lambda: True)():
            light.insert_strip()
        target = max(1, int(args.frame))
        jumped = None
        if hasattr(light, "goto_frame"):
            try:
                jumped = light.goto_frame(target)
            except ValueError:
                jumped = None
        if jumped is None:
            for _ in range(target - 1):
                if light.advance_frame() is None:
                    break
        out: dict[str, Any] = {"ok": True, "frame": target, "position_mm": light.position_mm() if hasattr(light, "position_mm") else None}
        if args.preview:
            cam = _open_camera()
            if args.white > 0:
                light.set_color(w=args.white)
                time.sleep(0.3)
                cam.start_preview()
                bgr, _seq = cam.wait_preview_frame(after_seq=-1, timeout=4.0)
                if bgr is not None:
                    _save_preview_jpeg(bgr, args.preview)
                    out["preview"] = _analyze_preview_bgr(bgr)
                    out["preview"]["preview_path"] = os.path.abspath(args.preview)
            else:
                _bgr, metrics = _grab_preview(cam, light, (args.r, args.g, args.b), out_path=args.preview)
                out["preview"] = metrics
        _emit(out)
        return 0
    finally:
        if cam is not None:
            cam.close()
        if args.keep_light:
            if args.white > 0:
                light.set_color(w=args.white)
            else:
                light.set_color(args.r, args.g, args.b)
            if hasattr(light, "_continuous"):
                light._continuous = False
        else:
            try:
                light.off()
            except Exception:
                pass
        light.close()


# ---------------------------------------------------------------------------
# Persistent Calibration Library (~Documents/NegPy/capture_calibrations.json)
# ---------------------------------------------------------------------------


def default_calibrations_path() -> str:
    """Return path to NegPy's persistent headless calibration preset library."""
    env_path = os.environ.get("NEGPY_CALIBRATIONS_PATH")
    if env_path:
        return os.path.abspath(os.path.expanduser(env_path))
    try:
        from negpy.kernel.system.config import APP_CONFIG

        base_dir = os.path.dirname(os.path.abspath(APP_CONFIG.settings_db_path))
    except Exception:
        base_dir = os.path.expanduser("~/Documents/NegPy")
    return os.path.join(base_dir, "capture_calibrations.json")


def load_calibration_library(path: Optional[str] = None) -> dict[str, dict[str, Any]]:
    lib_path = path or default_calibrations_path()
    if not os.path.exists(lib_path):
        return {}
    with open(lib_path, encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, dict) and isinstance(raw.get("calibrations"), dict):
        return {str(k): dict(v) for k, v in raw["calibrations"].items() if isinstance(v, dict)}
    return {}


def save_calibration_library(entries: dict[str, dict[str, Any]], path: Optional[str] = None) -> str:
    lib_path = os.path.abspath(path or default_calibrations_path())
    os.makedirs(os.path.dirname(lib_path), exist_ok=True)
    payload = {
        "version": 1,
        "updated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "calibrations": dict(sorted(entries.items(), key=lambda kv: kv[0].lower())),
    }
    tmp = lib_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, lib_path)
    return lib_path


def _sync_to_ui_preset_store(name: str, entry: dict[str, Any]) -> bool:
    """Mirror a saved calibration into NegPy desktop UI's `PresetStore` (`scanlight_presets`)."""
    try:
        from negpy.infrastructure.storage.repository import StorageRepository
        from negpy.kernel.system.config import APP_CONFIG
        from negpy.services.capture.presets import PresetStore, ScanlightPreset

        repo = StorageRepository(APP_CONFIG.edits_db_path, APP_CONFIG.settings_db_path)
        store = PresetStore(repo)
        preset = ScanlightPreset(
            r_level=int(entry.get("r", 0)),
            g_level=int(entry.get("g", 0)),
            b_level=int(entry.get("b", 0)),
            w_level=int(entry.get("w", 0)),
            shutter_r=str(entry.get("shutter_r") or entry.get("shutter") or ""),
            shutter_g=str(entry.get("shutter_g") or entry.get("shutter") or ""),
            shutter_b=str(entry.get("shutter_b") or entry.get("shutter") or ""),
            iso=str(entry.get("iso") or ""),
            aperture=str(entry.get("aperture") or ""),
            single_capture=bool(entry.get("single_capture", False)),
        )
        store.save(name, preset)
        return True
    except Exception as exc:
        _log(f"[warn] Could not sync preset '{name}' to NegPy UI PresetStore: {exc}")
        return False


def _delete_from_ui_preset_store(name: str) -> bool:
    try:
        from negpy.infrastructure.storage.repository import StorageRepository
        from negpy.kernel.system.config import APP_CONFIG
        from negpy.services.capture.presets import PresetStore

        repo = StorageRepository(APP_CONFIG.edits_db_path, APP_CONFIG.settings_db_path)
        PresetStore(repo).delete(name)
        return True
    except Exception:
        return False


def _auto_preset_name(stock: str, camera: str, light: str) -> str:
    stock_clean = stock.strip() or "Film Stock"
    rig_parts = [p.strip() for p in (camera, light) if p and p.strip()]
    return f"{stock_clean} ({' + '.join(rig_parts)})" if rig_parts else stock_clean


def save_calibration_entry(
    name: str,
    entry: dict[str, Any],
    *,
    library_path: Optional[str] = None,
    sync_ui: bool = True,
) -> tuple[str, bool]:
    """Save one richly annotated calibration entry to the JSON library (and optionally NegPy UI)."""
    entries = load_calibration_library(library_path)
    normalized = dict(entry)
    normalized["name"] = name
    normalized.setdefault("calibrated_at", datetime.date.today().isoformat())
    entries[name] = normalized
    saved_path = save_calibration_library(entries, library_path)
    ui_synced = False
    if sync_ui and library_path is None and not os.environ.get("NEGPY_CALIBRATIONS_PATH"):
        ui_synced = _sync_to_ui_preset_store(name, normalized)
    return saved_path, ui_synced


def find_calibration_entry(name: str, *, library_path: Optional[str] = None) -> Optional[dict[str, Any]]:
    entries = load_calibration_library(library_path)
    if name in entries:
        return entries[name]
    lower = name.strip().lower()
    for k, v in entries.items():
        if k.strip().lower() == lower:
            return v
    return None


def cmd_presets(args: argparse.Namespace) -> int:
    lib_path = getattr(args, "library", None)
    action = args.preset_action
    if action == "list":
        entries = load_calibration_library(lib_path)
        items = list(entries.values())
        if args.stock:
            q = args.stock.strip().lower()
            items = [e for e in items if q in str(e.get("film_stock", "")).lower() or q in str(e.get("name", "")).lower()]
        if args.camera:
            q = args.camera.strip().lower()
            items = [e for e in items if q in str(e.get("camera", "")).lower()]
        if args.light:
            q = args.light.strip().lower()
            items = [e for e in items if q in str(e.get("light", "")).lower()]
        if args.mode:
            q = args.mode.strip().lower()
            items = [e for e in items if str(e.get("mode", "")).lower() == q]
        _emit({"ok": True, "library": os.path.abspath(lib_path or default_calibrations_path()), "count": len(items), "presets": items})
        return 0

    if action == "show":
        entry = find_calibration_entry(args.name, library_path=lib_path)
        if entry is None:
            _emit({"ok": False, "error": f"Preset not found: {args.name}"})
            return 1
        _emit({"ok": True, "preset": entry})
        return 0

    if action == "delete":
        entries = load_calibration_library(lib_path)
        target_key = next((k for k in entries if k == args.name or k.strip().lower() == args.name.strip().lower()), None)
        if target_key is None:
            _emit({"ok": False, "error": f"Preset not found: {args.name}"})
            return 1
        del entries[target_key]
        saved_path = save_calibration_library(entries, lib_path)
        ui_deleted = False
        if not args.no_ui_sync and lib_path is None and not os.environ.get("NEGPY_CALIBRATIONS_PATH"):
            ui_deleted = _delete_from_ui_preset_store(target_key)
        _emit({"ok": True, "deleted": target_key, "library": saved_path, "ui_synced": ui_deleted})
        return 0

    if action == "save":
        base: dict[str, Any] = {}
        if args.from_file:
            with open(args.from_file, encoding="utf-8") as f:
                base = json.load(f)
        mode = args.mode or base.get("mode", "c41")
        shutter = args.shutter or base.get("shutter_r") or base.get("shutter") or ""
        entry: dict[str, Any] = {
            **base,
            "film_stock": args.stock or base.get("film_stock", ""),
            "mode": mode,
            "format": args.format or base.get("format", "35mm"),
            "camera": args.camera or base.get("camera", ""),
            "scanning_lens": args.scanning_lens if args.scanning_lens is not None else base.get("scanning_lens", ""),
            "light": args.light or base.get("light", ""),
            "light_firmware": args.light_fw if args.light_fw is not None else base.get("light_firmware", ""),
            "single_capture": bool(args.single_shot or base.get("single_capture", mode in ("bw", "e6"))),
            "r": int(args.r) if args.r is not None else int(base.get("r", 0)),
            "g": int(args.g) if args.g is not None else int(base.get("g", 0)),
            "b": int(args.b) if args.b is not None else int(base.get("b", 0)),
            "w": int(args.w) if args.w is not None else int(base.get("w", 0)),
            "shutter_r": args.shutter_r or shutter or str(base.get("shutter_r", "")),
            "shutter_g": args.shutter_g or shutter or str(base.get("shutter_g", "")),
            "shutter_b": args.shutter_b or shutter or str(base.get("shutter_b", "")),
            "iso": args.iso or str(base.get("iso", "")),
            "aperture": args.aperture if args.aperture is not None else str(base.get("aperture", "")),
            "notes": args.notes if args.notes is not None else str(base.get("notes", "")),
            "calibrated_at": args.date or str(base.get("calibrated_at") or datetime.date.today().isoformat()),
        }
        name = args.name or _auto_preset_name(entry["film_stock"], entry["camera"], entry["light"])
        saved_path, ui_synced = save_calibration_entry(name, entry, library_path=lib_path, sync_ui=not args.no_ui_sync)
        _emit({"ok": True, "name": name, "library": saved_path, "ui_synced": ui_synced, "preset": {**entry, "name": name}})
        return 0

    raise ValueError(f"Unknown presets action: {action}")


# ---------------------------------------------------------------------------
# Subcommand: calibrate
# ---------------------------------------------------------------------------


def cmd_calibrate(args: argparse.Namespace) -> int:
    from negpy.infrastructure.capture.raw_demosaic import linear_demosaic
    from negpy.services.capture.calibration import CalibrationService, Roi, normalize_start_point, scan_ladder

    light = _open_light(args.port)
    cam = _open_camera()
    try:
        roi_tuple = (0.35, 0.35, 0.30, 0.30)
        preview_metrics: dict[str, Any] = {}
        if args.roi:
            parts = [float(v.strip()) for v in args.roi.split(",")]
            if len(parts) != 4:
                raise ValueError("--roi expects x,y,w,h in normalized [0, 1] coordinates")
            roi_tuple = (parts[0], parts[1], parts[2], parts[3])
        elif args.auto_base or args.preview:
            _bgr, preview_metrics = _grab_preview(cam, light, (180, 180, 180), out_path=args.preview)
            if args.auto_base and "clear_base_roi" in preview_metrics:
                r = preview_metrics["clear_base_roi"]
                roi_tuple = (float(r[0]), float(r[1]), float(r[2]), float(r[3]))

        settings = cam.read_settings()
        shutter_opts = [opt["label"] for opt in (settings.get("shutter") or {}).get("options", []) if isinstance(opt, dict) and opt.get("label")]
        candidates = scan_ladder(shutter_opts)
        start_levels, start_shutter = normalize_start_point(args.iso, args.aperture, candidates=candidates)

        cal = CalibrationService(light, cam, linear_demosaic)
        single_capture = bool(args.single_shot or args.mode in ("bw", "e6"))
        with tempfile.TemporaryDirectory(prefix="negpy-cal-") as tmp:
            scratch = os.path.join(tmp, "cal.arw")
            res = cal.calibrate(
                Roi(*roi_tuple),
                scratch,
                start_levels=start_levels,
                start_shutter=start_shutter,
                candidates=candidates,
                progress=lambda frac, msg: _log(f"[cal {int(round(frac * 100)):3d}%] {msg}"),
                single_capture=single_capture,
            )

        light_name, _has_rgb, _has_ir = light.describe()
        light_fw = str(getattr(light, "firmware_version", "") or getattr(light, "fw_version", "") or "")
        dock_fmt = str(light.dock_format()) if hasattr(light, "dock_format") else "35mm"
        cam_model = str(getattr(cam, "model", "") or "")

        preset: dict[str, Any] = {
            "film_stock": str(getattr(args, "stock", "") or ""),
            "mode": args.mode,
            "format": dock_fmt or "35mm",
            "camera": cam_model,
            "scanning_lens": str(getattr(args, "scanning_lens", "") or ""),
            "light": light_name,
            "light_firmware": light_fw,
            "single_capture": single_capture,
            "r": int(res.channels["R"].level),
            "g": int(res.channels["G"].level),
            "b": int(res.channels["B"].level),
            "w": 0,
            "shutter_r": res.channels["R"].shutter,
            "shutter_g": res.channels["G"].shutter,
            "shutter_b": res.channels["B"].shutter,
            "iso": args.iso,
            "aperture": args.aperture,
            "roi": list(roi_tuple),
            "clip_fraction": {k: round(float(v.clip_fraction), 5) for k, v in res.channels.items()},
            "spread_stops": round(float(res.spread_stops), 3),
            "calibrated_at": datetime.date.today().isoformat(),
            "notes": str(getattr(args, "notes", "") or ""),
        }
        if args.out_preset:
            os.makedirs(os.path.dirname(os.path.abspath(args.out_preset)), exist_ok=True)
            with open(args.out_preset, "w", encoding="utf-8") as f:
                json.dump(preset, f, indent=2)
            preset["preset_path"] = os.path.abspath(args.out_preset)
        if getattr(args, "save_preset", None):
            save_name = (
                _auto_preset_name(preset["film_stock"], cam_model, light_name)
                if args.save_preset == "auto"
                else str(args.save_preset)
            )
            lib_path, ui_synced = save_calibration_entry(
                save_name,
                preset,
                library_path=getattr(args, "library", None),
                sync_ui=not bool(getattr(args, "no_ui_sync", False)),
            )
            preset["saved_preset_name"] = save_name
            preset["library"] = lib_path
            preset["ui_synced"] = ui_synced
        if preview_metrics:
            preset["preview"] = preview_metrics
        _emit({"ok": True, **preset})
        return 0
    finally:
        try:
            light.off()
        except Exception:
            pass
        cam.close()
        light.close()


# ---------------------------------------------------------------------------
# Subcommand: flat (empty-gate per-band flat-field capture & station profiles)
# ---------------------------------------------------------------------------


def cmd_flat(args: argparse.Namespace) -> int:
    action = args.flat_action
    lib_path = getattr(args, "flat_library", None)

    if action == "list":
        entries = hp.load_station_flats(lib_path)
        items = list(entries.values())
        if args.camera:
            q = args.camera.strip().lower()
            items = [e for e in items if q in str(e.get("camera", "")).lower()]
        if args.dock:
            q = args.dock.strip().lower()
            items = [e for e in items if q in str(e.get("dock", "")).lower()]
        if args.aperture:
            q = hp.normalize_aperture_label(args.aperture).lower()
            items = [e for e in items if hp.normalize_aperture_label(str(e.get("aperture", ""))).lower() == q]
        _emit(
            {
                "ok": True,
                "library": os.path.abspath(lib_path or hp.default_station_flats_path()),
                "count": len(items),
                "stations": items,
            }
        )
        return 0

    if action == "build":
        from negpy.infrastructure.capture.raw_demosaic import linear_demosaic

        bl_checks: list[dict[str, Any]] = []
        if args.from_tiff:
            arr = tifffile.imread(args.from_tiff).astype(np.float32)
            flat_rgb = arr / 65535.0 if float(arr.max()) > 2.0 else arr
        elif args.single_raw:
            bl_checks.append(hp.verify_raw_black_level(args.single_raw))
            raw_rgb = linear_demosaic(args.single_raw).astype(np.float32)
            flat_rgb = raw_rgb / 65535.0 if float(raw_rgb.max()) > 2.0 else raw_rgb
        else:
            if not (args.r_raw and args.g_raw and args.b_raw):
                raise ValueError("Provide either --from-tiff, --single-raw, or all three --r-raw/--g-raw/--b-raw")
            for p_raw in (args.r_raw, args.g_raw, args.b_raw):
                bl_checks.append(hp.verify_raw_black_level(p_raw))
            flat_rgb = (
                np.stack(
                    [
                        linear_demosaic(args.r_raw)[..., 0].astype(np.float32),
                        linear_demosaic(args.g_raw)[..., 1].astype(np.float32),
                        linear_demosaic(args.b_raw)[..., 2].astype(np.float32),
                    ],
                    axis=-1,
                )
                / 65535.0
            )
        res = hp.bake_station_flat(
            flat_rgb,
            camera=args.camera,
            aperture=args.aperture,
            dock=args.dock,
            dock_firmware=args.dock_fw or "",
            mode=args.mode,
            levels=(args.r, args.g, args.b),
            shutter=args.shutter or "",
            iso=args.iso or "",
            black_level_checks=bl_checks,
            station_name=args.station,
            out_flat_path=args.out_flat,
            library_path=lib_path,
            notes=args.notes or "",
            sync_ui_profile=not args.no_ui_sync,
        )
        _emit({"ok": True, **res})
        return 0

    if action == "capture":
        from negpy.infrastructure.capture.raw_demosaic import linear_demosaic

        preset = _load_preset(args.preset, args) if args.preset else None
        mode = str(args.mode or (preset.get("mode") if preset else "c41") or "c41").lower()
        r_lvl = int(args.r if args.r is not None else (preset.get("r", 140) if preset else 140))
        g_lvl = int(args.g if args.g is not None else (preset.get("g", 180) if preset else 180))
        b_lvl = int(args.b if args.b is not None else (preset.get("b", 60) if preset else 60))
        shutter = str(args.shutter or (preset.get("shutter_r") if preset else "") or "1/8")
        iso = str(args.iso or (preset.get("iso") if preset else "") or "100")
        aperture = str(args.aperture or (preset.get("aperture") if preset else "") or "8")

        light = _open_light(args.port)
        cam = _open_camera()
        try:
            if hasattr(light, "film_present") and light.film_present() and not args.allow_film:
                raise RuntimeError("Film is detected in the gate! Eject film first for an empty-gate flat (or pass --allow-film).")

            light_name, _has_rgb, _has_ir = light.describe()
            light_fw = str(getattr(light, "firmware_version", "") or getattr(light, "fw_version", "") or "")
            cam_model = str(getattr(cam, "model", "") or "")

            bl_checks = []
            with tempfile.TemporaryDirectory(prefix="negpy-flat-") as tmp:
                if mode in ("bw", "e6") or args.single_shot:
                    if mode in ("bw", "e6") and not args.single_shot:
                        light.set_color(w=max(1, int(args.white or 180)))
                    else:
                        light.set_color(r_lvl, g_lvl, b_lvl)
                    time.sleep(0.18)
                    actual = cam.capture(os.path.join(tmp, "flat_W.arw"), shutter=shutter, iso=iso, aperture=aperture)
                    bl_checks.append(hp.verify_raw_black_level(actual))
                    raw_rgb = linear_demosaic(actual).astype(np.float32)
                    flat_rgb = raw_rgb / 65535.0 if float(raw_rgb.max()) > 2.0 else raw_rgb
                else:
                    raw_paths: list[str] = []
                    for idx, (ch, lvls) in enumerate((("R", (r_lvl, 0, 0)), ("G", (0, g_lvl, 0)), ("B", (0, 0, b_lvl)))):
                        light.set_color(*lvls)
                        time.sleep(0.16)
                        out_p = os.path.join(tmp, f"flat_{ch}.arw")
                        if idx == 0:
                            actual = cam.capture(out_p, shutter=shutter, iso=iso, aperture=aperture)
                        else:
                            actual = cam.capture(out_p, shutter=shutter)
                        bl_checks.append(hp.verify_raw_black_level(actual))
                        raw_paths.append(actual)
                    flat_rgb = (
                        np.stack(
                            [
                                linear_demosaic(raw_paths[0])[..., 0].astype(np.float32),
                                linear_demosaic(raw_paths[1])[..., 1].astype(np.float32),
                                linear_demosaic(raw_paths[2])[..., 2].astype(np.float32),
                            ],
                            axis=-1,
                        )
                        / 65535.0
                    )

            res = hp.bake_station_flat(
                flat_rgb,
                camera=cam_model,
                aperture=aperture,
                dock=light_name,
                dock_firmware=light_fw,
                mode=mode,
                levels=(r_lvl, g_lvl, b_lvl),
                shutter=shutter,
                iso=iso,
                black_level_checks=bl_checks,
                station_name=args.station,
                out_flat_path=args.out_flat,
                library_path=lib_path,
                notes=args.notes or "",
                sync_ui_profile=not args.no_ui_sync,
            )
            _emit({"ok": True, **res})
            return 0
        finally:
            try:
                light.off()
            except Exception:
                pass
            cam.close()
            light.close()

    raise ValueError(f"Unknown flat action: {action}")


# ---------------------------------------------------------------------------
# Subcommand: chart-fit (ColorChecker 3x3 dye-crosstalk calibration)
# ---------------------------------------------------------------------------


def cmd_chart_fit(args: argparse.Namespace) -> int:
    from negpy.domain.models import GeometryConfig, ProcessConfig, WorkspaceConfig
    from negpy.features.process.chart import COLORCHECKER_24, DKC_PRO, SPYDERCHECKR_24, fit_chart_matrix
    from negpy.features.process.models import ProcessMode
    from negpy.services.assets.crosstalk import CrosstalkProfiles, CrosstalkType
    from negpy.services.rendering.engine import DarkroomEngine

    charts = {"colorchecker24": COLORCHECKER_24, "spydercheckr24": SPYDERCHECKR_24, "dkc_pro": DKC_PRO}
    chart = charts[args.chart]

    vals = [float(v.strip()) for v in args.corners.split(",")]
    if len(vals) != 8:
        raise ValueError("--corners requires 8 comma-separated numbers: x1,y1,x2,y2,x3,y3,x4,y4")

    arr = tifffile.imread(args.input_file).astype(np.float32)
    rgb_f32 = arr / 65535.0 if float(arr.max()) > 2.0 else arr
    if args.flat and args.flat.lower() != "none":
        gain, _gp, _sk = hp.resolve_station_flat(args.flat, library_path=args.flat_library)
        rgb_f32 = hp.apply_station_flat(rgb_f32, gain)

    h, w = rgb_f32.shape[:2]
    corners = np.asarray(vals, dtype=np.float64).reshape(4, 2)
    if float(np.max(corners)) <= 1.0:
        corners[:, 0] *= w
        corners[:, 1] *= h

    engine = DarkroomEngine()
    process_mode = {"c41": ProcessMode.C41.value, "e6": ProcessMode.E6.value}.get(args.mode, ProcessMode.C41.value)

    def _render(mat3x3: np.ndarray) -> np.ndarray:
        flat_mat = tuple(float(v) for v in mat3x3.ravel())
        cfg = WorkspaceConfig(
            process=ProcessConfig(
                process_mode=process_mode,
                crosstalk_strength=1.0,
                crosstalk_matrix=flat_mat,
                crosstalk_process=process_mode,
            ),
            geometry=GeometryConfig(rotation=0, crop_from_auto=False),
        )
        return engine.process(rgb_f32, cfg, source_hash=f"chart_{hash(flat_mat)}")

    fit = fit_chart_matrix(_render, corners, chart)
    saved_toml = None
    if args.save_profile:
        saved_toml = CrosstalkProfiles.save(
            args.save_profile,
            list(fit.matrix),
            profile_type=CrosstalkType.MEASURED,
            process=process_mode,
        )
    _emit(
        {
            "ok": True,
            "chart": chart.name,
            "orientation": int(fit.orientation),
            "matrix": [round(float(v), 6) for v in fit.matrix],
            "mean_de00_before": round(float(np.mean(fit.before)), 3),
            "mean_de00_after": round(float(np.mean(fit.after)), 3),
            "mean_color_de_before": round(float(np.mean(fit.before_color)), 3),
            "mean_color_de_after": round(float(np.mean(fit.after_color)), 3),
            "saved_profile_path": saved_toml,
        }
    )
    return 0


# ---------------------------------------------------------------------------
# Subcommand: strip (unattended scan with uncertain-frame flagging + review sheet)
# ---------------------------------------------------------------------------


def _load_preset(path: Optional[str], args: argparse.Namespace) -> dict[str, Any]:
    if path:
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        saved = find_calibration_entry(path, library_path=getattr(args, "library", None))
        if saved is not None:
            return saved
        raise FileNotFoundError(f"Calibration preset not found as file or saved library entry: {path}")
    return {
        "mode": getattr(args, "mode", "c41"),
        "single_capture": bool(getattr(args, "single_shot", False) or getattr(args, "mode", "c41") in ("bw", "e6")),
        "r": args.r,
        "g": args.g,
        "b": args.b,
        "shutter_r": args.shutter,
        "shutter_g": args.shutter,
        "shutter_b": args.shutter,
        "iso": args.iso,
        "aperture": args.aperture,
    }


def cmd_strip(args: argparse.Namespace) -> int:
    import subprocess as _sp
    from negpy.desktop.workers.capture_worker import CaptureRequest, CaptureWorker

    if sys.platform == "darwin":
        _sp.run(["killall", "-9", "ptpcamerad"], capture_output=True)
        time.sleep(0.2)

    os.makedirs(args.out, exist_ok=True)
    existing_manifest = hp.load_roll_manifest(args.out) if getattr(args, "resume", False) else None
    meta_path = os.path.join(args.out, "imprint_metadata.json")
    imprint_meta: dict[str, Any] = (
        json.load(open(meta_path, encoding="utf-8")) if (existing_manifest is not None and os.path.exists(meta_path)) else {}
    )

    if existing_manifest is not None:
        preset = dict(existing_manifest.get("preset") or {})
        if not preset:
            preset = _load_preset(args.preset, args)
        start_frame = int(existing_manifest.get("last_frame", 0)) + 1
        roll_name = str(existing_manifest.get("roll") or args.roll)
        mode = str(args.mode or existing_manifest.get("mode") or preset.get("mode") or "c41").lower()
        use_imprint = bool(args.imprint or existing_manifest.get("imprint", False))
        imprint_side = str(getattr(args, "imprint_side", None) or existing_manifest.get("imprint_side") or "left")
        rotated_180 = bool(getattr(args, "rotated_180", False) or existing_manifest.get("rotated_180", False))
        flat_arg = args.flat if args.flat != "none" else (existing_manifest.get("flat_path") or "none")
        _log(f"[resume] Resuming roll '{roll_name}' from Frame {start_frame:02d} (last_pos_mm={existing_manifest.get('last_pos_mm')})")
    else:
        preset = _load_preset(args.preset, args)
        start_frame = int(args.start_frame)
        roll_name = args.roll
        mode = str(args.mode or preset.get("mode") or "c41").lower()
        use_imprint = bool(args.imprint)
        imprint_side = str(getattr(args, "imprint_side", None) or "left")
        rotated_180 = bool(getattr(args, "rotated_180", False))
        flat_arg = getattr(args, "flat", "none")

    flat_gain, flat_path, flat_station = hp.resolve_station_flat(
        flat_arg,
        camera=str(preset.get("camera") or ""),
        aperture=str(preset.get("aperture") or args.aperture or ""),
        dock=str(preset.get("light") or ""),
        manifest_flat=existing_manifest.get("flat_path") if existing_manifest else None,
        library_path=getattr(args, "flat_library", None),
    )
    if flat_gain is not None:
        _log(f"[strip] Active station flat: {flat_station or flat_path}")

    levels = (int(preset["r"]), int(preset["g"]), int(preset["b"]))
    shutters = (
        str(preset.get("shutter_r") or preset.get("shutter") or ""),
        str(preset.get("shutter_g") or preset.get("shutter") or ""),
        str(preset.get("shutter_b") or preset.get("shutter") or ""),
    )

    manifest: dict[str, Any] = dict(existing_manifest) if existing_manifest is not None else {
        "roll": roll_name,
        "output_dir": os.path.abspath(args.out),
        "mode": mode,
        "imprint": use_imprint,
        "imprint_side": imprint_side,
        "rotated_180": rotated_180,
        "preset_ref": args.preset,
        "preset": preset,
        "flat_path": flat_path,
        "flat_station": flat_station,
        "flat_applied": False,
        "completed_frames": [],
        "last_frame": start_frame - 1,
        "last_pos_mm": None,
        "status": "in_progress",
    }
    manifest["status"] = "in_progress"
    if flat_path:
        manifest["flat_path"] = flat_path
        manifest["flat_station"] = flat_station
    hp.save_roll_manifest(args.out, manifest)

    worker = CaptureWorker()
    captured_frames: list[dict[str, Any]] = []
    uncertain: list[dict[str, Any]] = []
    errors: list[str] = []
    strip_done = {"scanned": 0, "at_end": False}

    def _on_status(msg: str) -> None:
        _log(f"[strip] {msg}")

    def _on_error(msg: str) -> None:
        _log(f"[ERROR] {msg}")
        errors.append(msg)

    def _on_imprint_ready(tiff_path: str, payload: object) -> None:
        if isinstance(payload, dict):
            imprint_meta[os.path.basename(tiff_path)] = payload
            tmp_m = meta_path + ".tmp"
            with open(tmp_m, "w", encoding="utf-8") as f:
                json.dump(imprint_meta, f, indent=2)
            os.replace(tmp_m, meta_path)

    def _on_uncertain(frame_num: int, reason: str) -> None:
        uncertain.append({"frame": int(frame_num), "reason": str(reason)})

    def _on_finished(paths: list[str]) -> None:
        if not paths:
            return
        frame_idx = len(captured_frames) + start_frame
        first = paths[0]
        bname = os.path.basename(first)

        # Apply station flat directly to captured TIFFs so optical density is flat-calibrated on disk.
        if flat_gain is not None and first.lower().endswith((".tif", ".tiff")) and os.path.exists(first):
            arr = tifffile.imread(first).astype(np.float32)
            if float(arr.max()) > 2.0:
                arr /= 65535.0
            flat_arr = hp.apply_station_flat(arr, flat_gain)
            u16 = np.round(np.clip(flat_arr, 0.0, 1.0) * 65535.0).astype(np.uint16)
            tifffile.imwrite(first, u16, photometric="rgb", compression="zlib", description="NegPy flat-corrected linear negative")
            manifest["flat_applied"] = True

        entry: dict[str, Any] = {"frame": frame_idx, "paths": list(paths)}
        exp_str = ""
        fl_val = None
        if bname in imprint_meta:
            imp = imprint_meta[bname]
            entry["imprint"] = imp
            exp_str = str(imp.get("exposure_override") or "")
            fl_val = imp.get("focal_length_mm")
            if not exp_str:
                uncertain.append({"frame": frame_idx, "reason": "exif_missing"})
        captured_frames.append(entry)

        pos_mm = None
        light_obj = getattr(worker, "_light", None)
        if light_obj is not None and hasattr(light_obj, "position_mm"):
            try:
                pos_mm = light_obj.position_mm()
            except Exception:
                pos_mm = None
        hp.record_manifest_frame(
            args.out,
            manifest,
            frame_num=frame_idx,
            files=paths,
            pos_mm=pos_mm,
            exposure=exp_str,
            focal_length_mm=fl_val,
        )
        _log(f"[frame {frame_idx:02d}] saved {bname} (manifest updated, pos={pos_mm})")

    def _on_strip_finished(scanned: int, at_end: bool) -> None:
        strip_done["scanned"] = int(scanned)
        strip_done["at_end"] = bool(at_end)

    worker.status.connect(_on_status)
    worker.error.connect(_on_error)
    worker.finished.connect(_on_finished)
    worker.strip_finished.connect(_on_strip_finished)
    if hasattr(worker, "imprint_frame_ready"):
        worker.imprint_frame_ready.connect(_on_imprint_ready)
    if hasattr(worker, "frame_uncertain"):
        worker.frame_uncertain.connect(_on_uncertain)

    use_white_led = mode in ("bw", "e6") and not args.single_shot
    single_capture = bool(args.single_shot or (preset.get("single_capture") and not use_white_led))
    from negpy.infrastructure.capture.settings import WhiteCaptureMode

    white_mode_enum = {"bw": WhiteCaptureMode.BW, "e6": WhiteCaptureMode.E6}.get(mode, WhiteCaptureMode.AUTO)
    req_kwargs: dict[str, Any] = {
        "roll_name": roll_name,
        "frame_number": start_frame,
        "output_folder": os.path.abspath(args.out),
        "levels": levels,
        "shutters": shutters,
        "w_level": 255 if use_white_led else 0,
        "shutter_w": str(preset.get("shutter_w") or shutters[0] or ""),
        "white_mode": use_white_led,
        "white_process_mode": white_mode_enum,
        "iso": str(preset.get("iso") or ""),
        "aperture": str(preset.get("aperture") or ""),
        "port": args.port or "",
        "single_capture": single_capture,
        "whole_strip": True,
        "advance_film": False,
        "strip_flat": False,
    }
    if "scan_imprint" in CaptureRequest.__dataclass_fields__:
        req_kwargs["scan_imprint"] = use_imprint
    req = CaptureRequest(**req_kwargs)

    t0 = time.time()
    try:
        worker.arm()
        worker.run_capture(req)
    finally:
        worker.shutdown()
        manifest["status"] = "completed" if (len(errors) == 0 and strip_done["at_end"]) else "interrupted"
        hp.save_roll_manifest(args.out, manifest)

    if imprint_meta:
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(imprint_meta, f, indent=2)

    # Check aspect ratios of any stitched imprint TIFFs and flag anomalies automatically
    for entry in captured_frames:
        first = entry["paths"][0]
        if first.lower().endswith((".tif", ".tiff")) and os.path.exists(first):
            with tifffile.TiffFile(first) as tf:
                h, w = tf.pages[0].shape[:2]
            ratio = w / max(1, h)
            entry["shape"] = [int(w), int(h)]
            entry["aspect"] = round(ratio, 3)
            if ratio < 1.38 or ratio > 1.72:
                uncertain.append({"frame": entry["frame"], "reason": f"aspect_out_of_range ({ratio:.2f})"})

    report = {
        "ok": len(errors) == 0 and len(captured_frames) > 0,
        "roll": roll_name,
        "resumed": existing_manifest is not None,
        "start_frame": start_frame,
        "output_dir": os.path.abspath(args.out),
        "manifest_path": hp.manifest_path_for(args.out),
        "flat_path": flat_path,
        "flat_applied": bool(manifest.get("flat_applied", False)),
        "frames_scanned": len(captured_frames),
        "total_completed_frames": len(manifest.get("completed_frames", [])),
        "at_end": strip_done["at_end"],
        "elapsed_s": round(time.time() - t0, 1),
        "uncertain_frames": uncertain,
        "errors": errors,
        "frames": captured_frames,
    }
    report_path = os.path.join(args.out, "scan_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    report["report_path"] = report_path

    if args.review_sheet and captured_frames:
        sheet_out = os.path.join(args.out, "review_sheet.jpg") if args.review_sheet == "auto" else args.review_sheet
        _render_quick_orient_sheet(args.out, sheet_out, frames=None, test_rotations=False)
        report["review_sheet"] = os.path.abspath(sheet_out)

    _emit(report)
    return 0 if report["ok"] else 1


# ---------------------------------------------------------------------------
# Helpers for export & orientation sheet
# ---------------------------------------------------------------------------


def _discover_frame_inputs(in_dir: str) -> list[tuple[int, str, list[str]]]:
    """Find frames in `in_dir`: prefers `*_imprint.tif`, then RGB RAW triplets `*_R/_G/_B.*`, then single RAWs (B&W/E-6)."""
    tifs = sorted(glob.glob(os.path.join(in_dir, "*_imprint.tif")) + glob.glob(os.path.join(in_dir, "*_imprint.tiff")))
    if tifs:
        out: list[tuple[int, str, list[str]]] = []
        for idx, p in enumerate(tifs, 1):
            m = re.search(r"Frame(\d+)", os.path.basename(p), re.IGNORECASE)
            fnum = int(m.group(1)) if m else idx
            out.append((fnum, "tif", [p]))
        return sorted(out, key=lambda x: x[0])

    triplets: list[tuple[int, str, list[str]]] = []
    used: set[str] = set()
    for r_path in sorted(glob.glob(os.path.join(in_dir, "*_R.*"))):
        base, ext = os.path.splitext(r_path)
        stem = base[:-2]
        g_path, b_path = f"{stem}_G{ext}", f"{stem}_B{ext}"
        if os.path.exists(g_path) and os.path.exists(b_path):
            m = re.search(r"Frame(\d+)", os.path.basename(r_path), re.IGNORECASE)
            fnum = int(m.group(1)) if m else len(triplets) + 1
            triplets.append((fnum, "triplet", [r_path, g_path, b_path]))
            used.update((r_path, g_path, b_path))
    if triplets:
        return sorted(triplets, key=lambda x: x[0])

    # Single-exposure RAWs (e.g. B&W / E-6 white-light captures)
    raw_exts = (".arw", ".dng", ".nef", ".cr2", ".cr3", ".raf", ".orf", ".rw2")
    singles: list[tuple[int, str, list[str]]] = []
    for name in sorted(os.listdir(in_dir)):
        full = os.path.join(in_dir, name)
        if full in used or not os.path.isfile(full):
            continue
        if os.path.splitext(name)[1].lower() in raw_exts:
            m = re.search(r"Frame(\d+)", name, re.IGNORECASE)
            fnum = int(m.group(1)) if m else len(singles) + 1
            singles.append((fnum, "single_raw", [full]))
    return sorted(singles, key=lambda x: x[0])


def _load_rgb_f32(kind: str, paths: list[str]) -> np.ndarray:
    if kind == "tif":
        arr = tifffile.imread(paths[0]).astype(np.float32)
        return arr / 65535.0 if float(arr.max()) > 2.0 else arr
    from negpy.infrastructure.capture.raw_demosaic import linear_demosaic

    if kind == "single_raw":
        rgb = linear_demosaic(paths[0]).astype(np.float32)
        return rgb / 65535.0 if float(rgb.max()) > 2.0 else rgb

    rgb = np.stack(
        [
            linear_demosaic(paths[0])[..., 0].astype(np.float32),
            linear_demosaic(paths[1])[..., 1].astype(np.float32),
            linear_demosaic(paths[2])[..., 2].astype(np.float32),
        ],
        axis=-1,
    )
    return rgb / 65535.0 if float(rgb.max()) > 2.0 else rgb


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in ("/System/Library/Fonts/SFNSMono.ttf", "/System/Library/Fonts/Menlo.ttc", "/System/Library/Fonts/Helvetica.ttc"):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _quick_invert_u8(rgb_f32: np.ndarray, step: int = 10) -> np.ndarray:
    small = rgb_f32[::step, ::step, :]
    hi = np.maximum(np.percentile(small, 95, axis=(0, 1)), 1e-4)
    inv = np.clip(1.0 - small / hi, 0.0, 1.0) ** 0.5
    return np.round(inv * 255.0).astype(np.uint8)


def _render_quick_orient_sheet(in_dir: str, out_path: str, frames: Optional[set[int]], test_rotations: bool) -> dict[str, Any]:
    items = _discover_frame_inputs(in_dir)
    if frames:
        items = [it for it in items if it[0] in frames]
    if not items:
        raise RuntimeError(f"No frames found in {in_dir}")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    font = _load_font(16)

    if test_rotations:
        tw, th = 260, 390
        sheet = Image.new("RGB", (len(items) * (tw + 12) + 12, 2 * (th + 32) + 12), (20, 20, 22))
        draw = ImageDraw.Draw(sheet)
        for ci, (fnum, kind, paths) in enumerate(items):
            u8 = _quick_invert_u8(_load_rgb_f32(kind, paths))
            for ri, (k, tag) in enumerate(((1, "CCW90 (--portraits)"), (3, "CW90 (--portrait-cw)"))):
                rot = np.rot90(u8, k)
                pil = Image.fromarray(rot).resize((tw, th), Image.Resampling.BILINEAR)
                x, y = 12 + ci * (tw + 12), 12 + ri * (th + 32)
                sheet.paste(pil, (x, y + 22))
                draw.text((x + 4, y + 2), f"F{fnum:02d} {tag}", fill=(245, 230, 175), font=font)
    else:
        cols = min(6, max(1, len(items)))
        rows = math.ceil(len(items) / cols)
        cw, ch = 360, 240
        sheet = Image.new("RGB", (cols * (cw + 12) + 12, rows * (ch + 28) + 12), (18, 18, 20))
        draw = ImageDraw.Draw(sheet)
        for idx, (fnum, kind, paths) in enumerate(items):
            r, c = divmod(idx, cols)
            u8 = _quick_invert_u8(_load_rgb_f32(kind, paths))
            pil = Image.fromarray(u8)
            s = min(cw / pil.width, ch / pil.height)
            pil = pil.resize((max(1, round(pil.width * s)), max(1, round(pil.height * s))), Image.Resampling.BILINEAR)
            x, y = 12 + c * (cw + 12), 12 + r * (ch + 28)
            sheet.paste(pil, (x + (cw - pil.width) // 2, y + 22 + (ch - pil.height) // 2))
            draw.text((x + 4, y + 2), f"F{fnum:02d}", fill=(245, 230, 175), font=font)

    sheet.save(out_path, format="JPEG", quality=88)
    return {"ok": True, "path": os.path.abspath(out_path), "frame_count": len(items), "mode": "rotations" if test_rotations else "grid"}


def cmd_orient_sheet(args: argparse.Namespace) -> int:
    frames = {int(x) for x in args.frames.split(",") if x.strip()} if args.frames else None
    res = _render_quick_orient_sheet(args.input_dir, args.out, frames, test_rotations=bool(args.test_rotations))
    _emit(res)
    return 0


# ---------------------------------------------------------------------------
# Subcommand: export (DarkroomEngine + EXIF + optional imprint decode + contact sheet)
# ---------------------------------------------------------------------------


def _parse_int_set(raw: Optional[str]) -> set[int]:
    if not raw:
        return set()
    return {int(tok.strip()) for tok in raw.split(",") if tok.strip()}


def _build_contact_sheet(
    exported: list[dict[str, Any]],
    out_path: str,
    title: str,
    subtitle: str,
) -> None:
    font_num = _load_font(15)
    font_exif = _load_font(13)
    font_hdr = _load_font(28)
    font_sub = _load_font(17)

    cols = 6 if len(exported) > 12 else min(4, max(1, len(exported)))
    rows = math.ceil(len(exported) / cols)
    cell_w, cell_h, cap_h = 460, 315, 46
    pad_x, pad_y, header_h = 22, 18, 84

    sheet = Image.new("RGB", (pad_x + cols * (cell_w + pad_x), header_h + rows * (cell_h + cap_h + pad_y) + pad_y), (16, 16, 18))
    draw = ImageDraw.Draw(sheet)
    draw.text((pad_x, 18), title, fill=(242, 242, 245), font=font_hdr)
    draw.text((pad_x, 54), subtitle, fill=(160, 162, 170), font=font_sub)

    for idx, item in enumerate(exported):
        r, c = divmod(idx, cols)
        cx = pad_x + c * (cell_w + pad_x)
        cy = header_h + r * (cell_h + cap_h + pad_y)
        draw.rectangle([cx, cy, cx + cell_w, cy + cell_h], fill=(8, 8, 10), outline=(42, 42, 46), width=1)
        with Image.open(item["path"]) as im:
            s = min((cell_w - 8) / im.width, (cell_h - 8) / im.height)
            thumb = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.Resampling.LANCZOS)
        sheet.paste(thumb, (cx + (cell_w - thumb.width) // 2, cy + (cell_h - thumb.height) // 2))
        draw.text((cx + 4, cy + cell_h + 7), item["caption_line1"], fill=(242, 224, 186), font=font_num)
        draw.text((cx + 4, cy + cell_h + 27), item["caption_line2"], fill=(134, 138, 150), font=font_exif)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    sheet.save(out_path, format="JPEG" if out_path.lower().endswith((".jpg", ".jpeg")) else "PNG", quality=92)


def cmd_export(args: argparse.Namespace) -> int:
    from negpy.domain.models import ExposureConfig, GeometryConfig, MetadataConfig, ProcessConfig, WorkspaceConfig
    from negpy.features.exposure.normalization import (
        analyze_log_exposure_bounds,
        effective_crosstalk_matrix,
        measure_neutral_axis,
        pool_neutral_axis,
        resolve_analysis_region,
    )
    from negpy.features.metadata.writer import embed_metadata
    from negpy.features.process.models import ProcessMode
    from negpy.infrastructure.display.color_spaces import WORKING_COLOR_SPACE, ColorSpace, ColorSpaceRegistry
    from negpy.services.rendering.engine import DarkroomEngine

    try:
        from negpy.services.capture import imprint as _imprint
    except ImportError:
        _imprint = None

    items = _discover_frame_inputs(args.input_dir)
    if not items:
        raise RuntimeError(f"No TIFF or RGB triplet frames found in {args.input_dir}")

    out_dir = args.out or os.path.join(args.input_dir, "exports")
    os.makedirs(out_dir, exist_ok=True)

    meta_path = os.path.join(args.input_dir, "imprint_metadata.json")
    imprint_meta: dict[str, Any] = json.load(open(meta_path, encoding="utf-8")) if os.path.exists(meta_path) else {}
    manifest = hp.load_roll_manifest(args.input_dir)
    grade_doc, grade_path = hp.load_roll_grade(getattr(args, "grade", None), input_dir=args.input_dir)

    portrait_ccw = _parse_int_set(args.portraits)
    portrait_cw = _parse_int_set(args.portrait_cw)

    src_icc = ColorSpaceRegistry.get_icc_path(WORKING_COLOR_SPACE)
    dst_icc = ColorSpaceRegistry.get_icc_path(ColorSpace.SRGB.value)
    transform = ImageCms.buildTransform(src_icc, dst_icc, "RGB", "RGB", renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC)
    srgb_icc_bytes = open(dst_icc, "rb").read()

    process_map = {"c41": ProcessMode.C41.value, "bw": ProcessMode.BW.value, "e6": ProcessMode.E6.value}
    process_mode = process_map.get(str(args.mode).lower(), ProcessMode.C41.value)

    # Resolve optional station flat-field (avoid double-applying if strip already flattened TIFFs).
    flat_arg = getattr(args, "flat", "none")
    already_flattened = bool(manifest and manifest.get("flat_applied", False))
    flat_gain, flat_path, flat_station = (None, None, None)
    if not already_flattened:
        preset_meta = manifest.get("preset", {}) if isinstance(manifest, dict) else {}
        flat_gain, flat_path, flat_station = hp.resolve_station_flat(
            flat_arg,
            camera=str(preset_meta.get("camera") or ""),
            aperture=str(preset_meta.get("aperture") or ""),
            dock=str(preset_meta.get("light") or ""),
            manifest_flat=manifest.get("flat_path") if isinstance(manifest, dict) else None,
            library_path=getattr(args, "flat_library", None),
        )
        if flat_gain is not None:
            _log(f"[export] Applying station flat: {flat_station or flat_path}")

    # Resolve roll-level CLI crosstalk / LUT overrides (per-frame roll_grade.json can also specify these).
    cli_xtalk_name, cli_xtalk_mat = hp.resolve_crosstalk_preset(getattr(args, "crosstalk_profile", None))
    cli_xtalk_strength = float(getattr(args, "crosstalk_strength", 0.0) or 0.0)
    if cli_xtalk_name and cli_xtalk_strength <= 0.0:
        cli_xtalk_strength = 0.65

    lut_cache: dict[str, hp.CubeLut] = {}

    def _get_lut(path_str: Optional[str]) -> Optional[hp.CubeLut]:
        if not path_str:
            return None
        resolved = path_str if os.path.isabs(path_str) else os.path.join(args.input_dir, path_str)
        if not os.path.exists(resolved) and os.path.exists(path_str):
            resolved = path_str
        if resolved not in lut_cache:
            lut_cache[resolved] = hp.load_cube_lut(resolved)
        return lut_cache[resolved]

    # Pass 1: uniformity-filtered roll-wide Dmin pooling + damped per-frame bounds (for negative rolls)
    use_roll_dmin = (
        not bool(getattr(args, "no_roll_dmin", False))
        and len(items) >= 2
        and process_mode != ProcessMode.E6.value
    )
    roll_dmin_summary: Optional[dict[str, Any]] = None
    damped_bounds_by_frame: dict[int, Any] = {}
    pooled_neutral_axis: Optional[tuple] = None
    roll_base_log: Optional[tuple[float, float, float]] = None

    if use_roll_dmin:
        rebate_samples: list[hp.RebateSample] = []
        frame_bounds_list = []
        frame_nums_list: list[int] = []
        neutral_axes: list[Optional[tuple]] = []

        roll_grade_base = hp.resolve_frame_grade(grade_doc, -1)
        xt_name, xt_mat = (
            (cli_xtalk_name, cli_xtalk_mat)
            if cli_xtalk_mat is not None
            else hp.resolve_crosstalk_preset(roll_grade_base["crosstalk_profile"], roll_grade_base["crosstalk_matrix"])
        )
        xt_strength = cli_xtalk_strength if cli_xtalk_mat is not None else float(roll_grade_base["crosstalk_strength"])
        probe_proc = ProcessConfig(
            process_mode=process_mode,
            analysis_buffer=0.05,
            crosstalk_profile=xt_name or "Generic C41",
            crosstalk_matrix=xt_mat,
            crosstalk_strength=xt_strength,
            crosstalk_process=process_mode,
        )
        unmix_probe = effective_crosstalk_matrix(probe_proc, process_mode)

        for fnum, kind, paths in items:
            rgb_probe = _load_rgb_f32(kind, paths)
            if flat_gain is not None:
                rgb_probe = hp.apply_station_flat(rgb_probe, flat_gain)
            bname = os.path.basename(paths[0])
            info = imprint_meta.get(bname, {})
            pic_rect = tuple(info["picture_rect"]) if info.get("picture_rect") else None
            side = str(info.get("side") or (manifest.get("imprint_side") if isinstance(manifest, dict) else "auto") or "auto")
            rebate_samples.append(hp.sample_frame_rebate_dmin(rgb_probe, pic_rect, frame=fnum, side=side))

            an_roi, an_buf = resolve_analysis_region(rgb_probe.shape, None, 0.05, pic_rect)
            b = analyze_log_exposure_bounds(
                rgb_probe,
                roi=an_roi,
                analysis_buffer=an_buf,
                percentile_clip=0.0,
                color_clip=probe_proc.color_range_clip,
                unmix=unmix_probe,
            )
            frame_bounds_list.append(b)
            frame_nums_list.append(fnum)
            if process_mode != ProcessMode.BW.value:
                neutral_axes.append(measure_neutral_axis(rgb_probe, b, roi=an_roi, analysis_buffer=an_buf))
            else:
                neutral_axes.append(None)

        roll_base_log, roll_dmin_summary = hp.pool_roll_dmin(rebate_samples)
        roll_damp = float(getattr(args, "roll_damp", 0.35))
        roll_bounds, damped_list = hp.compute_damped_roll_bounds(
            frame_bounds_list,
            roll_base_log=roll_base_log,
            damp=roll_damp,
        )
        for fn, db in zip(frame_nums_list, damped_list):
            damped_bounds_by_frame[fn] = db
        if process_mode != ProcessMode.BW.value:
            pooled_neutral_axis = pool_neutral_axis(neutral_axes, np.zeros(len(neutral_axes), dtype=bool))
        roll_dmin_summary["roll_damp"] = roll_damp
        roll_dmin_summary["roll_floors"] = [round(v, 5) for v in roll_bounds.floors]
        roll_dmin_summary["roll_ceils"] = [round(v, 5) for v in roll_bounds.ceils]
        _log(
            f"[roll-dmin] accepted={roll_dmin_summary['accepted_count']} rejected={roll_dmin_summary['rejected_count']} "
            f"base_log={roll_dmin_summary.get('roll_base_log')} damp={roll_damp}"
        )

    engine = DarkroomEngine()
    exported: list[dict[str, Any]] = []
    target_px = float(args.mp) * 1_000_000.0 if args.mp and args.mp > 0 else 0.0

    for fnum, kind, paths in items:
        rgb_f32 = _load_rgb_f32(kind, paths)
        if flat_gain is not None:
            rgb_f32 = hp.apply_station_flat(rgb_f32, flat_gain)
        h, w = rgb_f32.shape[:2]
        bname = os.path.basename(paths[0])
        info = imprint_meta.get(bname, {})

        crop_rect = tuple(info["crop_rect"]) if info.get("crop_rect") else None
        picture_rect = tuple(info["picture_rect"]) if info.get("picture_rect") else None
        imp_data = info.get("imprint_data") or {}
        rotate_180 = bool(
            getattr(args, "rotate_180", False)
            or info.get("rotated_180", False)
            or (isinstance(manifest, dict) and manifest.get("rotated_180", False))
        )

        # Optional fresh red-LED trim & 7-segment EXIF decode on stitched imprint TIFFs
        if kind == "tif" and _imprint is not None and (args.decode_imprints or not imp_data):
            side = str(info.get("side") or "left")
            if side == "right":
                x_start = int(w * 0.84)
                band = _imprint.locate_red_imprint_band(rgb_f32[:, x_start:w, :])
                if band is not None:
                    x_lo, x_hi = x_start + band[0], x_start + band[1]
                    pad = max(12, int(round((x_hi - x_lo) * 0.28)))
                    strip = rgb_f32[int(h * 0.05) : int(h * 0.95), max(0, x_lo - pad) : min(w, x_hi + pad), :]
                    decoded = _imprint.read_f6_imprint(strip)
                    if decoded.field_count > 0:
                        imp_data = {
                            "shutter": decoded.shutter,
                            "aperture": decoded.aperture,
                            "ev_comp": decoded.ev_comp,
                            "focal_length_mm": decoded.focal_length_mm,
                            "capture_date": decoded.capture_date,
                            "raw_text": decoded.raw_text,
                            "exposure_override": decoded.exposure_override(),
                        }
                    if crop_rect is not None:
                        cx2 = min(w - 2, x_hi + 52) / w
                        crop_rect = (crop_rect[0], crop_rect[1], cx2, crop_rect[3])
                    if picture_rect is not None:
                        px2 = min(picture_rect[2], max(picture_rect[0] + 0.05, (x_lo - 42) / w))
                        picture_rect = (picture_rect[0], picture_rect[1], px2, picture_rect[3])
            else:
                search_w = min(w, int(w * 0.36))
                band = _imprint.locate_red_imprint_band(rgb_f32[:, :search_w, :])
                if band is not None:
                    x_lo, x_hi = band
                    pad = max(12, int(round((x_hi - x_lo) * 0.28)))
                    strip = rgb_f32[int(h * 0.10) : int(h * 0.95), max(0, x_lo - pad) : min(w, x_hi + pad), :]
                    decoded = _imprint.read_f6_imprint(strip)
                    if decoded.field_count > 0:
                        imp_data = {
                            "shutter": decoded.shutter,
                            "aperture": decoded.aperture,
                            "ev_comp": decoded.ev_comp,
                            "focal_length_mm": decoded.focal_length_mm,
                            "capture_date": decoded.capture_date,
                            "raw_text": decoded.raw_text,
                            "exposure_override": decoded.exposure_override(),
                        }
                    if crop_rect is not None:
                        cx1 = max(0, x_lo - 48) / w
                        crop_rect = (cx1, crop_rect[1], crop_rect[2], crop_rect[3])
                    if picture_rect is not None:
                        px1 = max(picture_rect[0], min(picture_rect[2] - 0.05, (x_hi + 42) / w))
                        picture_rect = (px1, picture_rect[1], picture_rect[2], picture_rect[3])

        # Two-tier printer grading (`roll_grade.json`), pre-curve density zone tinting, crosstalk, LUT
        fg = hp.resolve_frame_grade(grade_doc, fnum)
        rgb_work = hp.apply_density_zone_tint(rgb_f32, fg["zone_tint"], picture_rect=picture_rect)

        xt_name, xt_mat = (
            (cli_xtalk_name, cli_xtalk_mat)
            if cli_xtalk_mat is not None
            else hp.resolve_crosstalk_preset(fg["crosstalk_profile"], fg["crosstalk_matrix"])
        )
        xt_strength = cli_xtalk_strength if cli_xtalk_mat is not None else float(fg["crosstalk_strength"])
        if xt_name and xt_strength <= 0.0:
            xt_strength = 0.65

        gp_c, gp_m, gp_y = hp.grey_point_cmy_offsets(rgb_work, fg["grey_point"])
        eff_d = float(fg["D"])
        eff_c = float(fg["R_C"]) + gp_c
        eff_m = float(fg["G_M"]) + gp_m
        eff_y = float(fg["B_Y"]) + gp_y

        tone_soft = fg["tone_mode"] == "soft"
        base_grade = 125.0 if tone_soft else 115.0
        base_toe = 0.25 if tone_soft else 0.0
        base_shoulder = 0.25 if tone_soft else 0.0

        focal = args.focal if args.focal is not None else imp_data.get("focal_length_mm")
        lens_model = args.lens_model or (f"{float(focal):g}mm" if focal is not None else "")
        cfg_meta = MetadataConfig(
            camera_make=args.camera_make,
            camera_model=args.camera_model,
            lens_make=args.lens_make,
            lens_model=lens_model,
            focal_length_mm=float(focal) if focal is not None else None,
            film=args.film,
            film_iso=int(args.iso) if args.iso else None,
            format="35mm",
            capture_roll=args.roll or os.path.basename(os.path.abspath(args.input_dir)),
            capture_frame=fnum,
            exposure_override=str(imp_data.get("exposure_override") or ""),
            capture_date=str(imp_data.get("capture_date") or ""),
        )

        damped_b = damped_bounds_by_frame.get(fnum)
        proc_kwargs: dict[str, Any] = {
            "process_mode": process_mode,
            "analysis_buffer": 0.05,
            "analysis_rect": picture_rect,
            "crosstalk_profile": xt_name or "Generic C41",
            "crosstalk_matrix": xt_mat,
            "crosstalk_strength": xt_strength,
            "crosstalk_process": process_mode,
        }
        if damped_b is not None:
            if getattr(args, "lock_roll_wb", False):
                proc_kwargs.update(
                    {
                        "use_luma_average": True,
                        "use_color_average": True,
                        "locked_floors": damped_b.floors,
                        "locked_ceils": damped_b.ceils,
                        "film_base": roll_base_log,
                    }
                )
                if pooled_neutral_axis is not None:
                    proc_kwargs["use_cast_average"] = True
                    proc_kwargs["locked_neutral_axis"] = pooled_neutral_axis
            elif roll_base_log is not None:
                # Default on mixed-lighting rolls: anchor physical clear film base (manual_dmin)
                # for consistent black borders while letting each scene's own lighting (daylight vs
                # tungsten) balance naturally without cross-scene cast contamination.
                proc_kwargs["manual_dmin"] = roll_base_log
                proc_kwargs["film_base"] = roll_base_log

        def _make_cfg(d_val: float, c_val: float, m_val: float, y_val: float) -> WorkspaceConfig:
            return WorkspaceConfig(
                process=ProcessConfig(**proc_kwargs),
                exposure=ExposureConfig(
                    density=1.0 + d_val,
                    grade=base_grade,
                    toe=base_toe,
                    shoulder=base_shoulder,
                    wb_cyan=c_val,
                    wb_magenta=m_val,
                    wb_yellow=y_val,
                    paper_profile=fg["paper_profile"],
                    cast_removal_strength=fg["cast_removal"],
                ),
                geometry=GeometryConfig(
                    rotation=0,
                    crop_from_auto=(crop_rect is None),
                    crop_rect=crop_rect,
                ),
                metadata=cfg_meta,
            )

        def _orient(arr_rgb: np.ndarray) -> np.ndarray:
            out_a = np.ascontiguousarray(np.rot90(arr_rgb, 2)) if rotate_180 else arr_rgb
            if fnum in portrait_ccw:
                out_a = np.ascontiguousarray(np.rot90(out_a, 1))
            elif fnum in portrait_cw:
                out_a = np.ascontiguousarray(np.rot90(out_a, 3))
            return out_a

        # Optional YuNet face-weighted portrait metering pass
        face_info: Optional[dict[str, Any]] = None
        if getattr(args, "face_meter", False):
            def _render_proxy() -> np.ndarray:
                step = max(1, max(h, w) // 640)
                small_rgb = np.ascontiguousarray(rgb_work[::step, ::step, :], dtype=np.float32)
                proxy_rendered = engine.process(small_rgb, _make_cfg(eff_d, eff_c, eff_m, eff_y), source_hash=f"proxy_{fnum:03d}")
                proxy_rendered = _orient(proxy_rendered)
                p_u8 = np.round(np.clip(proxy_rendered, 0.0, 1.0) * 255.0).astype(np.uint8)
                p_srgb = ImageCms.applyTransform(Image.fromarray(p_u8, mode="RGB"), transform)
                return np.asarray(p_srgb, dtype=np.uint8)

            face_info = hp.evaluate_face_metering(
                _render_proxy,
                model_path=getattr(args, "face_model", None),
                weight=float(getattr(args, "face_weight", 0.45)),
            )
            eff_d += float(face_info["dD"])
            eff_c += float(face_info["dC"])
            eff_m += float(face_info["dM"])
            eff_y += float(face_info["dY"])

        cfg_render = _make_cfg(eff_d, eff_c, eff_m, eff_y)
        rendered = engine.process(rgb_work, cfg_render, source_hash=f"headless_{fnum:03d}")
        rendered = _orient(rendered)

        rh, rw = rendered.shape[:2]
        if target_px > 0:
            scale = math.sqrt(target_px / float(rh * rw))
            new_w, new_h = max(1, round(rw * scale)), max(1, round(rh * scale))
        else:
            new_w, new_h = rw, rh

        u8 = np.round(np.clip(rendered, 0.0, 1.0) * 255.0).astype(np.uint8)
        pil_adobe = Image.fromarray(u8, mode="RGB")
        if (new_w, new_h) != (rw, rh):
            pil_adobe = pil_adobe.resize((new_w, new_h), Image.Resampling.LANCZOS)
        pil_srgb = ImageCms.applyTransform(pil_adobe, transform)

        # Optional Adobe .cube 3D LUT applied in display sRGB space at export
        lut_path = getattr(args, "lut", None) or fg.get("lut_cube")
        lut_strength = float(args.lut_strength) if getattr(args, "lut_strength", None) is not None else float(fg.get("lut_strength", 1.0))
        lut_obj = _get_lut(lut_path)
        if lut_obj is not None and lut_strength > 0.0:
            srgb_f32 = np.asarray(pil_srgb, dtype=np.float32) / 255.0
            lut_out = hp.apply_cube_lut(srgb_f32, lut_obj, strength=lut_strength)
            pil_srgb = Image.fromarray(np.round(lut_out * 255.0).astype(np.uint8), mode="RGB")

        buf = io.BytesIO()
        pil_srgb.save(buf, format="JPEG", quality=args.quality, subsampling=0, icc_profile=srgb_icc_bytes)
        jpg_bytes = embed_metadata(buf.getvalue(), cfg_meta, source_exif=None)

        prefix = args.prefix or args.roll or "Frame"
        out_name = f"{prefix}_Frame{fnum:03d}.jpg"
        out_path = os.path.join(out_dir, out_name)
        with open(out_path, "wb") as f:
            f.write(jpg_bytes)

        # Build caption for optional contact sheet
        parts = [f"F{fnum:02d}"]
        if imp_data.get("shutter"):
            parts.append(str(imp_data["shutter"]))
        elif str(imp_data.get("raw_text") or "").startswith("HI"):
            parts.append("HI")
        if imp_data.get("aperture") is not None:
            parts.append(f"f/{float(imp_data['aperture']):g}")
        elif "Lo" in str(imp_data.get("raw_text") or ""):
            parts.append("Lo")
        if imp_data.get("ev_comp") is not None:
            ev = float(imp_data["ev_comp"])
            parts.append("0.0ev" if abs(ev) < 1e-6 else f"{ev:+.1f}ev")
        if focal is not None:
            parts.append(f"{float(focal):g}mm")
        cam_str = " ".join(p for p in (args.camera_make, args.camera_model) if p)
        sub_parts = [p for p in (cam_str, args.film, f"ISO {args.iso}" if args.iso else "") if p]

        rec: dict[str, Any] = {
            "frame": fnum,
            "path": os.path.abspath(out_path),
            "width": new_w,
            "height": new_h,
            "mp": round((new_w * new_h) / 1e6, 2),
            "aspect": round(max(new_w, new_h) / max(1, min(new_w, new_h)), 3),
            "exif": imp_data,
            "grade": {"D": round(eff_d, 4), "R_C": round(eff_c, 4), "G_M": round(eff_m, 4), "B_Y": round(eff_y, 4), "tone_mode": fg["tone_mode"]},
            "caption_line1": " · ".join(parts),
            "caption_line2": " · ".join(sub_parts),
        }
        if face_info is not None:
            rec["face_metering"] = face_info
        exported.append(rec)
        _log(f"[export] {out_name} {new_w}x{new_h} ({rec['mp']:.2f}MP) | {rec['caption_line1']}")

    contact_sheet_path = None
    if args.contact_sheet:
        contact_sheet_path = (
            os.path.join(out_dir, f"{args.prefix or args.roll or 'Roll'}_ContactSheet_EXIF.jpg")
            if args.contact_sheet == "auto"
            else args.contact_sheet
        )
        hdr_parts = [p for p in (f"{args.camera_make} {args.camera_model}".strip().upper(), args.film.upper(), f"{float(args.focal):g}mm" if args.focal else "", f"{len(exported)}-FRAME CONTACT SHEET") if p]
        _build_contact_sheet(
            exported,
            contact_sheet_path,
            title=" · ".join(hdr_parts),
            subtitle="NegPy Headless Scan · Lento Dock 35 + Sony A7CR",
        )

    _emit(
        {
            "ok": True,
            "output_dir": os.path.abspath(out_dir),
            "count": len(exported),
            "flat_path": flat_path,
            "flat_station": flat_station,
            "roll_dmin": roll_dmin_summary,
            "grade_path": grade_path,
            "contact_sheet": os.path.abspath(contact_sheet_path) if contact_sheet_path else None,
            "frames": [{k: v for k, v in r.items() if not k.startswith("caption_")} for r in exported],
        }
    )
    return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="headless_scan.py", description="JSON-first headless film scanning CLI for NegPy.")
    p.add_argument("--port", default=None, help="Explicit light/dock serial port (default: auto-discover)")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Probe camera and Lento Dock status as JSON")

    pr = sub.add_parser("preview", help="Grab live-view JPEG and local CV metrics")
    pr.add_argument("--out", required=True, help="Output JPEG path")
    pr.add_argument("--r", type=int, default=180)
    pr.add_argument("--g", type=int, default=180)
    pr.add_argument("--b", type=int, default=180)

    jg = sub.add_parser("jog", help="Move film by signed mm via Lento Dock JOG")
    jg.add_argument("--mm", type=float, required=True, help="Signed millimeters (+ forward, - back)")
    jg.add_argument("--preview", default=None, help="Optional JPEG path to grab live view after jogging")
    jg.add_argument("--r", type=int, default=180)
    jg.add_argument("--g", type=int, default=180)
    jg.add_argument("--b", type=int, default=180)

    sub.add_parser("eject", help="Eject film strip from the Lento Dock")

    gt = sub.add_parser("goto", help="Feed waiting strip and jump to a 1-indexed frame")
    gt.add_argument("--frame", type=int, required=True, help="1-indexed frame number")
    gt.add_argument("--preview", default=None, help="Optional JPEG path to grab live view on arrival")
    gt.add_argument("--keep-light", action="store_true", help="Leave framing light lit for manual focus check")
    gt.add_argument("--white", type=int, default=0, help="Use dedicated white LED (1-255) instead of RGB")
    gt.add_argument("--r", type=int, default=35)
    gt.add_argument("--g", type=int, default=35)
    gt.add_argument("--b", type=int, default=35)

    cal = sub.add_parser("calibrate", help="Calibrate RGB or white-light levels and shutter on clear film base")
    cal.add_argument("--mode", choices=("c41", "bw", "e6"), default="c41", help="Film process (bw/e6 auto-uses single-shot white light)")
    cal.add_argument("--single-shot", action="store_true", help="Solve for single-exposure combined R+G+B white light")
    cal.add_argument("--stock", default="", help="Film stock label to record (e.g. 'Kodak Portra 800')")
    cal.add_argument("--scanning-lens", default="", help="Optional macro scanning lens label (e.g. 'Sigma 70mm f/2.8 Macro')")
    cal.add_argument("--notes", default="", help="Optional freeform calibration notes")
    cal.add_argument("--save-preset", default=None, help="Save into NegPy calibration library under this name (or 'auto')")
    cal.add_argument("--library", default=None, help="Override calibration library JSON path")
    cal.add_argument("--no-ui-sync", action="store_true", help="Do not mirror saved preset into NegPy UI PresetStore")
    cal.add_argument("--out-preset", default=None, help="Save calibrated JSON preset to this path")
    cal.add_argument("--preview", default=None, help="Save preview JPEG with clear-base ROI overlay")
    cal.add_argument("--auto-base", action="store_true", help="Auto-detect clear film base ROI")
    cal.add_argument("--roi", default=None, help="Explicit normalized ROI x,y,w,h")
    cal.add_argument("--iso", default="100")
    cal.add_argument("--aperture", default="8")

    ps = sub.add_parser("presets", help="Manage persistent film-base calibration presets (camera + stock + light)")
    ps.add_argument("--library", default=None, help="Override calibration library JSON path")
    ps_sub = ps.add_subparsers(dest="preset_action", required=True)

    ps_ls = ps_sub.add_parser("list", help="List saved calibration presets")
    ps_ls.add_argument("--stock", default=None, help="Filter by film stock substring")
    ps_ls.add_argument("--camera", default=None, help="Filter by camera substring")
    ps_ls.add_argument("--light", default=None, help="Filter by light source substring")
    ps_ls.add_argument("--mode", choices=("c41", "bw", "e6"), default=None)

    ps_sh = ps_sub.add_parser("show", help="Show one saved calibration preset")
    ps_sh.add_argument("--name", required=True)

    ps_sv = ps_sub.add_parser("save", help="Save or update a calibration preset (and sync to NegPy UI)")
    ps_sv.add_argument("--name", default=None, help="Preset name (default: '<stock> (<camera> + <light>)')")
    ps_sv.add_argument("--from-file", default=None, help="Load numeric calibration values from an existing preset JSON")
    ps_sv.add_argument("--stock", default="", help="Film stock name (e.g. 'Kodak Portra 800')")
    ps_sv.add_argument("--mode", choices=("c41", "bw", "e6"), default=None)
    ps_sv.add_argument("--format", default=None, help="Film format (default: 35mm)")
    ps_sv.add_argument("--camera", default="", help="Scanning camera body (e.g. 'Sony ILCE-7CR')")
    ps_sv.add_argument("--scanning-lens", default=None, help="Scanning macro lens")
    ps_sv.add_argument("--light", default="", help="Light source / dock (e.g. 'Lento Dock 35')")
    ps_sv.add_argument("--light-fw", default=None, help="Light firmware version (e.g. '1.0.264')")
    ps_sv.add_argument("--single-shot", action="store_true")
    ps_sv.add_argument("--r", type=int, default=None)
    ps_sv.add_argument("--g", type=int, default=None)
    ps_sv.add_argument("--b", type=int, default=None)
    ps_sv.add_argument("--w", type=int, default=None)
    ps_sv.add_argument("--shutter", default=None)
    ps_sv.add_argument("--shutter-r", default=None)
    ps_sv.add_argument("--shutter-g", default=None)
    ps_sv.add_argument("--shutter-b", default=None)
    ps_sv.add_argument("--iso", default=None)
    ps_sv.add_argument("--aperture", default=None)
    ps_sv.add_argument("--notes", default=None)
    ps_sv.add_argument("--date", default=None, help="Calibration date (YYYY-MM-DD)")
    ps_sv.add_argument("--no-ui-sync", action="store_true")

    ps_dl = ps_sub.add_parser("delete", help="Delete a saved calibration preset")
    ps_dl.add_argument("--name", required=True)
    ps_dl.add_argument("--no-ui-sync", action="store_true")

    fl = sub.add_parser("flat", help="Capture, build, or list empty-gate per-band station flat-field gain maps")
    fl.add_argument("--flat-library", default=None, help="Override station_flats.json path")
    fl_sub = fl.add_subparsers(dest="flat_action", required=True)

    fl_ls = fl_sub.add_parser("list", help="List saved station flat-field profiles")
    fl_ls.add_argument("--camera", default=None)
    fl_ls.add_argument("--aperture", default=None)
    fl_ls.add_argument("--dock", default=None)

    fl_cap = fl_sub.add_parser("capture", help="Capture empty-gate RGB/white flat triplet, verify black level, and save station profile")
    fl_cap.add_argument("--preset", default=None, help="Optional calibration preset name or JSON path for starting levels/exposure")
    fl_cap.add_argument("--library", default=None, help="Override calibration preset library path")
    fl_cap.add_argument("--mode", choices=("c41", "bw", "e6"), default=None)
    fl_cap.add_argument("--single-shot", action="store_true")
    fl_cap.add_argument("--white", type=int, default=180, help="White LED level (1-255) for bw/e6 flat")
    fl_cap.add_argument("--r", type=int, default=None)
    fl_cap.add_argument("--g", type=int, default=None)
    fl_cap.add_argument("--b", type=int, default=None)
    fl_cap.add_argument("--shutter", default=None)
    fl_cap.add_argument("--iso", default="100")
    fl_cap.add_argument("--aperture", default="8")
    fl_cap.add_argument("--station", default=None, help="Explicit station key (default: '<camera> | f/<ap> | <dock>')")
    fl_cap.add_argument("--out-flat", default=None, help="Optional explicit .npz output path (per-roll override)")
    fl_cap.add_argument("--notes", default="")
    fl_cap.add_argument("--allow-film", action="store_true", help="Bypass empty-gate film-present safety check")
    fl_cap.add_argument("--no-ui-sync", action="store_true")

    fl_bld = fl_sub.add_parser("build", help="Bake a station flat-field gain map offline from RAW triplet, single RAW, or linear TIFF")
    fl_bld.add_argument("--from-tiff", default=None, help="Linear 16-bit empty-gate TIFF")
    fl_bld.add_argument("--single-raw", default=None, help="Single empty-gate RAW file")
    fl_bld.add_argument("--r-raw", default=None, help="Red empty-gate RAW file")
    fl_bld.add_argument("--g-raw", default=None, help="Green empty-gate RAW file")
    fl_bld.add_argument("--b-raw", default=None, help="Blue empty-gate RAW file")
    fl_bld.add_argument("--camera", required=True, help="Scanning camera body (e.g. 'Sony ILCE-7CR')")
    fl_bld.add_argument("--aperture", required=True, help="Aperture (e.g. '8' or 'f/8')")
    fl_bld.add_argument("--dock", required=True, help="Dock/light source (e.g. 'Lento Dock 35')")
    fl_bld.add_argument("--dock-fw", default="")
    fl_bld.add_argument("--mode", choices=("c41", "bw", "e6"), default="c41")
    fl_bld.add_argument("--r", type=int, default=0)
    fl_bld.add_argument("--g", type=int, default=0)
    fl_bld.add_argument("--b", type=int, default=0)
    fl_bld.add_argument("--shutter", default="")
    fl_bld.add_argument("--iso", default="100")
    fl_bld.add_argument("--station", default=None)
    fl_bld.add_argument("--out-flat", default=None)
    fl_bld.add_argument("--notes", default="")
    fl_bld.add_argument("--no-ui-sync", action="store_true")

    cf = sub.add_parser("chart-fit", help="Fit a stock-specific 3x3 dye-crosstalk matrix from a photographed ColorChecker frame")
    cf.add_argument("--in", dest="input_file", required=True, help="Linear 16-bit TIFF of photographed color chart")
    cf.add_argument("--corners", required=True, help="4 chart corner coordinates: x1,y1,x2,y2,x3,y3,x4,y4 (px or normalized 0..1)")
    cf.add_argument("--chart", choices=("colorchecker24", "spydercheckr24", "dkc_pro"), default="colorchecker24")
    cf.add_argument("--mode", choices=("c41", "e6"), default="c41")
    cf.add_argument("--flat", default="none", help="Optional flat-field path, station key, or 'auto'")
    cf.add_argument("--flat-library", default=None)
    cf.add_argument("--save-profile", default=None, help="Save measured TOML profile into NegPy's crosstalk_dir under this name")

    st = sub.add_parser("strip", help="Scan a whole strip unattended with uncertain-frame flagging and resumable manifest")
    st.add_argument("--out", required=True, help="Output folder for captures, roll_manifest.json, and scan_report.json")
    st.add_argument("--roll", default="Roll", help="Roll prefix for filenames")
    st.add_argument("--preset", default=None, help="Calibrated JSON preset path OR saved calibration library name")
    st.add_argument("--library", default=None, help="Override calibration library JSON path")
    st.add_argument("--flat", default="none", help="Flat-field gain map: 'auto', station key, .npz/.tif path, or 'none'")
    st.add_argument("--flat-library", default=None, help="Override station_flats.json path")
    st.add_argument("--resume", action="store_true", help="Resume an interrupted scan from <out>/roll_manifest.json")
    st.add_argument("--mode", choices=("c41", "bw", "e6"), default=None, help="Override process mode (bw/e6 uses single-shot white light)")
    st.add_argument("--single-shot", action="store_true", help="Shoot one combined R+G+B white-light exposure per frame")
    st.add_argument("--r", type=int, default=162)
    st.add_argument("--g", type=int, default=244)
    st.add_argument("--b", type=int, default=74)
    st.add_argument("--shutter", default="1/4")
    st.add_argument("--iso", default="100")
    st.add_argument("--aperture", default="8")
    st.add_argument("--start-frame", type=int, default=1)
    st.add_argument("--imprint", action="store_true", help="Enable inter-frame data imprint stitch + EXIF decode")
    st.add_argument("--imprint-side", choices=("left", "right"), default=None, help="Record imprint edge side in roll_manifest.json")
    st.add_argument("--rotated-180", action="store_true", help="Mark tail-first strip (rotated 180 deg) in roll_manifest.json")
    st.add_argument("--review-sheet", default="auto", help="Path for quick thumbnail sheet ('auto' or '')")

    osh = sub.add_parser("orient-sheet", help="Render quick thumbnail or CCW90/CW90 orientation-check sheet")
    osh.add_argument("--in", dest="input_dir", required=True, help="Folder of scanned TIFFs or RGB triplets")
    osh.add_argument("--out", required=True, help="Output JPEG path")
    osh.add_argument("--frames", default=None, help="Comma-separated frame numbers to include")
    osh.add_argument("--test-rotations", action="store_true", help="Show CCW90 vs CW90 side by side")

    ex = sub.add_parser("export", help="Render scanned frames via DarkroomEngine, stamp EXIF, and build contact sheet")
    ex.add_argument("--in", dest="input_dir", required=True, help="Folder of scanned TIFFs, RGB triplets, or single RAWs")
    ex.add_argument("--out", default=None, help="Output JPEG folder (default: <in>/exports)")
    ex.add_argument("--mode", choices=("c41", "bw", "e6"), default="c41", help="NegPy darkroom process mode")
    ex.add_argument("--prefix", default=None, help="Output filename prefix")
    ex.add_argument("--roll", default="")
    ex.add_argument("--mp", type=float, default=12.0, help="Target megapixels (0 = native resolution)")
    ex.add_argument("--quality", type=int, default=94)
    ex.add_argument("--camera-make", default="")
    ex.add_argument("--camera-model", default="")
    ex.add_argument("--lens-make", default="")
    ex.add_argument("--lens-model", default="", help="Fixed lens model (omit for mixed lenses so F6 per-frame focal length is used)")
    ex.add_argument("--focal", type=float, default=None, help="Override focal length in mm (omit for mixed lenses)")
    ex.add_argument("--film", default="")
    ex.add_argument("--iso", type=int, default=None)
    ex.add_argument("--rotate-180", action="store_true", help="Rotate every exported frame 180 deg upright (for tail-first rolls)")
    ex.add_argument("--portraits", default=None, help="Comma-separated frame numbers to rotate CCW 90 deg")
    ex.add_argument("--portrait-cw", default=None, help="Comma-separated frame numbers to rotate CW 90 deg")
    ex.add_argument("--decode-imprints", action="store_true", help="Re-run red-LED trim and F6 7-segment EXIF decode")
    ex.add_argument("--flat", default="auto", help="Flat-field gain map: 'auto', station key, .npz/.tif path, or 'none'")
    ex.add_argument("--flat-library", default=None, help="Override station_flats.json path")
    ex.add_argument("--no-roll-dmin", action="store_true", help="Disable roll-wide uniformity-filtered Dmin pooling")
    ex.add_argument("--lock-roll-wb", action="store_true", help="Also lock damped roll-wide floors/neutral axis (for single-lighting rolls; omit on mixed daylight/tungsten rolls)")
    ex.add_argument("--roll-damp", type=float, default=0.35, help="Per-frame balance damping when --lock-roll-wb is active (0=locked roll, 1=independent)")
    ex.add_argument("--grade", default=None, help="Optional two-tier roll_grade.json path (auto-discovered in <in>/roll_grade.json)")
    ex.add_argument("--crosstalk-profile", default=None, help="Stock 3x3 dye-crosstalk preset name from NegPy's CrosstalkProfiles")
    ex.add_argument("--crosstalk-strength", type=float, default=0.0, help="Dye-crosstalk unmix strength (0..1; defaults to 0.65 if profile set)")
    ex.add_argument("--lut", default=None, help="Optional Adobe .cube 3D LUT applied in display sRGB at export")
    ex.add_argument("--lut-strength", type=float, default=None, help="3D LUT blend strength (0..1)")
    ex.add_argument("--face-meter", action="store_true", help="Opt-in YuNet ONNX face-weighted portrait exposure/skin-tone metering")
    ex.add_argument("--face-model", default=None, help="Path to face_detection_yunet_2023mar.onnx")
    ex.add_argument("--face-weight", type=float, default=0.45, help="Face-metering nudge weight (0..1)")
    ex.add_argument("--contact-sheet", default="auto", help="Contact sheet path ('auto' or '')")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handlers = {
        "status": cmd_status,
        "preview": cmd_preview,
        "jog": cmd_jog,
        "eject": cmd_eject,
        "goto": cmd_goto,
        "calibrate": cmd_calibrate,
        "presets": cmd_presets,
        "flat": cmd_flat,
        "chart-fit": cmd_chart_fit,
        "strip": cmd_strip,
        "orient-sheet": cmd_orient_sheet,
        "export": cmd_export,
    }
    return handlers[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
