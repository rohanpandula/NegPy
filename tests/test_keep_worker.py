"""Keep and Size in the worker: the sizes, the settings, and the TIFF and JPEG a scanned frame is made into."""

import json
import os
import threading
import time
from dataclasses import asdict, replace
from unittest.mock import MagicMock

import numpy as np
import pytest
import tifffile
from PIL import Image

from negpy.desktop.workers.export import ExportTask, ExportWorker
from negpy.desktop.workers.frame_merge import FrameMergeTask, FrameMergeWorker
from negpy.domain.models import (
    ExportConfig,
    ExportFormat,
    ExportPresetOutputMode,
    ExportResolutionMode,
    WorkspaceConfig,
    preset_from_export_config,
)
from negpy.features.geometry.models import GeometryConfig
from negpy.features.rgbscan.models import RgbScanConfig
from negpy.infrastructure.capture.settings import KEEP_SIZES_MP, KeepMode, ScanlightSettings
from negpy.services.export.frame_merge import merged_path_for
from negpy.services.export.scan_keep import cropped_size, shrunk_long_edge, size_choices
from negpy.services.rendering.image_processor import ImageProcessor

GFX = 11648 * 8736  # a 102 MP body

# --- sizes ------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("pixels", "offered"),
    [
        (GFX, (50, 25, 12)),
        (61_000_000, (50, 25, 12)),
        (45_000_000, (25, 12)),
        (24_000_000, (12,)),
        (12_000_000, ()),  # a 12 MP camera is offered Full alone
        (0, (50, 25, 12)),  # camera not known yet
    ],
)
def test_size_offers_only_the_sizes_below_the_camera(pixels, offered):
    assert size_choices(pixels) == offered


def test_a_size_that_is_not_smaller_never_enlarges():
    assert shrunk_long_edge(25, 4000, 3000) is None  # 12 MP frame, 25 MP asked
    assert shrunk_long_edge(12, 4000, 3000) is None  # the same size
    assert shrunk_long_edge(0, GFX // 8736, 8736) is None  # Full
    assert shrunk_long_edge(12, 4000, 2999) is None


@pytest.mark.parametrize("width, height", [(11648, 8736), (8736, 11648), (9000, 9000), (12000, 5000)])
@pytest.mark.parametrize("megapixels", KEEP_SIZES_MP)
def test_megapixels_become_dimensions_from_the_frames_own_aspect(width, height, megapixels):
    edge = shrunk_long_edge(megapixels, width, height)
    short = edge * min(width, height) / max(width, height)
    assert edge < max(width, height)
    assert edge * short == pytest.approx(megapixels * 1_000_000, rel=0.001)


def test_the_print_a_crop_cuts_is_sized_after_the_frame_turns():
    geometry = GeometryConfig(rotation=1, crop_rect=(0.25, 0.0, 0.75, 1.0))
    # Turned a quarter, the 4000 x 3000 frame is 3000 x 4000; half its width remains.
    assert cropped_size(geometry, 4000, 3000) == (1500, 4000)
    assert cropped_size(GeometryConfig(), 4000, 3000) == (4000, 3000)


# --- the settings -----------------------------------------------------------------------------------------------------


def test_keep_and_size_survive_a_round_trip_through_the_settings_store():
    saved = replace(ScanlightSettings(), keep=KeepMode.TIFF_JPEG, size_mp=25, source_pixels=GFX)
    stored = json.loads(json.dumps(asdict(saved)))
    assert ScanlightSettings(**stored) == saved
    assert stored["keep"] == "tiff_jpeg"


def test_a_stale_saved_value_falls_back_to_the_choice_that_trashes_nothing():
    settings = ScanlightSettings(keep="bogus", size_mp=30, source_pixels=-5)
    assert settings.keep is KeepMode.RAW
    assert settings.size_mp == 0
    assert settings.source_pixels == 0
    assert ScanlightSettings().keep is KeepMode.RAW


@pytest.mark.parametrize(
    ("keep", "tiff", "jpeg"),
    [(KeepMode.RAW, False, False), (KeepMode.TIFF, True, False), (KeepMode.TIFF_JPEG, True, True), (KeepMode.JPEG, False, True)],
)
def test_each_keep_choice_names_its_outputs(keep, tiff, jpeg):
    assert (keep.writes_tiff, keep.writes_jpeg) == (tiff, jpeg)


# --- the worker -------------------------------------------------------------------------------------------------------


def _triplet(folder):
    paths = tuple(str(folder / f"Roll001_Frame001_{c}.ARW") for c in "RGB")
    for p in paths:
        open(p, "wb").close()
    return paths


def _only_the_exposures(folder):
    return sorted(os.listdir(folder)) == sorted(f"Roll001_Frame001_{c}.ARW" for c in "RGB")


class _Exporter:
    """Stands in for the export code: records the task and writes a JPEG, or fails."""

    def __init__(self, folder, error="", on_export=None, unreadable=False):
        self.folder, self.error, self.on_export, self.tasks = folder, error, on_export, []
        self.unreadable = unreadable

    def export_one(self, task):
        self.tasks.append(task)
        if self.on_export:
            self.on_export()
        if self.error:
            return "", self.error
        path = str(self.folder / "Roll001_Frame001_R.jpg")
        if self.unreadable:
            with open(path, "wb") as f:
                f.write(b"not a jpeg")
        else:
            Image.new("RGB", (4, 4)).save(path, "JPEG")
        return path, ""


def _task(folder, megapixels=0, tiff=True, jpeg=False, geometry=None):
    red, green, blue = _triplet(folder)
    asset = {"name": "Roll001_Frame001_R (RGB)", "path": red, "hash": "red", "green_path": green, "blue_path": blue}
    config = replace(WorkspaceConfig(), rgbscan=RgbScanConfig(enabled=True, green_path=green, blue_path=blue, align=False))
    if geometry is not None:
        config = replace(config, geometry=geometry)
    export = (
        ExportTask(
            file_info=asset,
            params=config,
            export_settings=preset_from_export_config(ExportConfig(export_fmt=ExportFormat.TIFF, overwrite=True)),
        )
        if jpeg
        else None
    )
    return FrameMergeTask(
        asset=asset,
        params=config,
        out_path=merged_path_for(red, "rgb") if tiff else "",
        compression=config.export.tiff_compression,
        kind="rgb",
        megapixels=megapixels,
        jpeg=export,
    )


def _worker(shape=(1000, 1500, 3), exporter=None):
    worker = FrameMergeWorker()
    frame = np.full(shape, 0.25, dtype=np.float32)
    worker._processor._load_source_f32 = lambda path, params, **kw: (frame, None, "sRGB")
    if exporter is not None:
        worker._exporter = exporter
    return worker


def _run(worker, task):
    seen = []
    worker.finished.connect(lambda results, aborted: seen.append((results, aborted)))
    worker.run([task])
    return seen[0]


def test_the_tiff_is_resized_when_size_is_not_full(tmp_path):
    results, aborted = _run(_worker(), _task(tmp_path, megapixels=1))
    result = results[0]
    assert not aborted and not result.error
    height, width = tifffile.imread(result.out_path).shape[:2]
    assert height * width == pytest.approx(1_000_000, rel=0.005)
    assert width / height == pytest.approx(1.5, rel=0.01)
    assert result.pixels == 1_500_000, "the camera's own size is reported, not the shrunk one"


def test_full_size_and_a_size_not_below_the_frame_leave_the_tiff_whole(tmp_path):
    for megapixels in (0, 2):  # Full; 2 MP asked of a 1.5 MP frame
        folder = tmp_path / str(megapixels)
        folder.mkdir()
        results, _aborted = _run(_worker(), _task(folder, megapixels=megapixels))
        assert tifffile.imread(results[0].out_path).shape == (1000, 1500, 3)


@pytest.mark.parametrize(
    ("crop_rect", "megapixels", "mode", "edge"),
    [
        (None, 1, ExportResolutionMode.TARGET_PX, 1225),  # the whole 1500 x 1000 frame
        ((0.0, 0.0, 1.0, 0.8), 1, ExportResolutionMode.TARGET_PX, 1369),  # 1500 x 800 print, counted after the crop
        ((0.0, 0.0, 0.5, 1.0), 1, ExportResolutionMode.ORIGINAL, None),  # the print is under 1 MP: not enlarged
        (None, 0, ExportResolutionMode.ORIGINAL, None),  # Full, whatever the Export tab sizes to
    ],
)
def test_the_jpeg_is_sized_by_the_print_the_crop_cuts(tmp_path, crop_rect, megapixels, mode, edge):
    exporter = _Exporter(tmp_path)
    task = _task(tmp_path, megapixels=megapixels, jpeg=True, geometry=GeometryConfig(crop_rect=crop_rect))
    results, _aborted = _run(_worker(exporter=exporter), task)

    settings = exporter.tasks[0].export_settings
    assert settings.export_resolution_mode == mode
    assert edge is None or settings.export_target_long_edge_px == edge
    assert settings.export_fmt == ExportFormat.JPEG and settings.overwrite is False
    assert results[0].jpeg_path.endswith(".jpg") and os.path.exists(results[0].jpeg_path)


def test_jpeg_only_writes_no_tiff(tmp_path):
    results, _aborted = _run(_worker(exporter=_Exporter(tmp_path)), _task(tmp_path, tiff=False, jpeg=True))
    result = results[0]
    assert result.out_path == "" and result.new_hash == "" and os.path.exists(result.jpeg_path)
    assert not [f for f in os.listdir(tmp_path) if f.endswith((".tif", ".part"))]


def test_a_jpeg_that_fails_writes_no_tiff_and_leaves_the_exposures(tmp_path):
    results, aborted = _run(_worker(exporter=_Exporter(tmp_path, error="disk full")), _task(tmp_path, jpeg=True))
    assert not aborted and "disk full" in results[0].error
    assert _only_the_exposures(tmp_path)


def test_a_jpeg_that_does_not_read_back_is_a_failure_and_leaves_the_exposures(tmp_path):
    # JPEG only trashes the RAW files on the strength of the JPEG, so an export that wrote garbage must not pass.
    results, aborted = _run(_worker(exporter=_Exporter(tmp_path, unreadable=True)), _task(tmp_path, tiff=False, jpeg=True))
    assert not aborted and "did not read back" in results[0].error
    assert _only_the_exposures(tmp_path)


def test_a_tiff_that_fails_takes_the_jpeg_with_it(tmp_path, monkeypatch):
    import negpy.services.export.frame_merge as module  # where convert_scanned_frame looks it up

    monkeypatch.setattr(module, "write_merged_frame", MagicMock(side_effect=OSError("disk full")))
    results, aborted = _run(_worker(exporter=_Exporter(tmp_path)), _task(tmp_path, jpeg=True))
    assert not aborted and "disk full" in results[0].error
    assert _only_the_exposures(tmp_path)


def test_a_stop_after_the_outputs_are_written_removes_them(tmp_path):
    worker = _worker()
    exporter = _Exporter(tmp_path, on_export=worker.cancel)
    worker._exporter = exporter
    results, aborted = _run(worker, _task(tmp_path, jpeg=True))
    assert aborted and results == []
    assert _only_the_exposures(tmp_path)


def test_exposures_rewritten_during_the_merge_fail_the_frame(tmp_path):
    worker = _worker()
    task = _task(tmp_path, jpeg=True)
    exporter = _Exporter(tmp_path, on_export=lambda: open(task.asset["green_path"], "ab").write(b"retake"))
    worker._exporter = exporter
    results, _aborted = _run(worker, task)
    assert "changed while merging" in results[0].error
    assert not [f for f in os.listdir(tmp_path) if f.endswith((".tif", ".jpg"))]


def test_a_finished_frame_carries_the_stamps_of_its_exposures(tmp_path):
    from negpy.services.export.scan_keep import source_stamps

    task = _task(tmp_path)
    results, _aborted = _run(_worker(), task)
    assert results[0].stamps == source_stamps([task.asset["path"], task.asset["green_path"], task.asset["blue_path"]])


# --- decoding in turn -------------------------------------------------------------------------------------------------


def _peak_decodes(tmp_path, decode_in_turn):
    red, green, blue = _triplet(tmp_path)
    state = {"active": 0, "peak": 0}
    lock = threading.Lock()

    def decode(path, linear_raw, **kw):
        with lock:
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
        time.sleep(0.05)
        with lock:
            state["active"] -= 1
        return np.random.default_rng(1).integers(0, 65535, size=(6, 8, 3), dtype=np.uint16), {
            "orientation": 1,
            "cam_xyz": None,
            "camera_wb": [1.0, 1.0, 1.0],
        }

    processor = ImageProcessor(decode_in_turn=decode_in_turn)
    processor._decode_sensor_rgb = decode
    config = replace(WorkspaceConfig(), rgbscan=RgbScanConfig(enabled=True, green_path=green, blue_path=blue, align=False))
    processor._decode_oriented_f32(red, config)
    return state["peak"]


def test_scan_time_frames_decode_their_exposures_in_turn(tmp_path):
    (tmp_path / "keep").mkdir()
    (tmp_path / "manual").mkdir()
    assert _peak_decodes(tmp_path / "keep", decode_in_turn=True) == 1
    assert _peak_decodes(tmp_path / "manual", decode_in_turn=False) > 1, "a manual merge decodes together, as it did"


def test_only_the_keep_worker_asks_for_decoding_in_turn():
    assert FrameMergeWorker(decode_in_turn=True)._processor._decode_in_turn is True
    assert FrameMergeWorker()._processor._decode_in_turn is False


# --- the export code ---------------------------------------------------------------------------------------------------


class _Processor:
    def __init__(self, buffer=np.zeros((8, 12, 3), dtype=np.float32), status="sRGB"):
        self.buffer, self.status, self.calls = buffer, status, []

    def render_export(self, path, params, settings, source_hash, **kw):
        self.calls.append((path, settings, source_hash))
        return self.buffer, self.status

    def encode_export(self, buffer, settings, color_space, working_color_space, embed_plan=None, resolution=None):
        return b"\xff\xd8jpeg", "jpg"


def _export_task(folder):
    source = folder / "Roll001_Frame001_R.ARW"
    source.touch()
    preset = preset_from_export_config(ExportConfig(output_mode=ExportPresetOutputMode.SUBFOLDER_OF_SOURCE, output_subfolder="export"))
    return ExportTask(file_info={"name": source.name, "path": str(source), "hash": "red"}, params=WorkspaceConfig(), export_settings=preset)


def test_export_one_writes_beside_the_scan_by_the_export_tabs_rule_and_never_replaces(tmp_path):
    exporter = ExportWorker(_Processor())
    first, error = exporter.export_one(_export_task(tmp_path))
    assert error == "" and first == str(tmp_path / "export" / "Roll001_Frame001_R.jpg")
    assert open(first, "rb").read() == b"\xff\xd8jpeg"

    second, error = exporter.export_one(_export_task(tmp_path))
    assert error == "" and second == str(tmp_path / "export" / "Roll001_Frame001_R_2.jpg")
    assert os.path.exists(first)
    assert not [f for f in os.listdir(tmp_path / "export") if f.endswith(".part")]


def test_export_one_reports_a_render_that_fails(tmp_path):
    exporter = ExportWorker(_Processor(buffer=None, status="no such file"))
    assert exporter.export_one(_export_task(tmp_path)) == ("", "no such file")
    assert not (tmp_path / "export").exists()


# --- the whole path, with the real export code ------------------------------------------------------------------------


def test_a_tiff_and_a_jpeg_come_from_one_decode_at_the_size_asked(tmp_path):
    """The real render, CPU only, over three small synthetic exposures."""
    from PIL import Image

    red, green, blue = _triplet(tmp_path)
    ramp = np.linspace(2000, 60000, 1350, dtype=np.float64)[None, :, None] * np.ones((900, 1, 3))
    decodes: list[str] = []

    def decode(path, linear_raw, **kw):
        decodes.append(path)
        return ramp.astype(np.uint16), {"orientation": 1, "cam_xyz": None, "camera_wb": [1.0, 1.0, 1.0]}

    worker = FrameMergeWorker(decode_in_turn=True)
    worker._processor.engine_gpu = None
    worker._processor._decode_sensor_rgb = decode
    task = _task(tmp_path, megapixels=1, jpeg=True)
    task = replace(task, jpeg=replace(task.jpeg, gpu_enabled=False))

    results, aborted = _run(worker, task)
    result = results[0]

    assert not aborted and not result.error, result.error
    assert sorted(decodes) == sorted([red, green, blue]), "each exposure decoded once for both outputs"
    tiff_height, tiff_width = tifffile.imread(result.out_path).shape[:2]
    assert tiff_height * tiff_width == pytest.approx(1_000_000, rel=0.005)
    with Image.open(result.jpeg_path) as jpeg:
        assert jpeg.format == "JPEG"
        assert jpeg.size[0] * jpeg.size[1] == pytest.approx(1_000_000, rel=0.01)
    assert os.path.dirname(result.jpeg_path) == str(tmp_path / "export"), "by the Export tab's rule, beside the scan in its export folder"
    assert os.path.basename(result.jpeg_path) == "Roll001_Frame001_R.jpg"


def test_the_new_module_is_imported_inside_the_functions_that_use_it():
    """Keep's size module is fork code: a file the clean branch keeps imports it where it uses it, never at the top."""
    import ast
    from pathlib import Path

    module = "negpy.services.export.scan_keep"
    offenders = []
    for path in sorted((Path(__file__).resolve().parents[1] / "negpy").rglob("*.py")):
        if path.name == "scan_keep.py":
            continue
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if (
                isinstance(node, ast.ImportFrom)
                and node.module == module
                or isinstance(node, ast.Import)
                and any(a.name == module for a in node.names)
            ):
                offenders.append(str(path))
    assert offenders == []


# --- the Qt-free conversion -------------------------------------------------------------------------------------------


class _FrameDecoder:
    """Stands in for ImageProcessor: hands back one decoded frame."""

    def __init__(self, shape=(1000, 1500, 3)):
        self.frame = np.full(shape, 0.25, dtype=np.float32)

    def _load_source_f32(self, path, params, **_kw):
        return self.frame, None, "sRGB"


def _convert(folder, *, export_jpeg=None, tiff=True, megapixels=0, should_cancel=lambda: False):
    from negpy.services.export.scan_keep import convert_scanned_frame

    task = _task(folder, megapixels=megapixels, tiff=tiff)
    return task, convert_scanned_frame(
        task.asset,
        task.params,
        kind=task.kind,
        processor=_FrameDecoder(),
        export_jpeg=export_jpeg,
        tiff_path=task.out_path,
        compression=task.compression,
        megapixels=megapixels,
        should_cancel=should_cancel,
    )


def test_convert_writes_the_jpeg_then_the_tiff_and_returns_what_it_verified(tmp_path, monkeypatch):
    import negpy.services.export.frame_merge as merge
    from negpy.services.export.scan_keep import source_stamps

    order, real_write = [], merge.write_merged_frame
    monkeypatch.setattr(merge, "write_merged_frame", lambda *a, **kw: (order.append("tiff"), real_write(*a, **kw))[1])
    exporter = _Exporter(tmp_path, on_export=lambda: order.append("jpeg"))

    task, done = _convert(tmp_path, export_jpeg=lambda width, height: exporter.export_one(None), megapixels=1)

    assert order == ["jpeg", "tiff"]  # the TIFF last: Hot Folder loads a TIFF it finds
    assert os.path.exists(done.jpeg_path) and os.path.exists(done.tiff_path) and done.tiff_hash
    assert done.pixels == 1000 * 1500  # counted before the shrink
    shrunk = tifffile.imread(done.tiff_path).shape
    assert shrunk[0] * shrunk[1] == pytest.approx(1_000_000, rel=0.005)  # 1 MP asked
    assert done.stamps == source_stamps([task.asset["path"], task.asset["green_path"], task.asset["blue_path"]])


def test_convert_raises_with_nothing_left_for_a_jpeg_that_does_not_read_back(tmp_path):
    from negpy.services.export.scan_keep import ConvertError

    exporter = _Exporter(tmp_path, unreadable=True)
    with pytest.raises(ConvertError, match="did not read back") as failed:
        _convert(tmp_path, export_jpeg=lambda width, height: exporter.export_one(None))
    assert failed.value.pixels == 1000 * 1500
    assert _only_the_exposures(tmp_path)


def test_convert_raises_with_nothing_left_when_an_exposure_changes_meanwhile(tmp_path):
    from negpy.services.export.scan_keep import ConvertError

    red = tmp_path / "Roll001_Frame001_R.ARW"
    exporter = _Exporter(tmp_path, on_export=lambda: red.write_bytes(b"retaken"))
    with pytest.raises(ConvertError, match="changed while merging"):
        _convert(tmp_path, export_jpeg=lambda width, height: exporter.export_one(None))
    assert sorted(os.listdir(tmp_path)) == sorted(f"Roll001_Frame001_{c}.ARW" for c in "RGB")


@pytest.mark.parametrize(
    ("error", "words"),
    [
        (MemoryError(), "MemoryError"),  # an empty error reads as a success to the controller, so a failure must say something
        (ValueError(b"Input/output error"), "Input/output error"),  # rawpy gives its messages as bytes
        (OSError(28, "No space left on device"), "[Errno 28] No space left on device"),
        (ValueError("a", "b"), "('a', 'b')"),
    ],
)
def test_a_failure_says_what_failed_in_words(tmp_path, error, words):
    from negpy.services.export.scan_keep import ConvertError

    def broken(width, height):
        raise error

    with pytest.raises(ConvertError) as failed:
        _convert(tmp_path, export_jpeg=broken)
    assert str(failed.value) == words
    assert _only_the_exposures(tmp_path)


def test_convert_stops_before_writing_once_cancelled(tmp_path):
    from negpy.services.export.frame_merge import MergeCancelled

    with pytest.raises(MergeCancelled):
        _convert(tmp_path, should_cancel=lambda: True)
    assert _only_the_exposures(tmp_path)


def test_the_conversion_module_imports_no_qt():
    """A headless engine calls convert_scanned_frame, so scan_keep may not pull in Qt or the desktop layer."""
    import ast
    from pathlib import Path

    source = Path(__file__).resolve().parents[1] / "negpy" / "services" / "export" / "scan_keep.py"
    names = set()
    for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
        elif isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
    assert not [n for n in names if n.startswith(("PyQt", "negpy.desktop"))]
