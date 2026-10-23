import gc
import os
import threading
from dataclasses import dataclass, replace
from typing import List, Optional

import numpy as np
from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot

from negpy.desktop.workers.export import ExportTask, ExportWorker
from negpy.domain.models import ExportFormat, ExportResolutionMode, TiffCompression, WorkspaceConfig
from negpy.kernel.image.logic import calculate_file_hash
from negpy.services.export.frame_merge import MergeCancelled, decode_params, part_files, write_merged_frame
from negpy.services.rendering.image_processor import ImageProcessor


@dataclass(frozen=True)
class FrameMergeTask:
    """``asset`` is a copy of the Film Strip entry. A scanned frame also sets ``megapixels`` (0 = full size) to shrink its
    outputs and ``jpeg`` to export beside the TIFF; ``out_path`` is empty for a JPEG alone."""

    asset: dict
    params: WorkspaceConfig
    out_path: str
    compression: TiffCompression
    kind: str
    megapixels: int = 0
    jpeg: Optional[ExportTask] = None


@dataclass(frozen=True)
class FrameMergeResult:
    asset: dict
    out_path: str
    kind: str = ""
    new_hash: str = ""
    error: str = ""
    jpeg_path: str = ""
    pixels: int = 0  # the decoded frame's pixel count, before any shrinking
    stamps: tuple = ()  # source_stamps of the exposures when the merge began


def source_stamps(paths: List[str]) -> tuple:
    """Size and modification time of each file: a Retake that rewrites an exposure changes them."""
    return tuple((st.st_size, st.st_mtime_ns) for st in map(os.stat, paths))


def _shrunk(f32: np.ndarray, megapixels: int) -> np.ndarray:
    """*f32* at *megapixels*; the buffer itself when it is not larger."""
    from negpy.services.export.scan_keep import shrunk_long_edge
    from negpy.services.rendering.image_processor import _downsample_to_long_edge

    edge = shrunk_long_edge(megapixels, f32.shape[1], f32.shape[0])
    return f32 if edge is None else _downsample_to_long_edge(f32, edge)


def _reads_back(path: str) -> bool:
    """The JPEG is on disk and decodes. JPEG only trashes the RAW files on the strength of it, so an export
    that reported no error is still checked."""
    try:
        if not path or os.path.getsize(path) == 0:
            return False
        from PIL import Image

        with Image.open(path) as image:
            image.verify()
        return True
    except Exception:  # noqa: BLE001 — any failure to read it back means the RAW files stay
        return False


def _discard(paths: List[str]) -> None:
    """Remove outputs this task wrote, so a frame that fails leaves nothing but its exposures."""
    for path in paths:
        try:
            os.remove(path)
        except OSError:
            pass


class FrameMergeWorker(QObject):
    """Writes and verifies each merged TIFF, and the JPEG a scanned frame asks for. It trashes nothing; the controller
    trashes the sources."""

    progress = pyqtSignal(int, int, str)  # current, total, label
    finished = pyqtSignal(list, bool)  # [FrameMergeResult], aborted

    def __init__(self, decode_in_turn: bool = False) -> None:
        """*decode_in_turn* decodes a triplet's exposures one after another, at a lower peak memory: Keep's frames
        arrive while a roll is still scanning."""
        super().__init__()
        self._processor = ImageProcessor(decode_in_turn=decode_in_turn)
        self._exporter: Optional[ExportWorker] = None  # built on first use, on this worker's thread
        self._cancel = threading.Event()

    @pyqtSlot()
    def cancel(self) -> None:
        self._cancel.set()

    def arm(self) -> None:
        """Clears a Stop left from an earlier run. Called on the GUI thread before dispatch,
        so a Stop pressed before the queued run starts is kept."""
        self._cancel.clear()

    @pyqtSlot(list)
    def run(self, tasks: List[FrameMergeTask]) -> None:
        results: List[FrameMergeResult] = []
        aborted = False
        try:
            for i, task in enumerate(tasks):
                if self._cancel.is_set():
                    aborted = True
                    break
                self.progress.emit(i + 1, len(tasks), os.path.basename(task.out_path))
                try:
                    results.append(self._process(task))
                except MergeCancelled:
                    # No result: the controller trashes sources only for a result it was handed.
                    aborted = True
                    self._processor.release_source_cache()
                    break
                # A stitch canvas in the single-slot source cache is the largest buffer in the app.
                self._processor.cleanup(release_source_cache=True, collect=False)
                gc.collect()
        finally:
            self.finished.emit(results, aborted)

    def _process(self, task: FrameMergeTask) -> FrameMergeResult:
        """The task's outputs, or an error result with none of them left."""
        written: List[str] = []
        pixels = 0
        try:
            sources = [task.asset["path"], *part_files(task.asset, task.kind)]
            stamps = source_stamps(sources)
            # _load_source_f32, not _decode_oriented_f32: only it assembles a stitch.
            params = decode_params(task.params, task.kind)
            f32, _ir, _cs = self._processor._load_source_f32(task.asset["path"], params)
            height, width = f32.shape[:2]
            pixels = width * height
            # The decode cannot stop, so an Abort during it is honored here, before any write.
            if self._cancel.is_set():
                raise MergeCancelled(os.path.basename(task.out_path))
            jpeg_path = ""
            if task.jpeg is not None:
                jpeg_path, error = self._export_jpeg(task.jpeg, task.megapixels, width, height)
                if error:
                    raise OSError(error)
                written.append(jpeg_path)
            # Last: Hot Folder loads a TIFF it finds in the roll folder as a frame, so the TIFF appears as late as it can.
            if task.out_path:
                if self._cancel.is_set():
                    raise MergeCancelled(os.path.basename(task.out_path))
                tiff = _shrunk(f32, task.megapixels)
                write_merged_frame(tiff, task.asset["path"], task.out_path, params, task.compression, self._cancel.is_set)
                written.append(task.out_path)
                del tiff
            del f32
            # A Retake that rewrites the exposures mid-merge would have its new files trashed in place of the old.
            if source_stamps(sources) != stamps:
                raise OSError(f"{os.path.basename(task.asset['path'])} changed while merging")
            if self._cancel.is_set():
                raise MergeCancelled(os.path.basename(task.asset["path"]))
            new_hash = calculate_file_hash(task.out_path) if task.out_path else ""
            if new_hash.startswith("err_"):
                raise OSError(f"Could not read {os.path.basename(task.out_path)} back")
            return FrameMergeResult(
                task.asset, task.out_path, kind=task.kind, new_hash=new_hash, jpeg_path=jpeg_path, pixels=pixels, stamps=stamps
            )
        except MergeCancelled:
            _discard(written)
            raise
        except Exception as e:
            _discard(written)
            return FrameMergeResult(task.asset, task.out_path, kind=task.kind, error=str(e), pixels=pixels)

    def _export_jpeg(self, export: ExportTask, megapixels: int, width: int, height: int) -> tuple[str, str]:
        """Export *export* as a JPEG through the export code. The megapixels count the print the crop cuts from the
        frame, and a print that size or smaller exports at full size, whatever the Export panel sizes to."""
        from negpy.services.export.scan_keep import cropped_size, shrunk_long_edge

        edge = shrunk_long_edge(megapixels, *cropped_size(export.params.geometry, width, height))
        settings = replace(
            export.export_settings,
            export_resolution_mode=ExportResolutionMode.TARGET_PX if edge else ExportResolutionMode.ORIGINAL,
            export_target_long_edge_px=edge or export.export_settings.export_target_long_edge_px,
            export_fmt=ExportFormat.JPEG,
            overwrite=False,
        )
        if self._exporter is None:
            self._exporter = ExportWorker(self._processor)
        path, error = self._exporter.export_one(replace(export, export_settings=settings))
        if not error and not _reads_back(path):
            error = f"{os.path.basename(path) or 'the JPEG'} did not read back"
            _discard([path] if path else [])  # ours, and unusable: the frame stays a plain triplet
        return path, error
