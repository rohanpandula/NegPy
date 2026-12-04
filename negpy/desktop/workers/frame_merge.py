from negpy.kernel.system.i18n import tr
import gc
from functools import partial
import os
import threading
from dataclasses import dataclass, replace
from typing import List, Optional

from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot

from negpy.desktop.workers.export import ExportTask, ExportWorker
from negpy.domain.models import ExportFormat, ExportResolutionMode, TiffCompression, WorkspaceConfig
from negpy.services.export.frame_merge import MergeCancelled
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
        """The task's outputs, or an error result with none of them left. The work is scan_keep.convert_scanned_frame,
        which a headless engine calls too; this wraps it for the Qt thread."""
        from negpy.services.export.scan_keep import ConvertError, convert_scanned_frame

        export_jpeg = None if task.jpeg is None else partial(self._export_jpeg, task.jpeg, task.megapixels)
        try:
            done = convert_scanned_frame(
                task.asset,
                task.params,
                kind=task.kind,
                processor=self._processor,
                export_jpeg=export_jpeg,
                tiff_path=task.out_path,
                compression=task.compression,
                megapixels=task.megapixels,
                should_cancel=self._cancel.is_set,
            )
        except ConvertError as e:
            return FrameMergeResult(task.asset, task.out_path, kind=task.kind, error=str(e), pixels=e.pixels)
        return FrameMergeResult(
            task.asset,
            task.out_path,
            kind=task.kind,
            new_hash=done.tiff_hash,
            jpeg_path=done.jpeg_path,
            pixels=done.pixels,
            stamps=done.stamps,
        )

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
        return self._exporter.export_one(replace(export, export_settings=settings))
