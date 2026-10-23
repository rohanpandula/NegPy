"""What Keep leaves of a scanned frame, and at what size: megapixels count the same on every camera. No Qt here, so the
desktop worker and a headless engine run the same conversion."""

import math
import os
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Tuple

from negpy.features.geometry.logic import get_manual_rect_coords
from negpy.features.geometry.models import GeometryConfig
from negpy.infrastructure.capture.settings import KEEP_SIZES_MP


def size_choices(source_pixels: int) -> tuple[int, ...]:
    """The megapixel sizes Size offers: those below the camera's own pixel count, all of them while it is unknown (0)."""
    return tuple(mp for mp in KEEP_SIZES_MP if not source_pixels or mp * 1_000_000 < source_pixels)


def shrunk_long_edge(megapixels: int, width: int, height: int) -> Optional[int]:
    """The long edge a width x height picture takes at *megapixels* with its aspect kept; None for a picture that size or smaller."""
    if megapixels <= 0 or megapixels * 1_000_000 >= width * height:
        return None
    return max(1, round(math.sqrt(megapixels * 1_000_000 * max(width, height) / min(width, height))))


def cropped_size(geometry: GeometryConfig, width: int, height: int) -> tuple[int, int]:
    """The size of the print the geometry cuts from a width x height frame: turned by its rotation, then cut to its crop rect.
    The crop offset margin is left out, so the print may come out a few pixels smaller."""
    if geometry.rotation % 2:
        width, height = height, width
    if not geometry.crop_rect:
        return width, height
    top, bottom, left, right = get_manual_rect_coords((height, width), geometry.crop_rect)
    return max(1, right - left), max(1, bottom - top)


def source_stamps(paths: List[str]) -> tuple:
    """Size and modification time of each file: a Retake that rewrites an exposure changes them."""
    return tuple((st.st_size, st.st_mtime_ns) for st in map(os.stat, paths))


def shrink_to(f32: Any, megapixels: int) -> Any:
    """*f32* at *megapixels*; the buffer itself when it is not larger."""
    from negpy.services.rendering.image_processor import _downsample_to_long_edge

    edge = shrunk_long_edge(megapixels, f32.shape[1], f32.shape[0])
    return f32 if edge is None else _downsample_to_long_edge(f32, edge)


def jpeg_reads_back(path: str) -> bool:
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


def discard_outputs(paths: List[str]) -> None:
    """Remove outputs a conversion wrote, so a frame that fails leaves nothing but its exposures."""
    for path in paths:
        try:
            os.remove(path)
        except OSError:
            pass


class ConvertError(Exception):
    """A conversion that failed with nothing it wrote left behind. *pixels* is the decoded frame's pixel count, 0 when
    the decode itself failed: Size learns the camera's resolution from it either way."""

    def __init__(self, message: str, pixels: int = 0) -> None:
        super().__init__(message)
        self.pixels = pixels


def _words(error: Exception) -> str:
    """What went wrong, in words. rawpy gives its messages as bytes, which str() shows as b'...', and some errors have none:
    an empty message would read as no error at all."""
    first = error.args[0] if len(error.args) == 1 else None
    text = first.decode(errors="replace") if isinstance(first, bytes) else str(error)
    return text or type(error).__name__


@dataclass(frozen=True)
class ConvertedFrame:
    """What convert_scanned_frame verified on disk. Nothing is trashed yet; that is the caller's step."""

    tiff_path: str  # "" when no TIFF was asked for
    tiff_hash: str
    jpeg_path: str  # "" when no JPEG was asked for
    pixels: int  # the decoded frame's pixel count, before any shrinking
    stamps: tuple  # source_stamps of the exposures when the conversion began


def convert_scanned_frame(
    asset: dict,
    params: Any,
    *,
    kind: str,
    processor: Any,
    export_jpeg: Optional[Callable[[int, int], Tuple[str, str]]],
    tiff_path: str,
    compression: Any,
    megapixels: int,
    should_cancel: Callable[[], bool] = lambda: False,
) -> ConvertedFrame:
    """Turn a scanned frame into what Keep keeps, in this order: decode, the JPEG (read back), then the TIFF, shrunk to
    *megapixels* and written and verified last, then a check that the exposures did not change meanwhile.

    *processor* decodes through ``_load_source_f32(path, params)``, as ImageProcessor does. *export_jpeg* takes the
    decoded frame's width and height and returns ``(path, error)``; None asks for no JPEG, and an empty *tiff_path*
    for no TIFF. Raises MergeCancelled once *should_cancel* is set, and ConvertError for anything else, in both cases
    with every output it wrote removed. Trashes nothing."""
    from negpy.kernel.image.logic import calculate_file_hash
    from negpy.services.export.frame_merge import MergeCancelled, decode_params, part_files, write_merged_frame

    written: List[str] = []
    pixels = 0
    try:
        sources = [asset["path"], *part_files(asset, kind)]
        stamps = source_stamps(sources)
        decode = decode_params(params, kind)
        # _load_source_f32, not _decode_oriented_f32: only it assembles a stitch.
        f32, _ir, _cs = processor._load_source_f32(asset["path"], decode)
        height, width = f32.shape[:2]
        pixels = width * height
        # The decode cannot stop, so a cancel during it is honored here, before any write.
        if should_cancel():
            raise MergeCancelled(os.path.basename(tiff_path or asset["path"]))
        jpeg_path = ""
        if export_jpeg is not None:
            jpeg_path, error = export_jpeg(width, height)
            if error:
                raise OSError(error)
            written.append(jpeg_path)  # ours from here on, so a failure below removes it
            if not jpeg_reads_back(jpeg_path):
                raise OSError(f"{os.path.basename(jpeg_path) or 'the JPEG'} did not read back")
        # Last: Hot Folder loads a TIFF it finds in the roll folder as a frame, so the TIFF appears as late as it can.
        if tiff_path:
            if should_cancel():
                raise MergeCancelled(os.path.basename(tiff_path))
            tiff = shrink_to(f32, megapixels)
            write_merged_frame(tiff, asset["path"], tiff_path, decode, compression, should_cancel)
            written.append(tiff_path)
            del tiff
        del f32
        # A Retake that rewrites the exposures mid-merge would have its new files trashed in place of the old.
        if source_stamps(sources) != stamps:
            raise OSError(f"{os.path.basename(asset['path'])} changed while merging")
        if should_cancel():
            raise MergeCancelled(os.path.basename(asset["path"]))
        tiff_hash = calculate_file_hash(tiff_path) if tiff_path else ""
        if tiff_hash.startswith("err_"):
            raise OSError(f"Could not read {os.path.basename(tiff_path)} back")
        return ConvertedFrame(tiff_path, tiff_hash, jpeg_path, pixels, stamps)
    except MergeCancelled:
        discard_outputs(written)
        raise
    except Exception as e:
        discard_outputs(written)
        raise ConvertError(_words(e), pixels) from e
