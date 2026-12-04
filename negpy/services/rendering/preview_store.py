"""Stored previews: a small copy of each frame's linear preview on disk, so a frame reopens without decoding its RAW files.

The preview feeds the inversion, which stretches the negative's tones hard, so it is kept as float16 with no
lossy 8 or 10 bit step. float16 holds 11 significant bits: a relative error of at most 2**-11 (0.05%, about 0.0002
of density) on every sample, below the grain at preview size. Each plane is byte-shuffled, so the high bytes of all
samples sit together and compress well, then zstd compressed. Exports never read it.

One file per key, named by a digest of the key. A write goes to a temp name and is renamed, a read checks a CRC and
the key, and a file that fails either is deleted so the frame decodes afresh. The oldest files by last use go when the
folder passes its cap. Qt-free: the headless engine and the desktop share it.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields
from typing import Any, Optional

import imagecodecs
import numpy as np

from negpy.domain.types import Dimensions, ImageBuffer
from negpy.features.process.capture_color import SourcePrimaries
from negpy.features.lens.models import LensMetadata
from negpy.kernel.system.logging import get_logger
from negpy.services.rendering.preview_cache import PreviewCacheKey

logger = get_logger(__name__)

# Bump with any change that alters a preview's pixels or metadata for an unchanged file and settings. The in-memory
# cache clears with each run; this one does not, so a stale decode would be served until it was pruned.
STORE_VERSION = 1

_ZSTD_LEVEL = 3  # level 6 saves 2% for three times the write time
_MAGIC = b"NPS1"
_PREFIX = struct.Struct("<4sII")  # magic, header length, CRC32 of everything after the prefix
_SUFFIX = ".npv"
_STALE_TEMP_SECONDS = 600
# Planes beyond the buffer that ride in the metadata (the dust-detect plane, an IR plane). A scanner TIFF's full-size IR
# plane is far past this, and a frame holding one stays on the decode path.
_MAX_EXTRA_BYTES = 128 * 1024 * 1024


def _pack(value: Any, arrays: list[np.ndarray]) -> Any:
    """*value* as JSON, its arrays moved to *arrays*. A type that could not come back as it went in raises TypeError,
    which leaves the frame unstored rather than stored changed."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, np.ndarray):
        arrays.append(value)
        return {"@a": len(arrays) - 1}
    if isinstance(value, np.generic):
        return _pack(value.item(), arrays)
    if isinstance(value, SourcePrimaries):  # the type is the mark of a Positive source, so it comes back as one
        return {"@s": [_pack(v, arrays) for v in value]}
    if isinstance(value, tuple):
        return {"@t": [_pack(v, arrays) for v in value]}
    if isinstance(value, list):
        return [_pack(v, arrays) for v in value]
    if isinstance(value, dict) and all(isinstance(k, str) for k in value):
        return {"@d": {k: _pack(v, arrays) for k, v in value.items()}}
    if type(value) is LensMetadata:
        return {"@l": {f.name: _pack(getattr(value, f.name), arrays) for f in fields(value)}}
    raise TypeError(f"cannot store a {type(value).__name__}")


def _unpack(value: Any, arrays: list[np.ndarray]) -> Any:
    if isinstance(value, list):
        return [_unpack(v, arrays) for v in value]
    if not isinstance(value, dict):
        return value
    [(tag, body)] = value.items()
    if tag == "@a":
        return arrays[body]
    if tag == "@s":
        return SourcePrimaries(_unpack(v, arrays) for v in body)
    if tag == "@t":
        return tuple(_unpack(v, arrays) for v in body)
    if tag == "@d":
        return {k: _unpack(v, arrays) for k, v in body.items()}
    if tag == "@l":
        return LensMetadata(**{k: _unpack(v, arrays) for k, v in body.items()})
    raise ValueError(f"unknown tag {tag}")


def _deflate(array: np.ndarray) -> tuple[dict, bytes | bytearray]:
    """One plane as float16 where it was float32, byte-shuffled and zstd compressed; its spec says how to undo that."""
    stored = array
    if array.dtype == np.float32:
        with np.errstate(over="ignore"):
            stored = array.astype(np.float16)
        if not np.array_equal(np.isfinite(stored), np.isfinite(array)):
            raise ValueError("a sample is past float16's range")
    if stored.dtype.kind not in "fiub":
        raise TypeError(f"cannot store a {stored.dtype} plane")
    flat = np.ascontiguousarray(stored).reshape(-1)
    packed = imagecodecs.byteshuffle_encode(flat) if flat.itemsize > 1 else flat
    blob = imagecodecs.zstd_encode(packed, _ZSTD_LEVEL)
    return {"shape": list(array.shape), "stored": stored.dtype.str, "dtype": array.dtype.str, "size": len(blob)}, blob


def _inflate(spec: dict, blob: memoryview) -> np.ndarray:
    flat = np.frombuffer(imagecodecs.zstd_decode(blob), dtype=np.dtype(spec["stored"]))
    if flat.itemsize > 1:
        flat = imagecodecs.byteshuffle_decode(flat)
    return flat.reshape(spec["shape"]).astype(np.dtype(spec["dtype"]))


def _encode(digest: str, buffer: ImageBuffer, dims: Dimensions, metadata: dict) -> bytes:
    arrays = [buffer]
    packed = _pack(metadata, arrays)
    if sum(a.nbytes for a in arrays[1:]) > _MAX_EXTRA_BYTES:
        raise ValueError("metadata planes are too large to store")
    specs, blobs = zip(*(_deflate(a) for a in arrays))
    header = json.dumps(
        {"key": digest, "dims": [int(dims[0]), int(dims[1])], "meta": packed, "planes": list(specs)}, separators=(",", ":")
    ).encode()
    body = header + b"".join(blobs)
    return _PREFIX.pack(_MAGIC, len(header), zlib.crc32(body)) + body


def _decode(data: bytes, digest: str) -> tuple[ImageBuffer, Dimensions, dict]:
    magic, header_size, crc = _PREFIX.unpack_from(data)
    body = memoryview(data)[_PREFIX.size :]
    if magic != _MAGIC or zlib.crc32(body) != crc:
        raise ValueError("not an intact stored preview")
    header = json.loads(bytes(body[:header_size]))
    if header["key"] != digest:
        raise ValueError("stored for another key")
    arrays, offset = [], header_size
    for spec in header["planes"]:
        arrays.append(_inflate(spec, body[offset : offset + spec["size"]]))
        offset += spec["size"]
    if offset != len(body):
        raise ValueError("bytes after the last plane")
    height, width = header["dims"]
    return arrays[0], (int(height), int(width)), _unpack(header["meta"], arrays)


class PreviewStore:
    """A folder of stored previews, capped at *max_bytes*. *salt* names the decoder (app version, LibRaw, preview size):
    a preview stored under another salt is never read, and its file ages out."""

    def __init__(self, root: str, max_bytes: int, salt: str = "") -> None:
        if not imagecodecs.ZSTD.available:
            raise RuntimeError("imagecodecs was built without zstd")
        self._root = root
        self._max_bytes = max_bytes
        self._salt = salt
        # One writer: a write must not hold up the open that caused it, and two never race the size count.
        self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="preview-store")
        self._used: Optional[int] = None  # bytes in the folder, counted at the first write and kept by the writer
        self._failed = False  # a full or read-only disk warns once, not on every frame

    def digest(self, key: PreviewCacheKey) -> str:
        # JSON, not repr: a setting is a DemosaicMode when it comes from the defaults and a plain str when it comes from
        # a saved edit, which compare equal in the memory cache but print differently.
        canonical = json.dumps(key.as_tuple(), separators=(",", ":"))
        return hashlib.sha256(f"{STORE_VERSION}|{self._salt}|{canonical}".encode()).hexdigest()[:40]

    def path(self, key: PreviewCacheKey) -> str:
        return os.path.join(self._root, self.digest(key) + _SUFFIX)

    def has(self, key: PreviewCacheKey) -> bool:
        return os.path.exists(self.path(key))

    def load(self, key: PreviewCacheKey) -> Optional[tuple[ImageBuffer, Dimensions, dict]]:
        """The stored preview, or None when there is none or it does not read back, in which case the file is deleted."""
        path = self.path(key)
        try:
            with open(path, "rb") as source:
                data = source.read()
        except OSError:
            return None
        try:
            found = _decode(data, self.digest(key))
        except Exception as error:
            logger.warning("stored preview %s does not read back (%s); it will decode afresh", os.path.basename(path), error)
            self._remove(path)
            return None
        try:
            os.utime(path)  # this is what makes pruning least-recently-used
        except OSError:
            pass
        return found

    def save(self, key: PreviewCacheKey, buffer: ImageBuffer, dims: Dimensions, metadata: dict) -> None:
        """Write *buffer* in the background. The buffer is shared and read-only, as in the memory cache."""
        self._writer.submit(self._write, key, buffer, dims, dict(metadata))

    def flush(self) -> None:
        """Return once every save so far is on disk."""
        self._writer.submit(lambda: None).result()

    def _write(self, key: PreviewCacheKey, buffer: ImageBuffer, dims: Dimensions, metadata: dict) -> None:
        path = self.path(key)
        temp = f"{path}.{os.getpid()}.tmp"
        try:
            blob = _encode(self.digest(key), buffer, dims, metadata)
            os.makedirs(self._root, exist_ok=True)
            with open(temp, "wb") as target:
                target.write(blob)
            os.replace(temp, path)
        except (TypeError, ValueError) as error:
            logger.debug("preview store leaves %s unstored: %s", os.path.basename(path), error)
            self._remove(temp)
            return
        except Exception as error:
            (logger.debug if self._failed else logger.warning)("preview store could not write %s: %s", os.path.basename(path), error)
            self._failed = True
            self._remove(temp)
            return
        if self._used is None or self._used + len(blob) > self._max_bytes:
            self._used = self._prune()
        else:
            self._used += len(blob)

    def _prune(self) -> int:
        """Delete the least recently used files until the folder is under 90% of its cap; the bytes left."""
        found, now = [], time.time()
        try:
            names = os.listdir(self._root)
        except OSError:
            return 0
        for name in names:
            path = os.path.join(self._root, name)
            try:
                info = os.stat(path)
            except OSError:
                continue
            if name.endswith(".tmp"):
                if now - info.st_mtime > _STALE_TEMP_SECONDS:  # a writer that died
                    self._remove(path)
            elif name.endswith(_SUFFIX):
                found.append((info.st_mtime, info.st_size, path))
        used = sum(size for _, size, _ in found)
        for _, size, path in sorted(found):
            if used <= self._max_bytes * 0.9:
                break
            self._remove(path)
            used -= size
        return used

    @staticmethod
    def _remove(path: str) -> None:
        try:
            os.remove(path)
        except OSError:
            pass
