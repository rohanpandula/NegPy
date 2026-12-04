"""Stored previews: a frame reopens from a small float16 copy on disk, with no RAW file opened."""

import os
import shutil
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from ast_imports import imports
from negpy.features.lens.models import LensCorrections, LensMetadata
from negpy.features.lens.warps import SonyWarp
from negpy.features.process.models import DemosaicMode
from negpy.features.rgbscan.models import RgbScanConfig
from negpy.infrastructure.loaders.helpers import NonStandardFileWrapper
from negpy.infrastructure.loaders.memory import PreviewMemoryEstimate
from negpy.services.rendering import preview_manager, preview_store
from negpy.services.rendering.preview_cache import PreviewCacheKey
from negpy.services.rendering.preview_manager import PreviewManager
from negpy.services.rendering.preview_store import PreviewStore

ROOT = Path(__file__).resolve().parents[1]
KEY = PreviewCacheKey(file_hash="frame-a", use_camera_wb=False, workspace_color_space="Adobe RGB", full_resolution=False)
# float16 keeps 11 significant bits, so a sample is off by at most 2**-11 of itself; below 6e-5 the spacing is absolute.
FLOAT16 = {"rtol": 2**-11, "atol": 3e-8}
LOADER = "negpy.services.rendering.preview_manager.loader_factory.get_loader"


def frame(seed: int = 0, shape: tuple = (48, 64, 3)) -> np.ndarray:
    """A noisy linear frame, a little past [0, 1] on both sides as an aligned triplet's is, with a few tiny samples."""
    rng = np.random.default_rng(seed)
    out = (rng.random(shape, dtype=np.float32) * 1.05 - 0.01).astype(np.float32)
    out[0, :3, 0] = (1e-5, 3e-5, 6e-5)
    return out


def store_in(tmp_path: Path, max_bytes: int = 10**9, salt: str = "test") -> PreviewStore:
    return PreviewStore(str(tmp_path / "previews"), max_bytes, salt)


def kept(store: PreviewStore, key: PreviewCacheKey = KEY, buffer=None, dims=(480, 640), meta=None) -> None:
    store.save(key, frame() if buffer is None else buffer, dims, {"orientation": 6} if meta is None else meta)
    store.flush()


def files(store: PreviewStore, suffix: str = ".npv") -> list[str]:
    root = Path(store._root)
    return sorted(p.name for p in root.iterdir() if p.name.endswith(suffix)) if root.exists() else []


# --- the format ---------------------------------------------------------------------------------------------------


def test_a_preview_comes_back_within_float16_precision(tmp_path):
    store, buffer = store_in(tmp_path), frame()
    kept(store, buffer=buffer)

    back, dims, _ = store.load(KEY)

    assert back.dtype == np.float32 and back.shape == buffer.shape and dims == (480, 640)
    np.testing.assert_allclose(back, buffer, **FLOAT16)


def test_a_stored_preview_is_smaller_than_its_float32_buffer(tmp_path):
    store = store_in(tmp_path)
    buffer = np.linspace(0, 1, 200 * 300 * 3, dtype=np.float32).reshape(200, 300, 3) ** 2
    kept(store, buffer=buffer)

    assert 0 < os.path.getsize(store.path(KEY)) < buffer.nbytes / 2


def test_metadata_comes_back_as_it_went_in(tmp_path):
    store = store_in(tmp_path)
    detect = frame(seed=1)
    meta = {
        "orientation": 6,
        "color_space": None,
        "ir": None,
        "lens_correction": LensMetadata(reason="Embedded lens correction is not supported for this file type."),
        "cam_xyz": [[1.0, 0.5, 0.25], [0.1, 0.2, 0.3], [0.0, 1.0, 2.0]],
        "camera_wb": None,
        "detect_preview": detect,
        "pair": (1, 2.5),
        "nested": {"a": [1, (2, 3)], "nan": float("nan")},
    }
    kept(store, meta=meta)

    _, _, out = store.load(KEY)

    assert out.keys() == meta.keys()
    assert out["lens_correction"] == meta["lens_correction"]
    assert out["cam_xyz"] == meta["cam_xyz"] and isinstance(out["cam_xyz"], list)
    assert out["pair"] == (1, 2.5) and isinstance(out["pair"], tuple)
    assert out["nested"]["a"] == [1, (2, 3)] and np.isnan(out["nested"]["nan"])
    assert out["detect_preview"].dtype == np.float32
    np.testing.assert_allclose(out["detect_preview"], detect, **FLOAT16)
    assert {k: out[k] for k in ("orientation", "color_space", "ir", "camera_wb")} == {
        "orientation": 6,
        "color_space": None,
        "ir": None,
        "camera_wb": None,
    }


@pytest.mark.parametrize(
    "meta",
    [
        {"x": object()},
        {"lens_correction": LensMetadata("Sony ARW", (SonyWarp((1.0,), (0.5,), (0.5,)),))},
        {"keys": {1: "not a string"}},
    ],
    ids=["an object", "a lens warp", "a dict keyed by a number"],
)
def test_a_frame_it_could_not_restore_exactly_is_left_unstored(tmp_path, meta):
    store = store_in(tmp_path)
    kept(store, meta=meta)

    assert not store.has(KEY) and files(store) == []


def test_a_sample_past_float16_range_leaves_the_frame_unstored(tmp_path):
    store = store_in(tmp_path)
    buffer = frame()
    buffer[3, 3, 1] = 1e6  # finite as float32, infinite as float16
    kept(store, buffer=buffer)

    assert not store.has(KEY)


def test_metadata_planes_past_the_cap_leave_the_frame_unstored(tmp_path, monkeypatch):
    monkeypatch.setattr(preview_store, "_MAX_EXTRA_BYTES", 1000)
    store = store_in(tmp_path)
    kept(store, meta={"ir": np.zeros((100, 100), np.float32)})  # a scanner TIFF's IR plane is far larger than the preview

    assert not store.has(KEY)


# --- the key -------------------------------------------------------------------------------------------------------


def test_the_file_name_follows_the_key_and_the_decoder(tmp_path):
    store = store_in(tmp_path)
    changed = [
        replace(KEY, file_hash="frame-b"),  # a retaken frame has a new hash
        replace(KEY, use_camera_wb=True),
        replace(KEY, workspace_color_space="sRGB"),
        replace(KEY, demosaic="LINEAR"),
        replace(KEY, highlight_mode=2),
        replace(KEY, bake_camera_wb=True),
        replace(KEY, positive_decode="slide"),
        replace(KEY, half=1, split_x=0.4),
        replace(KEY, file_hash="rgb|frame-a|rgb:/g.raf:10:20:abcd"),  # a triplet's token
    ]

    assert len({store.path(k) for k in [KEY, *changed]}) == len(changed) + 1
    assert store.path(KEY) == store_in(tmp_path).path(KEY), "stable from one run to the next"
    assert store.path(replace(KEY, demosaic=DemosaicMode.AUTO)) == store.path(KEY), "an enum and its string are one setting"
    assert store.path(KEY) != store_in(tmp_path, salt="another decoder").path(KEY)
    assert Path(store.path(KEY)).parent == tmp_path / "previews"


# --- damage --------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("damage", ["truncated", "flipped byte", "not a preview", "empty", "another key's file"])
def test_a_file_that_does_not_read_back_is_deleted_and_decodes_afresh(tmp_path, damage):
    store = store_in(tmp_path)
    kept(store)
    path = Path(store.path(KEY))
    data = bytearray(path.read_bytes())
    if damage == "truncated":
        data = data[: len(data) // 2]
    elif damage == "flipped byte":
        data[len(data) // 2] ^= 0xFF
    elif damage == "not a preview":
        data = bytearray(b"not a preview at all")
    elif damage == "empty":
        data = bytearray()
    else:
        other = replace(KEY, file_hash="frame-b")
        kept(store, other)
        data = bytearray(Path(store.path(other)).read_bytes())
    path.write_bytes(bytes(data))

    assert store.load(KEY) is None
    assert not path.exists()
    kept(store)
    assert store.load(KEY) is not None, "the frame stores again afterwards"


def test_a_write_goes_through_a_temp_name_and_a_rename(tmp_path, monkeypatch):
    store, seen = store_in(tmp_path), []
    real = os.replace

    def spy(source, target):
        if str(target).startswith(str(tmp_path)):
            seen.append((str(source).endswith(".tmp"), os.path.exists(target), os.path.getsize(source) > 0))
        real(source, target)

    monkeypatch.setattr(preview_store.os, "replace", spy)
    kept(store)

    assert seen == [(True, False, True)], "the finished file appears only by the rename"
    assert store.has(KEY) and files(store, ".tmp") == []


def test_a_write_that_fails_leaves_no_file_and_does_not_raise(tmp_path, monkeypatch):
    store, real = store_in(tmp_path), os.replace

    def full(source, target):
        if not str(target).startswith(str(tmp_path)):
            return real(source, target)
        raise OSError("disk full")

    monkeypatch.setattr(preview_store.os, "replace", full)
    kept(store)

    assert files(store) == [] and files(store, ".tmp") == [] and store.load(KEY) is None


def test_a_folder_that_cannot_be_made_is_survived(tmp_path):
    blocker = tmp_path / "previews"
    blocker.write_text("a file where the folder should be")
    store = PreviewStore(str(blocker), 10**9, "test")
    kept(store)

    assert store.load(KEY) is None


def test_the_write_does_not_hold_up_the_open_that_caused_it(tmp_path, monkeypatch):
    store = store_in(tmp_path)
    slow = preview_store._encode

    def encode(*args):
        time.sleep(0.4)
        return slow(*args)

    monkeypatch.setattr(preview_store, "_encode", encode)
    started = time.perf_counter()
    store.save(KEY, frame(), (480, 640), {})

    assert time.perf_counter() - started < 0.2 and not store.has(KEY)
    store.flush()
    assert store.has(KEY)


# --- the cap -------------------------------------------------------------------------------------------------------


def test_the_least_recently_used_go_when_the_folder_passes_its_cap(tmp_path):
    keys = [replace(KEY, file_hash=f"frame-{i}") for i in range(5)]
    probe = store_in(tmp_path)
    kept(probe, keys[0], buffer=frame(0))
    size = os.path.getsize(probe.path(keys[0]))
    shutil.rmtree(tmp_path / "previews")

    store = store_in(tmp_path, max_bytes=int(size * 3.5))
    past = time.time() - 1000
    for i in range(3):
        kept(store, keys[i], buffer=frame(i))
        os.utime(store.path(keys[i]), (past + i, past + i))
    assert store.load(keys[0]) is not None  # used again: no longer the oldest
    kept(store, keys[3], buffer=frame(3))

    assert [store.has(k) for k in keys[:4]] == [True, False, True, True]
    assert sum(os.path.getsize(os.path.join(store._root, n)) for n in files(store)) <= size * 3.5


def test_a_dead_writers_temp_file_is_swept_with_the_prune(tmp_path):
    store = store_in(tmp_path, max_bytes=1)
    os.makedirs(store._root)
    old, fresh = Path(store._root, "old.tmp"), Path(store._root, "fresh.tmp")
    for p in (old, fresh):
        p.write_bytes(b"x")
    os.utime(old, (time.time() - 3600,) * 2)
    kept(store)

    assert not old.exists() and fresh.exists()


# --- the preview manager -------------------------------------------------------------------------------------------


def loader(frames: dict, opened: list):
    def get_loader(path, **_kwargs):
        opened.append(path)
        return NonStandardFileWrapper(frames[path]), {"color_space": "Adobe RGB", "orientation": 1}

    return get_loader


def test_a_stored_frame_opens_with_no_raw_file_opened(tmp_path):
    store, opened = store_in(tmp_path), []
    scans = {"/scan.raf": frame(2, (96, 128, 3))}

    with patch(LOADER, side_effect=loader(scans, opened)):
        decoded = PreviewManager(store=store).load_linear_preview("/scan.raf", "Adobe RGB", use_camera_wb=False, file_hash="h1")
        store.flush()
        assert opened == ["/scan.raf"] and store.has(replace(KEY, file_hash="h1"))
        second = PreviewManager(store=store)  # a new run: nothing in memory
        again = second.load_linear_preview("/scan.raf", "Adobe RGB", use_camera_wb=False, file_hash="h1")

    assert opened == ["/scan.raf"], "the second open decoded nothing"
    np.testing.assert_allclose(again[0], decoded[0], **FLOAT16)
    assert again[1] == decoded[1] and again[2] == decoded[2]
    assert second.peek_linear_preview("/scan.raf", "Adobe RGB", use_camera_wb=False, file_hash="h1") is not None, (
        "and it is in the memory cache"
    )


def test_a_changed_decode_setting_is_a_miss_and_decodes(tmp_path):
    store, opened = store_in(tmp_path), []
    scans = {"/scan.raf": frame(3)}

    with patch(LOADER, side_effect=loader(scans, opened)):
        PreviewManager(store=store).load_linear_preview("/scan.raf", "Adobe RGB", use_camera_wb=False, file_hash="h1")
        store.flush()
        PreviewManager(store=store).load_linear_preview("/scan.raf", "Adobe RGB", use_camera_wb=True, file_hash="h1")
        PreviewManager(store=store).load_linear_preview("/scan.raf", "Adobe RGB", use_camera_wb=False, file_hash="a retaken frame")

    assert opened == ["/scan.raf"] * 3


def test_a_frame_with_no_hash_is_never_stored(tmp_path):
    store, opened = store_in(tmp_path), []

    with patch(LOADER, side_effect=loader({"/scan.raf": frame()}, opened)):
        PreviewManager(store=store).load_linear_preview("/scan.raf", "Adobe RGB", use_camera_wb=False)
        store.flush()

    assert files(store) == []


def test_the_dust_plane_a_raw_preview_carries_comes_back_with_it(tmp_path):
    store, opened = store_in(tmp_path), []
    big = np.random.default_rng(4).random((1500, 2000, 3), dtype=np.float32) * 0.9  # past preview size, so a pooled plane rides along

    with patch(LOADER, side_effect=loader({"/big.raf": big}, opened)):
        decoded = PreviewManager(store=store).load_linear_preview("/big.raf", "Adobe RGB", use_camera_wb=False, file_hash="big")
        store.flush()
        again = PreviewManager(store=store).load_linear_preview("/big.raf", "Adobe RGB", use_camera_wb=False, file_hash="big")

    assert decoded[2]["detect_preview"] is not None and again[2]["detect_preview"].shape == decoded[2]["detect_preview"].shape
    np.testing.assert_allclose(again[2]["detect_preview"], decoded[2]["detect_preview"], **FLOAT16)
    assert opened == ["/big.raf"]


def test_lens_corrected_and_full_resolution_frames_are_not_stored(tmp_path):
    store, opened = store_in(tmp_path), []
    scans = {"/scan.raf": frame()}

    with patch(LOADER, side_effect=loader(scans, opened)), patch("negpy.services.rendering.preview_manager.GPUDevice") as gpu:
        gpu.get.return_value = SimpleNamespace(is_integrated=False)
        manager = PreviewManager(store=store)
        manager.load_linear_preview(
            "/scan.raf", "Adobe RGB", use_camera_wb=False, file_hash="lens", lens_corrections=LensCorrections(True, True)
        )
        manager.load_linear_preview("/scan.raf", "Adobe RGB", use_camera_wb=False, file_hash="hq", full_resolution=True)
        store.flush()

    assert files(store) == []


def triplet(tmp_path):
    paths = [str(tmp_path / name) for name in ("r.raf", "g.raf", "b.raf")]
    for path in paths:
        Path(path).write_bytes(b"x")
    return paths, RgbScanConfig(enabled=True, green_path=paths[1], blue_path=paths[2], align=False)


def test_a_stored_triplet_opens_with_none_of_its_three_files_opened(tmp_path):
    store, opened = store_in(tmp_path), []
    paths, config = triplet(tmp_path)
    scans = {p: frame(i) for i, p in enumerate(paths)}

    with patch(LOADER, side_effect=loader(scans, opened)):
        decoded = PreviewManager(store=store).load_linear_preview_rgb(
            paths[0], config, "Adobe RGB", use_camera_wb=False, file_hash="red", together=True
        )
        store.flush()
        assert sorted(opened) == sorted(paths)
        assert len(files(store)) == 1, "the merge is stored, not the red exposure under it"
        again = PreviewManager(store=store).load_linear_preview_rgb(paths[0], config, "Adobe RGB", use_camera_wb=False, file_hash="red")

    assert sorted(opened) == sorted(paths), "the second open decoded nothing"
    np.testing.assert_allclose(again[0], decoded[0], **FLOAT16)
    assert again[1] == decoded[1] and again[2]["camera_wb"] is None and again[2] == decoded[2]


def test_a_retaken_exposure_misses_the_stored_triplet(tmp_path):
    store, opened = store_in(tmp_path), []
    paths, config = triplet(tmp_path)
    scans = {p: frame(i) for i, p in enumerate(paths)}

    with patch(LOADER, side_effect=loader(scans, opened)):
        PreviewManager(store=store).load_linear_preview_rgb(paths[0], config, "Adobe RGB", use_camera_wb=False, file_hash="red")
        store.flush()
        Path(paths[1]).write_bytes(b"a retaken green exposure, a different size")  # the token holds each file's size and mtime
        PreviewManager(store=store).load_linear_preview_rgb(paths[0], config, "Adobe RGB", use_camera_wb=False, file_hash="red")

    assert len(opened) == 6


def test_prefetching_a_stored_frame_needs_no_decode_memory(tmp_path):
    store, opened = store_in(tmp_path), []
    scans = {"/near.raf": frame(5), "/far.raf": frame(6)}
    # Past any machine's memory, so a decode could not be admitted. A stored frame has no working set to admit.
    estimate = PreviewMemoryEstimate(cached_bytes=24 * 1024**2, temporary_bytes=64 * 1024**3, source_dimensions=(8746, 11662))

    with patch(LOADER, side_effect=loader(scans, opened)):
        with patch.object(preview_manager.loader_factory, "estimate_linear_preview_prefetch_memory", return_value=estimate):
            with patch.object(preview_manager, "available_system_memory_bytes", return_value=4 * 1024**3):
                kept_manager = PreviewManager(store=store)
                kept_manager.load_linear_preview("/near.raf", "Adobe RGB", use_camera_wb=False, file_hash="near")
                store.flush()
                opened.clear()

                warm = PreviewManager(store=store)
                assert warm.prefetch_linear_preview("/near.raf", "Adobe RGB", use_camera_wb=False, file_hash="near")
                assert warm.peek_linear_preview("/near.raf", "Adobe RGB", use_camera_wb=False, file_hash="near") is not None
                assert not warm.prefetch_linear_preview("/far.raf", "Adobe RGB", use_camera_wb=False, file_hash="far")

    assert opened == [], "neither frame decoded: one came from the store, the other was refused for memory"


def test_the_default_store_sits_in_the_cache_folder_and_is_shared(tmp_path, monkeypatch):
    config = SimpleNamespace(cache_dir=str(tmp_path / "cache"), preview_store_max_bytes=10**9, preview_render_size=1600)
    monkeypatch.setattr(preview_manager, "APP_CONFIG", config)
    monkeypatch.setattr(preview_manager, "_STORES", {})

    first, second = PreviewManager(), PreviewManager()

    assert first._store is second._store and first._store._root == str(tmp_path / "cache" / "previews")
    config.preview_store_max_bytes = 0
    assert PreviewManager()._store is None, "a cap of 0 turns it off"
    config.preview_store_max_bytes = 10**9
    config.preview_render_size = 2400
    assert PreviewManager()._store is not first._store, "another preview size is another decoder"


# --- layering ------------------------------------------------------------------------------------------------------


def test_the_store_is_imported_where_it_is_used_and_not_by_the_file_that_loads_it():
    loads = imports(ROOT / "negpy" / "services" / "rendering" / "preview_manager.py", inside_functions=False)

    assert not any(name.startswith("negpy.services.rendering.preview_store") for name in loads)


def test_the_store_imports_no_qt_or_desktop_code():
    names = imports(ROOT / "negpy" / "services" / "rendering" / "preview_store.py", inside_functions=True)

    assert not [n for n in names if n.startswith(("PyQt6", "negpy.desktop"))]
    code = "import sys, negpy.services.rendering.preview_store; print(sorted(m for m in sys.modules if m.startswith('PyQt6') or m.startswith('negpy.desktop')))"
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "[]", "nothing it imports reaches Qt"
