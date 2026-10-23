"""A scan starts in the orientation the live view showed when the frame was shot."""

from dataclasses import replace as dc_replace

import numpy as np
import pytest

from negpy.desktop.controller import _PendingCaptureImport, _with_capture_import
from negpy.domain.interfaces import PipelineContext
from negpy.domain.models import WorkspaceConfig
from negpy.features.geometry.processor import GeometryProcessor


def _as_live_view_draws(image: np.ndarray, turns: int, mirror: bool) -> np.ndarray:
    # roi_image turns clockwise (QTransform.rotate(90 * turns)), then mirrors left to right.
    out = np.rot90(image, k=-turns)
    return np.fliplr(out) if mirror else out


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("turns", range(4))
def test_scan_starts_as_the_live_view_showed_it(turns: int, mirror: bool) -> None:
    config = _with_capture_import(WorkspaceConfig(), _PendingCaptureImport(view_turns=turns, view_mirror=mirror))
    frame = np.arange(3 * 4 * 3, dtype=np.float32).reshape(3, 4, 3)
    context = PipelineContext(original_size=(4, 3), scale_factor=1.0, process_mode=config.process.process_mode)
    scanned = GeometryProcessor(config.geometry).process(frame, context)
    assert np.array_equal(scanned, _as_live_view_draws(frame, turns, mirror))


def test_an_unturned_view_leaves_the_geometry_alone() -> None:
    base = WorkspaceConfig()
    assert _with_capture_import(base, _PendingCaptureImport()).geometry == base.geometry


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("turns", range(4))
def test_an_orientation_carried_in_the_sticky_settings_does_not_stack_on_the_view(turns: int, mirror: bool) -> None:
    # The owner's sticky settings held rotation 2 with both flips; under a 180 degree mirrored view the scans came out unturned.
    sticky = WorkspaceConfig()
    sticky = dc_replace(sticky, geometry=dc_replace(sticky.geometry, rotation=2, flip_horizontal=True, flip_vertical=True))
    config = _with_capture_import(sticky, _PendingCaptureImport(view_turns=turns, view_mirror=mirror))
    frame = np.arange(3 * 4 * 3, dtype=np.float32).reshape(3, 4, 3)
    context = PipelineContext(original_size=(4, 3), scale_factor=1.0, process_mode=config.process.process_mode)
    scanned = GeometryProcessor(config.geometry).process(frame, context)
    assert np.array_equal(scanned, _as_live_view_draws(frame, turns, mirror))
