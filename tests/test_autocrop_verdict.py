"""Auto Crop's verdict on its own edges: no film box, or a box scored under the trusted
confidence, is weak. The verdict rides with the rect from the detector to the armed crop."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from negpy.domain.models import WorkspaceConfig
from negpy.features.geometry import logic
from negpy.features.geometry.logic import (
    _TRUSTED_CONFIDENCE,
    AutocropRect,
    get_autocrop_coords,
    get_autocrop_coords_with_verdict,
    resolve_autocrop_rect,
)
from negpy.features.geometry.models import GeometryConfig
from negpy.services.rendering.image_processor import _resolve_armed_autocrop


def _clear_film(h: int = 360, w: int = 540) -> np.ndarray:
    """Dark film on a bright bed: the detector finds the box with room to spare."""
    image = np.full((h, w, 3), 1.0, dtype=np.float32)
    image[h // 6 : 5 * h // 6, 4 * w // 27 : 23 * w // 27] = 0.55
    return image


def _no_film_edge(h: int = 360, w: int = 540) -> np.ndarray:
    """Texture to every side: the detector abstains and the threshold fallback answers."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    texture = 0.45 + 0.22 * np.sin(xx / 11.0) * np.cos(yy / 17.0)
    return np.repeat(texture[..., None], 3, axis=2).astype(np.float32)


def test_a_clear_film_box_is_a_strong_crop():
    _, weak = get_autocrop_coords_with_verdict(_clear_film())
    found = resolve_autocrop_rect(_clear_film(), GeometryConfig(autocrop_ratio="Free"), 1600.0)

    assert weak is False
    assert isinstance(found, AutocropRect) and found.weak is False


def test_the_threshold_fallback_is_a_weak_crop():
    """The fallback box is the whole frame, which is how frame 5 ended up nearly uncropped."""
    _, weak = get_autocrop_coords_with_verdict(_no_film_edge())
    found = resolve_autocrop_rect(_no_film_edge(), GeometryConfig(autocrop_ratio="Free"), 1600.0)

    assert weak is True
    assert found is not None and found.weak is True
    assert found.rect == pytest.approx((0.0, 0.0, 1.0, 1.0))


@pytest.mark.parametrize("confidence,weak", [(_TRUSTED_CONFIDENCE - 0.01, True), (_TRUSTED_CONFIDENCE, False)])
def test_a_film_box_scored_under_the_trusted_confidence_is_weak(monkeypatch, confidence, weak):
    detection = SimpleNamespace(roi=(10, 470, 10, 710), confidence=confidence)
    monkeypatch.setattr(logic, "detect_film_bounds_with_confidence", lambda image: detection)
    monkeypatch.setattr(logic, "_trim_opaque_border", lambda lum, roi: roi)
    monkeypatch.setattr(logic, "_refine_roi_to_image", lambda image, roi: ((90, 390, 135, 585), None, None))

    _, verdict = get_autocrop_coords_with_verdict(np.full((480, 720, 3), 0.5, np.float32))

    assert verdict is weak


@pytest.mark.parametrize("image", [_clear_film(), _no_film_edge()])
def test_the_plain_coords_are_the_roi_of_the_verdict_call(image):
    assert get_autocrop_coords(image) == get_autocrop_coords_with_verdict(image)[0]


@pytest.mark.parametrize("image,weak", [(_clear_film(), False), (_no_film_edge(), True)])
def test_the_verdict_reaches_the_armed_crop(image, weak):
    armed = replace(WorkspaceConfig(), geometry=GeometryConfig(crop_from_auto=True, autocrop_ratio="Free"))

    settings, resolved = _resolve_armed_autocrop(image, armed)

    assert resolved.weak is weak
    assert resolved.rect == settings.geometry.crop_rect
