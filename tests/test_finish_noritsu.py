import numpy as np

from negpy.features.finish.noritsu import _cube, apply_noritsu


def _ramp(n: int = 33) -> np.ndarray:
    v = np.linspace(0.0, 1.0, n, dtype=np.float32)
    return np.stack([v, v, v], axis=-1)[None, :, :]


def test_cube_is_well_formed():
    cube = _cube()
    assert cube.shape == (33, 33, 33, 3)
    assert cube.dtype == np.float32
    assert float(cube.min()) >= 0.0
    assert float(cube.max()) <= 1.0


def test_colour_ramp_is_monotonic():
    v = np.linspace(0.0, 1.0, 33, dtype=np.float32)
    ramp = np.stack([v, v * 0.8, v * 0.6], axis=-1)[None, :, :]
    out = apply_noritsu(ramp)
    assert np.all(np.diff(out[0, :, 0]) >= 0.0)
    assert np.all(np.diff(out[0, :, 1]) >= 0.0)
    assert np.all(np.diff(out[0, :, 2]) >= 0.0)


def test_flat_neutral_image_is_untouched():
    img = np.full((1, 4, 4, 3), 0.42, dtype=np.float32)
    assert np.array_equal(apply_noritsu(img), img)


def test_alpha_is_preserved():
    img = np.zeros((1, 4, 4), dtype=np.float32)
    img[..., 0] = np.linspace(0.2, 0.8, 4)
    img[..., 1] = np.linspace(0.1, 0.6, 4)
    img[..., 2] = np.linspace(0.05, 0.3, 4)
    img[..., 3] = np.linspace(10, 40, 4)
    out = apply_noritsu(img)
    assert out.shape == img.shape
    assert np.array_equal(out[..., 3], img[..., 3])


def test_endpoints_are_anchored():
    ramp = _ramp()
    out = apply_noritsu(ramp)
    assert np.all(out[0, 0] < 0.1)
    assert np.all(out[0, -1] > 0.95)
