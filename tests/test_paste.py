"""paste split into prepare_tile (workers) and paste_prepared (parent) must equal v1.22.1."""

import numpy as np
import pytest
import scipy.ndimage
import skimage.registration

import synthetic
from ashlar import utils


def _paste_v1221(target, img, pos, angle, func=None):
    """utils.paste as released in v1.22.1."""
    pos = np.array(pos)
    if np.any(pos >= target.shape[:2]) or np.any(pos + img.shape[:2] < 0):
        return
    if angle != 0:
        orig_shape = img.shape
        img = scipy.ndimage.rotate(img, angle)
        shape_diff = np.subtract(img.shape, orig_shape)[:2]
        pos -= shape_diff / 2
    pos_f, pos_i = np.modf(pos)
    yi, xi = pos_i.astype('i8')
    if yi < 0:
        img = img[-yi:]
        yi = 0
    if xi < 0:
        img = img[:, -xi:]
        xi = 0
    target_slice = target[yi:yi+img.shape[0], xi:xi+img.shape[1]]
    img = utils.crop_like(img, target_slice)
    if pos_f.any():
        if img.ndim == 2:
            img = scipy.ndimage.shift(img, pos_f)
        else:
            for c in range(img.shape[2]):
                img[...,c] = scipy.ndimage.shift(img[...,c], pos_f)
        y1 = None if pos_f[0] <= 0 else 1
        y2 = None if pos_f[0] >= 0 else -1
        x1 = None if pos_f[1] <= 0 else 1
        x2 = None if pos_f[1] >= 0 else -1
        img = img[y1:y2, x1:x2]
        target_slice = target_slice[y1:y2, x1:x2]
        if not np.all(img.shape):
            return
    if np.issubdtype(img.dtype, np.floating):
        np.clip(img, 0, 1, img)
    img = utils.dtype_convert(img, target.dtype)
    if func is None:
        target_slice[:] = img
    elif isinstance(func, np.ufunc):
        func(target_slice, img, out=target_slice)
    else:
        target_slice[:] = func(target_slice, img)


def _target():
    rng = np.random.default_rng(0)
    target = np.zeros((300, 300), np.uint16)
    target[:150] = rng.integers(1, 60000, (150, 300))
    return target


def _tile(dtype):
    rng = np.random.default_rng(1)
    img = scipy.ndimage.gaussian_filter(rng.random((90, 120)), 2)
    img = (img - img.min()) / (img.max() - img.min())
    if dtype == "float":
        return img * 1.2 - 0.1  # some values outside [0, 1] exercise the clip
    return (img * 60000).astype(np.uint16)


# Rows/columns at a tile's edge where v1.22.1's second spline pass blurred in the zero border.
EDGE = 5


def _footprint(tile_shape, pos, angle, target_shape):
    """Target pixels the tile's content covers, and its pasted rectangle."""
    tile = utils.prepare_tile(np.ones(tile_shape), pos, angle, target_shape, np.uint16)
    content, rect = np.zeros(target_shape, bool), np.zeros(target_shape, bool)
    if tile is not None:
        h, w = tile.img.shape
        rect[tile.yi:tile.yi + h, tile.xi:tile.xi + w] = True
        content[tile.yi:tile.yi + h, tile.xi:tile.xi + w] = tile.img > 0
    return content, rect


@pytest.mark.parametrize("dtype", ["uint16", "float"])
@pytest.mark.parametrize("func", [None, utils.pastefunc_blend, np.maximum])
@pytest.mark.parametrize(
    "pos",
    [(10, 10), (10.4, 7.6), (-5.3, 3.2), (290.5, 10), (299.5, 10), (400, 400)],
)
@pytest.mark.parametrize("angle", [0, 0.8])
def test_paste_equals_prepare_then_paste_prepared(angle, pos, func, dtype):
    pos = np.array(pos, float)  # Ashlar positions are always float
    expected, actual = _target(), _target()
    _paste_v1221(expected, _tile(dtype), pos.copy(), angle, func=func)
    utils.paste(actual, _tile(dtype), pos.copy(), angle, func=func)

    split = _target()
    tile = utils.prepare_tile(_tile(dtype), pos.copy(), angle, split.shape, split.dtype)
    if tile is not None:
        utils.paste_prepared(split, tile, func=func)
    assert np.array_equal(split, actual)

    if angle == 0 and not np.modf(pos)[0].any():
        assert np.array_equal(actual, expected)
        return
    content, rect = _footprint(_tile(dtype).shape, pos, angle, actual.shape)
    # Placement is unchanged: nothing outside the pasted rectangle differs.
    assert np.array_equal(actual[~rect], expected[~rect])
    inner = scipy.ndimage.binary_erosion(content, iterations=EDGE, border_value=0)
    if inner.sum() > 100:
        a, e = actual[inner].astype(float), expected[inner].astype(float)
        assert np.corrcoef(a, e)[0, 1] >= 0.999
        assert np.abs(a - e).max() <= 0.01 * np.iinfo(np.uint16).max


@pytest.mark.parametrize("angle", [0, 0.8, -0.8, 3.7, 45, -90])
@pytest.mark.parametrize("shape", [(90, 120), (101, 57)])
def test_transform_tile_keeps_rotate_shape(angle, shape):
    img = np.ones(shape, np.uint16)
    out = utils._transform_tile(img, angle, (0.3, -0.2))
    assert out.shape == scipy.ndimage.rotate(img, angle).shape

def _covered(a, b, border=3):
    """Pixels both outputs cover, minus a border where edge handling differs."""
    mask = (a > 0) & (b > 0)
    return scipy.ndimage.binary_erosion(mask, iterations=border)


def test_single_interpolation_close_to_two_step():
    img = synthetic.texture((400, 400)) / 60000.0
    pos, angle = np.array([10.4, 7.6]), 0.8
    expected = np.zeros((430, 430), np.uint16)
    _paste_v1221(expected, img.copy(), pos.copy(), angle)
    actual = np.zeros_like(expected)
    tile = utils.prepare_tile(img.copy(), pos.copy(), angle, actual.shape, actual.dtype)
    utils.paste_prepared(actual, tile)

    mask = _covered(actual, expected)
    assert mask.sum() > 0.9 * img.size
    r = np.corrcoef(actual[mask].astype(float), expected[mask].astype(float))[0, 1]
    assert r >= 0.999
    shift = skimage.registration.phase_cross_correlation(
        actual.astype(float), expected.astype(float), upsample_factor=20
    )[0]
    assert np.linalg.norm(shift) < 0.05
    assert utils._transform_tile(img, angle, np.array([0.4, 0.6])).dtype == np.float32
