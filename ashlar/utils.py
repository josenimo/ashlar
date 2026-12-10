import collections
import functools
import itertools
import warnings
import skimage
import skimage.restoration.uft
import scipy.ndimage
import scipy.special
import numpy as np
from . import transform


# Pre-calculate the Laplacian operator kernel. We'll always be using 2D images.
_laplace_kernel = skimage.restoration.uft.laplacian(2, (3, 3))[1]

def whiten(img, sigma):
    img = skimage.img_as_float32(img)
    if sigma == 0:
        output = scipy.ndimage.convolve(img, _laplace_kernel)
    else:
        output = scipy.ndimage.gaussian_laplace(img, sigma)
    return output


@functools.lru_cache
def get_window(shape):
    if isinstance(shape, int) or len(shape) == 1:
        return np.hanning(shape).astype(np.float32)
    else:
        # Build a 2D Hann window by taking the outer product of two 1-D windows.
        wy = np.hanning(shape[0]).astype(np.float32)
        wx = np.hanning(shape[1]).astype(np.float32)
        window = np.outer(wy, wx)
        return window


def window(img):
    assert img.ndim == 2
    return img * get_window(img.shape)


def register(img1, img2, sigma, upsample=10):
    img1w = window(whiten(img1, sigma))
    img2w = window(whiten(img2, sigma))

    shift = skimage.registration.phase_cross_correlation(
        img1w,
        img2w,
        upsample_factor=upsample,
        normalization=None
    )[0]

        # At this point we may have a shift in the wrong quadrant since the FFT
    # assumes the signal is periodic. We test all four possibilities and return
    # the shift that gives the highest direct correlation (sum of products).
    shape = np.array(img1.shape)
    shift_pos = (shift + shape) % shape
    shift_neg = shift_pos - shape
    shifts = list(itertools.product(*zip(shift_pos, shift_neg)))
    correlations = [
        np.abs(np.sum(img1w * scipy.ndimage.shift(img2w, s, order=0)))
        for s in shifts
    ]
    idx = np.argmax(correlations)
    shift = shifts[idx]
    correlation = correlations[idx]
    total_amplitude = np.linalg.norm(img1w) * np.linalg.norm(img2w)
    if correlation > 0 and total_amplitude > 0:
        error = -np.log(correlation / total_amplitude)
    else:
        error = np.inf
    return shift, error


def register_angle(img1, img2, sigma, upsample=10):
    p1w = whiten(reg_transform_polar(img1), sigma)
    p2w = whiten(reg_transform_polar(img2), sigma)
    shift = skimage.registration.phase_cross_correlation(
        p1w,
        p2w,
        upsample_factor=upsample,
        normalization=None,
    )[0]
    # The output of reg_transform_polar has ambiguous phase (+/- 180 degrees) in
    # the polar axis due to the way it produces a shift-invariant image.  We
    # expect the true angle to be close to zero, so we'll invert anything beyond
    # +/-90 degrees.
    angle = (shift[0] / p1w.shape[0] * 360 + 90) % 180 - 90
    # skimage's warp_polar maps polar angle to the Y-axis in the opposite
    # direction our math expects, so we need to flip the angle's sign.
    angle = -angle
    return angle


def reg_transform_polar(img):
    freq_mag = np.abs(np.fft.fft2(window(img)))
    trans_inv_img = np.fft.fftshift(np.fft.ifft2(freq_mag).real)
    pshape = (360 * 10, round(np.linalg.norm(img.shape) / 2))
    polar_img = skimage.transform.warp_polar(
        window(trans_inv_img), output_shape=pshape
    )
    polar_img = np.clip(polar_img, 0, None) * get_window(polar_img.shape[1])
    return polar_img


def nccw(img1, img2, sigma):
    img1w = whiten(img1, sigma)
    img2w = whiten(img2, sigma)
    correlation = np.abs(np.sum(img1w * img2w))
    total_amplitude = np.linalg.norm(img1w) * np.linalg.norm(img2w)
    if correlation > 0 and total_amplitude > 0:
        diff = correlation - total_amplitude
        if diff <= 0:
            error = -np.log(correlation / total_amplitude)
        elif diff < 1e-5:
            # This situation can occur due to numerical precision issues when
            # img1 and img2 are very nearly or exactly identical. If the
            # difference is small enough, let it slide.
            error = 0
        else:
            raise RuntimeError(
                f"correlation > total_amplitude (diff={diff})"
            )
    else:
        error = np.inf
    return error


def crop(img, offset, shape):
    # Note that this only crops to the nearest whole-pixel offset.
    start = offset.round().astype(int)
    end = start + shape
    img = img[start[0]:end[0], start[1]:end[1]]
    return img


# TODO:
# - Deal with ringing from high-frequency elements. The wrapped edges of the
#   image are especially bad, where the wrapping introduces sharp
#   discontinuities. The edge artifacts could be dealt with in several ways
#   (extend the trailing image edge via mirroring, throw away some of the
#   trailing edge of the shifted result) but edges in the "true" image content
#   would require proper pre-filtering. What filter to use, and how to apply it
#   quickly?
# - Can we use real FFT for a ~50% overall speedup? Fourier-space matrices will
#   all be half-size in the last dimension, so FFT is around 50% faster and our
#   fshift calculations will be too.
# - Trailing edge pixels should be zeroed to match the behavior of
#   scipy.ndimage.shift, which we rely on in our maximum-intensity projection.
def fourier_shift(img, shift):
    # Ensure properly aligned complex64 data (fft requires complex to avoid
    # reallocation and copying).
    img = skimage.util.img_as_float32(img)
    img = pyfftw.byte_align(img, dtype=np.complex64)
    # Compute per-axis frequency values according to the Fourier shift theorem.
    # (Read "w" here as "omega".) We pre-multiply as many scalar values as
    # possible on these vectors to avoid operations on the full w matrix below.
    v = np.fft.fftfreq(img.shape[0])
    wy = (2 * np.pi * v * shift[0]).astype(np.float32).reshape(-1, 1)
    u = np.fft.fftfreq(img.shape[1])
    wx = (2 * np.pi * u * shift[1]).astype(np.float32)
    # Add column and row vector to get full expanded matrix of frequencies.
    w = wy + wx
    # We perform an explicit application of Euler's formula with careful
    # management of output arrays to avoid extra memory allocations and copies,
    # squeezing out some speed over the obvious np.exp(-1j*w).
    fshift = np.empty_like(img, dtype=np.complex64)
    np.cos(w, out=fshift.real)
    np.sin(w, out=fshift.imag)
    np.negative(fshift.imag, out=fshift.imag)
    # Perform the FFT, multiply in-place by the shift matrix, then IFFT.
    freq = pyfftw.builders.fft2(img, planner_effort='FFTW_ESTIMATE',
                                avoid_copy=True, auto_align_input=True,
                                auto_contiguous=True)()
    freq *= fshift
    img_s = pyfftw.builders.ifft2(freq, planner_effort='FFTW_ESTIMATE',
                                  avoid_copy=True, auto_align_input=True,
                                  auto_contiguous=True)()
    # Any non-zero imaginary component of the resulting array is due to
    # numerical error, so we can just return the real part.
    # FIXME need to zero out row(s) and column(s) we shifted away from,
    # since at this point we have a cyclic rotation rather than a shift.
    return img_s.real


# A tile ready to paste: img is final (rotated, shifted, cropped, target dtype); (yi, xi) is its top-left.
PreparedTile = collections.namedtuple("PreparedTile", "img yi xi")


def paste(target, img, pos, angle, func=None):
    """Composite img into target."""
    tile = prepare_tile(img, pos, angle, target.shape, target.dtype)
    if tile is not None:
        paste_prepared(target, tile, func=func)


def prepare_tile(img, pos, angle, target_shape, target_dtype):
    """Rotate, shift and crop img for pasting at pos; None if nothing lands in the target."""
    pos = np.array(pos)
    # Bail out if destination region is out of bounds.
    if np.any(pos >= target_shape[:2]) or np.any(pos + img.shape[:2] < 0):
        return None
    if angle != 0:
        shape_diff = np.subtract(_rotated_shape(img.shape[:2], angle), img.shape[:2])
        pos -= shape_diff / 2
    pos_f, pos_i = np.modf(pos)
    yi, xi = pos_i.astype('i8')
    # Skip the expensive resampling if there is no rotation or sub-pixel shift.
    if angle != 0 or pos_f.any():
        img = _transform_tile(img, angle, pos_f)
    # Clip img to the edges of the mosaic.
    if yi < 0:
        img = img[-yi:]
        yi = 0
    if xi < 0:
        img = img[:, -xi:]
        xi = 0
    # Same crop as slicing target[yi:yi+h, xi:xi+w], without the target array.
    img = img[:max(0, target_shape[0] - yi), :max(0, target_shape[1] - xi)]
    if pos_f.any():
        # For any axis where there is a non-zero subpixel shift, crop out the
        # last row or column of pixels on the "losing" side. These pixels will
        # be darker than normal and will introduce artifacts in most blending
        # modes.
        y1 = None if pos_f[0] <= 0 else 1
        y2 = None if pos_f[0] >= 0 else -1
        x1 = None if pos_f[1] <= 0 else 1
        x2 = None if pos_f[1] >= 0 else -1
        img = img[y1:y2, x1:x2]
        yi += y1 or 0
        xi += x1 or 0
        # Exit if image area is zero after subpixel shift.
        if not np.all(img.shape):
            return None
    if np.issubdtype(img.dtype, np.floating):
        np.clip(img, 0, 1, img)
    img = dtype_convert(img, target_dtype)
    return PreparedTile(img, int(yi), int(xi))


def _rotation_matrix(angle):
    # Same matrix (and exact cos/sin in degrees) as scipy.ndimage.rotate.
    c, s = scipy.special.cosdg(angle), scipy.special.sindg(angle)
    return np.array([[c, s], [-s, c]])


def _rotated_shape(shape, angle):
    """Output shape of scipy.ndimage.rotate(reshape=True)."""
    iy, ix = shape
    bounds = _rotation_matrix(angle) @ [[0, 0, iy, iy], [0, ix, 0, ix]]
    return (np.ptp(bounds, axis=1) + 0.5).astype(int)


def _transform_tile(img, angle, frac):
    """ndimage.rotate(img, angle) then ndimage.shift(frac), as one float32 resampling."""
    img = skimage.util.img_as_float32(img)
    frac = np.asarray(frac, float)
    out_shape = tuple(_rotated_shape(img.shape[:2], angle))
    out = np.empty(out_shape + img.shape[2:], np.float32)
    if angle == 0:
        # A pure shift: keep ndimage.shift, so unrotated tiles resample as before.
        transform = functools.partial(scipy.ndimage.shift, shift=frac)
    else:
        matrix = _rotation_matrix(angle)
        # Shifting the rotation by frac samples it at o - frac, hence the extra -matrix @ frac.
        in_center = (np.array(img.shape[:2]) - 1) / 2
        offset = in_center - matrix @ ((np.array(out_shape) - 1) / 2) - matrix @ frac
        transform = functools.partial(
            scipy.ndimage.affine_transform, matrix=matrix, offset=offset,
            output_shape=out_shape,
        )
    if img.ndim == 2:
        transform(img, output=out, order=3)
    else:
        for c in range(img.shape[2]):
            transform(img[..., c], output=out[..., c], order=3)
    return out


def paste_prepared(target, tile, func=None):
    """Composite a prepare_tile result into target."""
    img = tile.img
    target_slice = target[tile.yi:tile.yi+img.shape[0], tile.xi:tile.xi+img.shape[1]]
    if func is None:
        target_slice[:] = img
    elif isinstance(func, np.ufunc):
        func(target_slice, img, out=target_slice)
    else:
        target_slice[:] = func(target_slice, img)


def pastefunc_blend(target, img):
    """Linear blend based on distance to unfilled space in target."""
    # This should catch actual holes but not the actual unfilled space.
    # FIXME Should generate mask from tile boundaries instead.
    hole_threshold = np.mean(target.shape)
    mask = skimage.morphology.remove_small_holes(target != 0, hole_threshold)
    dist = scipy.ndimage.distance_transform_cdt(mask)
    dmax = dist.max()
    if dmax == 0:
        alpha = 0
    else:
        alpha = dist / dmax
        # Keep target pixel values where img has value 0 (with a 1-pixel
        # dilation to clean up the edge). This is a temporary hack to support
        # image corrections that leave regions of zero pixels around the edge of
        # img, such as barrel correction and rotation.
        # FIXME Should compute the geometry of the source image mask more
        # deliberately and precisely.
        alpha[skimage.morphology.binary_dilation(img == 0)] = 1
    return target * alpha + img * (1 - alpha)


def crop_like(img, target):
    if (img.shape[0] > target.shape[0]):
        img = img[:target.shape[0], :]
    if (img.shape[1] > target.shape[1]):
        img = img[:, :target.shape[1]]
    return img


def dtype_convert(img, dtype):
    """Convert an image to the requested data-type.

    This is just a wrapper around skimage.util.dtype.convert that silences its
    FutureWarning, as Ashlar pins skimage to a version before that planned
    deprecation.

    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", r".*scikit-image 1\.0", FutureWarning)
        return skimage.util.dtype.convert(img, dtype)


def imsave(fname, arr, **kwargs):
    """Save an image to file.

    This is a wrapper around skimage.io.imsave to force check_contrast=False
    since the contrast check kills us on the huge images we create.

    """

    if "check_contrast" in kwargs:
        warnings.warn("ignoring check_contrast argument -- forcing to False")
    kwargs["check_contrast"] = False

    # We use scikit-image's vendored copy of tifffile directly rather than allow
    # scikit-image to optimistically use a separately-installed copy of tifffile
    # due to bugs and API inconsistencies in the latest pypi-hosted version:
    # * Use of "centimeter" for resolution units instead of "cm"
    # * A bug in writing single-tile planes -- issue #3 on GitHub
    # FIXME Once scikit-image un-vendors tifffile (#4235) AND tifffile fixes #3
    # we can remove this block and use `skimage.io.imsave` directly again. Or we
    # might just want to switch to tifffile.imsave.
    del kwargs["check_contrast"]
    import skimage.external.tifffile
    skimage.external.tifffile.imsave(fname, arr, **kwargs)
