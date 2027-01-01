# Licensed under a 3-clause BSD style license - see LICENSE.rst

import inspect
import warnings

import array_api_compat
import array_api_extra as xpx
import numpy as np
import pytest
from astropy import units as u
from astropy.nddata import (
    CCDData,
    InverseVariance,
    StdDevUncertainty,
    UnknownUncertainty,
    VarianceUncertainty,
)
from astropy.utils.exceptions import AstropyDeprecationWarning
from numpy import array as np_array
from numpy import zeros as np_zeros
from numpy.ma import array as np_ma_array
from numpy.ma import nomask as np_ma_nomask
from numpy.random import default_rng
from numpy.testing import assert_allclose

# Set up the array library to be used in tests
from ccdproc.conftest import testing_array_device as xp_device
from ccdproc.conftest import testing_array_library as xp
from ccdproc.core import (
    _to_numpy,
    background_deviation_box,
    background_deviation_filter,
    cosmicray_lacosmic,
    cosmicray_median,
)
from ccdproc.tests.pytest_fixtures import ccd_data as ccd_data_func

pytest.importorskip("astroscrappy", reason="astroscrappy not installed")

DATA_SCALE = 5.3
NCRAYS = 30


def count_true(mask):
    """
    Number of set entries of a boolean array, as a Python int.

    ``mask.sum()`` is not available: the array API has no methods on arrays
    beyond the operators, and ``xp.sum`` of a boolean array is not allowed
    either, hence the cast.
    """
    return int(xp.sum(xp.astype(mask, xp.int32)))


def add_cosmicrays(data, scale, threshold, ncrays=NCRAYS):
    size = data.shape[0]
    rng = default_rng(99)
    crrays = rng.integers(0, size, size=(ncrays, 2))
    # use (threshold + 15) below to make sure cosmic ray is well above the
    # threshold no matter what the random number generator returns
    # add_cosmicrays is highly sensitive to the seed
    # ideally threshold should be set so it is not sensitive to seed, but
    # this is not working right now
    crflux = np_array(10 * scale * rng.random(ncrays) + (threshold + 15) * scale)

    # Build the rays as a host-side overlay and blend it in with a single
    # ``where``. Element assignment is not in the array API (jax rejects it
    # outright), and copying ``data.data`` to numpy to do it there -- which
    # is what this used to do -- fails for a backend whose arrays are not on
    # the host, which is exactly the case the array-api-strict test run
    # stands in for.
    is_ray = np_zeros(data.data.shape, dtype=bool)
    ray_values = np_zeros(data.data.shape)
    for i in range(ncrays):
        y, x = crrays[i]
        is_ray[y, x] = True
        ray_values[y, x] = crflux[i]

    device = array_api_compat.device(data.data)
    data.data = xp.where(
        xp.asarray(is_ray, device=device),
        xp.asarray(ray_values, dtype=data.data.dtype, device=device),
        data.data,
    )
    return crrays


def test_cosmicray_lacosmic():
    ccd_data = ccd_data_func(data_scale=DATA_SCALE)
    threshold = 10
    add_cosmicrays(ccd_data, DATA_SCALE, threshold, ncrays=NCRAYS)
    _, crarr = cosmicray_lacosmic(ccd_data.data, sigclip=5.9)

    # check the number of cosmic rays detected
    # Note that to get this to succeed reliably meant tuning
    # both sigclip and the threshold
    assert count_true(crarr) == NCRAYS


def test_cosmicray_lacosmic_ccddata():
    ccd_data = ccd_data_func(data_scale=DATA_SCALE)
    threshold = 5
    add_cosmicrays(ccd_data, DATA_SCALE, threshold, ncrays=NCRAYS)
    noise = DATA_SCALE * xp.ones_like(ccd_data.data)

    ccd_data.uncertainty = StdDevUncertainty(noise)
    nccd_data = cosmicray_lacosmic(ccd_data, sigclip=5.9)

    # check the number of cosmic rays detected
    # Note that to get this to succeed reliably meant tuning
    # both sigclip and the threshold
    assert count_true(nccd_data.mask) == NCRAYS


def test_cosmicray_lacosmic_check_data():
    ccd_data = ccd_data_func(data_scale=DATA_SCALE)
    with pytest.raises(TypeError):
        noise = DATA_SCALE * xp.ones_like(ccd_data.data)
        cosmicray_lacosmic(10, noise)


@pytest.mark.parametrize("array_input", [True, False])
@pytest.mark.parametrize("gain_correct_data", [True, False])
def test_cosmicray_gain_correct(array_input, gain_correct_data):
    # Add regression check for #705 and for the new gain_correct
    # argument.
    # The issue is that cosmicray_lacosmic gain-corrects the
    # data and returns that gain corrected data. That is not the
    # intent...
    ccd_data = ccd_data_func(data_scale=DATA_SCALE)
    threshold = 5
    add_cosmicrays(ccd_data, DATA_SCALE, threshold, ncrays=NCRAYS)
    noise = DATA_SCALE * xp.ones_like(ccd_data.data)

    ccd_data.uncertainty = StdDevUncertainty(noise)
    # No units here on purpose.
    gain = 2.0

    if array_input:
        new_data, cr_mask = cosmicray_lacosmic(
            ccd_data.data, gain=gain, gain_apply=gain_correct_data
        )
    else:
        new_ccd = cosmicray_lacosmic(ccd_data, gain=gain, gain_apply=gain_correct_data)
        new_data = new_ccd.data
        cr_mask = new_ccd.mask

    # Turn the mask into array API compatible thing
    cr_mask = xp.asarray(cr_mask)
    # Fill masked locations with 0 since there is no simple relationship
    # between the original value and the corrected value.
    orig_data = xpx.at(ccd_data.data)[cr_mask].set(0.0)
    new_data = xpx.at(new_data)[cr_mask].set(0.0)

    if gain_correct_data:
        gain_for_test = gain
    else:
        gain_for_test = 1.0

    assert_allclose(_to_numpy(gain_for_test * orig_data), _to_numpy(new_data))


@pytest.mark.parametrize(
    ("uncertainty_type", "gain_power", "gain_apply", "expected_uncertainty_unit"),
    [
        pytest.param(
            StdDevUncertainty,
            1,
            True,
            u.electron,
            id="stddev-gain-applied",
        ),
        pytest.param(
            VarianceUncertainty,
            2,
            True,
            u.electron**2,
            id="variance-gain-applied",
        ),
        pytest.param(
            InverseVariance,
            -2,
            True,
            u.electron**-2,
            id="inverse-variance-gain-applied",
        ),
        pytest.param(
            StdDevUncertainty,
            1,
            False,
            u.adu,
            id="stddev-gain-disabled",
        ),
        pytest.param(
            VarianceUncertainty,
            2,
            False,
            u.adu**2,
            id="variance-gain-disabled",
        ),
        pytest.param(
            InverseVariance,
            -2,
            False,
            u.adu**-2,
            id="inverse-variance-gain-disabled",
        ),
    ],
)
def test_cosmicray_gain_correct_uncertainty(
    monkeypatch, uncertainty_type, gain_power, gain_apply, expected_uncertainty_unit
):
    ccd_data, result, original_data, original_uncertainty, original_uncertainty_unit = (
        _run_cosmicray_gain_correct_uncertainty(
            monkeypatch, uncertainty_type, gain_power, gain_apply
        )
    )

    gain = 2.0
    gain_factor = gain**gain_power if gain_apply else 1.0
    expected_unit = u.electron if gain_apply else u.adu

    assert type(result.uncertainty) is uncertainty_type
    assert result.unit == expected_unit
    assert result.uncertainty.unit == expected_uncertainty_unit
    assert_allclose(
        _to_numpy(result.data),
        _to_numpy((gain if gain_apply else 1.0) * original_data),
    )
    assert_allclose(
        _to_numpy(result.uncertainty.array),
        _to_numpy(gain_factor * original_uncertainty),
    )
    assert_allclose(_to_numpy(ccd_data.data), _to_numpy(original_data))
    assert_allclose(
        _to_numpy(ccd_data.uncertainty.array), _to_numpy(original_uncertainty)
    )
    assert ccd_data.unit == u.adu
    assert ccd_data.uncertainty.unit == original_uncertainty_unit


def _run_cosmicray_gain_correct_uncertainty(
    monkeypatch, uncertainty_type, gain_power, gain_apply
):
    def no_cosmics(data, **_kwargs):
        # astroscrappy is handed, and returns, numpy arrays; the stand-in
        # must do the same or it would not exercise the conversion back to
        # the caller's namespace.
        return np.zeros_like(data, dtype=bool), data

    monkeypatch.setattr("astroscrappy.detect_cosmics", no_cosmics)

    ccd_data = ccd_data_func(data_scale=DATA_SCALE)
    uncertainty = DATA_SCALE**gain_power * xp.ones_like(ccd_data.data)
    ccd_data.uncertainty = uncertainty_type(uncertainty)
    original_data = xp.asarray(ccd_data.data, copy=True)
    original_uncertainty = xp.asarray(ccd_data.uncertainty.array, copy=True)
    original_uncertainty_unit = ccd_data.uncertainty.unit
    gain = 2.0

    result = cosmicray_lacosmic(ccd_data, gain=gain, gain_apply=gain_apply)

    return (
        ccd_data,
        result,
        original_data,
        original_uncertainty,
        original_uncertainty_unit,
    )


@pytest.mark.parametrize(
    ("uncertainty_type", "gain_power", "gain_apply"),
    [
        (StdDevUncertainty, 1, True),
        (VarianceUncertainty, 2, True),
        (InverseVariance, -2, True),
        (StdDevUncertainty, 1, False),
        (VarianceUncertainty, 2, False),
        (InverseVariance, -2, False),
    ],
)
def test_cosmicray_gain_correct_uncertainty_namespace(
    monkeypatch, uncertainty_type, gain_power, gain_apply
):
    _, result, _, _, _ = _run_cosmicray_gain_correct_uncertainty(
        monkeypatch, uncertainty_type, gain_power, gain_apply
    )

    assert array_api_compat.array_namespace(result.uncertainty.array) is xp


def test_cosmicray_lacosmic_accepts_quantity_gain():
    ccd_data = ccd_data_func(data_scale=DATA_SCALE)
    threshold = 5
    add_cosmicrays(ccd_data, DATA_SCALE, threshold, ncrays=NCRAYS)
    noise = DATA_SCALE * xp.ones_like(ccd_data.data)

    ccd_data.uncertainty = StdDevUncertainty(noise)
    # The units below are the point of the test
    gain = 2.0 * u.electron / u.adu

    _ = cosmicray_lacosmic(ccd_data, gain=gain, gain_apply=True)


def test_cosmicray_lacosmic_accepts_quantity_readnoise():
    ccd_data = ccd_data_func(data_scale=DATA_SCALE)
    threshold = 5
    add_cosmicrays(ccd_data, DATA_SCALE, threshold, ncrays=NCRAYS)
    noise = DATA_SCALE * xp.ones_like(ccd_data.data)

    ccd_data.uncertainty = StdDevUncertainty(noise)
    gain = 2.0 * u.electron / u.adu
    # The units below are the point of this test
    readnoise = 6.5 * u.electron
    _ = cosmicray_lacosmic(ccd_data, gain=gain, gain_apply=True, readnoise=readnoise)


def test_cosmicray_lacosmic_detects_inconsistent_units():
    # This is intended to detect cases like a ccd with units
    # of adu, a readnoise in electrons and a gain in adu / electron.
    # That is not internally inconsistent.
    ccd_data = ccd_data_func(data_scale=DATA_SCALE)
    ccd_data.unit = "adu"
    threshold = 5
    add_cosmicrays(ccd_data, DATA_SCALE, threshold, ncrays=NCRAYS)
    noise = DATA_SCALE * xp.ones_like(ccd_data.data)

    ccd_data.uncertainty = StdDevUncertainty(noise)
    readnoise = 6.5 * u.electron

    # The units below are deliberately incorrect.
    gain = 2.0 * u.adu / u.electron
    with pytest.raises(ValueError) as e:
        cosmicray_lacosmic(ccd_data, gain=gain, gain_apply=True, readnoise=readnoise)
    assert "Inconsistent units" in str(e.value)


def test_cosmicray_lacosmic_warns_on_ccd_in_electrons():
    # Check that an input ccd in electrons raises a warning.
    ccd_data = ccd_data_func(data_scale=DATA_SCALE)
    # The unit below is important for the test; this unit on
    # input is supposed to raise an error.
    ccd_data.unit = u.electron
    threshold = 5
    add_cosmicrays(ccd_data, DATA_SCALE, threshold, ncrays=NCRAYS)
    noise = DATA_SCALE * xp.ones_like(ccd_data.data)

    ccd_data.uncertainty = StdDevUncertainty(noise)
    # No units here on purpose.
    gain = 2.0
    # Don't really need to set this (6.5 is the default value) but want to
    # make lack of units explicit.
    readnoise = 6.5
    with pytest.warns(UserWarning, match="Image unit is electron"):
        cosmicray_lacosmic(ccd_data, gain=gain, gain_apply=True, readnoise=readnoise)


def test_cosmicray_lacosmic_electron_warning_points_at_caller():
    """
    The warning about an image in electrons with a gain other than 1 is
    attributed to the line that called ``cosmicray_lacosmic``.

    Notes
    -----
    ``cosmicray_lacosmic`` is wrapped by astropy's
    ``deprecated_renamed_argument``, so the fixed ``stacklevel=2`` this
    warning used to have pointed at astropy's decorator module instead of
    at the user's code. Pinning ``lineno`` as well as ``filename`` catches
    a drift of one frame that still lands in this file.
    """
    ccd_data = ccd_data_func(data_scale=DATA_SCALE)
    ccd_data.unit = u.electron
    with pytest.warns(UserWarning) as record:
        call_line = inspect.currentframe().f_lineno + 1
        cosmicray_lacosmic(ccd_data, gain=2.0, gain_apply=True)

    electron_warnings = [
        w for w in record if "Image unit is electron" in str(w.message)
    ]
    assert len(electron_warnings) == 1
    assert electron_warnings[0].filename == __file__
    assert electron_warnings[0].lineno == call_line


# The values for inbkg and invar are DELIBERATELY BAD. They are supposed to be
# arrays, so if detect_cosmics is called with these bad values a ValueError
# will be raised, which we can check for.
@pytest.mark.parametrize(
    "new_args", [dict(inbkg=5), dict(invar=5), dict(inbkg=5, invar=5)]
)
def test_cosmicray_lacosmic_invar_inbkg(new_args):
    # This IS NOT TESTING FUNCTIONALITY it is simply testing
    # that calling with the new keyword arguments to astroscrappy
    # 1.1.0 raises no error.
    ccd_data = ccd_data_func(data_scale=DATA_SCALE)
    threshold = 5
    add_cosmicrays(ccd_data, DATA_SCALE, threshold, ncrays=NCRAYS)
    noise = DATA_SCALE * xp.ones_like(ccd_data.data)

    ccd_data.uncertainty = StdDevUncertainty(noise)

    with pytest.raises(TypeError):
        cosmicray_lacosmic(ccd_data, sigclip=5.9, **new_args)


def test_cosmicray_lacosmic_float64_invar():
    """
    A float64 ``invar`` finds the cosmic rays instead of making astroscrappy
    raise.

    Notes
    -----
    A variance image built with NumPy defaults is float64. astroscrappy
    works in float32 and does not convert ``invar`` itself, so it raised a
    ``ValueError`` about the item size of the buffer.
    """
    ccd_data = ccd_data_func(data_scale=DATA_SCALE)
    add_cosmicrays(ccd_data, DATA_SCALE, threshold=10, ncrays=NCRAYS)
    # The data are near zero, so their variance is the read noise squared.
    readnoise = 6.5
    invar = xp.full(ccd_data.shape, readnoise**2, dtype=xp.float64, device=xp_device)

    result = cosmicray_lacosmic(ccd_data, sigclip=5.9, readnoise=readnoise, invar=invar)

    assert count_true(result.mask) == NCRAYS


def test_cosmicray_median_check_data():
    with pytest.raises(TypeError):
        ndata, crarr = cosmicray_median(10, thresh=5, mbox=11, error_image=DATA_SCALE)


def test_cosmicray_median():
    ccd_data = ccd_data_func(data_scale=DATA_SCALE)
    threshold = 5
    add_cosmicrays(ccd_data, DATA_SCALE, threshold, ncrays=NCRAYS)
    ndata, crarr = cosmicray_median(
        ccd_data.data, thresh=5, mbox=11, error_image=DATA_SCALE
    )

    # check the number of cosmic rays detected
    assert count_true(crarr) == NCRAYS


def test_cosmicray_median_ccddata():
    ccd_data = ccd_data_func(data_scale=DATA_SCALE)
    threshold = 5
    add_cosmicrays(ccd_data, DATA_SCALE, threshold, ncrays=NCRAYS)

    ccd_data.uncertainty = StdDevUncertainty(ccd_data.data * 0.0 + DATA_SCALE)
    nccd = cosmicray_median(ccd_data, thresh=5, mbox=11, error_image=None)

    # check the number of cosmic rays detected
    assert count_true(nccd.mask) == NCRAYS


@pytest.mark.parametrize(
    "error_image", [DATA_SCALE, np.float64(DATA_SCALE), None], ids=repr
)
def test_cosmicray_median_ccddata_scalar_or_none_error_image(error_image):
    # Regression test for #1030: a scalar error_image, or None on a CCDData
    # without an uncertainty, used to fail the CCDData branch's shape check
    # although the same values work for a bare array.
    ccd_data = ccd_data_func(data_scale=DATA_SCALE)
    add_cosmicrays(ccd_data, DATA_SCALE, 5, ncrays=NCRAYS)
    assert ccd_data.uncertainty is None

    nccd = cosmicray_median(ccd_data, thresh=5, mbox=11, error_image=error_image)
    _, crarr = cosmicray_median(
        ccd_data.data, thresh=5, mbox=11, error_image=error_image
    )

    assert count_true(nccd.mask) == NCRAYS
    assert bool(xp.all(nccd.mask == crarr))


def test_cosmicray_median_ccddata_error_image_wrong_shape():
    """
    An array ``error_image`` that does not match the image shape raises.
    """
    ccd_data = ccd_data_func(data_scale=DATA_SCALE)
    error_image = xp.ones((3, 3), device=xp_device)
    with pytest.raises(ValueError, match="not the same shape"):
        cosmicray_median(ccd_data, thresh=5, mbox=11, error_image=error_image)


def _data_with_cosmic_rays():
    """
    Image data with ``NCRAYS`` cosmic rays that ``cosmicray_median`` finds
    with ``thresh=5, mbox=11`` and an error of ``DATA_SCALE``.
    """
    ccd_data = ccd_data_func(data_scale=DATA_SCALE)
    add_cosmicrays(ccd_data, DATA_SCALE, 5, ncrays=NCRAYS)
    return ccd_data.data


def test_cosmicray_median_keeps_unknown_uncertainty():
    """
    ``cosmicray_median`` accepts an image with an ``UnknownUncertainty`` and
    returns it unchanged.

    Notes
    -----
    Only the uncertainty's array is used, as the error image, so its type
    does not matter. This guards against copying the image through
    ``_wrap_ccddata_for_array_api``, which wraps the uncertainty for
    array-API arithmetic, knows only the three variance-like uncertainty
    types, and raises ``TypeError: Unsupported uncertainty type`` for any
    other.
    """
    data = _data_with_cosmic_rays()
    noise = DATA_SCALE * xp.ones_like(data)
    ccd = CCDData(data, unit=u.adu, uncertainty=UnknownUncertainty(noise))

    nccd = cosmicray_median(ccd, thresh=5, mbox=11)

    assert isinstance(nccd.uncertainty, UnknownUncertainty)
    assert count_true(nccd.mask) == NCRAYS


@pytest.mark.parametrize("dtype", ["=f8", ">f8"])
def test_cosmicray_median_numpy_uncertainty(dtype):
    """
    An uncertainty that is a NumPy array is used as the error image whatever
    the array library of the data, and is returned unchanged.

    Notes
    -----
    Arrays read from a FITS file are big-endian, hence ``>f8``.
    """
    data = _data_with_cosmic_rays()
    noise = np.full(data.shape, DATA_SCALE, dtype=dtype)
    ccd = CCDData(data, unit=u.adu, uncertainty=StdDevUncertainty(noise))

    nccd = cosmicray_median(ccd, thresh=5, mbox=11)

    assert count_true(nccd.mask) == NCRAYS
    assert isinstance(nccd.uncertainty.array, np.ndarray)
    np.testing.assert_array_equal(nccd.uncertainty.array, noise)


def test_cosmicray_median_keeps_uncertainty_unit():
    """
    The uncertainty of the result keeps its own unit when that differs from
    the data's.

    Notes
    -----
    This guards against copying the image through the array-API wrapper
    and back. ``_unwrap_ccddata_for_array_api`` rebuilds the uncertainty
    from its array, which gives it the unit of the data, so mJy data with an
    uncertainty of 1 Jy would come back with an uncertainty of 1 mJy, a
    thousand times too small.
    """
    data = _data_with_cosmic_rays()
    noise = DATA_SCALE * xp.ones_like(data)
    ccd = CCDData(data, unit=u.mJy, uncertainty=StdDevUncertainty(noise, unit=u.Jy))

    nccd = cosmicray_median(ccd, thresh=5, mbox=11)

    assert nccd.uncertainty.unit == u.Jy
    np.testing.assert_array_equal(_to_numpy(nccd.uncertainty.array), _to_numpy(noise))


class _MyCCDData(CCDData):
    """
    A user's subclass of ``CCDData``, for checking that it is kept.
    """


def test_cosmicray_median_keeps_ccddata_subclass():
    """
    ``cosmicray_median`` returns an image of the same class as its input.

    Notes
    -----
    ``ccd.copy()`` keeps the class. This guards against copying the image
    through the array-API wrapper instead, since
    ``_unwrap_ccddata_for_array_api`` returns a plain ``CCDData``.
    """
    data = _data_with_cosmic_rays()
    noise = DATA_SCALE * xp.ones_like(data)
    ccd = _MyCCDData(data, unit=u.adu, uncertainty=StdDevUncertainty(noise))

    nccd = cosmicray_median(ccd, thresh=5, mbox=11)

    assert type(nccd) is _MyCCDData


@pytest.mark.parametrize("masked", ["none", "some", "all"])
def test_cosmicray_median_masked(masked):
    # Regression test for #932: an input mask used to be silently ignored.
    # "none": a masked array with nomask behaves like a plain array.
    # "some": mask a subset of the injected cosmic rays; those must NOT be
    #         flagged while the rest are.
    # "all":  nothing is flagged, and no warning (e.g. 0/0) is emitted.
    ccd_data = ccd_data_func(data_scale=DATA_SCALE)
    crrays = add_cosmicrays(ccd_data, DATA_SCALE, 5, ncrays=NCRAYS)
    # A numpy.ma.MaskedArray is what is under test, so the image has to
    # reach the host; _to_numpy is the sanctioned way to get it there, and
    # unlike np.array it also works for a backend on a non-default device.
    np_data = _to_numpy(ccd_data.data)
    np_mask = np_zeros(np_data.shape, dtype=bool)
    if masked == "some":
        for y, x in crrays[: NCRAYS // 3]:
            np_mask[y, x] = True
    elif masked == "all":
        np_mask[:] = True

    data = np_ma_array(np_data, mask=np_mask if masked != "none" else np_ma_nomask)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ndata, crarr = cosmicray_median(data, thresh=5, mbox=11, error_image=DATA_SCALE)

    crarr = _to_numpy(crarr)
    # no masked pixel is flagged, every unmasked cosmic ray is, nothing else is
    assert not crarr[np_mask].any()
    for y, x in crrays:
        assert crarr[y, x] == (not np_mask[y, x])
    assert crarr.sum() == sum(not np_mask[y, x] for y, x in crrays)
    # masked pixels are returned unchanged
    assert_allclose(_to_numpy(ndata)[np_mask], np_data[np_mask])


def _masked_column_image(seed=1, sigma=1.0):
    """
    A flat noise image with a masked, saturated column and two cosmic rays:
    one well away from the column and one immediately next to it.
    """
    rng = default_rng(seed=seed)
    np_data = rng.normal(loc=100.0, scale=sigma, size=(60, 60))
    np_mask = np_zeros(np_data.shape, dtype=bool)
    np_mask[:, 30] = True
    np_data[np_mask] = 65535.0
    crays = [(10, 10), (40, 31)]
    for y, x in crays:
        np_data[y, x] = 100.0 + 20 * sigma
    return np_data, np_mask, crays


# (The CCDData branch takes its error image from the uncertainty.)
@pytest.mark.parametrize(
    "kind,error_image",
    [
        ("masked_array", 1.0),
        ("masked_array", None),
        ("ccddata", None),
    ],
)
def test_cosmicray_median_masked_column(kind, error_image):
    # Masked pixels are never flagged, not even by the gbox growth step,
    # whether growth would start from a masked pixel (the saturated column
    # has an enormous residual) or spread into one from the cosmic ray next
    # to the column. With rbox > 0 the cosmic rays are replaced while masked
    # pixels are returned unchanged. With error_image=None on a masked array
    # the noise is estimated from the unmasked pixels only; if the saturated
    # column were included nothing would be detected. For a CCDData the
    # mask is forwarded to the detection and the output mask is the union of
    # the input mask and the (grown) cosmic rays.
    np_data, np_mask, crays = _masked_column_image()
    if kind == "masked_array":
        ccd = np_ma_array(np_data, mask=np_mask)
    else:
        ccd = CCDData(
            xp.asarray(np_data, device=xp_device),
            unit="adu",
            mask=np_mask,
            uncertainty=StdDevUncertainty(
                xp.ones_like(xp.asarray(np_data, device=xp_device))
            ),
        )
    result = cosmicray_median(
        ccd, thresh=5, mbox=11, gbox=3, rbox=5, error_image=error_image
    )
    if kind == "masked_array":
        ndata, crarr = result
    else:
        out_mask = _to_numpy(result.mask)
        assert out_mask[np_mask].all()
        ndata, crarr = result.data, out_mask & ~np_mask
    crarr = _to_numpy(crarr)
    ndata = _to_numpy(ndata)

    assert not crarr[np_mask].any()
    for y, x in crays:
        assert crarr[y, x]
    # growth happened around the cosmic rays (3x3 minus the masked column)
    assert crarr.sum() == 9 + 6
    assert_allclose(ndata[np_mask], np_data[np_mask])
    for y, x in crays:
        assert abs(ndata[y, x] - 100.0) < 5


def test_cosmicray_median_background_None():
    ccd_data = ccd_data_func(data_scale=DATA_SCALE)
    threshold = 5
    add_cosmicrays(ccd_data, DATA_SCALE, threshold, ncrays=NCRAYS)
    data, crarr = cosmicray_median(ccd_data.data, thresh=5, mbox=11, error_image=None)

    # check the number of cosmic rays detected
    assert count_true(crarr) == NCRAYS


def test_cosmicray_median_gbox():
    ccd_data = ccd_data_func(data_scale=DATA_SCALE)
    scale = DATA_SCALE  # yuck. Maybe use pytest.parametrize?
    threshold = 5
    add_cosmicrays(ccd_data, scale, threshold, ncrays=NCRAYS)
    error = ccd_data.data * 0.0 + DATA_SCALE
    data, crarr = cosmicray_median(
        ccd_data.data, error_image=error, thresh=5, mbox=11, rbox=0, gbox=5
    )
    assert count_true(crarr) > NCRAYS
    # The deviation of the pixels the growth step did *not* flag: a masked
    # array is not part of the array API, so select with the mask instead.
    assert abs(float(xp.std(data[~crarr])) - scale) < 0.1


def test_cosmicray_median_rbox():
    ccd_data = ccd_data_func(data_scale=DATA_SCALE)
    scale = DATA_SCALE  # yuck. Maybe use pytest.parametrize?
    threshold = 5
    add_cosmicrays(ccd_data, scale, threshold, ncrays=NCRAYS)
    error = ccd_data.data * 0.0 + DATA_SCALE
    data, crarr = cosmicray_median(
        ccd_data.data, error_image=error, thresh=5, mbox=11, rbox=21, gbox=5
    )
    assert float(xp.mean(data[crarr])) < float(xp.mean(ccd_data.data[crarr]))
    assert count_true(crarr) > NCRAYS


def test_cosmicray_median_integer_input_gives_a_floating_result():
    """
    An integer frame is cleaned, and comes back in a floating dtype on
    every array library.

    Notes
    -----
    Raw CCD frames out of a FITS file are commonly int16 or uint16, so this
    is the ordinary case rather than an edge one. The median filter
    promotes integer input off numpy where ``scipy.ndimage`` preserves it,
    which used to leave ``data - marr`` mixing an integer with a float:
    numpy returned int16, dask float64 and array-api-strict raised
    ``int16 and float64 cannot be type promoted together``. ``rbox`` is
    non-zero here because the replacement step is the second place the two
    kinds met.
    """
    rng = default_rng(seed=4242)
    frame = rng.normal(loc=1000.0, scale=DATA_SCALE, size=(40, 40))
    frame[10, 10] = frame[25, 31] = 3000.0
    data = xp.asarray(np.asarray(frame, dtype=np.int16), device=xp_device)

    cleaned, crarr = cosmicray_median(data, thresh=5, mbox=5, rbox=5, gbox=0)

    assert xp.isdtype(cleaned.dtype, "real floating")
    assert xp.isdtype(crarr.dtype, "bool")
    assert count_true(crarr) >= 2
    # The replacement really happened: the flagged pixels are no longer the
    # spikes they were.
    assert float(xp.max(cleaned)) < 3000.0


def test_cosmicray_median_background_deviation():
    ccd_data = ccd_data_func(data_scale=DATA_SCALE)
    with pytest.raises(TypeError):
        cosmicray_median(ccd_data.data, thresh=5, mbox=11, error_image="blank")


def test_background_deviation_box():
    scale = 5.3
    cd = xp.asarray(default_rng(seed=123).normal(loc=0, size=(100, 100), scale=scale))
    bd = background_deviation_box(cd, 25)
    assert abs(float(xp.mean(bd)) - scale) < 0.10


def test_background_deviation_box_per_box_values():
    # Regression test for #963: the per-box deviation must actually be
    # written into the result. A pure-mean check passes even if every box is
    # silently left at the global standard deviation.
    rng = default_rng(seed=123)
    left = rng.normal(loc=0, size=(100, 50), scale=1.0)
    right = rng.normal(loc=0, size=(100, 50), scale=10.0)
    cd = xp.asarray(np.hstack([left, right]))
    bd = background_deviation_box(cd, 50)
    global_std = float(xp.std(cd))
    left_val = float(bd[25, 25])
    right_val = float(bd[25, 75])
    # The sample standard deviation of a 50x50 box scatters by roughly
    # sigma / sqrt(2 * 2500) ~ 0.014 * sigma, so with a fixed seed these
    # bounds are comfortably above the noise while still far tighter than the
    # gap to the global standard deviation (~7).
    assert abs(left_val - 1.0) < 0.05
    assert abs(right_val - 10.0) < 0.5
    assert left_val != right_val
    assert abs(left_val - global_std) > 1.0
    assert abs(right_val - global_std) > 1.0
    # every pixel within a box shares that box's value. setbox clamps the
    # upper edge to len - 1, so the last row and column of the image are never
    # filled (they keep the global standard deviation) and are deliberately
    # excluded from the comparison.
    assert bool(xp.all(bd[:50, :50] == bd[0, 0]))
    assert bool(xp.all(bd[:50, 50:99] == bd[0, 50]))


def test_background_deviation_box_fail():
    scale = 5.3
    cd = xp.asarray(default_rng(seed=123).normal(loc=0, size=(100, 100), scale=scale))
    with pytest.raises(ValueError):
        background_deviation_box(cd, 0.5)


def test_background_deviation_filter():
    scale = 5.3
    cd = xp.asarray(default_rng(seed=123).normal(loc=0, size=(100, 100), scale=scale))
    bd = background_deviation_filter(cd, 25)
    # xp.mean rather than bd.mean(): the array API has no mean method, and
    # the deviation now comes back in the caller's namespace rather than as
    # the numpy array scipy.ndimage used to hand back.
    assert abs(float(xp.mean(bd)) - scale) < 0.10


def test_background_deviation_filter_fail():
    scale = 5.3
    cd = xp.asarray(default_rng(seed=123).normal(loc=0, size=(100, 100), scale=scale))
    with pytest.raises(ValueError):
        background_deviation_filter(cd, 0.5)


# This test can be removed in ccdproc 3.0 when support for old
# astroscrappy is removed.
def test_cosmicray_lacosmic_pssl_deprecation_warning():
    ccd_data = ccd_data_func(data_scale=DATA_SCALE)
    with pytest.warns(AstropyDeprecationWarning):
        cosmicray_lacosmic(ccd_data, pssl=1.0)


def test_cosmicray_lacosmic_pssl_and_inbkg_fails():
    ccd_data = ccd_data_func(data_scale=DATA_SCALE)
    with pytest.raises(ValueError) as err:
        # An error should be raised if both pssl and inbkg are provided
        with pytest.warns(AstropyDeprecationWarning):
            # The deprecation warning is expected and should be captured
            cosmicray_lacosmic(ccd_data, pssl=3, inbkg=ccd_data.data)

    assert "pssl and inbkg" in str(err)


def test_cosmicray_lacosmic_pssl_does_not_fail():
    # This test is a copy/paste of test_cosmicray_lacosmic_ccddata
    # except with pssl=0.0001 as an argument. Subtracting nearly zero from
    # the background should have no effect. The test is really
    # to make sure that passing in pssl does not lead to an error
    # since the new interface does not include pssl.
    ccd_data = ccd_data_func(data_scale=DATA_SCALE)
    threshold = 5
    add_cosmicrays(ccd_data, DATA_SCALE, threshold, ncrays=NCRAYS)
    noise = DATA_SCALE * xp.ones_like(ccd_data.data)
    ccd_data.uncertainty = StdDevUncertainty(noise)
    with pytest.warns(AstropyDeprecationWarning):
        # The deprecation warning is expected and should be captured
        nccd_data = cosmicray_lacosmic(ccd_data, sigclip=5.9, pssl=0.0001)

    # check the number of cosmic rays detected
    # Note that to get this to succeed reliably meant tuning
    # both sigclip and the threshold
    assert count_true(nccd_data.mask) == NCRAYS


@pytest.mark.parametrize("array_input", [True, False])
def test_cosmicray_lacosmic_float_pssl_on_integer_data(monkeypatch, array_input):
    """
    A fractional ``pssl`` on integer data works on every array library, for
    both a ``CCDData`` and a bare array, and is added before astroscrappy
    runs and taken back out after.

    Notes
    -----
    Raw frames are integer, so this is the ordinary way to use ``pssl``.
    The offset used to be added in the caller's namespace, which
    array-api-strict refuses for an integer array and a Python float. The
    stand-in for astroscrappy records what it was handed, so that the test
    can check the offset really reached it.
    """
    handed_to_astroscrappy = []

    def no_cosmics(data, **_kwargs):
        handed_to_astroscrappy.append(data)
        return np.zeros_like(data, dtype=bool), data

    monkeypatch.setattr("astroscrappy.detect_cosmics", no_cosmics)

    frame = default_rng(seed=1).integers(90, 110, size=(20, 20), dtype=np.int64)
    data = xp.asarray(frame, device=xp_device)
    ccd = data if array_input else CCDData(data, unit=u.adu)

    with pytest.warns(AstropyDeprecationWarning):
        result = cosmicray_lacosmic(ccd, pssl=0.5)

    cleaned = result[0] if array_input else result.data
    assert_allclose(handed_to_astroscrappy[0], frame + 0.5)
    assert_allclose(_to_numpy(cleaned), frame)


@pytest.mark.parametrize("array_input", [True, False])
def test_cosmicray_lacosmic_integer_pssl_on_uint16_data(monkeypatch, array_input):
    """
    An integer ``pssl`` added to unsigned 16-bit data near the top of its
    range gives the right sum instead of wrapping around.

    Notes
    -----
    Raw frames are often ``uint16``, and a sky level is naturally given as
    an integer number of ADU. Under NumPy's promotion rules a ``uint16``
    array plus a Python int stays ``uint16``, so a pixel at 65530 plus a
    ``pssl`` of 100 used to reach astroscrappy as 94. The offset is now
    converted to a Python float first, which promotes the data to floating
    point.
    """
    handed_to_astroscrappy = []

    def no_cosmics(data, **_kwargs):
        handed_to_astroscrappy.append(data)
        return np.zeros_like(data, dtype=bool), data

    monkeypatch.setattr("astroscrappy.detect_cosmics", no_cosmics)

    frame = default_rng(seed=1).integers(
        65400, 65535, size=(20, 20), dtype=np.uint16, endpoint=True
    )
    data = xp.asarray(frame, device=xp_device)
    ccd = data if array_input else CCDData(data, unit=u.adu)

    with pytest.warns(AstropyDeprecationWarning):
        result = cosmicray_lacosmic(ccd, pssl=100)

    cleaned = result[0] if array_input else result.data
    assert_allclose(handed_to_astroscrappy[0], frame.astype(np.float64) + 100)
    assert_allclose(_to_numpy(cleaned), frame)


@pytest.mark.parametrize("array_input", [True, False])
def test_cosmicray_lacosmic_integer_pssl_on_uint16_data_real_astroscrappy(
    array_input,
):
    """
    An integer ``pssl`` on ``uint16`` data near the top of its range flags
    nothing in a smooth frame with no cosmic rays, and leaves the data
    unchanged.

    Notes
    -----
    This is the end-to-end companion of
    ``test_cosmicray_lacosmic_integer_pssl_on_uint16_data``, which checks
    exactly what reaches ``detect_cosmics`` through a stand-in. Here the
    real astroscrappy runs, to show what the wrap-around did to a user:
    pixels that wrapped from near 65535 to near 0 looked like sharp
    features, so a frame with no cosmic rays came back with pixels flagged
    and "cleaned" to values tens of thousands of ADU away from the input.
    """
    y, x = np.mgrid[0:50, 0:50]
    frame = np.round(65400 + 135 * (x + y) / 98).astype(np.uint16)
    data = xp.asarray(frame, device=xp_device)
    ccd = data if array_input else CCDData(data, unit=u.adu)

    with pytest.warns(AstropyDeprecationWarning):
        result = cosmicray_lacosmic(ccd, pssl=100)

    cleaned, crmask = result if array_input else (result.data, result.mask)
    assert count_true(crmask) == 0
    assert_allclose(_to_numpy(cleaned), frame)


@pytest.mark.parametrize("array_input", [True, False])
def test_cosmicray_lacosmic_numpy_scalar_pssl(monkeypatch, array_input):
    """
    A NumPy scalar ``pssl`` works on every array library, for both a
    ``CCDData`` and a bare array.

    Notes
    -----
    A sky level computed from a ``float32`` frame, for instance with
    ``np.median``, is a ``np.float32`` scalar. array-api-strict refuses a
    NumPy scalar as an operand, so taking the offset back out of the
    cleaned data used to raise a ``TypeError``, after astroscrappy had
    already run.
    """

    def no_cosmics(data, **_kwargs):
        return np.zeros_like(data, dtype=bool), data

    monkeypatch.setattr("astroscrappy.detect_cosmics", no_cosmics)

    frame = default_rng(seed=1).normal(100, 5, size=(20, 20)).astype(np.float32)
    data = xp.asarray(frame, device=xp_device)
    ccd = data if array_input else CCDData(data, unit=u.adu)

    with pytest.warns(AstropyDeprecationWarning):
        result = cosmicray_lacosmic(ccd, pssl=np.float32(12.5))

    cleaned = result[0] if array_input else result.data
    assert_allclose(_to_numpy(cleaned), frame, rtol=1e-6)


@pytest.mark.parametrize("array_input", [True, False])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_cosmicray_lacosmic_keeps_floating_dtype(dtype, array_input):
    """
    Floating data comes back from ``cosmicray_lacosmic`` in its own dtype,
    for both a ``CCDData`` and a bare array (#1023).

    Notes
    -----
    astroscrappy always returns float32, and its result used to be returned
    as it was, so float64 data came back as float32.
    """
    ccd_data = ccd_data_func(data_scale=DATA_SCALE, data_mean=1000.0, dtype=dtype)
    add_cosmicrays(ccd_data, DATA_SCALE, threshold=10, ncrays=NCRAYS)
    ccd = ccd_data.data if array_input else ccd_data

    result = cosmicray_lacosmic(ccd, sigclip=5.9, gain=2.0)

    cleaned = result[0] if array_input else result.data
    assert cleaned.dtype == getattr(xp, dtype)


@pytest.mark.parametrize("gain", [1.0, 2.0])
@pytest.mark.parametrize("dtype", ["uint16", "int32"])
def test_cosmicray_lacosmic_integer_input_gives_float32(dtype, gain):
    """
    Integer data comes back from ``cosmicray_lacosmic`` as float32, whatever
    the integer type and whatever the gain.

    Notes
    -----
    float32 is the only dtype astroscrappy provides. This was settled in
    #1023: floating input keeps its dtype, but integer input is not
    promoted to float64 just to match other ccdproc functions. The integer
    types are the ones NumPy promotes differently with float32 (uint16
    gives float32, int32 gives float64), so a result left to type promotion
    would differ between them. In 2.5.1 a gain other than 1 promoted the
    result to float64 by accident, through a NumPy float64 scalar; the
    ``gain`` parametrization pins that it no longer does.
    """
    ccd_data = ccd_data_func(data_scale=DATA_SCALE, data_mean=1000.0, dtype=dtype)
    add_cosmicrays(ccd_data, DATA_SCALE, threshold=10, ncrays=NCRAYS)

    result = cosmicray_lacosmic(ccd_data, sigclip=5.9, gain=gain)

    assert result.data.dtype == xp.float32


@pytest.mark.parametrize(
    "dtype",
    [
        "float32",
        "float64",
        "uint16",
    ],
)
def test_cosmicray_lacosmic_gain_apply_keeps_uncertainty_dtype(dtype):
    """
    With ``gain_apply=True`` the uncertainty keeps its own dtype, whatever
    the dtype of the data (#1023).

    Notes
    -----
    The uncertainty is multiplied by the gain, which used to be made a
    float64 array, so a float32 uncertainty came back as float64 on every
    backend except JAX. The gain now has the uncertainty's dtype.
    """
    ccd_data = ccd_data_func(
        data_size=40, data_scale=DATA_SCALE, data_mean=1000.0, dtype=dtype
    )
    ccd_data.uncertainty = StdDevUncertainty(
        xp.full(ccd_data.shape, DATA_SCALE, dtype=xp.float32, device=xp_device)
    )

    result = cosmicray_lacosmic(
        ccd_data, gain=2.0 * u.electron / u.adu, gain_apply=True
    )

    assert result.uncertainty.array.dtype == xp.float32


def test_cosmicray_median_mask_shape_mismatch():
    # CCDData and MaskedArray validate the mask shape themselves, so exercise
    # the shared helper directly.
    from ccdproc.core import _cosmicray_median_array

    np_data = default_rng(seed=4).normal(size=(20, 20))
    # Use the compat namespace, as the public function does: plain numpy < 2
    # has no ``bool`` attribute.
    np_xp = array_api_compat.array_namespace(np_data)

    with pytest.raises(ValueError, match="mask is not the same shape"):
        _cosmicray_median_array(
            np_data, np_zeros((10, 20), dtype=bool), 1.0, 5, 11, 0, 0, np_xp
        )
