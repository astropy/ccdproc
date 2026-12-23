# Licensed under a 3-clause BSD style license - see LICENSE.rst

import types
import warnings

import array_api_compat
import array_api_extra as xpx
import astropy
import astropy.units as u
import pytest
from astropy.io import fits
from astropy.modeling import models
from astropy.nddata import (
    CCDData,
    InverseVariance,
    StdDevUncertainty,
    VarianceUncertainty,
)
from astropy.stats import mad_std, median_absolute_deviation
from astropy.units.quantity import Quantity
from astropy.utils.exceptions import AstropyUserWarning
from astropy.wcs import WCS
from numpy import array as np_array
from numpy import asarray as np_asarray
from numpy import float32 as np_float32
from numpy import mgrid as np_mgrid
from numpy import nan as np_nan
from numpy import nan_to_num as np_nan_to_num
from numpy import ones as np_ones
from numpy import random as np_random
from numpy import zeros as np_zeros

from ccdproc.conftest import testing_array_device as xp_device
from ccdproc.conftest import testing_array_library as xp
from ccdproc.core import (
    Keyword,
    _mad_fallback,
    _median_fallback,
    block_average,
    block_reduce,
    block_replicate,
    ccd_process,
    cosmicray_lacosmic,
    cosmicray_median,
    create_deviation,
    flat_correct,
    gain_correct,
    sigma_func,
    subtract_bias,
    subtract_dark,
    subtract_overscan,
    transform_image,
    trim_image,
    wcs_project,
)
from ccdproc.tests.pytest_fixtures import ccd_data as ccd_data_func
from ccdproc.tests.pytest_fixtures import wcs_for_testing

RNG = np_random.default_rng

# import dask.array as da
# import numpy
# data = numpy.arange(100_000).reshape(200, 500)
# a = da.from_array(data, chunks=(100, 100))

# np = array_api_compat.array_namespace(a)


# Test creating deviation
# Success expected if u_image * u_gain = u_readnoise
@pytest.mark.parametrize(
    "u_image,u_gain,u_readnoise,expect_success",
    [
        (u.electron, None, u.electron, True),
        (u.electron, u.electron, u.electron, False),
        (u.adu, u.electron / u.adu, u.electron, True),
        (u.electron, None, u.dimensionless_unscaled, False),
        (u.electron, u.dimensionless_unscaled, u.electron, True),
        (u.adu, u.dimensionless_unscaled, u.electron, False),
        (u.adu, u.photon / u.adu, u.electron, False),
    ],
)
def test_create_deviation(u_image, u_gain, u_readnoise, expect_success):
    ccd_data = ccd_data_func(data_size=10, data_mean=100)
    ccd_data.unit = u_image
    if u_gain is not None:
        gain = 2.0 * u_gain
    else:
        gain = None
    readnoise = 5 * u_readnoise
    if expect_success:
        ccd_var = create_deviation(ccd_data, gain=gain, readnoise=readnoise)
        assert ccd_var.uncertainty.array.shape == (10, 10)
        assert ccd_var.uncertainty.array.size == 100
        assert xp.isdtype(ccd_var.uncertainty.array.dtype, "real floating")
        if gain is not None:
            expected_var = xp.sqrt(2 * ccd_data.data + 5**2) / 2
        else:
            expected_var = xp.sqrt(ccd_data.data + 5**2)
        assert xp.all(xpx.isclose(ccd_var.uncertainty.array, expected_var))
        assert ccd_var.unit == ccd_data.unit
        # Uncertainty should *not* have any units -- does it?
        with pytest.raises(AttributeError):
            ccd_var.uncertainty.array.unit  # noqa B018 useless expression
    else:
        with pytest.raises(u.UnitsError):
            ccd_var = create_deviation(ccd_data, gain=gain, readnoise=readnoise)


def test_create_deviation_from_negative():
    ccd_data = ccd_data_func(data_mean=0, data_scale=10)
    ccd_data.unit = u.electron
    readnoise = 5 * u.electron
    ccd_var = create_deviation(
        ccd_data, gain=None, readnoise=readnoise, disregard_nan=False
    )
    assert xp.all(xpx.isclose(ccd_data.data < 0, xp.isnan(ccd_var.uncertainty.array)))


def test_create_deviation_from_negative_2():
    ccd_data = ccd_data_func(data_mean=0, data_scale=10)
    ccd_data.unit = u.electron
    readnoise = 5 * u.electron
    ccd_var = create_deviation(
        ccd_data, gain=None, readnoise=readnoise, disregard_nan=True
    )
    mask = ccd_data.data < 0
    # Set the variance to zero where the data is negative
    # In-place replacement of values does not work in some array
    # libraries.
    ccd_data.data = ccd_data.data * xp.astype(~mask, ccd_data.data.dtype)
    expected_var = xp.sqrt(ccd_data.data + float(readnoise.value) ** 2)
    assert xp.all(xpx.isclose(ccd_var.uncertainty.array, expected_var))


def test_create_deviation_keywords_must_have_unit():
    ccd_data = ccd_data_func()
    # Gain must have units if provided
    with pytest.raises(TypeError):
        create_deviation(ccd_data, gain=3)
    # Readnoise must have units
    with pytest.raises(TypeError):
        create_deviation(ccd_data, readnoise=5)
    # Readnoise must be provided
    with pytest.raises(ValueError):
        create_deviation(ccd_data)


# Tests for overscan
@pytest.mark.parametrize("data_rectangle", [False, True])
@pytest.mark.parametrize(
    "median,transpose",
    [
        (False, False),
        (False, True),
        (True, False),
    ],
)
def test_subtract_overscan(median, transpose, data_rectangle):
    ccd_data = ccd_data_func()
    xp = array_api_compat.array_namespace(ccd_data.data)
    # Make data non-square if desired
    if data_rectangle:
        ccd_data.data = ccd_data.data[:, :-30]

    # Create the overscan region
    oscan = 300.0
    oscan_region = (slice(None), slice(0, 10))  # Indices 0 through 9
    fits_section = "[1:10, :]"
    science_region = (slice(None), slice(10, None))

    overscan_axis = 1
    if transpose:
        # Put overscan in first axis, not second, a test for #70
        oscan_region = oscan_region[::-1]
        fits_section = "[:, 1:10]"
        science_region = science_region[::-1]
        overscan_axis = 0

    # Since some array libraries do not support in-place operations, we
    # work on the science and overscan regions separately.
    science_data = xp.asarray(ccd_data.data[science_region], copy=True)
    overscan_data = 0 * xp.asarray(ccd_data.data[oscan_region], copy=True) + oscan

    # Add a fake sky background so the "science" part of the image has a
    # different average than the "overscan" part.
    sky = 10.0
    original_mean = xp.mean(science_data)
    science_data = science_data + oscan + sky

    # Reconstruct the full image
    ccd_data.data = xp.concat([overscan_data, science_data], axis=overscan_axis)
    # Test once using the overscan argument to specify the overscan region
    ccd_data_overscan = subtract_overscan(
        ccd_data,
        overscan=ccd_data[oscan_region],
        overscan_axis=overscan_axis,
        median=median,
        model=None,
    )
    # Is the mean of the "science" region the sum of sky and the mean the
    # "science" section had before backgrounds were added?
    assert xp.all(
        xpx.isclose(
            xp.mean(ccd_data_overscan.data[science_region]),
            sky + original_mean,
            rtol=1e-6,
        )
    )
    # Is the overscan region zero?
    assert xp.all(ccd_data_overscan.data[oscan_region] == 0)

    # Now do what should be the same subtraction, with the overscan specified
    # with the fits_section
    ccd_data_fits_section = subtract_overscan(
        ccd_data,
        overscan_axis=overscan_axis,
        fits_section=fits_section,
        median=median,
        model=None,
    )
    # Is the mean of the "science" region the sum of sky and the mean the
    # "science" section had before backgrounds were added?
    assert xp.all(
        xpx.isclose(
            xp.mean(ccd_data_fits_section.data[science_region]),
            sky + original_mean,
            rtol=1e-6,
        )
    )
    # Is the overscan region zero?
    assert xp.all(ccd_data_fits_section.data[oscan_region] == 0)

    # Do both ways of subtracting overscan give exactly the same result?
    assert xp.all(
        xpx.isclose(
            ccd_data_overscan.data[science_region],
            ccd_data_fits_section.data[science_region],
        )
    )

    # Set overscan_axis to None, and let the routine figure out the axis.
    # This should lead to the same results as before.
    ccd_data_overscan_auto = subtract_overscan(
        ccd_data,
        overscan_axis=None,
        overscan=ccd_data[oscan_region],
        median=median,
        model=None,
    )
    assert xp.all(
        xpx.isclose(
            xp.mean(ccd_data_overscan_auto.data[science_region]),
            sky + original_mean,
            rtol=1e-6,
        )
    )
    # Use overscan_axis=None with a FITS section
    ccd_data_fits_section_overscan_auto = subtract_overscan(
        ccd_data,
        overscan_axis=None,
        fits_section=fits_section,
        median=median,
        model=None,
    )
    assert xp.all(
        xpx.isclose(
            xp.mean(ccd_data_fits_section_overscan_auto.data[science_region]),
            sky + original_mean,
            rtol=1e-6,
        )
    )
    # Overscan_axis should be 1 for a square overscan region
    # This test only works for a non-square data region, but the
    # default has the wrong axis.
    if data_rectangle:
        ccd_data.data = ccd_data.data.T
        oscan_region = (slice(None), slice(0, -30))
        science_region = (slice(None), slice(-30, None))
        ccd_data_square_overscan_auto = subtract_overscan(
            ccd_data,
            overscan_axis=None,
            overscan=ccd_data[oscan_region],
            median=median,
            model=None,
        )
        ccd_data_square = subtract_overscan(
            ccd_data,
            overscan_axis=1,
            overscan=ccd_data[oscan_region],
            median=median,
            model=None,
        )
        assert xp.all(
            xpx.isclose(ccd_data_square_overscan_auto.data, ccd_data_square.data)
        )


# A more substantial test of overscan modeling
@pytest.mark.parametrize("transpose", [True, False])
def test_subtract_overscan_model(transpose):
    ccd_data = ccd_data_func()
    # Create the overscan region
    size = ccd_data.shape[0]

    oscan_region = (slice(None), slice(0, 10))
    science_region = (slice(None), slice(10, None))

    mgrid_scan = (
        xp.asarray(np_mgrid[0:size, 0:size], dtype=xp.float64, device=xp_device) / 10.0
        + 300.0
    )
    yscan, xscan = mgrid_scan[0, ...], mgrid_scan[1, ...]

    if transpose:
        oscan_region = oscan_region[::-1]
        science_region = science_region[::-1]
        scan = xscan
        overscan_axis = 0
    else:
        overscan_axis = 1
        scan = yscan

    original_mean = xp.mean(ccd_data.data[science_region])

    science_data = xp.asarray(ccd_data.data[science_region], copy=True)
    # Set any existing overscan to zero. Overscan is stored for the entire
    # image, so we need to do this before we add the new overscan.
    overscan_data = 0 * xp.asarray(ccd_data.data[oscan_region], copy=True)
    # Reconstruct the full image
    ccd_data.data = xp.concat([overscan_data, science_data], axis=overscan_axis) + scan

    ccd_data = subtract_overscan(
        ccd_data,
        overscan=ccd_data[oscan_region],
        overscan_axis=overscan_axis,
        median=False,
        model=models.Polynomial1D(2),
    )
    assert xp.all(
        xpx.isclose(xp.mean(ccd_data.data[science_region]), original_mean, atol=1e-5)
    )
    # Set the overscan_axis explicitly to None, and let the routine
    # figure it out.
    ccd_data = subtract_overscan(
        ccd_data,
        overscan=ccd_data[oscan_region],
        overscan_axis=None,
        median=False,
        model=models.Polynomial1D(2),
    )
    assert xp.all(
        xpx.isclose(xp.mean(ccd_data.data[science_region]), original_mean, atol=1e-5)
    )


def test_subtract_overscan_fails():
    ccd_data = ccd_data_func()
    # Do we get an error if the *image* is neither CCDData nor an array?
    with pytest.raises(TypeError):
        subtract_overscan(3, xp.zeros((5, 5)))
    # Do we get an error if the *overscan* is not an image or an array?
    with pytest.raises(TypeError):
        subtract_overscan(xp.zeros((10, 10)), 3, median=False, model=None)
    # Do we get an error if we specify both overscan and fits_section?
    with pytest.raises(TypeError):
        subtract_overscan(ccd_data, overscan=ccd_data[0:10, ...], fits_section="[1:10]")
    # Do we raise an error if we specify neither overscan nor fits_section?
    with pytest.raises(TypeError):
        subtract_overscan(ccd_data)
    # Does a fits_section which is not a string raise an error?
    with pytest.raises(TypeError):
        subtract_overscan(ccd_data, fits_section=5)
    # Do we raise an error if the input is a plain array?
    with pytest.raises(TypeError):
        subtract_overscan(xp.zeros((10, 10)), fits_section="[1:10]")


def test_median_fallback_without_native_median():
    # The except branch of _median_fallback only runs naturally on namespaces
    # with no ``median`` (array-api-strict is the only such backend in CI, and
    # it does not report coverage), so hide the native function behind a proxy
    # namespace that otherwise delegates to the backend under test.
    class _NamespaceWithoutMedian(types.ModuleType):
        def __getattr__(self, name):
            if name == "median":
                raise AttributeError(name)
            return getattr(xp, name)

    proxy = _NamespaceWithoutMedian("xp_without_median")
    data = xp.asarray(np_array([[1.0, 2.0, 4.0], [3.0, 5.0, 6.0]]), device=xp_device)

    result = _median_fallback(data, 0, xp=proxy)

    expected = xp.asarray(np_array([2.0, 3.5, 5.0]), device=xp_device)
    assert xp.all(xpx.isclose(result, expected))


_MAD_RNG = np_random.default_rng(929)
_MAD_3D = _MAD_RNG.normal(size=(5, 4, 3))
_MAD_3D[[0, 1, 2, 4], [1, 2, 0, 3], [0, 2, 1, 1]] = np_nan  # scattered NaNs

_MAD_CASES = [
    # axis=None (background_deviation_box), an int (median_combine), a tuple
    # with a negative, unsorted entry, and every axis.
    *[(_MAD_3D, axis) for axis in (None, 0, (-1, 0), (0, 1, 2))],
    (np_array([[1, 4], [2, 3], [5, 6], [4, 1]]), 0),  # int -> default float
    (np_array([[1.0, 2.0, 3.0], [4.0, 5.0, 7.0]], dtype=np_float32), 1),  # float32 kept
]


# _mad_fallback agrees with astropy.stats.median_absolute_deviation on every
# backend for each axis form sigma_func's callers use, and handles dtype
# like the _nanfuncs medians (int promoted, float32 kept). This is a
# differential check against astropy over the axis forms, not a coverage
# device.
#
# The reference gets a tuple axis with its negative entries normalised:
# astropy's bottleneck dispatch (astropy.stats.nanfunctions.
# _move_tuple_axes_last) transposes with the tuple as given and raises
# on a negative entry. The fallback still receives the tuple as written.
@pytest.mark.filterwarnings("ignore:All-NaN slice encountered:RuntimeWarning")
@pytest.mark.parametrize("ignore_nan", [False, True])
@pytest.mark.parametrize(("data", "axis"), _MAD_CASES)
def test_mad_fallback_matches_astropy(data, axis, ignore_nan):
    reference_axis = axis
    if isinstance(axis, tuple):
        reference_axis = tuple(ax % data.ndim for ax in axis)
    expected_np = np_asarray(
        median_absolute_deviation(data, axis=reference_axis, ignore_nan=ignore_nan)
    )
    expected = xp.asarray(expected_np, device=xp_device)

    result = _mad_fallback(xp.asarray(data, device=xp_device), axis, ignore_nan)

    assert result.shape == expected.shape
    assert result.dtype == expected.dtype
    assert xp.all(xpx.isclose(result, expected, equal_nan=True))


def test_mad_fallback_bad_axis_propagates():
    """
    ``_mad_fallback`` delegates axis validation to ``_nanfuncs._setup``
    (via ``nanmad``) and lets its error out unchanged; the full grid of
    bad axis forms, messages included, lives in
    ``test_nanfuncs.py::test_bad_axis``.
    """
    data = xp.asarray(_MAD_3D, device=xp_device)
    with pytest.raises(ValueError, match="repeated axis"):
        _mad_fallback(data, (0, 0), True)


# The except branch of _mad_fallback's med() only runs naturally on
# namespaces without a native nanmedian/median (array-api-strict is the only
# such backend in CI, and it does not report coverage), so hide the native
# functions behind a proxy namespace that otherwise delegates to the backend
# under test, as test_median_fallback_without_native_median does.
@pytest.mark.parametrize("ignore_nan", [False, True])
def test_mad_fallback_without_native_medians(ignore_nan):
    class _NamespaceWithoutMedians(types.ModuleType):
        def __getattr__(self, name):
            if name in ("median", "nanmedian"):
                raise AttributeError(name)
            return getattr(xp, name)

    proxy = _NamespaceWithoutMedians("xp_without_medians")
    data = xp.asarray(_MAD_3D, device=xp_device)

    result = _mad_fallback(data, 0, ignore_nan, xp=proxy)

    expected = _mad_fallback(data, 0, ignore_nan)
    assert xp.all(xpx.isclose(result, expected, equal_nan=True))


@pytest.mark.parametrize("ignore_nan", [False, True])
def test_median_and_mad_fallback_ignore_untrusted_namespace_medians(ignore_nan):
    """Unverified namespaces exposing median/nanmedian must still use spec fallbacks."""

    class _UntrustedMedianNamespace(types.ModuleType):
        def median(self, *_args, **_kwargs):
            raise AssertionError("untrusted median should not be called")

        def nanmedian(self, *_args, **_kwargs):
            raise AssertionError("untrusted nanmedian should not be called")

        def __getattr__(self, name):
            return getattr(xp, name)

    proxy = _UntrustedMedianNamespace("untrusted_median_ns")

    even_data = xp.asarray(
        np_array(
            [[1.0, 2.0, 4.0], [3.0, 5.0, 6.0], [7.0, 8.0, 10.0], [9.0, 11.0, 12.0]]
        ),
        device=xp_device,
    )
    med_result = _median_fallback(even_data, 0, xp=proxy)
    med_expected = xp.asarray(np_array([5.0, 6.5, 8.0]), device=xp_device)
    assert xp.all(xpx.isclose(med_result, med_expected))

    mad_data = xp.asarray(_MAD_3D, device=xp_device)
    mad_result = _mad_fallback(mad_data, 0, ignore_nan, xp=proxy)
    mad_expected = _mad_fallback(mad_data, 0, ignore_nan)
    assert xp.all(xpx.isclose(mad_result, mad_expected, equal_nan=True))


# The public entry point matches astropy.stats.mad_std, stays in the
# input's namespace and device, and for axis=None gives a 0-d result that
# converts to float (what background_deviation_box relies on).
@pytest.mark.parametrize("force_fallback", [False, True])
@pytest.mark.parametrize(
    ("data", "axis", "ignore_nan"),
    [
        pytest.param(np_nan_to_num(_MAD_3D), None, False, id="all-no_nan"),
        pytest.param(_MAD_3D, 0, True, id="axis0-ignore_nan"),
        pytest.param(_MAD_3D, (0, 1), True, id="axes01-ignore_nan"),
    ],
)
def test_sigma_func_matches_mad_std(
    data, axis, ignore_nan, force_fallback, monkeypatch
):
    if force_fallback:
        # On numpy sigma_func hands the data to astropy directly; every
        # other backend already takes the fallback branch, and none of them
        # reports coverage, so make numpy take it too.
        monkeypatch.setattr(array_api_compat, "is_numpy_namespace", lambda _xp: False)

    expected_np = np_asarray(mad_std(data, axis=axis, ignore_nan=ignore_nan))
    expected = xp.asarray(expected_np, device=xp_device)

    arr = xp.asarray(data, device=xp_device)
    result = sigma_func(arr, axis=axis, ignore_nan=ignore_nan)

    assert result.shape == expected.shape
    assert xp.all(xpx.isclose(result, expected, equal_nan=True))
    assert array_api_compat.array_namespace(result) is array_api_compat.array_namespace(
        arr
    )
    if xp_device is not None:
        assert array_api_compat.device(result) == xp_device
    if axis is None:
        # background_deviation_box relies on the 0-d result converting to float.
        assert result.shape == ()
        assert float(result) == pytest.approx(float(expected_np))


# Masked CCDData pixels are excluded on every backend by the same mask->NaN
# substitution in sigma_func (which forces ignore_nan on); an all-masked
# slice gives NaN, not 0.0. The ignore mark: the NaN-filled data reach
# numpy.nanmedian, which warns on the entirely masked column and on the
# all-masked input.
@pytest.mark.filterwarnings("ignore:All-NaN slice encountered:RuntimeWarning")
@pytest.mark.parametrize(
    ("axis", "ignore_nan", "all_masked"),
    [
        # axis=0 with ignore_nan=True is the form median_combine uses.
        pytest.param(0, True, False, id="axis0"),
        pytest.param(None, False, False, id="axis-none"),
        pytest.param(None, False, True, id="all-masked-axis-none"),
    ],
)
def test_sigma_func_ccddata_mask_is_honored(axis, ignore_nan, all_masked):
    ccd = ccd_data_func()
    if all_masked:
        mask_np = np_ones(ccd.shape, dtype=bool)
    else:
        mask_np = RNG(929).random(ccd.shape) > 0.7
        mask_np[:, 3] = True  # an entirely masked column gives NaN along axis 0
    mask = xp.asarray(mask_np, device=xp_device)
    # TODO: Set .mask instead of ._mask when CCDData is array-api compliant
    ccd._mask = mask
    nan = xp.asarray(np_nan, dtype=ccd.data.dtype, device=xp_device)
    nanned = xp.where(mask, nan, ccd.data)

    expected = sigma_func(nanned, axis=axis, ignore_nan=True)
    result = sigma_func(ccd, axis=axis, ignore_nan=ignore_nan)
    assert result.shape == expected.shape
    assert xp.all(xpx.isclose(result, expected, equal_nan=True))
    if all_masked:
        assert bool(xp.isnan(result))


def test_trim_image_fits_section_requires_string():
    ccd_data = ccd_data_func()
    with pytest.raises(TypeError):
        trim_image(ccd_data, fits_section=5)


@pytest.mark.parametrize("mask_data, uncertainty", [(False, False), (True, True)])
def test_trim_image_fits_section(mask_data, uncertainty):
    ccd_data = ccd_data_func(data_size=50)
    if mask_data:
        # TODO: Set .mask instead of ._mask when CCData is array-api compliant
        ccd_data._mask = xp.zeros_like(ccd_data.data)
    if uncertainty:
        err = RNG().normal(size=ccd_data.shape)
        ccd_data.uncertainty = StdDevUncertainty(err)

    trimmed = trim_image(ccd_data, fits_section="[20:40,:]")
    # FITS reverse order, bounds are inclusive and starting index is 1-based
    assert trimmed.shape == (50, 21)
    assert xp.all(xpx.isclose(trimmed.data, ccd_data.data[:, 19:40]))
    if mask_data:
        assert trimmed.shape == trimmed.mask.shape
    if uncertainty:
        assert trimmed.shape == trimmed.uncertainty.array.shape


def test_trim_image_no_section():
    ccd_data = ccd_data_func(data_size=50)
    trimmed = trim_image(ccd_data[:, 19:40])
    assert trimmed.shape == (50, 21)
    assert xp.all(xpx.isclose(trimmed.data, ccd_data.data[:, 19:40]))


def test_trim_with_wcs_alters_wcs():
    ccd_data = ccd_data_func()
    # WCS construction example pulled form astropy.wcs docs
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = xp.asarray(ccd_data.shape, dtype=xp.float64) / 2
    wcs.wcs.cdelt = xp.asarray([-0.066667, 0.066667])
    wcs.wcs.crval = [0, -90]
    wcs.wcs.ctype = ["RA---AIR", "DEC--AIR"]
    wcs.wcs.set_pv([(2, 1, 45.0)])
    ccd_wcs = CCDData(ccd_data, wcs=wcs)
    # The trim below should subtract 10 from the 2nd element of crpix.
    # (Second element because the FITS convention for index ordering is
    #  opposite that of python)
    trimmed = trim_image(ccd_wcs[10:, :])
    assert trimmed.wcs.wcs.crpix[1] == wcs.wcs.crpix[1] - 10


def test_subtract_bias():
    ccd_data = ccd_data_func()
    data_avg = xp.mean(ccd_data.data)
    bias_level = 5.0
    ccd_data.data = ccd_data.data + bias_level
    ccd_data.header["key"] = "value"
    master_bias_array = xp.zeros_like(ccd_data.data) + bias_level
    master_bias = CCDData(master_bias_array, unit=ccd_data.unit)
    no_bias = subtract_bias(ccd_data, master_bias, add_keyword=None)
    # Does the data we are left with have the correct average?
    assert xp.all(xpx.isclose(xp.mean(no_bias.data), data_avg))
    # With logging turned off, metadata should not change
    assert no_bias.header == ccd_data.header
    del no_bias.header["key"]
    assert "key" in ccd_data.header
    assert no_bias.header is not ccd_data.header


def test_subtract_bias_fails():
    ccd_data = ccd_data_func(data_size=50)
    # Should fail if shapes don't match
    bias = CCDData(xp.asarray([200, 200]), unit=u.adu)
    with pytest.raises(ValueError):
        subtract_bias(ccd_data, bias)
    # Should fail because units don't match
    bias = CCDData(xp.zeros_like(ccd_data.data), unit=u.meter)
    with pytest.raises(u.UnitsError):
        subtract_bias(ccd_data, bias)


@pytest.mark.parametrize("scale", [True, False])
def test_subtract_dark_keeps_float32_dtype(scale):
    # Regression test for #1013: scaling a float32 dark promoted the result
    # to float64, while scale=False kept float32.
    data = ccd_data_func()
    data = CCDData(xp.astype(data.data, xp.float32), unit=u.adu)
    master_dark = CCDData(xp.zeros_like(data.data) + 1.7, unit=u.adu)
    data.header["exposure"] = 30.0
    master_dark.header["exposure"] = 10.0
    dark_sub = subtract_dark(
        data,
        master_dark,
        exposure_time="exposure",
        exposure_unit=u.second,
        scale=scale,
        add_keyword=None,
    )
    assert dark_sub.data.dtype == xp.float32


@pytest.mark.parametrize("exposure_keyword", [True, False])
@pytest.mark.parametrize("explicit_times", [True, False])
@pytest.mark.parametrize("scale", [True, False])
def test_subtract_dark(explicit_times, scale, exposure_keyword):
    ccd_data = ccd_data_func()
    exptime = 30.0
    exptime_key = "exposure"
    exposure_unit = u.second
    dark_level = 1.7
    master_dark_data = xp.zeros_like(ccd_data.data) + dark_level
    master_dark = CCDData(master_dark_data, unit=u.adu)
    master_dark.header[exptime_key] = 2 * exptime
    dark_exptime = master_dark.header[exptime_key]
    ccd_data.header[exptime_key] = exptime
    dark_exposure_unit = exposure_unit
    if explicit_times:
        # Test case when units of dark and data exposures are different
        dark_exposure_unit = u.minute
        dark_sub = subtract_dark(
            ccd_data,
            master_dark,
            dark_exposure=dark_exptime * dark_exposure_unit,
            data_exposure=exptime * exposure_unit,
            scale=scale,
            add_keyword=None,
        )
    elif exposure_keyword:
        key = Keyword(exptime_key, unit=u.second)
        dark_sub = subtract_dark(
            ccd_data, master_dark, exposure_time=key, scale=scale, add_keyword=None
        )
    else:
        dark_sub = subtract_dark(
            ccd_data,
            master_dark,
            exposure_time=exptime_key,
            exposure_unit=u.second,
            scale=scale,
            add_keyword=None,
        )

    dark_scale = 1.0
    if scale:
        dark_scale = float(
            (exptime / dark_exptime) * (exposure_unit / dark_exposure_unit)
        )

    assert xp.all(
        xpx.isclose(ccd_data.data - dark_scale * dark_level, dark_sub.data, rtol=1e-6)
    )
    # Headers should have the same content...do they?
    assert dark_sub.header == ccd_data.header
    # But the headers should not be the same object -- a copy was made
    assert dark_sub.header is not ccd_data.header


# Test that exposure time info is not needed/used when dark scaling is disabled
def test_subtract_dark_without_exposure_times():
    ccd_data = ccd_data_func()
    master = CCDData(xp.ones_like(ccd_data.data), unit=ccd_data.unit)

    result = subtract_dark(ccd_data, master, add_keyword=None)
    assert xp.all(xpx.isclose(result.data, ccd_data.data - master.data))

    result = subtract_dark(
        ccd_data, master, exposure_time="missing", scale=False, add_keyword=None
    )
    assert xp.all(xpx.isclose(result.data, ccd_data.data - master.data))


def test_subtract_dark_fails():
    ccd_data = ccd_data_func()
    # None of these tests check a result so the content of the master
    # can be anything.
    ccd_data.header["exptime"] = 30.0
    master = ccd_data.copy()

    # Do we fail if we give one of dark_exposure, data_exposure but not both?
    with pytest.raises(TypeError):
        subtract_dark(ccd_data, master, dark_exposure=30 * u.second, scale=True)
    with pytest.raises(TypeError):
        subtract_dark(ccd_data, master, data_exposure=30 * u.second, scale=True)

    # Do we fail if we supply dark_exposure and data_exposure and exposure_time
    with pytest.raises(TypeError):
        subtract_dark(
            ccd_data,
            master,
            dark_exposure=10 * u.second,
            data_exposure=10 * u.second,
            exposure_time="exptime",
            scale=True,
        )

    # Fail if we supply none of the exposure-related arguments?
    with pytest.raises(TypeError):
        subtract_dark(ccd_data, master, scale=True)

    # Fail if we supply exposure time but not a unit?
    with pytest.raises(TypeError):
        subtract_dark(ccd_data, master, exposure_time="exptime", scale=True)

    # Fail if ccd_data or master are not CCDData objects?
    with pytest.raises(TypeError):
        subtract_dark(ccd_data.data, master, exposure_time="exptime")
    with pytest.raises(TypeError):
        subtract_dark(ccd_data, master.data, exposure_time="exptime")

    # Fail if units do not match...

    # ...when there is no scaling?
    master = CCDData(ccd_data)
    master.unit = u.meter

    with pytest.raises(u.UnitsError) as e:
        subtract_dark(ccd_data, master, exposure_time="exptime", exposure_unit=u.second)
    assert "uncalibrated image" in str(e.value)

    # Fail when the arrays are not the same size
    with pytest.raises(ValueError):
        small_master = CCDData(ccd_data)
        small_master.data = xp.zeros((1, 1))
        subtract_dark(ccd_data, small_master)


@pytest.mark.backend_xfail(
    "array-api-strict",
    reason="astropy's arithmetic mixin builds the Quantity with "
    "``data << unit``, and array-api-strict rejects the astropy unit "
    "operand (astropy is not array-API aware, see #936)",
)
def test_unit_mismatch_behaves_as_expected():
    ccd_data = ccd_data_func()
    """
    Test to alert us to any changes in how errors are raised in astropy when units
    do not match.
    """
    bad_unit = ccd_data.copy()
    bad_unit.unit = u.meter

    if astropy.__version__.startswith("1.0"):
        expected_error = ValueError
        expected_message = "operand units"
    else:
        expected_error = u.UnitConversionError
        # Make this an empty string, which always matches. In this case
        # we are really only checking by the type of error raised.
        expected_message = ""

    # Did we raise the right error?
    with pytest.raises(expected_error) as e:
        ccd_data.subtract(bad_unit)

    # Was the error message as expected?
    assert expected_message in str(e.value)


# Test for flat correction
def test_flat_correct():
    ccd_data = ccd_data_func(data_scale=10)
    # Add metadata to header for a test below...
    ccd_data.header["my_key"] = 42
    size = ccd_data.shape[0]
    # create the flat, with some scatter
    data = 2 * RNG().normal(loc=1.0, scale=0.05, size=(size, size))
    flat = CCDData(
        xp.asarray(data, device=xp_device),
        meta=fits.header.Header(),
        unit=ccd_data.unit,
    )
    flat_data = flat_correct(ccd_data, flat, add_keyword=None)

    # Check that the flat was normalized
    # Should be the case that flat * flat_data = ccd_data * flat.data.mean
    # if the normalization was done correctly.
    assert xp.all(
        xpx.isclose(
            xp.mean(flat_data.data * flat.data),
            xp.mean(ccd_data.data) * xp.mean(flat.data),
            rtol=1e-6,
        )
    )

    assert xp.all(
        xpx.isclose(
            ccd_data.data / flat_data.data,
            flat.data / xp.mean(flat.data),
            rtol=1e-6,
        )
    )

    # Check that metadata is unchanged (since logging is turned off)
    assert flat_data.header == ccd_data.header


def test_flat_correct_masked_flat_with_immutable_array():
    ccd_values = [[8.0, 8.0], [8.0, 8.0]]
    flat_values = [[2.0, 0.0], [4.0, 8.0]]
    mask_values = [[False, True], [False, False]]
    ccd_data = CCDData(xp.asarray(ccd_values, device=xp_device), unit="adu")
    flat = CCDData(xp.asarray(flat_values, device=xp_device), unit="adu")
    flat._mask = xp.asarray(mask_values, device=xp_device)

    ccd_before = xp.asarray(ccd_values, device=xp_device)
    flat_before = xp.asarray(flat_values, device=xp_device)
    mask_before = xp.asarray(mask_values, device=xp_device)

    result = flat_correct(ccd_data, flat, norm_value=1, add_keyword=None)

    expected_data = xp.asarray([[4.0, 8.0], [2.0, 1.0]], device=xp_device)
    assert xp.all(xpx.isclose(result.data, expected_data))
    assert xp.all(result.mask == mask_before)
    assert xp.all(ccd_data.data == ccd_before)
    assert xp.all(flat.data == flat_before)
    assert xp.all(flat.mask == mask_before)


# Test for flat correction with min_value
def test_flat_correct_min_value():
    ccd_data = ccd_data_func()
    size = ccd_data.shape[0]

    # Create the flat
    data = 2 * RNG().normal(loc=1.0, scale=0.05, size=(size, size))
    flat = CCDData(
        xp.asarray(data, device=xp_device),
        meta=fits.header.Header(),
        unit=ccd_data.unit,
    )
    flat_orig_data = xp.asarray(data, device=xp_device, copy=True)
    min_value = 2.1  # Should replace some, but not all, values
    flat_corrected_data = flat_correct(ccd_data, flat, min_value=min_value)
    flat_with_min = flat.copy()
    flat_with_min.data = xpx.at(flat_with_min.data)[flat_with_min.data < min_value].set(
        min_value
    )

    # Check that the flat was normalized. The asserts below, which look a
    # little odd, are correctly testing that
    #    flat_corrected_data = ccd_data / (flat_with_min / mean(flat_with_min))
    # This first one is just comparing two numbers, so use pytest.approx...
    # ...actually, not. pytest.approx converts its argument to numpy, whcih
    # raises an error in cupy.
    assert xpx.isclose(
        xp.mean(flat_corrected_data.data * flat_with_min.data),
        xp.mean(ccd_data.data) * xp.mean(flat_with_min.data),
        rtol=1e-6,
    )

    assert xp.all(
        xpx.isclose(
            ccd_data.data / flat_corrected_data.data,
            flat_with_min.data / xp.mean(flat_with_min.data),
            rtol=1e-6,
        )
    )

    # Test that flat is not modified.
    assert xp.all(flat_orig_data == flat.data)
    assert flat_orig_data is not flat.data


def test_flat_correct_norm_value():
    ccd_data = ccd_data_func(data_scale=10)
    # Test flat correction with mean value that is different than
    # the mean of the flat frame.

    # Create the flat, with some scatter
    # Note that mean value of flat is set below and is different than
    # the mean of the flat data.
    flat_mean = 5.0
    data = RNG().normal(loc=1.0, scale=0.05, size=ccd_data.shape)
    flat = CCDData(
        xp.asarray(data, device=xp_device), meta=fits.Header(), unit=ccd_data.unit
    )
    flat_data = flat_correct(ccd_data, flat, add_keyword=None, norm_value=flat_mean)

    # Check that the flat was normalized
    # Should be the case that flat * flat_data = ccd_data * flat_mean
    # if the normalization was done correctly.
    assert xp.all(
        xpx.isclose(
            xp.mean(flat_data.data * flat.data),
            xp.mean(ccd_data.data) * flat_mean,
            rtol=1e-6,
        )
    )
    assert xp.all(
        xpx.isclose(ccd_data.data / flat_data.data, flat.data / flat_mean, rtol=1e-6)
    )


def test_flat_correct_norm_value_bad_value():
    """
    ``flat_correct`` raises ``ValueError`` for a ``norm_value`` that is not
    positive.

    Dividing by a zero or negative normalisation would give a meaningless
    flat-corrected image, so it must be rejected rather than applied. The
    flat is built in the image's array library and on its device, as a real
    flat would be: otherwise the mixed-input check would raise first and
    the ``norm_value`` check would go untested.
    """
    ccd_data = ccd_data_func()

    # Create the flat, with some scatter
    data = RNG().normal(loc=1.0, scale=0.05, size=ccd_data.shape)
    flat = CCDData(
        xp.asarray(data, device=xp_device), meta=fits.Header(), unit=ccd_data.unit
    )
    with pytest.raises(ValueError) as e:
        flat_correct(ccd_data, flat, add_keyword=None, norm_value=-7)
    assert "norm_value must be" in str(e.value)


# Test for deviation and for flat correction
def test_flat_correct_deviation():
    ccd_data = ccd_data_func(data_scale=10, data_mean=300)
    size = ccd_data.shape[0]
    ccd_data.unit = u.electron
    ccd_data = create_deviation(ccd_data, readnoise=5 * u.electron)
    # Create the flat
    data = 2 * xp.ones((size, size), device=xp_device)
    flat = CCDData(data, meta=fits.header.Header(), unit=ccd_data.unit)
    flat = create_deviation(flat, readnoise=0.5 * u.electron)
    ccd_data = flat_correct(ccd_data, flat)


# Test the uncertainty on the data after flat correction
def test_flat_correct_data_uncertainty():
    # Regression test for #345
    dat = CCDData(
        xp.ones([100, 100]),
        unit="adu",
        uncertainty=StdDevUncertainty(xp.ones([100, 100])),
    )
    # Note flat is set to 10, error, if present, is set to one.
    flat = CCDData(10 * xp.ones([100, 100]), unit="adu")
    res = flat_correct(dat, flat)
    assert xp.all(res.data == dat.data)
    assert xp.all(res.uncertainty.array == dat.uncertainty.array)


# Tests for gain correction
def test_gain_correct():
    ccd_data = ccd_data_func()
    init_data = ccd_data.data
    gain_data = gain_correct(ccd_data, gain=3, add_keyword=None)
    assert xp.all(xpx.isclose(gain_data.data, 3 * init_data))
    assert ccd_data.meta == gain_data.meta


def test_gain_correct_quantity():
    ccd_data = ccd_data_func()
    init_data = ccd_data.data
    g = Quantity(3, u.electron / u.adu)
    ccd_data = gain_correct(ccd_data, gain=g)

    assert xp.all(xpx.isclose(ccd_data.data, 3 * init_data))
    assert ccd_data.unit == u.electron


# Test transform is ccd
def test_transform_isccd():
    with pytest.raises(TypeError):
        transform_image(1, 1)


# Test function is callable
def test_transform_isfunc():
    ccd_data = ccd_data_func()
    with pytest.raises(TypeError):
        transform_image(ccd_data, 1)


# Test warning is issue if WCS information is available
def test_catch_transform_wcs_warning():
    ccd_data = ccd_data_func()

    def tran(arr):
        return 10 * arr

    # No warning.
    transform_image(ccd_data, tran)

    # Issue warning when data has WCS.
    ccd_data.wcs = wcs_for_testing(ccd_data.shape)
    with pytest.warns(UserWarning, match="WCS information may be incorrect"):
        transform_image(ccd_data, tran)


@pytest.mark.parametrize("mask_data, uncertainty", [(False, False), (True, True)])
def test_transform_image(mask_data, uncertainty):
    ccd_data = ccd_data_func(data_size=50)
    if mask_data:
        # Set the _mask rather than .mask to avoid issues with array-api
        # TODO: Fix this when CCDData is array-api compliant
        ccd_data._mask = xp.zeros_like(ccd_data.data, dtype=xp.bool)
        # xpx.at(...).set(...) returns the updated array rather than
        # mutating in place, so the return value must be kept.
        ccd_data._mask = xpx.at(ccd_data._mask)[10, 10].set(True)
    if uncertainty:
        err = RNG().normal(size=ccd_data.shape)
        ccd_data.uncertainty = StdDevUncertainty(xp.asarray(err))

    def tran(arr):
        return 10 * arr

    tran = transform_image(ccd_data, tran)

    assert xp.all(xpx.isclose(10 * ccd_data.data, tran.data))
    if mask_data:
        assert tran.shape == tran.mask.shape
        assert xp.all(xpx.isclose(ccd_data.mask, tran.mask))
        # The mask was True only at [10, 10]; check that the transformed
        # mask preserves that location instead of, say, being trivially
        # all-True or all-False.
        expected_mask = xp.zeros_like(tran.mask, dtype=xp.bool)
        expected_mask = xpx.at(expected_mask)[10, 10].set(True)
        assert xp.all(tran.mask == expected_mask)
    if uncertainty:
        assert tran.shape == tran.uncertainty.array.shape
        assert xp.all(
            xpx.isclose(10 * ccd_data.uncertainty.array, tran.uncertainty.array)
        )


# Test block_reduce and block_replicate wrapper
def test_block_reduce():
    """Pin the ``CCDData`` round trip through the public ``block_reduce``.

    Notes
    -----
    This is the only coverage of ``block_reduce`` on a ``CCDData``: the
    block sums come back as a ``CCDData`` that carries the input's ``unit``
    and a copy of its ``meta`` which is not aliased to the input's, while
    ``mask`` and ``uncertainty`` are dropped, and dropping them raises
    exactly one ``AstropyUserWarning``.
    """
    ccd = CCDData(
        xp.ones((4, 4)),
        unit="adu",
        meta={"testkw": 1},
        uncertainty=StdDevUncertainty(xp.ones((4, 4))),
    )
    # TODO: Set mask in caller above when CCDData is array-api compliant
    ccd._mask = xp.zeros((4, 4), dtype=xp.bool)
    with pytest.warns(AstropyUserWarning) as w:
        ccd_summed = block_reduce(ccd, (2, 2))
    assert len(w) == 1
    assert "following attributes were set" in str(w[0].message)
    assert isinstance(ccd_summed, CCDData)
    assert xp.all(ccd_summed.data == 4)
    assert ccd_summed.data.shape == (2, 2)
    assert ccd_summed.unit == u.adu
    # Other attributes are set to None. In case the function is modified to
    # work on these attributes correctly those tests need to be updated!
    assert ccd_summed.meta == {"testkw": 1}
    assert ccd_summed.mask is None
    assert ccd_summed.uncertainty is None

    # Make sure meta is copied
    ccd_summed.meta["testkw2"] = 10
    assert "testkw2" not in ccd.meta


def test_block_average():
    """Pin the ``CCDData`` round trip through the public ``block_average``.

    Notes
    -----
    This is the only coverage of ``block_average`` on a ``CCDData``: the
    block averages come back as a ``CCDData`` that carries the input's
    ``unit`` and a copy of its ``meta`` which is not aliased to the
    input's, while ``mask``, ``uncertainty`` and ``wcs`` are dropped.
    Requiring exactly one ``AstropyUserWarning`` also pins that the nested
    ``support_nddata`` decorators do not warn twice: ``_blocks.block_average``
    is decorated and calls the likewise decorated ``_blocks.block_reduce``.
    """
    data = xp.asarray(
        [
            [2.0, 1.0, 2.0, 1.0],
            [1.0, 1.0, 1.0, 1.0],
            [2.0, 1.0, 2.0, 1.0],
            [1.0, 1.0, 1.0, 1.0],
        ]
    )
    ccd = CCDData(
        data,
        unit="adu",
        meta={"testkw": 1},
        mask=xp.zeros((4, 4), dtype=xp.bool),
        uncertainty=StdDevUncertainty(xp.ones((4, 4))),
    )

    with pytest.warns(AstropyUserWarning) as w:
        ccd_avgd = block_average(ccd, (2, 2))
    assert len(w) == 1
    assert "following attributes were set" in str(w[0].message)

    assert isinstance(ccd_avgd, CCDData)
    assert xp.all(ccd_avgd.data == 1.25)
    assert ccd_avgd.data.shape == (2, 2)
    assert ccd_avgd.unit == u.adu
    # Other attributes are set to None. In case the function is modified to
    # work on these attributes correctly those tests need to be updated!
    assert ccd_avgd.meta == {"testkw": 1}
    assert ccd_avgd.mask is None
    assert ccd_avgd.wcs is None
    assert ccd_avgd.uncertainty is None

    # Make sure meta is copied
    ccd_avgd.meta["testkw2"] = 10
    assert "testkw2" not in ccd.meta


def test_block_replicate():
    """Pin the ``CCDData`` round trip through the public ``block_replicate``.

    Notes
    -----
    This is the only coverage of ``block_replicate`` on a ``CCDData``: the
    replicated data come back as a ``CCDData`` that carries the input's
    ``unit`` and a copy of its ``meta`` which is not aliased to the input's,
    while ``mask``, ``uncertainty`` and ``wcs`` are dropped, and dropping
    them raises exactly one ``AstropyUserWarning``.
    """
    ccd = CCDData(
        xp.ones((4, 4)),
        unit="adu",
        meta={"testkw": 1},
        mask=xp.zeros((4, 4), dtype=xp.bool),
        uncertainty=StdDevUncertainty(xp.ones((4, 4))),
    )
    with pytest.warns(AstropyUserWarning) as w:
        ccd_repl = block_replicate(ccd, (2, 2))
    assert len(w) == 1
    assert "following attributes were set" in str(w[0].message)

    assert isinstance(ccd_repl, CCDData)
    assert xp.all(ccd_repl.data == 0.25)
    assert ccd_repl.data.shape == (8, 8)
    assert ccd_repl.unit == u.adu
    # Other attributes are set to None. In case the function is modified to
    # work on these attributes correctly those tests need to be updated!
    assert ccd_repl.meta == {"testkw": 1}
    assert ccd_repl.mask is None
    assert ccd_repl.wcs is None
    assert ccd_repl.uncertainty is None

    # Make sure meta is copied
    ccd_repl.meta["testkw2"] = 10
    assert "testkw2" not in ccd.meta


# Test overscan changes
def test__overscan_schange():
    ccd_data = ccd_data_func()
    old_data = ccd_data.copy()
    new_data = subtract_overscan(ccd_data, overscan=ccd_data[:, 1], overscan_axis=0)
    assert not xp.all(xpx.isclose(old_data.data, new_data.data))
    assert xp.all(xpx.isclose(old_data.data, ccd_data.data))


def test_create_deviation_does_not_change_input():
    ccd_data = ccd_data_func()
    original = ccd_data.copy()
    _ = create_deviation(
        ccd_data, gain=5 * u.electron / u.adu, readnoise=10 * u.electron
    )
    assert xp.all(xpx.isclose(original.data, ccd_data.data))
    assert original.unit == ccd_data.unit


def test_cosmicray_median_does_not_change_input():
    ccd_data = ccd_data_func()
    original = ccd_data.copy()
    error = xp.ones_like(ccd_data.data)
    _ = cosmicray_median(ccd_data, error_image=error, thresh=5, mbox=11, gbox=0, rbox=0)
    assert xp.all(xpx.isclose(original.data, ccd_data.data))
    assert original.unit == ccd_data.unit


def test_cosmicray_lacosmic_does_not_change_input():
    ccd_data = ccd_data_func()
    original = ccd_data.copy()
    _ = cosmicray_lacosmic(ccd_data)
    assert xp.all(xpx.isclose(original.data, ccd_data.data))
    assert original.unit == ccd_data.unit


def test_flat_correct_does_not_change_input():
    ccd_data = ccd_data_func()
    original = ccd_data.copy()
    flat = CCDData(xp.zeros_like(ccd_data.data), unit=ccd_data.unit)
    # Ignore the divide by zero warning that is raised when the flat is zero.
    with warnings.catch_warnings(action="ignore", category=RuntimeWarning):
        _ = flat_correct(ccd_data, flat=flat)
    assert xp.all(xpx.isclose(original.data, ccd_data.data))
    assert original.unit == ccd_data.unit


def test_gain_correct_does_not_change_input():
    ccd_data = ccd_data_func()
    original = ccd_data.copy()
    _ = gain_correct(ccd_data, gain=1, gain_unit=ccd_data.unit)
    assert xp.all(xpx.isclose(original.data, ccd_data.data))
    assert original.unit == ccd_data.unit


def test_subtract_bias_does_not_change_input():
    ccd_data = ccd_data_func()
    original = ccd_data.copy()
    master_frame = CCDData(xp.zeros_like(ccd_data.data), unit=ccd_data.unit)
    _ = subtract_bias(ccd_data, master=master_frame)
    assert xp.all(xpx.isclose(original.data, ccd_data.data))
    assert original.unit == ccd_data.unit


def test_trim_image_does_not_change_input():
    ccd_data = ccd_data_func()
    original = ccd_data.copy()
    _ = trim_image(ccd_data, fits_section=None)
    assert xp.all(xpx.isclose(original.data, ccd_data.data))
    assert original.unit == ccd_data.unit


def test_transform_image_does_not_change_input():
    ccd_data = ccd_data_func()
    original = ccd_data.copy()
    # Using a function here that is really unlikely to produce
    # an invalid value (like square root does) to avoid
    # warning messages.
    _ = transform_image(ccd_data, xp.positive)
    assert xp.all(xpx.isclose(original.data, ccd_data.data))
    assert original.unit == ccd_data.unit


def test_wcs_project_onto_same_wcs():
    ccd_data = ccd_data_func()
    # The trivial case, same WCS, no mask.
    target_wcs = wcs_for_testing(ccd_data.shape)
    ccd_data.wcs = wcs_for_testing(ccd_data.shape)

    new_ccd = wcs_project(ccd_data, target_wcs)

    # Make sure new image has correct WCS.
    assert new_ccd.wcs.wcs.compare(target_wcs.wcs)

    # Make sure data matches within some reasonable tolerance.
    assert xp.all(xpx.isclose(ccd_data.data, new_ccd.data, rtol=1e-5))


def test_wcs_project_accepts_an_array_target_shape():
    """
    ``target_shape`` may be an array from the test namespace, on the test
    device, and gives the same result as the equivalent tuple.

    reproject needs ``len`` of the shape and array-api-strict arrays have
    none, so without the coercion in `wcs_project` an array shape works on
    numpy, jax and dask but not on strict; this pins that the documented
    "list-like" includes an array on every backend.
    """
    ccd_data = ccd_data_func()
    target_wcs = wcs_for_testing(ccd_data.shape)
    ccd_data.wcs = wcs_for_testing(ccd_data.shape)
    shape_tuple = tuple(size + 2 for size in ccd_data.shape)
    shape_array = xp.asarray(shape_tuple, device=xp_device)

    from_tuple = wcs_project(ccd_data, target_wcs, target_shape=shape_tuple)
    from_array = wcs_project(ccd_data, target_wcs, target_shape=shape_array)

    assert from_array.shape == shape_tuple
    assert from_array.shape == from_tuple.shape
    assert bool(xp.all(xpx.isclose(from_array.data, from_tuple.data, equal_nan=True)))


def test_wcs_project_rejects_a_float_target_shape():
    """
    A ``target_shape`` with a non-integer element, such as ``(20.7, 20)``,
    raises ``TypeError`` instead of being silently truncated.

    Pins the fix from ``int(size)`` to ``operator.index(size)``: ``int()``
    happily truncates a float, so a caller's typo (or an off-by-something
    computed shape) would have produced a wrong-shaped image instead of an
    error.
    """
    ccd_data = ccd_data_func()
    target_wcs = wcs_for_testing(ccd_data.shape)
    ccd_data.wcs = wcs_for_testing(ccd_data.shape)

    with pytest.raises(TypeError):
        wcs_project(ccd_data, target_wcs, target_shape=(20.7, 20))


def test_wcs_project_accepts_zero_d_integer_array_target_shape_elements():
    """
    ``target_shape`` may be a tuple whose elements are 0-d integer arrays
    of the test namespace and device, not just a tuple of Python ints or a
    1-d array of the whole shape (already covered by
    ``test_wcs_project_accepts_an_array_target_shape``).

    ``target_shape`` is converted with ``operator.index`` so that a float
    raises instead of being truncated. That must not cost the array case:
    a 0-d integer array implements ``__index__``, so it is still accepted
    and converted to a Python int.
    """
    ccd_data = ccd_data_func()
    target_wcs = wcs_for_testing(ccd_data.shape)
    ccd_data.wcs = wcs_for_testing(ccd_data.shape)
    shape_tuple = tuple(size + 2 for size in ccd_data.shape)
    shape_elements = tuple(xp.asarray(size, device=xp_device) for size in shape_tuple)

    result = wcs_project(ccd_data, target_wcs, target_shape=shape_elements)

    assert result.shape == shape_tuple


def test_wcs_project_onto_same_wcs_remove_headers():
    ccd_data = ccd_data_func()
    # Remove an example WCS keyword from the header
    target_wcs = wcs_for_testing(ccd_data.shape)
    ccd_data.wcs = wcs_for_testing(ccd_data.shape)
    ccd_data.header = ccd_data.wcs.to_header()

    new_ccd = wcs_project(ccd_data, target_wcs)

    for k in ccd_data.wcs.to_header():
        assert k not in new_ccd.header


@pytest.mark.parametrize("mask_dtype", ["bool", "int", "float"])
def test_wcs_project_onto_shifted_wcs(mask_dtype):
    """
    Pin that a non-bool mask goes through ``wcs_project``'s host round trip
    the same way a bool one does.

    Notes
    -----
    ``wcs_project`` copies the mask to the host, reprojects it as floats
    and thresholds it back to bool. Masks in user data are not always
    bool: int 0/1 masks are common, and this test used one until the
    array-api-strict cleanup switched it to bool. No other ``wcs_project``
    test sends a non-bool mask, so the test is parametrized over the mask
    dtype to keep int and float masks covered.
    """
    ccd_data = ccd_data_func()
    # Just make the target WCS the same as the initial with the center
    # pixel shifted by 1 in x and y.

    ccd_data.wcs = wcs_for_testing(ccd_data.shape)
    target_wcs = wcs_for_testing(ccd_data.shape)
    target_wcs.wcs.crpix += [1, 1]

    mask = RNG().choice([False, True], size=ccd_data.shape)
    if mask_dtype != "bool":
        mask = mask.astype(mask_dtype)
    # TODO: change back to .mask when CCDData is array-api compliant
    ccd_data._mask = xp.asarray(mask, device=xp_device)

    new_ccd = wcs_project(ccd_data, target_wcs)

    # Make sure new image has correct WCS.
    assert new_ccd.wcs.wcs.compare(target_wcs.wcs)

    # Make sure data matches within some reasonable tolerance, keeping in mind
    # that the pixels should all be shifted.
    assert xp.all(xpx.isclose(ccd_data.data[:-1, :-1], new_ccd.data[1:, 1:], rtol=1e-5))

    # The masks should all be shifted too. new_ccd.mask is always bool
    # (wcs_project's output mask), so cast ccd_data.mask to bool before
    # comparing: array-api-strict refuses to promote int64 or float64
    # against bool, whether through isclose's own equality branch (int) or
    # through the isinf it needs for the inexact-dtype branch (float).
    assert xp.all(
        xpx.isclose(xp.astype(ccd_data.mask[:-1, :-1], xp.bool), new_ccd.mask[1:, 1:])
    )

    # We should have more values that are masked in the output array
    # than on input because some on output were not in the footprint
    # of the original array.

    # In the case of a shift, one row and one column should be nan, and they
    # will share one common nan where they intersect, so we know how many nan
    # there should be.
    n_nan = int(xp.sum(xp.astype(xp.isnan(new_ccd.data), xp.int64)))
    assert n_nan == sum(new_ccd.shape) - 1


# Use an odd number of pixels to make a well-defined center pixel
def test_wcs_project_onto_scale_wcs():
    # Make the target WCS with half the pixel scale and number of pixels
    # and the values should drop by a factor of 4.
    ccd_data = ccd_data_func(data_size=31)

    ccd_data.wcs = wcs_for_testing(ccd_data.shape)

    # Make sure wcs is centered at the center of the center pixel.
    ccd_data.wcs.wcs.crpix += 0.5

    # Use uniform input data value for simplicity.
    ccd_data.data = xp.ones_like(ccd_data.data)

    # Make mask zero...
    # TODO: change back to .mask when CCDData is array-api compliant
    ccd_data._mask = xp.zeros_like(ccd_data.data, dtype=xp.bool)
    # ...except the center pixel, which is one.
    ccd_data._mask = xpx.at(ccd_data._mask)[
        int(ccd_data.wcs.wcs.crpix[0]), int(ccd_data.wcs.wcs.crpix[1])
    ].set(True)

    target_wcs = wcs_for_testing(ccd_data.shape)
    target_wcs.wcs.cdelt /= 2

    # Choice below ensures we are really at the center pixel of an odd range.
    # ``target_shape`` is a shape, not data, so keep it a plain tuple: it is
    # handed straight to reproject, which needs something with ``len``.
    target_shape = tuple(2 * size + 1 for size in ccd_data.shape)
    target_wcs.wcs.crpix = 2 * target_wcs.wcs.crpix + 1 + 0.5

    # Explicitly set the interpolation method so we know what to
    # expect for the mass.
    new_ccd = wcs_project(
        ccd_data, target_wcs, target_shape=target_shape, order="nearest-neighbor"
    )

    # Make sure new image has correct WCS.
    assert new_ccd.wcs.wcs.compare(target_wcs.wcs)

    # Define a cutout from the new array that should match the old.
    # Shapes are plain tuples of Python ints, so keep the bounds Python ints
    # too: array-API arrays are not valid slice bounds.
    new_lower_bound = [
        (n - o) // 2 for n, o in zip(new_ccd.shape, ccd_data.shape, strict=True)
    ]
    new_upper_bound = [
        (n + o) // 2 for n, o in zip(new_ccd.shape, ccd_data.shape, strict=True)
    ]
    data_cutout = new_ccd.data[
        new_lower_bound[0] : new_upper_bound[0], new_lower_bound[1] : new_upper_bound[1]
    ]

    # Make sure data matches within some reasonable tolerance, keeping in mind
    # that the pixels have been scaled.
    assert xp.all(xpx.isclose(ccd_data.data / 4, data_cutout, rtol=1e-5))

    # Mask should be true for four pixels (all nearest neighbors)
    # of the single pixel we masked initially.
    new_center = [int(crpix) for crpix in new_ccd.wcs.wcs.crpix]
    assert xp.all(
        new_ccd.mask[
            new_center[0] : new_center[0] + 2, new_center[1] : new_center[1] + 2
        ]
    )

    # Those four, and any that reproject made nan because they draw on
    # pixels outside the footprint of the original image, are the only
    # pixels that should be masked.
    n_masked = int(xp.sum(xp.astype(new_ccd.mask, xp.int64)))
    n_nan = int(xp.sum(xp.astype(xp.isnan(new_ccd.data), xp.int64)))
    assert n_masked == 4 + n_nan


def test_ccd_process_does_not_change_input():
    ccd_data = ccd_data_func()
    original = ccd_data.copy()
    _ = ccd_process(ccd_data, gain=5 * u.electron / u.adu, readnoise=10 * u.electron)
    assert xp.all(xpx.isclose(original.data, ccd_data.data))
    assert original.unit == ccd_data.unit


def test_ccd_process_parameters_are_appropriate():
    ccd_data = ccd_data_func()
    # oscan check
    with pytest.raises(TypeError):
        ccd_process(ccd_data, oscan=True)

    # Trim section check
    with pytest.raises(TypeError):
        ccd_process(ccd_data, trim=True)

    # Error frame check
    # gain and readnoise must be specified
    with pytest.raises(ValueError):
        ccd_process(ccd_data, error=True)

    # gain must be specified
    with pytest.raises(ValueError):
        ccd_process(ccd_data, error=True, gain=None, readnoise=5)

    # Mask check
    with pytest.raises(TypeError):
        ccd_process(ccd_data, bad_pixel_mask=3)

    # master bias check
    with pytest.raises(TypeError):
        ccd_process(ccd_data, master_bias=3)

    # Master flat check
    with pytest.raises(TypeError):
        ccd_process(ccd_data, master_flat=3)


def test_ccd_process_rejects_bad_pixel_mask_of_wrong_shape():
    """
    A bad-pixel mask whose shape differs from the data's raises (#1027).

    ``ccd_process`` used to set the private ``_mask`` attribute, which
    skips the mask setter's shape check, so a mask for the wrong detector,
    or for the untrimmed image, was silently accepted and returned as the
    result's mask.
    """
    ccd_data = ccd_data_func(data_size=32)
    wrong_shape = xp.zeros((3, 3), dtype=xp.bool, device=xp_device)

    with pytest.raises(ValueError, match="dimensions of mask"):
        ccd_process(ccd_data, bad_pixel_mask=wrong_shape)


class _TaggedCCDData(CCDData):
    """
    A user's subclass of ``CCDData`` that sets an attribute in ``__init__``.

    Notes
    -----
    Taking ``tag`` from the image being copied is how such a subclass makes
    ``copy()``, which calls ``self.__class__(self, copy=True)``, keep it.
    """

    def __init__(self, *args, tag=None, **kwargs):
        super().__init__(*args, **kwargs)
        if tag is None and args:
            tag = getattr(args[0], "tag", None)
        self.tag = tag


def _copying_calls():
    """
    Functions that copy their input image, and that slice it for the
    overscan, to build their result.
    """
    return [
        pytest.param(
            lambda ccd: create_deviation(ccd, readnoise=5 * u.electron),
            id="create_deviation",
        ),
        pytest.param(lambda ccd: ccd_process(ccd), id="ccd_process"),
        pytest.param(
            lambda ccd: subtract_overscan(
                ccd, fits_section="[1:3, :]", overscan_axis=1
            ),
            id="subtract_overscan",
        ),
    ]


def _masked_subclass_image(cls, **kwargs):
    """
    An image of class ``cls`` with a NumPy mask, which the copy moves to the
    data's namespace and device.
    """
    data = xp.ones((10, 10), device=xp_device) * 100
    mask = np_zeros((10, 10), dtype=bool)
    return cls(data, unit=u.electron, mask=mask, **kwargs)


@pytest.mark.parametrize("call", _copying_calls())
def test_copy_keeps_state_set_in_subclass_init(call):
    """
    Copying an image of a ``CCDData`` subclass keeps the attributes the
    subclass sets in ``__init__``.

    Notes
    -----
    This guards against making the copy some other way than ``ccd.copy()``,
    such as building it as the array-API wrapper and then assigning
    ``__class__``. That skips the subclass's ``__init__``, so the result
    has no ``tag`` attribute at all.
    """
    ccd = _masked_subclass_image(_TaggedCCDData, tag="X")

    result = call(ccd)

    assert type(result) is _TaggedCCDData
    assert result.tag == "X"


@pytest.mark.parametrize(
    "uncertainty_type",
    [StdDevUncertainty, VarianceUncertainty, InverseVariance],
)
def test_ccd_process(uncertainty_type):
    # Test the through ccd_process
    # Data has value 10
    ccd_data = CCDData(10.0 * xp.ones((100, 100)), unit=u.adu)
    # Sets overscan to 2 without changing data in-place,
    ccd_data.data = xp.concat([ccd_data.data[:, :-10], 2 * xp.ones((100, 10))], axis=1)

    ccd_data.meta["testkw"] = 100

    mask = xp.zeros((100, 90), dtype=xp.bool)

    masterbias = CCDData(2.0 * xp.ones((100, 90)), unit=u.electron)
    masterbias.uncertainty = uncertainty_type(xp.zeros((100, 90)))

    dark_frame = CCDData(0.0 * xp.ones((100, 90)), unit=u.electron)
    dark_frame.uncertainty = uncertainty_type(xp.zeros((100, 90)))

    masterflat = CCDData(10.0 * xp.ones((100, 90)), unit=u.electron)
    masterflat.uncertainty = uncertainty_type(xp.zeros((100, 90)))

    match uncertainty_type.__name__:
        case "StdDevUncertainty":
            # Let create_deviation make a StdDevUncertainty
            error = True
            expected_error_factor = 3.0

        case "VarianceUncertainty":
            # We supply the uncertainty as a variance, equivalent to StdDevUncertainty
            # with value 6.0.
            error = False
            # For the values of the data above (8 adu after subtracting overscan), the
            # readnoise of 5**0.5 * u.electron and gain of 0.5 * u.electron / u.adu
            # below, the variance prior to gain correction should be the square of
            # sqrt(8 * 0.5 + 5) / 0.5 = 3.0.
            ccd_data.uncertainty = VarianceUncertainty(xp.ones((100, 90)) * 6.0**2)
            # Value below is just the square of the factor for standard deviation.
            expected_error_factor = 3.0**2
        case "InverseVariance":
            # We supply the uncertainty as an inverse variance, equivalent to
            # StdDevUncertainty with value 2.0.
            error = False
            ccd_data.uncertainty = InverseVariance(xp.ones((100, 90)) / (6.0**2))
            # The value below is the inverse of the square of the factor for standard
            # deviation.
            expected_error_factor = 3.0**-2
            # We cannot use zero for the InverseVariance uncertainties in this case in
            # the master images since 1 / 0 is undefined, so we needset them all to
            # none.
            masterbias.uncertainty = None
            dark_frame.uncertainty = None
            masterflat.uncertainty = None
        case _:
            raise ValueError("something went seriously wrong")

    occd = ccd_process(
        ccd_data,
        oscan=ccd_data[:, -10:],
        trim="[1:90,1:100]",
        error=error,
        master_bias=masterbias,
        master_flat=masterflat,
        dark_frame=dark_frame,
        bad_pixel_mask=mask,
        gain=0.5 * u.electron / u.adu,
        readnoise=5**0.5 * u.electron,
        oscan_median=True,
        dark_scale=False,
        dark_exposure=1.0 * u.s,
        data_exposure=1.0 * u.s,
    )

    # Final results should be (10 - 2) / 2.0 - 2 = 2
    # Error should be (4 + 5)**0.5 / 0.5  = 3.0

    assert xp.all(xpx.isclose(2.0 * xp.ones((100, 90)), occd.data))
    assert xp.all(
        xpx.isclose(expected_error_factor * xp.ones((100, 90)), occd.uncertainty.array)
    )
    # ``mask`` is boolean, so compare exactly instead of with ``isclose``,
    # which strict array namespaces only accept numeric dtypes for.
    assert xp.all(mask == occd.mask)
    assert occd.unit == u.electron
    # Make sure the original keyword is still present. Regression test for #401
    assert occd.meta["testkw"] == 100


def test_ccd_process_gain_corrected():
    # Test the through ccd_process with gain_corrected as False
    ccd_data = CCDData(10.0 * xp.ones((100, 100)), unit=u.adu)

    # Rewrite to not change data in-place.
    ccd_data.data = xp.concat([ccd_data.data[:, :-10], 2 * xp.ones((100, 10))], axis=1)
    ccd_data.meta["testkw"] = 100

    mask = xp.zeros((100, 90), dtype=xp.bool)

    masterbias = CCDData(4.0 * xp.ones((100, 90)), unit=u.adu)
    masterbias.uncertainty = StdDevUncertainty(xp.zeros((100, 90)))

    dark_frame = CCDData(0.0 * xp.ones((100, 90)), unit=u.adu)
    dark_frame.uncertainty = StdDevUncertainty(xp.zeros((100, 90)))

    masterflat = CCDData(5.0 * xp.ones((100, 90)), unit=u.adu)
    masterflat.uncertainty = StdDevUncertainty(xp.zeros((100, 90)))

    occd = ccd_process(
        ccd_data,
        oscan=ccd_data[:, -10:],
        trim="[1:90,1:100]",
        error=True,
        master_bias=masterbias,
        master_flat=masterflat,
        dark_frame=dark_frame,
        bad_pixel_mask=mask,
        gain=0.5 * u.electron / u.adu,
        readnoise=5**0.5 * u.electron,
        oscan_median=True,
        dark_scale=False,
        dark_exposure=1.0 * u.s,
        data_exposure=1.0 * u.s,
        gain_corrected=False,
    )

    # Final results should be (10 - 2) / 2.0 - 2 = 2
    # Error should be (4 + 5)**0.5 / 0.5  = 3.0

    assert xp.all(xpx.isclose(2.0 * xp.ones((100, 90)), occd.data))
    assert xp.all(xpx.isclose(3.0 * xp.ones((100, 90)), occd.uncertainty.array))
    # ``mask`` is boolean, so compare exactly instead of with ``isclose``,
    # which strict array namespaces only accept numeric dtypes for.
    assert xp.all(mask == occd.mask)
    assert occd.unit == u.electron
    # Make sure the original keyword is still present. Regression test for #401
    assert occd.meta["testkw"] == 100


def test_sigma_func_for_ccddata():
    ccd_data = ccd_data_func()
    assert sigma_func(ccd_data) == sigma_func(ccd_data.data)
