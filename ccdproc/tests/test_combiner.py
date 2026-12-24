# Licensed under a 3-clause BSD style license - see LICENSE.rst
import math
import types
import warnings
from functools import partial

import array_api_compat
import array_api_extra as xpx
import astropy
import astropy.units as u
import numpy as np
import pytest
from astropy.nddata import (
    CCDData,
    InverseVariance,
    StdDevUncertainty,
    VarianceUncertainty,
)
from astropy.stats import median_absolute_deviation as mad
from astropy.stats import sigma_clip
from astropy.utils import minversion
from astropy.utils.data import get_pkg_data_filename
from astropy.utils.exceptions import AstropyDeprecationWarning
from numpy.testing import assert_allclose

import ccdproc.combiner as combiner_module
from ccdproc import create_deviation, subtract_overscan
from ccdproc._nanfuncs import nanmean, nanmedian, nanstd, nansum
from ccdproc.combiner import (
    Combiner,
    _calculate_size_of_image,
    _calculate_step_sizes,
    _default_average,
    _default_median,
    _default_std,
    _default_sum,
    _sigma_clip_mask,
    combine,
    sigma_func,
)

# Set up the array library to be used in tests
from ccdproc.conftest import testing_array_device as xp_device
from ccdproc.conftest import testing_array_library as xp
from ccdproc.core import _namespace_dtype, _native_numpy, _to_numpy
from ccdproc.image_collection import ImageFileCollection
from ccdproc.tests.pytest_fixtures import (
    assert_same_namespace_and_device,
    numpy_ccddata,
    to_xp,
)
from ccdproc.tests.pytest_fixtures import ccd_data as ccd_data_func

# Several tests have many more NaNs in them than real data. numpy generates
# lots of warnings in those cases and it makes more sense to suppress them
# than to generate them.
pytestmark = pytest.mark.filterwarnings(
    "ignore:All-NaN slice encountered:RuntimeWarning"
)


def _overall_median(arr):
    """NaN-aware median of every element of ``arr``, staying in ``xp``."""
    return nanmedian(xp.reshape(arr, (-1,)), axis=0, xp=xp)


def _make_mean_scaler(ccd_data):
    # Use the namespace of each argument: the reference image may be a
    # NumPy array read from FITS while ``x`` is a namespace array (or vice
    # versa), so neither side can assume the other's array library.
    ref_xp = array_api_compat.array_namespace(ccd_data.data)
    ref_mean = float(ref_xp.mean(ccd_data.data))

    def scale_by_mean(x):
        # scale each array to the mean of the first image
        xp_x = array_api_compat.array_namespace(x)
        return ref_mean / float(xp_x.mean(x))

    return scale_by_mean


# test that the Combiner raises error if empty
def test_combiner_empty():
    with pytest.raises(TypeError):
        Combiner()  # empty initializer should fail


# test that the Combiner raises error if empty if ccd_list is None
def test_combiner_init_with_none():
    with pytest.raises(TypeError):
        Combiner(None)  # empty initializer should fail


# test that Combiner throws an error if input
# objects are not ccddata objects
def test_ccddata_combiner_objects():
    ccd_data = ccd_data_func()
    ccd_list = [ccd_data, ccd_data, None]
    with pytest.raises(TypeError):
        Combiner(ccd_list)  # different objects should fail


# test that Combiner throws an error if input
# objects do not have the same size
def test_ccddata_combiner_size():
    ccd_data = ccd_data_func()
    ccd_large = CCDData(xp.zeros((200, 100)), unit=u.adu)
    ccd_list = [ccd_data, ccd_data, ccd_large]
    with pytest.raises(TypeError):
        Combiner(ccd_list)  # arrays of different sizes should fail


# test that Combiner throws an error if input
# objects do not have the same units
def test_ccddata_combiner_units():
    ccd_data = ccd_data_func()
    ccd_large = CCDData(xp.zeros((100, 100)), unit=u.second)
    ccd_list = [ccd_data, ccd_data, ccd_large]
    with pytest.raises(TypeError):
        Combiner(ccd_list)


# test if mask and data array are created
def test_combiner_create():
    ccd_data = ccd_data_func()
    ccd_list = [ccd_data, ccd_data, ccd_data]
    c = Combiner(ccd_list)
    assert c._data_arr.shape == (3, 100, 100)
    assert c._data_arr_mask.shape == (3, 100, 100)
    # Also test the public properties
    assert c.data.shape == c._data_arr.shape
    assert c.mask.shape == c._data_arr_mask.shape


# Each of the four Combiner defaults, paired with the name of the native
# function it prefers and the spec-only fallback it uses when the namespace
# has none. None of the four names are in the array API standard, so on a
# minimal namespace (array-api-strict) every one of them falls back.
_DEFAULT_FUNCS = [
    (_default_median, "nanmedian", nanmedian),
    (_default_average, "nanmean", nanmean),
    (_default_sum, "nansum", nansum),
    (_default_std, "nanstd", nanstd),
]


@pytest.mark.parametrize(("default_func", "function_name", "fallback"), _DEFAULT_FUNCS)
def test_bottleneck_defaults_respect_array_namespace(
    default_func, function_name, fallback
):
    default = default_func(xp=xp)

    if array_api_compat.is_numpy_namespace(xp):
        # Only this branch needs bottleneck; skipping the whole test on it
        # would leave the fallback branch below dead on the strict job,
        # whose env deliberately omits bottleneck.
        bottleneck = pytest.importorskip("bottleneck")
        expected = getattr(bottleneck, function_name)
    elif hasattr(xp, function_name):
        expected = getattr(xp, function_name)
    else:
        # The namespace has no such function -- array-api-strict has none of
        # the four -- so the spec-only fallback stands in, bound to it.
        assert isinstance(default, partial)
        assert default.func is fallback
        assert default.keywords == {"xp": xp}
        return
    assert default is expected


@pytest.mark.parametrize(("default_func", "_name", "fallback"), _DEFAULT_FUNCS)
def test_defaults_fall_back_without_native_nan_function(default_func, _name, fallback):
    # A namespace with none of the nan-aware reductions (not one of them is in
    # the array API standard) gets the spec-only fallback, bound to that
    # namespace. Use a stand-in namespace so this is exercised regardless of
    # which backend is under test; most backends in CI happen to provide all
    # four natively.
    fake_xp = types.ModuleType("not_a_real_array_namespace")
    default = default_func(xp=fake_xp)

    assert isinstance(default, partial)
    assert default.func is fallback
    assert default.keywords == {"xp": fake_xp}


def test_default_median_ignores_untrusted_namespace_nanmedian():
    """
    The default median for a library that is not on the trusted list is
    ccdproc's own nanmedian, even when the library has a ``nanmedian``.
    PyTorch's ``nanmedian`` returns a (values, indices) pair and picks the
    lower of the two middle values, so it cannot stand in for numpy's.
    """

    class _UntrustedMedianNamespace(types.ModuleType):
        def nanmedian(self, *_args, **_kwargs):
            raise AssertionError("untrusted nanmedian should not be called")

        def __getattr__(self, name):
            return getattr(xp, name)

    proxy = _UntrustedMedianNamespace("untrusted_median_ns")
    default = _default_median(xp=proxy)

    assert isinstance(default, partial)
    assert default.func is nanmedian
    assert default.keywords == {"xp": proxy}


def test_torch_median_paths_work_without_error():
    """
    Median combining, median/MAD sigma clipping and median overscan
    subtraction work on PyTorch tensors. These are the paths in #1036 where
    ccdproc used to call torch's own median. Runs only if torch is installed.
    """
    torch = pytest.importorskip("torch")
    ccds = [
        CCDData(torch.full((4, 4), float(v)), unit=u.adu) for v in (1.0, 2.0, 3.0, 4.0)
    ]
    combined = Combiner(ccds).median_combine()
    assert float(combined.data[0, 0]) == pytest.approx(2.5)

    clip_ccds = ccds + [CCDData(torch.full((4, 4), 100.0), unit=u.adu)]
    clipped = Combiner(clip_ccds)
    clipped.sigma_clipping(
        low_thresh=3, high_thresh=3, func="median", dev_func="mad_std"
    )
    assert clipped._data_arr_mask[-1, 0, 0]

    oscan_ccd = CCDData(torch.ones((6, 8)), unit=u.adu)
    sub = subtract_overscan(
        oscan_ccd, fits_section="[7:8,1:6]", median=True, overscan_axis=1
    )
    assert float(sub.data[0, 0]) == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("combine_method", "expected"),
    [("average_combine", 2.0), ("sum_combine", 6.0)],
)
def test_bottleneck_combination_defaults_respect_array_namespace(
    combine_method, expected
):
    pytest.importorskip("bottleneck")
    ccd_list = [
        CCDData(xp.full((2, 2), value), unit=u.adu) for value in (1.0, 2.0, 3.0)
    ]

    result = getattr(Combiner(ccd_list), combine_method)()

    assert array_api_compat.array_namespace(result.data) is xp
    assert xp.all(xpx.isclose(result.data, expected))


# test if dtype matches the value that is passed
def test_combiner_dtype():
    ccd_data = ccd_data_func()
    ccd_list = [ccd_data, ccd_data, ccd_data]
    c = Combiner(ccd_list, dtype=xp.float32)
    assert c._data_arr.dtype == xp.float32
    avg = c.average_combine()
    # dtype of average should match input dtype
    assert avg.dtype == c.dtype
    med = c.median_combine()
    # dtype of median should match dtype of input
    assert med.dtype == c.dtype
    result_sum = c.sum_combine()
    # dtype of sum should match dtype of input
    assert result_sum.dtype == c.dtype


# A dtype that is not one of the namespace's own dtype objects (a builtin
# type, a string, a NumPy scalar type) is mapped to the namespace's dtype of
# the same name, so ``dtype=int`` works on every backend.
@pytest.mark.parametrize(
    "dtype,expected_name",
    [
        (int, "int64"),
        (float, "float64"),
        ("float32", "float32"),
        (np.float32, "float32"),
    ],
)
def test_combiner_dtype_mapped_to_namespace(dtype, expected_name):
    ccd_data = ccd_data_func()
    c = Combiner([ccd_data, ccd_data], dtype=dtype)
    assert c.dtype == getattr(xp, expected_name)
    assert c._data_arr.dtype == getattr(xp, expected_name)
    avg = c.average_combine()
    assert avg.dtype == getattr(xp, expected_name)


def test_namespace_dtype_passes_through_what_numpy_cannot_read():
    """
    A dtype that NumPy cannot interpret is returned unchanged for the
    namespace to deal with. On array-api-strict the namespace's own dtype
    objects take this path; on the other backends they are NumPy types, so
    an arbitrary object stands in for that case here.
    """

    class NotADtype:
        pass

    sentinel = NotADtype()
    assert _namespace_dtype(sentinel, xp) is sentinel
    # The namespace's own dtype objects always come back as themselves.
    assert _namespace_dtype(xp.float32, xp) == xp.float32


# test mask is created from ccd.data
def test_combiner_mask():
    data = xp.zeros((10, 10))
    data = xpx.at(data)[5, 5].set(1)
    mask = data == 0
    ccd = CCDData(data, unit=u.adu, mask=mask)
    ccd_list = [ccd, ccd, ccd]
    c = Combiner(ccd_list)
    assert c._data_arr.shape == (3, 10, 10)
    assert c._data_arr_mask.shape == (3, 10, 10)
    assert not c._data_arr_mask[0, 5, 5]


# Regression test for #965: the Combiner must stack the input images and
# masks instead of passing a nested list of arrays to xp.asarray, and the
# stacked arrays must live in the namespace and on the device of the inputs.
def test_combiner_stacks_arrays_on_input_device():
    data = xp.zeros((4, 4), dtype=xp.float32, device=xp_device)
    data = xpx.at(data)[1, 2].set(1)
    mask = xp.zeros((4, 4), dtype=xp.bool, device=xp_device)
    mask = xpx.at(mask)[3, 3].set(True)
    # astropy's CCDData.mask setter always coerces to numpy, which is not
    # possible for arrays on a non-default device, so assign the mask in the
    # data's namespace directly to emulate an array-API-aware CCDData.
    ccd_masked = CCDData(data, unit=u.adu)
    ccd_masked._mask = mask
    ccd_unmasked = CCDData(data, unit=u.adu)
    # Masks on CCDData may be plain numpy arrays even when the data is not.
    ccd_np_mask = CCDData(data, unit=u.adu, mask=np.ones((4, 4), dtype=bool))

    c = Combiner([ccd_masked, ccd_unmasked, ccd_np_mask], dtype=xp.float32)

    for arr in (c.data, c.mask):
        assert array_api_compat.array_namespace(
            arr
        ) is array_api_compat.array_namespace(data)
        assert array_api_compat.device(arr) == array_api_compat.device(data)
        assert arr.shape == (3, 4, 4)
    assert c.data.dtype == xp.float32
    assert c.mask.dtype == xp.bool
    assert c.data[0, 1, 2] == 1
    assert c.mask[0, 3, 3]
    assert not xp.any(c.mask[1, ...])
    assert xp.all(c.mask[2, ...])

    # Scaling values should end up on the same device as the data, and in
    # the dtype of the data: integer scaling must not rely on int/float type
    # promotion, which the array API does not guarantee.
    c.scaling = [1.0, 2.0, 3.0]
    assert array_api_compat.device(c.scaling) == array_api_compat.device(data)
    c.scaling = [1, 2, 3]
    assert c.scaling.dtype == c.data.dtype
    assert float(c.scaling[1, 0, 0]) == 2.0
    c.scaling = lambda arr: float(arr.shape[0])
    assert array_api_compat.device(c.scaling) == array_api_compat.device(data)
    c.scaling = lambda arr: arr.shape[0]
    assert c.scaling.dtype == c.data.dtype
    assert float(c.scaling[0, 0, 0]) == 4.0
    # A backend array, which need not implement __len__, is accepted as
    # scaling as long as its length matches the number of images.
    c.scaling = xp.asarray([1.0, 0.5, 2.0], device=xp_device)
    assert array_api_compat.device(c.scaling) == array_api_compat.device(data)
    assert float(c.scaling[2, 0, 0]) == 2.0
    with pytest.raises(ValueError, match="same length"):
        c.scaling = xp.asarray([1.0, 0.5], device=xp_device)
    with pytest.raises(TypeError, match="same length"):
        c.scaling = 2.0
    # A scaling callable that returns a 0-d array of the backend (rather than
    # a Python float) must also work; array-api-strict rejects a list of such
    # arrays passed to asarray.
    c.scaling = lambda arr: xp.mean(arr) + 1
    assert array_api_compat.device(c.scaling) == array_api_compat.device(data)
    assert c.scaling.shape == (3, 1, 1)
    # all three images share ``data``, whose mean is 1/16
    assert float(xp.max(xp.abs(c.scaling - (1.0 + 1 / 16)))) < 1e-6


def test_combine_scale_callable_returning_backend_scalar():
    # Added in #976: ``combine(scale=<callable>)`` must accept a callable that
    # returns a 0-d array of the backend. Only array-api-strict rejects the
    # previous ``xp.asarray([0-d array, ...])``, so this test guards the
    # scaling path on that backend.
    ccds = [
        CCDData(xp.full((4, 4), float(i), dtype=xp.float64), unit=u.adu)
        for i in (1, 2, 4)
    ]
    result = combine(ccds, method="average", scale=lambda arr: 1 / xp.mean(arr))
    assert_allclose(np.asarray(result.data), 1.0)


def test_weights():
    ccd_data = ccd_data_func()
    ccd_list = [ccd_data, ccd_data, ccd_data]
    c = Combiner(ccd_list)
    with pytest.raises(TypeError):
        c.weights = 1


def test_weights_shape():
    ccd_data = ccd_data_func()
    ccd_list = [ccd_data, ccd_data, ccd_data]
    c = Combiner(ccd_list)
    with pytest.raises(ValueError):
        c.weights = ccd_data.data


def test_1Dweights():
    ccd_list = [
        CCDData(xp.zeros((10, 10)), unit=u.adu),
        CCDData(xp.zeros((10, 10)) - 1000, unit=u.adu),
        CCDData(xp.zeros((10, 10)) + 1000, unit=u.adu),
    ]

    combo = Combiner(ccd_list)
    combo.weights = xp.asarray([1, 5, 10])
    ccd = combo.average_combine()
    assert xp.all(xpx.isclose(ccd.data, 312.5))

    with pytest.raises(ValueError):
        combo.weights = xp.asarray([1, 5, 10, 20])


def test_pixelwise_weights():
    ccd_list = [
        CCDData(xp.zeros((10, 10)), unit=u.adu),
        CCDData(xp.zeros((10, 10)) - 1000, unit=u.adu),
        CCDData(xp.zeros((10, 10)) + 1000, unit=u.adu),
    ]
    combo = Combiner(ccd_list)
    combo.weights = xp.ones_like(combo._data_arr)
    combo.weights = xpx.at(combo.weights)[:, 5, 5].set(xp.asarray([1.0, 5.0, 10.0]))
    ccd = combo.average_combine()
    assert xp.all(xpx.isclose(ccd.data[5, 5], 312.5))
    assert xp.all(xpx.isclose(ccd.data[0, 0], 0))


def test_combine_weighted_average_with_mask():
    mask = xp.asarray([[True, False], [False, False]])
    ccd_list = [
        CCDData(xp.asarray([[1, 2], [3, 4]]), unit=u.adu, mask=mask),
        CCDData(xp.asarray([[10, 20], [30, 40]]), unit=u.adu),
    ]

    combined = combine(
        ccd_list,
        method="average",
        weights=xp.asarray([1, 3]),
    )

    expected = xp.asarray([[10, 15.5], [23.25, 31]])
    assert xp.all(xpx.isclose(combined.data, expected))


def test_combiner_weighted_average_with_mask_by_pixel():
    mask = xp.asarray([[True, False], [False, False]])
    ccd_list = [
        CCDData(xp.asarray([[1, 2], [3, 4]]), unit=u.adu, mask=mask),
        CCDData(xp.asarray([[10, 20], [30, 40]]), unit=u.adu),
    ]
    combiner = Combiner(ccd_list)
    combiner.weights = xp.asarray(
        [
            [[4, 1], [1, 1]],
            [[1, 3], [2, 4]],
        ]
    )

    combined = combiner.average_combine()

    expected = xp.asarray([[10, 15.5], [21, 32.8]])
    assert xp.all(xpx.isclose(combined.data, expected))


def test_combiner_weighted_average_with_clipping():
    ccd_list = [
        CCDData(xp.ones((2, 2)), unit=u.adu),
        CCDData(xp.full((2, 2), 3), unit=u.adu),
        CCDData(xp.asarray([[100, 5], [5, 5]]), unit=u.adu),
    ]
    combiner = Combiner(ccd_list)
    combiner.weights = xp.asarray([1, 1, 10])
    combiner.minmax_clipping(max_clip=50)

    combined = combiner.average_combine()

    expected = xp.asarray([[2, 4.5], [4.5, 4.5]])
    assert xp.all(xpx.isclose(combined.data, expected))


def test_combiner_weighted_average_preserves_custom_scale_func():
    mask = xp.asarray([[True, False]])
    ccd_list = [
        CCDData(xp.asarray([[1, 2]]), unit=u.adu, mask=mask),
        CCDData(xp.asarray([[10, 20]]), unit=u.adu),
    ]
    combiner = Combiner(ccd_list)
    combiner.weights = xp.asarray([1, 3])

    combined = combiner.average_combine(scale_func=xp.mean)

    # A custom scale function historically opts out of internal NaN
    # substitution, and the weighted path does not call it.
    expected = xp.asarray([[7.75, 15.5]])
    assert xp.all(xpx.isclose(combined.data, expected))


@pytest.mark.filterwarnings(
    "ignore:Degrees of freedom <= 0 for slice.:RuntimeWarning",
    "ignore:invalid value encountered in divide:RuntimeWarning",
)
def test_combiner_weighted_average_fully_masked():
    mask = xp.ones((1, 1), dtype=xp.bool)
    ccd_list = [
        CCDData(xp.ones((1, 1)), unit=u.adu, mask=mask),
        CCDData(xp.ones((1, 1)), unit=u.adu, mask=mask),
    ]
    combiner = Combiner(ccd_list)
    combiner.weights = xp.asarray([1, 2])

    combined = combiner.average_combine()

    assert combined.mask[0, 0]


# test the min-max rejection
def test_combiner_minmax():
    ccd_list = [
        CCDData(xp.zeros((10, 10)), unit=u.adu),
        CCDData(xp.zeros((10, 10)) - 1000, unit=u.adu),
        CCDData(xp.zeros((10, 10)) + 1000, unit=u.adu),
    ]

    c = Combiner(ccd_list)
    c.minmax_clipping(min_clip=-500, max_clip=500)
    ccd = c.median_combine()
    assert xp.mean(ccd.data) == 0


def test_combiner_minmax_max():
    ccd_list = [
        CCDData(xp.zeros((10, 10)), unit=u.adu),
        CCDData(xp.zeros((10, 10)) - 1000, unit=u.adu),
        CCDData(xp.zeros((10, 10)) + 1000, unit=u.adu),
    ]

    c = Combiner(ccd_list)
    c.minmax_clipping(min_clip=None, max_clip=500)
    assert xp.all(c._data_arr_mask[2, ...])


def test_combiner_minmax_min():
    ccd_list = [
        CCDData(xp.zeros((10, 10)), unit=u.adu),
        CCDData(xp.zeros((10, 10)) - 1000, unit=u.adu),
        CCDData(xp.zeros((10, 10)) + 1000, unit=u.adu),
    ]

    c = Combiner(ccd_list)
    c.minmax_clipping(min_clip=-500, max_clip=None)
    assert xp.all(c._data_arr_mask[1, ...])


def test_combiner_sigmaclip_high():
    # Five frames at 0 / -10 / +10 and a sixth at +1000. With a median
    # center and mad_std deviation the sixth frame is above the 3-sigma
    # upper bound at every pixel (median 5, bound ~49), so it is masked
    # everywhere and the other five nowhere; low_thresh=None means 3 too.
    ccd_list = [
        CCDData(xp.zeros((10, 10)), unit=u.adu),
        CCDData(xp.zeros((10, 10)) - 10, unit=u.adu),
        CCDData(xp.zeros((10, 10)) + 10, unit=u.adu),
        CCDData(xp.zeros((10, 10)) - 10, unit=u.adu),
        CCDData(xp.zeros((10, 10)) + 10, unit=u.adu),
        CCDData(xp.zeros((10, 10)) + 1000, unit=u.adu),
    ]

    c = Combiner(ccd_list)
    c.sigma_clipping(high_thresh=3, low_thresh=None, func="median", dev_func="mad_std")
    assert xp.all(c._data_arr_mask[5, ...])
    assert not xp.any(c._data_arr_mask[:5, ...])


def test_combiner_sigmaclip_single_pix():
    # Six frames at 0 / -10 / +10, then pixel (5, 5) of the fifth frame is
    # set to 25 while the other frames stay within +-10 there. With a median
    # center and mad_std deviation the bound at that pixel is ~19.7, so only
    # that one value is rejected: not the rest of its frame and not the
    # other frames' values at (5, 5).
    ccd_list = [
        CCDData(xp.zeros((10, 10)), unit=u.adu),
        CCDData(xp.zeros((10, 10)) - 10, unit=u.adu),
        CCDData(xp.zeros((10, 10)) + 10, unit=u.adu),
        CCDData(xp.zeros((10, 10)) - 10, unit=u.adu),
        CCDData(xp.zeros((10, 10)) + 10, unit=u.adu),
        CCDData(xp.zeros((10, 10)) - 10, unit=u.adu),
    ]
    combo = Combiner(ccd_list)
    # add a single pixel in another array to check that
    # that one gets rejected
    combo._data_arr = xpx.at(combo._data_arr)[0, 5, 5].set(0)
    combo._data_arr = xpx.at(combo._data_arr)[1, 5, 5].set(-5)
    combo._data_arr = xpx.at(combo._data_arr)[2, 5, 5].set(5)
    combo._data_arr = xpx.at(combo._data_arr)[3, 5, 5].set(-5)
    combo._data_arr = xpx.at(combo._data_arr)[4, 5, 5].set(25)
    combo.sigma_clipping(
        high_thresh=3, low_thresh=None, func="median", dev_func="mad_std"
    )
    assert bool(combo._data_arr_mask[4, 5, 5])
    assert not xp.any(combo._data_arr_mask[:4, ...])
    assert not xp.any(combo._data_arr_mask[5, ...])


def test_combiner_sigmaclip_low():
    # Five frames at 0 / -10 / +10 and a sixth at -1000. With a median
    # center and mad_std deviation the sixth frame is below the 3-sigma
    # lower bound at every pixel (median -5, bound ~-49), so it is masked
    # everywhere and the other five nowhere; high_thresh=None means 3 too.
    ccd_list = [
        CCDData(xp.zeros((10, 10)), unit=u.adu),
        CCDData(xp.zeros((10, 10)) - 10, unit=u.adu),
        CCDData(xp.zeros((10, 10)) + 10, unit=u.adu),
        CCDData(xp.zeros((10, 10)) - 10, unit=u.adu),
        CCDData(xp.zeros((10, 10)) + 10, unit=u.adu),
        CCDData(xp.zeros((10, 10)) - 1000, unit=u.adu),
    ]

    c = Combiner(ccd_list)
    c.sigma_clipping(high_thresh=None, low_thresh=3, func="median", dev_func="mad_std")
    assert xp.all(c._data_arr_mask[5, ...])
    assert not xp.any(c._data_arr_mask[:5, ...])


# test that the median combination works and returns a ccddata object
def test_combiner_median():
    ccd_data = ccd_data_func()
    ccd_list = [ccd_data, ccd_data, ccd_data]
    c = Combiner(ccd_list)
    ccd = c.median_combine()
    assert isinstance(ccd, CCDData)
    assert ccd.shape == (100, 100)
    assert ccd.unit == u.adu
    assert ccd.meta["NCOMBINE"] == len(ccd_list)


# test that the average combination works and returns a ccddata object
def test_combiner_average():
    ccd_data = ccd_data_func()
    ccd_list = [ccd_data, ccd_data, ccd_data]
    c = Combiner(ccd_list)
    ccd = c.average_combine()
    assert isinstance(ccd, CCDData)
    assert ccd.shape == (100, 100)
    assert ccd.unit == u.adu
    assert ccd.meta["NCOMBINE"] == len(ccd_list)


# test that the sum combination works and returns a ccddata object
def test_combiner_sum():
    ccd_data = ccd_data_func()
    ccd_list = [ccd_data, ccd_data, ccd_data]
    c = Combiner(ccd_list)
    ccd = c.sum_combine()
    assert isinstance(ccd, CCDData)
    assert ccd.shape == (100, 100)
    assert ccd.unit == u.adu
    assert ccd.meta["NCOMBINE"] == len(ccd_list)


# test weighted sum
def test_combiner_sum_weighted():
    ccd_data = CCDData(data=xp.asarray([[0.0, 1.0], [2.0, 3.0]]), unit="adu")
    ccd_list = [ccd_data, ccd_data, ccd_data]
    c = Combiner(ccd_list)
    c.weights = xp.asarray([1.0, 2.0, 3.0])
    ccd = c.sum_combine()
    expected_result = sum(w * d.data for w, d in zip(c.weights, ccd_list, strict=True))
    assert xp.all(xpx.isclose(ccd.data, expected_result))


# test weighted sum
def test_combiner_sum_weighted_by_pixel():
    ccd_data = CCDData(data=xp.asarray([[1, 2], [4, 8]]), unit="adu")
    ccd_list = [ccd_data, ccd_data, ccd_data]
    c = Combiner(ccd_list)
    # Weights below are chosen so that every entry in
    weights_pixel = [[8.0, 4.0], [2.0, 1.0]]
    c.weights = xp.asarray([weights_pixel] * 3)
    ccd = c.sum_combine()
    expected_result = xp.asarray([[24.0, 24.0], [24.0, 24.0]])
    assert xp.all(xpx.isclose(ccd.data, expected_result))


def test_combiner_sum_weighted_with_mask():
    mask = xp.asarray([[True, False]])
    ccd_list = [
        CCDData(xp.asarray([[1, 2]]), unit=u.adu, mask=mask),
        CCDData(xp.asarray([[10, 20]]), unit=u.adu),
    ]
    combiner = Combiner(ccd_list)
    combiner.weights = xp.asarray([1.0, 3.0])

    combined = combiner.sum_combine()

    expected = xp.asarray([[30.0, 62.0]])
    assert xp.all(xpx.isclose(combined.data, expected))


# This warning is generated by numpy and is expected when
# many pixels are masked.
@pytest.mark.filterwarnings(
    "ignore:Mean of empty slice:RuntimeWarning",
    "ignore:Degrees of freedom <= 0:RuntimeWarning",
)
def test_combiner_mask_average():
    # test data combined with mask is created correctly
    data = xp.zeros((10, 10))
    data = xpx.at(data)[5, 5].set(1)
    mask = data == 0
    ccd = CCDData(data, unit=u.adu, mask=mask)
    ccd_list = [ccd, ccd, ccd]
    c = Combiner(ccd_list)

    ccd = c.average_combine()

    # How can we assert anything about the data if all values
    # are masked?!
    # assert ccd.data[0, 0] == 0
    assert ccd.data[5, 5] == 1
    # Ensure that the mask is correctly applied to pixels that are fully masked
    assert ccd.mask[0, 0]
    assert not ccd.mask[5, 5]


def test_combiner_with_scaling():
    ccd_data = ccd_data_func()
    # The factors below are not particularly important; just avoid anything
    # whose average is 1.
    ccd_data_lower = CCDData(ccd_data.data * 3, unit=ccd_data.unit)
    ccd_data_higher = CCDData(ccd_data.data * 0.9, unit=ccd_data.unit)
    combiner = Combiner([ccd_data, ccd_data_higher, ccd_data_lower])
    scale_by_mean = _make_mean_scaler(ccd_data)
    combiner.scaling = scale_by_mean
    avg_ccd = combiner.average_combine()
    # Does the mean of the scaled arrays match the value to which it was
    # scaled?
    assert xp.all(xpx.isclose(xp.mean(avg_ccd.data), xp.mean(ccd_data.data)))
    assert avg_ccd.shape == ccd_data.shape
    median_ccd = combiner.median_combine()
    # Does median also scale to the correct value?
    assert xp.all(
        xpx.isclose(_overall_median(median_ccd.data), _overall_median(ccd_data.data))
    )

    # Set the scaling manually...
    combiner.scaling = [scale_by_mean(combiner._data_arr[i, ...]) for i in range(3)]
    avg_ccd = combiner.average_combine()
    assert xp.all(xpx.isclose(xp.mean(avg_ccd.data), xp.mean(ccd_data.data)))
    assert avg_ccd.shape == ccd_data.shape

    # Scale by a float
    avg_ccd = combiner.average_combine(scale_to=2.0)
    expected_avg = 2 * xp.mean(
        xp.stack((ccd_data.data, ccd_data_lower.data, ccd_data_higher.data))
    )
    assert xp.all(xpx.isclose(xp.mean(avg_ccd.data), expected_avg))
    assert avg_ccd.shape == ccd_data.shape


def test_combiner_scaling_fails():
    ccd_data = ccd_data_func()
    combiner = Combiner([ccd_data, ccd_data.copy()])
    # Should fail unless scaling is set to a function or list-like
    with pytest.raises(TypeError):
        combiner.scaling = 5

    # Should calendar because the scaling function is not the right shape
    with pytest.raises(ValueError):
        combiner.scaling = [5, 5, 5]


# test data combined with mask is created correctly
def test_combiner_mask_median():
    data = xp.zeros((10, 10))
    data = xpx.at(data)[5, 5].set(1)
    mask = data == 0
    ccd = CCDData(data, unit=u.adu, mask=mask)
    ccd_list = [ccd, ccd, ccd]
    c = Combiner(ccd_list)
    ccd = c.median_combine()
    # We should not check the data value for masked entries.
    # Instead, just check that entries are masked appropriately.
    assert ccd.mask[0, 0]
    assert ccd.data[5, 5] == 1
    assert not ccd.mask[5, 5]


# Ignore warnings generated because most values are masked
@pytest.mark.filterwarnings("ignore:Degrees of freedom <= 0:RuntimeWarning")
def test_combiner_mask_sum():
    # test data combined with mask is created correctly
    data = xp.zeros((10, 10))
    data = xpx.at(data)[5, 5].set(1)
    mask = data == 0
    ccd = CCDData(data, unit=u.adu, mask=mask)
    ccd_list = [ccd, ccd, ccd]
    c = Combiner(ccd_list)
    ccd = c.sum_combine()
    assert ccd.data[0, 0] == 0
    assert ccd.data[5, 5] == 3
    assert ccd.mask[0, 0]
    assert not ccd.mask[5, 5]


# Test that calling combine with a bad input raises an error
def test_combine_bad_input():
    with pytest.raises(ValueError, match="unrecognised input for list of images"):
        combine(1)

    with pytest.raises(ValueError, match="unrecognised combine method"):
        combine([1, 2, 3], method="bad_method")


# test combiner convenience function reads fits file and combine as expected
def test_combine_average_fitsimages():
    """
    Averaging a list of FITS file names with ``combine`` gives the same
    result as ``Combiner`` on the images read from those files.
    """
    fitsfile = get_pkg_data_filename("data/a8280271.fits", package="ccdproc.tests")
    ccd = CCDData.read(fitsfile, unit=u.adu)
    # Combiner takes its namespace from its data, so read the reference
    # into ``xp`` like ``combine`` does to compare like with like.
    ccd.data = xp.asarray(_native_numpy(ccd.data))
    ccd_list = [ccd] * 3
    c = Combiner(ccd_list)
    ccd_by_combiner = c.average_combine()

    fitsfilename_list = [fitsfile] * 3
    avgccd = combine(
        fitsfilename_list,
        output_file=None,
        method="average",
        unit=u.adu,
        array_package=xp,
    )
    # averaging same fits images should give back same fits image
    assert xp.all(xpx.isclose(avgccd.data, ccd_by_combiner.data))


def test_combine_numpyndarray():
    """Test of numpy ndarray implementation: #493

    Test the average combine using ``Combiner`` and ``combine`` with input
    ``img_list`` in the format of ``numpy.ndarray``.
    """
    fitsfile = get_pkg_data_filename("data/a8280271.fits")
    ccd = CCDData.read(fitsfile, unit=u.adu)
    # Combiner takes its namespace from its data, so read the reference
    # into ``xp`` like ``combine`` does to compare like with like.
    ccd.data = xp.asarray(_native_numpy(ccd.data))
    ccd_list = [ccd] * 3
    c = Combiner(ccd_list)
    ccd_by_combiner = c.average_combine()

    fitsfilename_list = [fitsfile] * 3
    avgccd = combine(
        fitsfilename_list,
        output_file=None,
        method="average",
        unit=u.adu,
        array_package=xp,
    )
    # averaging same fits images should give back same fits image
    assert xp.all(xpx.isclose(avgccd.data, ccd_by_combiner.data))


def test_combiner_result_dtype():
    """Regression test: #391

    The result should have the appropriate dtype not the dtype of the first
    input."""
    ccd = CCDData(xp.ones((3, 3), dtype=xp.uint16), unit="adu")
    ccd_times_2 = CCDData(ccd.data * 2, unit=ccd.unit)
    ccd_times_3 = CCDData(ccd.data * 3, unit=ccd.unit)
    res = combine([ccd, ccd_times_2])
    # The default dtype of Combiner is float64
    assert res.data.dtype == xp.float64
    ref = xp.ones((3, 3)) * 1.5
    assert xp.all(xpx.isclose(res.data, ref))
    res = combine([ccd, ccd_times_2, ccd_times_3], dtype=int)
    # The result dtype should be integer:
    assert xp.isdtype(res.data.dtype, "integral")
    # Compare with a Python int: an integer array and a float reference
    # cannot be promoted together under the array API standard.
    assert xp.all(res.data == 2)


def test_combiner_image_file_collection_input(tmp_path):
    # Regression check for #754
    ccd = ccd_data_func()
    for i in range(3):
        numpy_ccddata(ccd).write(tmp_path / f"ccd-{i}.fits")

    ifc = ImageFileCollection(tmp_path)
    ccds = list(ifc.ccds())

    # Need to convert these to the array namespace.
    for a_ccd in ccds:
        a_ccd.data = xp.asarray(a_ccd.data, dtype=xp.float64)
        if a_ccd.mask is not None:
            a_ccd.mask = xp.asarray(a_ccd.mask, dtype=xp.bool)
        if a_ccd.uncertainty is not None:
            a_ccd.uncertainty.array = xp.asarray(
                a_ccd.uncertainty.array, dtype=xp.float64
            )
    comb = Combiner(ccds)

    # Do this on a separate line from the assert to make debugging easier
    result = comb.average_combine()
    # ``result`` lands on the namespace's default device (the conversion
    # above did not request ``xp_device``), while ``ccd.data`` is on
    # ``xp_device``; compare via NumPy copies rather than requiring both
    # sides to share a device.
    assert_allclose(_to_numpy(ccd.data), _to_numpy(result.data))


def test_combine_image_file_collection_input(tmp_path):
    # Another regression check for #754 but this time with the
    # combine function instead of Combiner
    ccd = ccd_data_func()
    xp = array_api_compat.array_namespace(ccd.data)
    for i in range(3):
        numpy_ccddata(ccd).write(tmp_path / f"ccd-{i}.fits")

    ifc = ImageFileCollection(tmp_path, array_package=xp)

    comb_files = combine(
        ifc.files_filtered(include_path=True), method="average", array_package=xp
    )

    comb_ccds = combine(ifc.ccds(), method="average", array_package=xp)

    comb_string = combine(
        ",".join(ifc.files_filtered(include_path=True)),
        method="average",
        array_package=xp,
    )

    # The combine() results land on the namespace's default device, while
    # ``ccd.data`` is on ``xp_device``; compare via NumPy copies rather than
    # requiring both sides to share a device.
    assert_allclose(_to_numpy(ccd.data), _to_numpy(comb_files.data))
    assert_allclose(_to_numpy(ccd.data), _to_numpy(comb_ccds.data))
    assert_allclose(_to_numpy(ccd.data), _to_numpy(comb_string.data))

    with pytest.raises(FileNotFoundError):
        # This should fail because the test is not running in the
        # folder where the images are.
        _ = combine(ifc.files_filtered())


# test combiner convenience function works with list of ccddata objects
def test_combine_average_ccddata():
    fitsfile = get_pkg_data_filename("data/a8280271.fits")
    ccd = CCDData.read(fitsfile, unit=u.adu)
    # ``combine`` takes the namespace of CCDData input from its data, so
    # convert the data to the namespace ourselves.
    ccd.data = xp.asarray(_native_numpy(ccd.data))
    ccd_list = [ccd] * 3
    c = Combiner(ccd_list)
    ccd_by_combiner = c.average_combine()

    avgccd = combine(ccd_list, output_file=None, method="average", unit=u.adu)
    # averaging same ccdData should give back same images
    assert xp.all(xpx.isclose(avgccd.data, ccd_by_combiner.data))


# combine() sizes images without ``.nbytes``, which not every array library
# provides; check the count against the known element sizes.
@pytest.mark.parametrize(
    "dtype,element_size",
    [
        (xp.float32, 4),
        (xp.complex64, 8),
        (xp.complex128, 16),
    ],
)
def test_calculate_size_of_image(dtype, element_size):
    ccd = CCDData(
        xp.zeros((7, 5), dtype=dtype),
        unit=u.adu,
        mask=xp.zeros((7, 5), dtype=xp.bool),
    )
    # data (element_size bytes) plus bool mask (1 byte)
    assert _calculate_size_of_image(ccd) == 7 * 5 * (element_size + 1)


# test combiner convenience function reads fits file and
# and combine as expected when asked to run in limited memory
def test_combine_limitedmem_fitsimages():
    """
    ``combine`` of FITS file names under a ``mem_limit`` small enough to
    split the images into tiles matches ``Combiner`` on the whole images.

    The tiles are read and combined separately, so this pins that they are
    stitched back together correctly.
    """
    fitsfile = get_pkg_data_filename("data/a8280271.fits")
    ccd = CCDData.read(fitsfile, unit=u.adu)
    # Combiner takes its namespace from its data, so read the reference
    # into ``xp`` like ``combine`` does to compare like with like.
    ccd.data = xp.asarray(_native_numpy(ccd.data))
    ccd_list = [ccd] * 5
    c = Combiner(ccd_list)
    ccd_by_combiner = c.average_combine()

    fitsfilename_list = [fitsfile] * 5
    avgccd = combine(
        fitsfilename_list,
        output_file=None,
        method="average",
        mem_limit=1e6,
        unit=u.adu,
        array_package=xp,
    )
    # averaging same ccdData should give back same images
    assert xp.all(xpx.isclose(avgccd.data, ccd_by_combiner.data))


# test combiner convenience function reads fits file and
# and combine as expected when asked to run in limited memory with scaling
def test_combine_limitedmem_scale_fitsimages():
    """
    ``combine`` of FITS file names with a callable ``scale`` under a
    tiling ``mem_limit`` matches ``Combiner`` with the same scaling.

    The scale factors must come from the whole images, not from each tile,
    or tiles would be scaled differently.
    """
    fitsfile = get_pkg_data_filename("data/a8280271.fits")
    ccd = CCDData.read(fitsfile, unit=u.adu)
    # scale each array to the mean of the first image
    scale_by_mean = _make_mean_scaler(ccd)
    # Combiner takes its namespace from its data, so read the reference
    # into ``xp`` like ``combine`` does to compare like with like.
    ccd.data = xp.asarray(_native_numpy(ccd.data))
    ccd_list = [ccd] * 5
    c = Combiner(ccd_list)
    c.scaling = scale_by_mean
    ccd_by_combiner = c.average_combine()

    fitsfilename_list = [fitsfile] * 5
    avgccd = combine(
        fitsfilename_list,
        output_file=None,
        method="average",
        mem_limit=1e6,
        scale=scale_by_mean,
        unit=u.adu,
        array_package=xp,
    )

    assert xp.all(xpx.isclose(avgccd.data, ccd_by_combiner.data))


# test the optional uncertainty function in average_combine
def test_average_combine_uncertainty():
    ccd_data = ccd_data_func()
    ccd_list = [ccd_data, ccd_data, ccd_data]
    c = Combiner(ccd_list)
    ccd = c.average_combine(uncertainty_func=xp.sum)
    uncert_ref = xp.sum(c._data_arr, axis=0) / math.sqrt(3)
    assert xp.all(xpx.isclose(ccd.uncertainty.array, uncert_ref))

    # Compare this also to the "combine" call
    ccd2 = combine(ccd_list, method="average", combine_uncertainty_function=xp.sum)
    assert xp.all(xpx.isclose(ccd.data, ccd2.data))
    assert xp.all(xpx.isclose(ccd.uncertainty.array, ccd2.uncertainty.array))


# test the optional uncertainty function in median_combine
def test_median_combine_uncertainty():
    ccd_data = ccd_data_func()
    ccd_list = [ccd_data, ccd_data, ccd_data]
    c = Combiner(ccd_list)
    ccd = c.median_combine(uncertainty_func=xp.sum)
    uncert_ref = xp.sum(c._data_arr, axis=0) / math.sqrt(3)
    assert xp.all(xpx.isclose(ccd.uncertainty.array, uncert_ref))

    # Compare this also to the "combine" call
    ccd2 = combine(ccd_list, method="median", combine_uncertainty_function=xp.sum)
    assert xp.all(xpx.isclose(ccd.data, ccd2.data))
    assert xp.all(xpx.isclose(ccd.uncertainty.array, ccd2.uncertainty.array))


# test the optional uncertainty function in sum_combine
def test_sum_combine_uncertainty():
    ccd_data = ccd_data_func()
    ccd_list = [ccd_data, ccd_data, ccd_data]
    c = Combiner(ccd_list)
    ccd = c.sum_combine(uncertainty_func=xp.sum)
    uncert_ref = xp.sum(c._data_arr, axis=0) * math.sqrt(3)
    assert xp.all(xpx.isclose(ccd.uncertainty.array, uncert_ref))

    # Compare this also to the "combine" call
    ccd2 = combine(ccd_list, method="sum", combine_uncertainty_function=xp.sum)
    assert xp.all(xpx.isclose(ccd.data, ccd2.data))
    assert xp.all(xpx.isclose(ccd.uncertainty.array, ccd2.uncertainty.array))


@pytest.mark.parametrize("scale", ["function", "mean"])
def test_combine_ccd_with_uncertainty_and_mask_from_fits(scale, tmp_path):
    """
    ``combine`` works on FITS files that have an uncertainty and a mask.

    Notes
    -----
    This is a smoke test: combining three copies of one file must run with
    ``array_package`` set and give back the file's data. It checks neither
    the combined uncertainty nor the combined mask. It exists because the
    combined template is built from the first file, so reading its
    uncertainty and mask into the array package is on the path of every
    such call.
    """
    fitsfile = get_pkg_data_filename("data/a8280271.fits", package="ccdproc.tests")
    ccd_data = CCDData.read(fitsfile, unit=u.adu)
    ccd_data.data = xp.asarray(ccd_data.data, dtype=xp.float64)
    # A NumPy mask, as read from a file; create_deviation moves it to the
    # data's namespace and device.
    ccd_data.mask = np.zeros(ccd_data.data.shape, dtype=bool)
    if scale == "function":
        scale_by_mean = _make_mean_scaler(ccd_data)
    else:
        scale_by_mean = [1.0, 1.0, 1.0]

    ccd_data = create_deviation(
        ccd_data, gain=1.0 * u.electron / u.adu, readnoise=5 * u.electron
    )
    # create_deviation keeps the mask in the data's namespace, and astropy's
    # FITS writer can only save a NumPy mask.
    ccd_data.mask = _to_numpy(ccd_data.mask)
    fits_with_uncertainty = tmp_path / "test.fits"
    ccd_data.write(fits_with_uncertainty)

    ccd2 = combine(
        [fits_with_uncertainty] * 3,
        method="average",
        array_package=xp,
        scale=scale_by_mean,
    )
    assert xp.all(xpx.isclose(ccd2.data, ccd_data.data))


# Ignore warnings generated because most values are masked and we divide
# by zero in at least one place
@pytest.mark.filterwarnings(
    "ignore:Mean of empty slice:RuntimeWarning",
    "ignore:Degrees of freedom <= 0:RuntimeWarning",
    "ignore:invalid value encountered in divide:RuntimeWarning",
)
@pytest.mark.parametrize("mask_point", [True, False])
@pytest.mark.parametrize(
    "comb_func", ["average_combine", "median_combine", "sum_combine"]
)
def test_combine_result_uncertainty_and_mask(comb_func, mask_point):
    # Regression test for #774
    # Turns out combine does not return an uncertainty or mask if the input
    # CCDData has no uncertainty or mask, which makes very little sense.
    ccd_data = ccd_data_func()

    # Make sure the initial ccd_data has no uncertainty, which was the condition that
    # led to no uncertainty being returned.
    assert ccd_data.uncertainty is None

    if mask_point:
        # Make one pixel really negative so we can clip it and guarantee a resulting
        # pixel is masked.
        # Handle case where array is immutable by using array_api_extra,
        # which provides at for all array libraries.
        ccd_data.data = xpx.at(ccd_data.data)[0, 0].set(-1000)

    ccd_list = [ccd_data, ccd_data, ccd_data]
    c = Combiner(ccd_list)

    c.minmax_clipping(min_clip=-100)

    expected_result = getattr(c, comb_func)()

    # Just need the first part of the name for the combine function
    combine_method_name = comb_func.split("_")[0]

    ccd_comb = combine(
        ccd_list, method=combine_method_name, minmax_clip=True, minmax_clip_min=-100
    )

    assert xp.all(
        xpx.isclose(
            ccd_comb.uncertainty.array,
            expected_result.uncertainty.array,
            equal_nan=True,
        )
    )

    # Check that the right point is masked, and only one point is
    # masked
    assert expected_result.mask[0, 0] == mask_point
    assert int(xp.count_nonzero(expected_result.mask)) == int(mask_point)
    assert ccd_comb.mask[0, 0] == mask_point
    assert int(xp.count_nonzero(ccd_comb.mask)) == int(mask_point)


def test_combine_overwrite_output(tmp_path):
    """
    The combine function should *not* overwrite the result file
    unless the overwrite_output argument is True
    """
    output_file = tmp_path / "fake.fits"

    ccd = CCDData(xp.ones((3, 3)), unit="adu")
    ccd_times_2 = CCDData(ccd.data * 2, unit=ccd.unit)

    # Make sure we have a file to overwrite
    ccd.write(output_file)
    # Test that overwrite does NOT happen by default
    with pytest.raises(OSError, match="fake.fits already exists"):
        res = combine([ccd, ccd_times_2], output_file=str(output_file))

    # Should be no error here...
    # The default dtype of Combiner is float64
    res = combine([ccd, ccd_times_2], output_file=output_file, overwrite_output=True)

    # The returned result must still be in the array namespace, with its
    # uncertainty and mask; only the file is written from a NumPy copy.
    xp_compat = array_api_compat.array_namespace(xp.asarray(0))
    for arr in (res.data, res.uncertainty.array, res.mask):
        assert array_api_compat.array_namespace(arr) is xp_compat

    # Need to convert this to the array namespace.
    res_from_disk = CCDData.read(output_file)
    assert res_from_disk.uncertainty is not None
    assert res_from_disk.mask is not None
    res_from_disk.data = xp.asarray(_native_numpy(res_from_disk.data))

    # Data should be the same
    assert xp.all(xpx.isclose(res.data, res_from_disk.data))


# test resulting uncertainty is corrected for the number of images
def test_combiner_uncertainty_average():
    ccd_list = [
        CCDData(xp.ones((10, 10)), unit=u.adu),
        CCDData(xp.ones((10, 10)) * 2, unit=u.adu),
    ]
    c = Combiner(ccd_list)
    ccd = c.average_combine()
    # Just the standard deviation of ccd data.
    ref_uncertainty = xp.ones((10, 10)) / 2
    # Correction because we combined two images.
    ref_uncertainty /= xp.sqrt(xp.asarray(2.0))
    assert xp.all(xpx.isclose(ccd.uncertainty.array, ref_uncertainty))


# test resulting uncertainty is corrected for the number of images (with mask)
def test_combiner_uncertainty_average_mask():
    mask = xp.zeros((10, 10), dtype=xp.bool)
    mask = xpx.at(mask)[5, 5].set(True)
    ccd_with_mask = CCDData(xp.ones((10, 10)), unit=u.adu, mask=mask)
    ccd_list = [
        ccd_with_mask,
        CCDData(xp.ones((10, 10)) * 2, unit=u.adu),
        CCDData(xp.ones((10, 10)) * 3, unit=u.adu),
    ]
    c = Combiner(ccd_list)
    ccd = c.average_combine()
    # Just the standard deviation of ccd data.
    ref_uncertainty = xp.ones((10, 10)) * xp.std(xp.asarray([1.0, 2.0, 3.0]))
    # Correction because we combined two images.
    ref_uncertainty /= xp.sqrt(xp.asarray(3.0))
    ref_uncertainty = xpx.at(ref_uncertainty)[5, 5].set(
        xp.std(xp.asarray([2.0, 3.0])) / xp.sqrt(xp.asarray(2.0))
    )
    assert xp.all(xpx.isclose(ccd.uncertainty.array, ref_uncertainty))


# test resulting uncertainty is corrected for the number of images (with mask)
def test_combiner_uncertainty_median_mask():
    mad_to_sigma = 1.482602218505602
    mask = xp.zeros((10, 10), dtype=xp.bool)
    mask = xpx.at(mask)[5, 5].set(True)
    ccd_with_mask = CCDData(xp.ones((10, 10)), unit=u.adu, mask=mask)
    ccd_list = [
        ccd_with_mask,
        CCDData(xp.ones((10, 10)) * 2, unit=u.adu),
        CCDData(xp.ones((10, 10)) * 3, unit=u.adu),
    ]
    c = Combiner(ccd_list)
    ccd = c.median_combine()
    # Just the standard deviation of ccd data.
    # It turns out that the expression below evaluates to a np.float64, which
    # introduces numpy into the array namespace, which raises an error
    # when arrat_api_compat tries to figure out the namespace. Casting
    # it to a regular float fixes that.
    ref_uncertainty = xp.ones((10, 10)) * float(mad_to_sigma * mad([1, 2, 3]))
    # Correction because we combined two images.
    ref_uncertainty /= xp.sqrt(xp.asarray(3.0))  # 0.855980789955
    med_value = float(mad_to_sigma * mad([2, 3])) / float(xp.sqrt(xp.asarray(2.0)))
    ref_uncertainty = xpx.at(ref_uncertainty)[5, 5].set(med_value)  # 0.524179041254
    assert xp.all(xpx.isclose(ccd.uncertainty.array, ref_uncertainty))


# test resulting uncertainty is corrected for the number of images (with mask)
def test_combiner_uncertainty_sum_mask():
    mask = xp.zeros((10, 10), dtype=xp.bool)
    mask = xpx.at(mask)[5, 5].set(True)
    ccd_with_mask = CCDData(xp.ones((10, 10)), unit=u.adu, mask=mask)
    ccd_list = [
        ccd_with_mask,
        CCDData(xp.ones((10, 10)) * 2, unit=u.adu),
        CCDData(xp.ones((10, 10)) * 3, unit=u.adu),
    ]
    c = Combiner(ccd_list)
    ccd = c.sum_combine()
    # Just the standard deviation of ccd data.
    ref_uncertainty = xp.ones((10, 10)) * xp.std(xp.asarray([1.0, 2.0, 3.0]))
    ref_uncertainty *= xp.sqrt(xp.asarray(3.0))
    ref_uncertainty = xpx.at(ref_uncertainty)[5, 5].set(
        xp.std(xp.asarray([2.0, 3.0])) * xp.sqrt(xp.asarray(2.0))
    )
    assert xp.all(xpx.isclose(ccd.uncertainty.array, ref_uncertainty))


def test_combiner_3d():
    data1 = CCDData(3 * xp.ones((5, 5, 5)), unit=u.adu)
    data2 = CCDData(2 * xp.ones((5, 5, 5)), unit=u.adu)
    data3 = CCDData(4 * xp.ones((5, 5, 5)), unit=u.adu)

    ccd_list = [data1, data2, data3]

    c = Combiner(ccd_list)
    assert c._data_arr.shape == (3, 5, 5, 5)
    assert c._data_arr_mask.shape == (3, 5, 5, 5)

    ccd = c.average_combine()
    assert ccd.shape == (5, 5, 5)
    assert xp.all(xpx.isclose(ccd.data, data1.data))


def test_3d_combiner_with_scaling():
    ccd_data = ccd_data_func()
    # The factors below are not particularly important; just avoid anything
    # whose average is 1.
    ccd_data = CCDData(xp.ones((5, 5, 5)), unit=u.adu)
    ccd_data_lower = CCDData(3 * xp.ones((5, 5, 5)), unit=u.adu)
    ccd_data_higher = CCDData(0.9 * xp.ones((5, 5, 5)), unit=u.adu)
    combiner = Combiner([ccd_data, ccd_data_higher, ccd_data_lower])
    scale_by_mean = _make_mean_scaler(ccd_data)

    combiner.scaling = scale_by_mean
    avg_ccd = combiner.average_combine()
    # Does the mean of the scaled arrays match the value to which it was
    # scaled?
    assert xp.all(xpx.isclose(xp.mean(avg_ccd.data), xp.mean(ccd_data.data)))
    assert avg_ccd.shape == ccd_data.shape
    median_ccd = combiner.median_combine()
    # Does median also scale to the correct value?
    assert xp.all(
        xpx.isclose(_overall_median(median_ccd.data), _overall_median(ccd_data.data))
    )

    # Set the scaling manually...
    combiner.scaling = [scale_by_mean(combiner._data_arr[i, ...]) for i in range(3)]
    avg_ccd = combiner.average_combine()
    assert xp.all(xpx.isclose(xp.mean(avg_ccd.data), xp.mean(ccd_data.data)))
    assert avg_ccd.shape == ccd_data.shape


def test_clip_extrema_stays_in_array_namespace_and_device():
    data = [
        [[9.0, 2.0, 7.0], [4.0, 8.0, 1.0]],
        [[3.0, 6.0, 5.0], [9.0, 2.0, 8.0]],
        [[6.0, 1.0, 4.0], [2.0, 7.0, 3.0]],
    ]

    c = Combiner(
        [CCDData(xp.asarray(image, device=xp_device), unit=u.adu) for image in data]
    )
    c.clip_extrema(nlow=1, nhigh=1)

    expected_mask = xp.asarray(
        [
            [[True, False, True], [False, True, True]],
            [[True, True, False], [True, True, True]],
            [[False, True, True], [True, False, False]],
        ],
        device=xp_device,
    )
    assert array_api_compat.array_namespace(c._data_arr_mask) is xp
    assert array_api_compat.device(c.mask) == array_api_compat.device(c.data)
    assert xp.all(c.mask == expected_mask)


def test_clip_extrema_masks_expected_indices():
    # pixel [0, 0] is a 3-way tie at 5.0; with the standard's stable=True
    # argsort the last tied image (index 3) is the one nhigh masks --
    # identical to the pre-rewrite behavior for this input.
    data = [[[5.0, 1.0]], [[5.0, 4.0]], [[3.0, 2.0]], [[5.0, 3.0]]]

    c = Combiner(
        [CCDData(xp.asarray(image, device=xp_device), unit=u.adu) for image in data]
    )
    c.clip_extrema(nlow=1, nhigh=1)

    expected_mask = xp.asarray(
        [
            [[False, True]],
            [[False, True]],
            [[True, False]],
            [[True, False]],
        ],
        device=xp_device,
    )
    assert xp.all(c.mask == expected_mask)


def test_clip_extrema_3d():
    ccdlist = [
        CCDData(xp.ones((3, 3, 3)) * 90.0, unit="adu"),
        CCDData(xp.ones((3, 3, 3)) * 20.0, unit="adu"),
        CCDData(xp.ones((3, 3, 3)) * 10.0, unit="adu"),
        CCDData(xp.ones((3, 3, 3)) * 40.0, unit="adu"),
        CCDData(xp.ones((3, 3, 3)) * 25.0, unit="adu"),
        CCDData(xp.ones((3, 3, 3)) * 35.0, unit="adu"),
    ]
    c = Combiner(ccdlist)
    c.clip_extrema(nlow=1, nhigh=1)
    result = c.average_combine()
    expected = CCDData(xp.ones((3, 3, 3)) * 30, unit="adu")
    assert xp.all(xpx.isclose(result.data, expected.data))


@pytest.mark.parametrize(
    "comb_func", ["average_combine", "median_combine", "sum_combine"]
)
def test_writeable_after_combine(tmpdir, comb_func):
    ccd_data = ccd_data_func()
    tmp_file = tmpdir.join("tmp.fits")
    from ..combiner import Combiner

    combined = Combiner([ccd_data for _ in range(3)])
    ccd2 = getattr(combined, comb_func)()
    # This should not fail because the resulting uncertainty has a mask
    numpy_ccddata(ccd2).write(tmp_file.strpath)


def test_clip_extrema_alone():
    ccdlist = [
        CCDData(xp.ones((3, 5)) * 90.0, unit="adu"),
        CCDData(xp.ones((3, 5)) * 20.0, unit="adu"),
        CCDData(xp.ones((3, 5)) * 10.0, unit="adu"),
        CCDData(xp.ones((3, 5)) * 40.0, unit="adu"),
        CCDData(xp.ones((3, 5)) * 25.0, unit="adu"),
        CCDData(xp.ones((3, 5)) * 35.0, unit="adu"),
    ]
    ccdlist[0].data = xpx.at(ccdlist[0].data)[0, 1].set(3.1)
    ccdlist[1].data = xpx.at(ccdlist[1].data)[1, 2].set(100.1)
    ccdlist[1].data = xpx.at(ccdlist[1].data)[2, 0].set(100.1)
    c = Combiner(ccdlist)
    c.clip_extrema(nlow=1, nhigh=1)
    result = c.average_combine()
    expected = xp.asarray(
        [
            [30.0, 22.5, 30.0, 30.0, 30.0],
            [30.0, 30.0, 47.5, 30.0, 30.0],
            [47.5, 30.0, 30.0, 30.0, 30.0],
        ]
    )
    assert xp.all(xpx.isclose(result.data, expected))


def test_clip_extrema_via_combine():
    ccdlist = [
        CCDData(xp.ones((3, 5)) * 90.0, unit="adu"),
        CCDData(xp.ones((3, 5)) * 20.0, unit="adu"),
        CCDData(xp.ones((3, 5)) * 10.0, unit="adu"),
        CCDData(xp.ones((3, 5)) * 40.0, unit="adu"),
        CCDData(xp.ones((3, 5)) * 25.0, unit="adu"),
        CCDData(xp.ones((3, 5)) * 35.0, unit="adu"),
    ]
    ccdlist[0].data = xpx.at(ccdlist[0].data)[0, 1].set(3.1)
    ccdlist[1].data = xpx.at(ccdlist[1].data)[1, 2].set(100.1)
    ccdlist[1].data = xpx.at(ccdlist[1].data)[2, 0].set(100.1)
    result = combine(
        ccdlist,
        clip_extrema=True,
        nlow=1,
        nhigh=1,
    )
    expected = xp.asarray(
        [
            [30.0, 22.5, 30.0, 30.0, 30.0],
            [30.0, 30.0, 47.5, 30.0, 30.0],
            [47.5, 30.0, 30.0, 30.0, 30.0],
        ]
    )
    assert xp.all(xpx.isclose(result.data, expected))


def test_clip_extrema_with_other_rejection():
    ccdlist = [
        CCDData(xp.ones((3, 5)) * 90.0, unit="adu"),
        CCDData(xp.ones((3, 5)) * 20.0, unit="adu"),
        CCDData(xp.ones((3, 5)) * 10.0, unit="adu"),
        CCDData(xp.ones((3, 5)) * 40.0, unit="adu"),
        CCDData(xp.ones((3, 5)) * 25.0, unit="adu"),
        CCDData(xp.ones((3, 5)) * 35.0, unit="adu"),
    ]
    ccdlist[0].data = xpx.at(ccdlist[0].data)[0, 1].set(3.1)
    ccdlist[1].data = xpx.at(ccdlist[1].data)[1, 2].set(100.1)
    ccdlist[1].data = xpx.at(ccdlist[1].data)[2, 0].set(100.1)
    c = Combiner(ccdlist)
    # Reject ccdlist[1].data[1,2] by other means
    c._data_arr_mask = xpx.at(c._data_arr_mask)[1, 1, 2].set(True)
    # Reject ccdlist[1].data[1,2] by other means
    c._data_arr_mask = xpx.at(c._data_arr_mask)[3, 0, 0].set(True)

    c.clip_extrema(nlow=1, nhigh=1)
    result = c.average_combine()
    expected = xp.asarray(
        [
            [80.0 / 3.0, 22.5, 30.0, 30.0, 30.0],
            [30.0, 30.0, 47.5, 30.0, 30.0],
            [47.5, 30.0, 30.0, 30.0, 30.0],
        ]
    )
    assert xp.all(xpx.isclose(result.data, expected))


# The expected values below assume an image that is 2000x2000
@pytest.mark.parametrize(
    "num_chunks, expected",
    [
        (53, (37, 2000)),
        (1500, (1, 2000)),
        (2001, (1, 1000)),
        (2999, (1, 1000)),
        (10000, (1, 333)),
    ],
)
def test_ystep_calculation(num_chunks, expected):
    # Regression test for
    # https://github.com/astropy/ccdproc/issues/639
    # See that issue for the motivation for the choice of
    # image size and number of chunks in the test below.

    xstep, ystep = _calculate_step_sizes(2000, 2000, num_chunks)
    assert xstep == expected[0] and ystep == expected[1]


def test_combiner_gen():
    ccd_data = ccd_data_func()

    def create_gen():
        yield ccd_data
        yield ccd_data
        yield ccd_data

    c = Combiner(create_gen())
    assert c._data_arr.shape == (3, 100, 100)
    assert c._data_arr_mask.shape == (3, 100, 100)


@pytest.mark.parametrize(
    "comb_func", ["average_combine", "median_combine", "sum_combine"]
)
def test_combiner_with_scaling_uncertainty(comb_func):
    # A regression test for #719, in which it was pointed out that the
    # uncertainty was not properly calculated from scaled data in
    # median_combine

    ccd_data = ccd_data_func()
    # The factors below are not particularly important; just avoid anything
    # whose average is 1.
    ccd_data_lower = CCDData(ccd_data.data * 3, unit=ccd_data.unit)
    ccd_data_higher = CCDData(ccd_data.data * 0.9, unit=ccd_data.unit)

    combiner = Combiner([ccd_data, ccd_data_higher, ccd_data_lower])
    # scale each array to the mean of the first image
    scale_by_mean = _make_mean_scaler(ccd_data)
    combiner.scaling = scale_by_mean

    scaled_ccds = xp.stack(
        [
            ccd_data.data * scale_by_mean(ccd_data.data),
            ccd_data_lower.data * scale_by_mean(ccd_data_lower.data),
            ccd_data_higher.data * scale_by_mean(ccd_data_higher.data),
        ]
    )

    avg_ccd = getattr(combiner, comb_func)()

    if comb_func != "median_combine":
        uncertainty_func = _default_std(xp=xp)
    else:
        uncertainty_func = sigma_func

    expected_unc = uncertainty_func(scaled_ccds, axis=0)

    assert xp.all(xpx.isclose(avg_ccd.uncertainty.array, expected_unc, atol=1e-10))


@pytest.mark.parametrize(
    "comb_func", ["average_combine", "median_combine", "sum_combine"]
)
def test_user_supplied_combine_func_that_relies_on_masks(comb_func):
    # Test to make sure that setting some values to NaN internally
    # does not affect results when the user supplies a function that
    # uses masks to screen out bad data.

    data = xp.ones((10, 10))
    data = xpx.at(data)[5, 5].set(2)
    mask = data == 2
    ccd = CCDData(data, unit=u.adu, mask=mask)
    # Same, but no mask
    ccd2 = CCDData(data, unit=u.adu)

    ccd_list = [ccd, ccd, ccd2]
    c = Combiner(ccd_list)

    if comb_func == "sum_combine":

        def my_summer(data, mask, axis=None):
            xp = array_api_compat.array_namespace(data)
            new_data = []
            for i in range(data.shape[0]):
                if mask[i, ...] is not None:
                    new_data.append(
                        xp.where(
                            mask[i, ...], xp.zeros_like(data[i, ...]), data[i, ...]
                        )
                    )
                else:
                    new_data.append(xp.zeros_like(data[i, ...]))

            new_data = xp.stack(new_data)

            def sum_func(_, axis=axis):
                return xp.sum(new_data, axis=axis)

        expected_result = 3 * data
        actual_result = c.sum_combine(sum_func=my_summer(c._data_arr, c._data_arr_mask))
    elif comb_func == "average_combine":
        expected_result = data
        actual_result = c.average_combine(scale_func=xp.mean)
    elif comb_func == "median_combine":
        expected_result = data
        actual_result = c.median_combine(median_func=partial(nanmedian, xp=xp))

    # Two of the three values are masked, so no matter what the combination
    # method is the result in this pixel should be 2.
    expected_result = xpx.at(expected_result)[5, 5].set(2)

    assert xp.all(xpx.isclose(expected_result, actual_result.data))


# Regression tests for #982: combine()'s ``array_package`` only normalised
# an already-instantiated array (via array_api_compat.array_namespace), so a
# raw array module (e.g. plain ``numpy`` or ``dask.array``, as opposed to
# ``array_api_compat.numpy``/``array_api_compat.dask.array``) passed through
# unnormalised into code that relies on array-API features the raw module
# does not provide.
def test_combine_array_package_raw_module(tmp_path):
    """A raw array module passed as ``array_package`` should be normalised
    to its array-api-compat namespace.
    """
    ccd = CCDData(np.arange(9, dtype=float).reshape(3, 3), unit=u.adu)
    files = []
    for i in range(3):
        path = tmp_path / f"raw-module-{i}.fits"
        ccd.write(path)
        files.append(str(path))

    result = combine(files, array_package=np, unit="adu")
    assert array_api_compat.is_numpy_array(result.data)

    # On strict and jax, the suite's own ``xp`` fixture is itself a raw
    # module (``array_api_strict``/``jax.numpy`` imported directly, not
    # through array_api_compat), so this also exercises the raw-module
    # path of #982 on those backends without a separate test case.
    result = combine(files, array_package=xp, unit="adu")
    expected_xp = array_api_compat.array_namespace(xp.asarray(0))
    assert array_api_compat.array_namespace(result.data) is expected_xp


def test_combine_array_package_dask_module(tmp_path):
    """Regression test for #982.

    Passing the raw ``dask.array`` module (rather than its
    array-api-compat wrapper, ``array_api_compat.dask.array``) as
    ``array_package`` used to reach ``dask.array.from_array`` with an
    unsupported ``device=`` keyword, raising ``TypeError: from_array() got
    an unexpected keyword argument 'device'``.
    """
    dask = pytest.importorskip("dask.array")

    ccd = CCDData(np.arange(9, dtype=float).reshape(3, 3), unit=u.adu)
    files = []
    for i in range(3):
        path = tmp_path / f"raw-dask-{i}.fits"
        ccd.write(path)
        files.append(str(path))

    result = combine(files, array_package=dask, unit="adu")
    assert array_api_compat.is_dask_array(result.data)


def test_combine_tiled_converts_only_tiles_of_files(tmp_path, monkeypatch):
    """
    When ``mem_limit`` splits the images into tiles, ``combine`` converts
    only each tile of a file into the array namespace, never the whole file
    again for every tile.

    Notes
    -----
    Files are read whole for every tile. Converting the whole file before
    slicing out the tile made a full copy of every file for every tile,
    because FITS data are big-endian and each conversion copies: for three
    200 x 200 images and ``mem_limit=2e5``, 3.5 million converted values
    where the tiles need 160 thousand.
    The result is the same either way, so only the shapes of the converted
    images show the difference. The template, the first file, is the one
    whole image converted.
    """
    rng = np.random.default_rng(1028)
    files = []
    for i in range(3):
        path = tmp_path / f"flat-{i}.fits"
        CCDData(rng.normal(1000, 10, (100, 100)).astype(np.float32), unit=u.adu).write(
            path
        )
        files.append(str(path))

    converted_shapes = []
    convert = combiner_module._ccddata_from_numpy

    def recording_convert(ccd, *args, **kwargs):
        converted_shapes.append(ccd.shape)
        return convert(ccd, *args, **kwargs)

    monkeypatch.setattr(combiner_module, "_ccddata_from_numpy", recording_convert)

    combine(files, array_package=xp, mem_limit=2e5)

    template_shape, *tile_shapes = converted_shapes
    assert template_shape == (100, 100)
    # Tiling happened, so there are more conversions than files ...
    assert len(tile_shapes) > len(files)
    # ... and each of them is a tile, not a whole image.
    assert all(shape != (100, 100) for shape in tile_shapes)


@pytest.mark.parametrize("file_first", [True, False], ids=["file-first", "ccd-first"])
def test_combine_callable_scale_sees_dtype_data(tmp_path, file_first):
    """
    A callable ``scale`` in ``combine`` gets every image cast to ``dtype``,
    whether it was read from a file or passed in memory, as ``Combiner``
    casts its data before applying one.

    Notes
    -----
    Raw frames are usually integers. A scale such as ``1 / xp.mean(data)``
    fails on array-api-strict for integer data, so an image that reached the
    callable uncast broke a mixed list there while the same images worked
    in ``Combiner``. Casting only the files, and not the images in memory,
    is the mistake this pins.
    """
    raw = np.arange(1, 13, dtype=np.int16).reshape(3, 4)
    path = tmp_path / "raw.fits"
    CCDData(raw, unit=u.adu).write(path)
    in_memory = CCDData(to_xp(2 * raw), unit=u.adu)
    img_list = [str(path), in_memory] if file_first else [in_memory, str(path)]
    seen_dtypes = []

    def inverse_mean(data):
        seen_dtypes.append(data.dtype)
        return 1 / xp.mean(data)

    combine(img_list, scale=inverse_mean)

    assert seen_dtypes == [xp.float64, xp.float64]


@pytest.mark.parametrize("file_first", [True, False], ids=["file-first", "ccd-first"])
def test_combine_mixed_file_and_ccddata_follows_the_ccddata(tmp_path, file_first):
    """
    A list mixing a file name and an image in memory, with no
    ``array_package``, combines in the array library and on the device of
    the image in memory, whichever comes first.

    Notes
    -----
    Files always read as NumPy; unless ``combine`` reads them into the
    namespace of the images in memory, each tile's ``Combiner`` sees two
    array libraries and raises (#1025). Before #1025 the result depended on
    the order and the library: with the file first it was NumPy, or an
    error on array-api-strict, and with the image first jax failed under
    this suite's warning filters.
    """
    image = np.arange(1.0, 10.0).reshape(3, 3)
    path = tmp_path / "on-disk.fits"
    CCDData(image, unit=u.adu).write(path)
    in_memory = CCDData(to_xp(3 * image), unit=u.adu)
    img_list = [str(path), in_memory] if file_first else [in_memory, str(path)]

    result = combine(img_list)

    assert_same_namespace_and_device(result.data, in_memory.data)
    assert_allclose(_to_numpy(result.data), 2 * image)


@pytest.mark.parametrize("file_first", [True, False], ids=["file-first", "ccd-first"])
def test_combine_mixed_list_with_masked_file(tmp_path, file_first):
    """
    A masked file combined with an image in memory uses the file's mask,
    on the device of the image in memory, whichever comes first.

    Notes
    -----
    Regression test from the review of #1025: ``combine`` moved the file's
    mask onto the device of the image in memory, and slicing the file's
    CCDData into tiles runs the ``CCDData.mask`` setter, which converts to
    NumPy and so fails for a mask on a non-CPU device. Only the
    array-api-strict run, whose arrays are on a non-default device, could
    catch it.
    """
    image = np.arange(1.0, 10.0).reshape(3, 3)
    mask = np.zeros((3, 3), dtype=bool)
    mask[1, 1] = True
    path = tmp_path / "masked.fits"
    CCDData(image, unit=u.adu, mask=mask).write(path)
    in_memory = CCDData(to_xp(3 * image), unit=u.adu)
    img_list = [str(path), in_memory] if file_first else [in_memory, str(path)]

    result = combine(img_list)

    assert_same_namespace_and_device(result.data, in_memory.data)
    # The masked pixel is the in-memory value alone; the rest average.
    expected = 2 * image
    expected[1, 1] = 3 * image[1, 1]
    assert_allclose(_to_numpy(result.data), expected)
    assert not np.any(_to_numpy(result.mask))


@pytest.mark.parametrize("file_first", [True, False], ids=["file-first", "ccd-first"])
def test_combine_mixed_list_keeps_float64_file_precision(tmp_path, file_first):
    """
    A ``float64`` file combined with a ``float32`` image in memory keeps
    its ``float64`` values until ``combine`` casts it to its ``dtype``.

    Notes
    -----
    Guards the interaction of #1023 with #1025. ``combine`` reads files onto
    the device of the image in memory with ``_ccddata_from_numpy``. If that
    applied ``_from_numpy``'s floating dtype rule, meant for results
    computed from an input, the file would first be cast to the ``float32``
    of the image in memory, rounding ``1 + 2**-30`` to ``1``.
    """
    value = 1 + 2**-30
    path = tmp_path / "float64.fits"
    CCDData(np.full((3, 3), value), unit=u.adu).write(path)
    in_memory = CCDData(to_xp(np.zeros((3, 3), dtype=np.float32)), unit=u.adu)
    img_list = [str(path), in_memory] if file_first else [in_memory, str(path)]

    result = combine(img_list)

    assert result.data.dtype == xp.float64
    np.testing.assert_array_equal(_to_numpy(result.data), np.full((3, 3), value / 2))


@pytest.mark.parametrize("method", ["average", "median", "sum"])
@pytest.mark.parametrize(
    ("uncertainty_class", "uncertainty_unit"),
    [
        (VarianceUncertainty, u.Jy**2),
        (InverseVariance, u.Jy**-2),
        (StdDevUncertainty, u.mJy),
    ],
)
def test_combine_returns_standard_deviation(
    method, uncertainty_class, uncertainty_unit
):
    images = [
        CCDData(
            to_xp(np.full((2, 3), value)),
            unit=u.Jy,
            uncertainty=uncertainty_class(
                to_xp(np.ones((2, 3), dtype=np.float32)), unit=uncertainty_unit
            ),
        )
        for value in (1.0, 3.0, 7.0)
    ]
    expected = getattr(Combiner(images), f"{method}_combine")().uncertainty
    result = combine(images, method=method).uncertainty

    assert isinstance(result, StdDevUncertainty)
    assert result.unit == u.Jy
    assert result.array.dtype == xp.float32
    assert_allclose(_to_numpy(result.array), _to_numpy(expected.array), rtol=1e-6)


def test_combine_files_keeps_uncertainty_dtype(tmp_path):
    """
    ``combine`` of files with a float32 uncertainty into ``array_package``
    returns a float32 uncertainty, as it does for NumPy.

    Notes
    -----
    The result's uncertainty is the first file's, with each combined tile
    written into it. array-api-strict does not cast on assignment, so
    writing the float64 tiles into it raised ``TypeError: mismatched
    dtypes`` before #1025; the other libraries cast to float32.
    """
    ccd = CCDData(
        np.ones((3, 3)),
        unit=u.adu,
        uncertainty=StdDevUncertainty(np.ones((3, 3), dtype=np.float32)),
    )
    files = []
    for i in range(2):
        path = tmp_path / f"uncertainty-{i}.fits"
        ccd.write(path)
        files.append(str(path))

    result = combine(files, array_package=xp)

    assert result.uncertainty.array.dtype == xp.float32


def test_combine_array_package_disagreeing_with_ccddata_raises(tmp_path):
    """
    An ``array_package`` other than the array library of an image in memory
    raises ``TypeError`` naming that ``img_list`` entry and
    ``array_package``.

    ``array_package`` is the library to read files into; an image already
    in memory in another library is a mismatch the caller should resolve,
    e.g. a master read without ``array_package``. Converting it instead
    could be a silent copy through the host.
    """
    if array_api_compat.is_numpy_namespace(xp):
        requested = pytest.importorskip("dask.array")
    else:
        requested = xp
    path = tmp_path / "on-disk.fits"
    CCDData(np.ones((3, 3)), unit=u.adu).write(path)
    numpy_image = CCDData(np.ones((3, 3)), unit=u.adu)

    with pytest.raises(
        TypeError, match=r"img_list\[1\] comes from numpy but array_package is"
    ):
        combine([str(path), numpy_image], array_package=requested)


# Sigma clipping off numpy: Combiner.sigma_clipping hands numpy data to
# astropy.stats.sigma_clip and everything else to the array-API
# implementation _sigma_clip_mask. The tests below run the array-API
# implementation on every backend, numpy included, so that it is covered by
# the numpy coverage job, and check it against astropy's mask.


def _sigma_clip_datasets():
    """
    Numpy data sets that exercise the corners of astropy's mask; see the
    comment on each array below for the corner it targets.
    """
    rng = np.random.default_rng(929)
    # The plain case: planted outliers among otherwise normal values.
    normal = rng.normal(size=(8, 5, 4))
    normal[0, 0, 0] = 10.0
    normal[3, 1, 2] = -25.0
    normal[7, 4, 3] = 6.0
    normal[2, 2, 2] = -7.0

    # NaNs and infs that must always be masked, a NaN next to finite values
    # that must not drag the whole column with it, and an all-NaN column.
    nan_inf = normal.copy()
    nan_inf[1, 0, 1] = np.nan
    nan_inf[5, 3, 3] = np.nan
    nan_inf[2, 4, 0] = np.inf
    nan_inf[6, 1, 1] = -np.inf
    nan_inf[:, 1, 2] = np.nan  # an all-NaN column

    # One value barely above a constant slice: with std it is the only
    # thing inside the bounds; with mad_std the deviation is 0 and the
    # bounds collapse onto the center, so whether the 5.0s are rejected
    # comes down to strict "<"/">" comparisons, as astropy uses.
    zero_std = np.full((6, 3, 3), 5.0)
    zero_std[2, 1, 1] = 5.0 + 1e-12

    # One column that mean/mad_std clips entirely in the first iteration
    # (its MAD is tiny while its mean is far off), and one whose second
    # iteration has zero spread, next to two ordinary columns. Non-round
    # values, so that no value sits exactly on a bound (see the rounding
    # caveat in the _sigma_clip_mask Notes for why that would matter).
    collapse = rng.normal(size=(6, 2, 2))
    collapse[:, 0, 0] = [50.0, 0.1, -0.2, 0.05, 1.3, 2.7]
    collapse[:, 1, 1] = [0.0, 0.0, 0.0, 0.0, 0.0, 7.0]

    # Integer input; the helper must promote it to the namespace default
    # float before subtracting a float center (a strict namespace rejects
    # int - float), and the mask must still match astropy's.
    ints = np.array([[1, 50], [2, 51], [3, 52], [100, 53]])

    # Same corners as normal, in float32: pins the promotion in
    # _sigma_clip_mask that keeps a float32 clip matching astropy's, which
    # always computes in float64.
    float32 = normal.astype(np.float32)

    return {
        "normal": normal,
        "nan_inf": nan_inf,
        "zero_std": zero_std,
        "collapse": collapse,
        "int": ints,
        "float32": float32,
    }


# astropy's compiled path masks a slice that an iteration empties only once
# astropy/astropy#20331 is fixed (astropy PR #20393, released in 8.0.2);
# before that it kept iterating on the empty slice, read out of bounds and
# returned NaN bounds that left the slice's finite values unmasked. Once
# 8.0.2 is the floor in pyproject.toml, this flag, the numpy carve-out in
# _sigma_clip_reference and its ``checked`` line can all go: ``expected``
# then always masks an emptied slice and astropy's own mask always agrees.
_ASTROPY_MASKS_EMPTIED_SLICE = minversion(astropy, "8.0.2")


def _sigma_clip_reference(np_data, *, via_sigma_clipping=False, **kwargs):
    """
    Mask of ``astropy.stats.sigma_clip``'s final bounds applied to ``np_data``.

    Parameters
    ----------
    np_data : numpy.ndarray
        Data to clip, in numpy (the values the backend under test sees).
    via_sigma_clipping : bool, optional
        Whether the mask this reference will be compared against came from
        `~ccdproc.Combiner.sigma_clipping`, which hands numpy data to
        astropy, rather than from ``_sigma_clip_mask`` called directly.
        Only that route can see an unfixed astropy's emptied-slice
        behaviour. Default is `False`.
    **kwargs
        Passed to `astropy.stats.sigma_clip`: ``sigma_lower``,
        ``sigma_upper``, ``maxiters``, ``cenfunc``, ``stdfunc``, ``axis``.

    Returns
    -------
    numpy.ndarray of bool
        True where ``np_data`` is non-finite or outside the bounds of the
        last iteration. For string ``cenfunc``/``stdfunc`` this is also
        asserted to equal astropy's own mask, which is what numpy data get
        from ``Combiner.sigma_clipping``.

    Notes
    -----
    The bounds are what astropy's two code paths agree on. Its compiled
    path (string ``cenfunc`` and ``stdfunc``) masks the data outside the
    bounds of the last iteration. Its python loop (any callable) did the
    same with ``copy=False``, which is what ``Combiner.sigma_clipping``
    passes, up to astropy 8.0; from 8.1 (astropy#19858) it masks the union
    of every iteration's rejections whatever ``copy`` is. The two differ
    only when the bounds widen between iterations, which the mad_std cases
    of the data sets provoke. ``_sigma_clip_mask`` follows the compiled
    path, so the reference is built from the bounds. For the compiled path
    astropy's own mask is checked against it too: that is what numpy data
    get from ``Combiner.sigma_clipping``, and the other backends must
    agree with it.

    A slice that an iteration empties (also provoked by the mad_std cases)
    comes back with NaN bounds from the python loop and from the compiled
    path of astropy versions without the fix for astropy#20331 (astropy
    PR #20393, in 8.0.2), which iterated on over the empty slice; the
    fixed compiled path stops at the iteration that emptied the slice and
    returns its finite bounds and so masks the slice entirely, as
    ``_sigma_clip_mask`` does. NaN bounds therefore mean "everything in
    this slice rejected" -- except on the one path that does not do that,
    numpy data on an astropy without the fix, which
    `Combiner.sigma_clipping` hands straight to astropy. The reference has
    to produce what the code under test produces, so that term is dropped
    exactly there: ``via_sigma_clipping`` and a numpy namespace, the
    module level ``xp`` that every caller of this helper clips in. Reading
    the predicate here rather than caching it keeps the reference on the
    branch a call actually took: ``test_sigma_clipping_dispatch``
    monkeypatches ``array_api_compat.is_numpy_namespace`` to force the
    array API branch on numpy too. Astropy's own mask is checked for the
    same reason only where its bounds are finite (or the data are not); on
    a fixed astropy that is the whole array.
    """
    # Normalize a tuple axis once, up front: astropy's bottleneck dispatch
    # cannot take negative tuple entries, and the bounds shape below needs
    # the non-negative values too.
    axis = kwargs.get("axis", 0)
    if isinstance(axis, tuple):
        kwargs["axis"] = axis = tuple(ax % np_data.ndim for ax in axis)
    _, lower, upper = sigma_clip(
        np_data.copy(), masked=False, return_bounds=True, **kwargs
    )
    # The compiled path drops the clipped axes from the bounds while the
    # python loop keeps them with length one; either way, make them
    # broadcast. ``axis`` may be an int, a tuple of ints or None here.
    if axis is None:
        axes = tuple(range(np_data.ndim))
    elif isinstance(axis, tuple):
        axes = axis
    else:
        axes = (axis % np_data.ndim,)
    shape = tuple(1 if dim in axes else n for dim, n in enumerate(np_data.shape))
    lower = np.reshape(lower, shape)
    upper = np.reshape(upper, shape)
    emptied = np.isnan(lower)
    with np.errstate(invalid="ignore"):
        expected = ~np.isfinite(np_data) | (np_data < lower) | (np_data > upper)
    if _ASTROPY_MASKS_EMPTIED_SLICE or not (
        via_sigma_clipping and array_api_compat.is_numpy_namespace(xp)
    ):
        # An emptied slice: everything in it rejected.
        expected |= emptied

    if isinstance(kwargs.get("cenfunc", "median"), str) and isinstance(
        kwargs.get("stdfunc", "std"), str
    ):
        from_astropy = np.ma.getmaskarray(
            sigma_clip(np_data.copy(), masked=True, copy=False, **kwargs)
        )
        # An unfixed astropy leaves an emptied slice's finite values
        # unmasked. ``np.ones_like(emptied)`` has the bounds' reduced
        # shape, which cannot index the mask, hence the full-shape ones.
        checked = (
            np.ones(np_data.shape, dtype=bool)
            if _ASTROPY_MASKS_EMPTIED_SLICE
            else ~emptied | ~np.isfinite(np_data)
        )
        assert np.array_equal(from_astropy[checked], expected[checked])
    return expected


# This is a differential test: the only specification of _sigma_clip_mask is
# "astropy.stats.sigma_clip's bounds applied to the data" (see
# _sigma_clip_reference for why the bounds rather than astropy's mask), and
# astropy's behaviour has corners that no hand-written expectation would pin
# down (see the Notes of _sigma_clip_mask: final-bounds-not-union, None/0
# thresholds meaning 3, fully clipped slices, always-masked non-finite
# values, and the floating-point rounding caveat). The (cenfunc, stdfunc)
# pairs cover the string dispatch table plus a callable pair; (None, 0)
# exercises the None/0 -> 3 threshold rule. Wrapping the _sigma_clip_mask
# call in simplefilter("error") folds in silence on the all-NaN column of
# the nan_inf/float32 datasets (skipped on dask: a lazy backend only runs
# numpy's nan-functions on its chunks when the graph is computed, outside
# this test's control). No value in the datasets sits exactly on a bound
# (see the rounding caveat above) except where a corner intentionally
# provokes it. 6 datasets x 4 (cenfunc, stdfunc) pairs x 4 threshold pairs
# x 3 maxiters = 288 cases per backend.
@pytest.mark.filterwarnings("ignore::astropy.utils.exceptions.AstropyUserWarning")
@pytest.mark.filterwarnings("ignore:invalid value encountered:RuntimeWarning")
@pytest.mark.filterwarnings("ignore:Mean of empty slice:RuntimeWarning")
@pytest.mark.filterwarnings("ignore:Degrees of freedom <= 0:RuntimeWarning")
@pytest.mark.parametrize("maxiters", [1, 3, None])
@pytest.mark.parametrize(
    ("sigma_lower", "sigma_upper"), [(None, 0), (2, 2.5), (1.5, 1.5), (3, 1)]
)
@pytest.mark.parametrize(
    ("cenfunc", "stdfunc"),
    [
        ("median", "std"),
        ("mean", "std"),
        ("mean", "mad_std"),
        ("callable", "callable"),
    ],
)
@pytest.mark.parametrize("dataset", sorted(_sigma_clip_datasets()))
def test_sigma_clip_mask_matches_astropy(
    dataset, cenfunc, stdfunc, sigma_lower, sigma_upper, maxiters
):
    data = xp.asarray(_sigma_clip_datasets()[dataset], device=xp_device)
    # Build the reference from the backend's own values so that a backend
    # with a different default float width still sees identical data.
    np_data = _to_numpy(data)

    if cenfunc == "callable":
        xp_cenfunc, ref_cenfunc = partial(nanmean, xp=xp), np.nanmean
    else:
        xp_cenfunc = ref_cenfunc = cenfunc
    if stdfunc == "callable":
        xp_stdfunc, ref_stdfunc = partial(nanstd, xp=xp), np.nanstd
    else:
        xp_stdfunc = ref_stdfunc = stdfunc

    with warnings.catch_warnings():
        if not array_api_compat.is_dask_namespace(xp):
            warnings.simplefilter("error")
        result = _sigma_clip_mask(
            data,
            sigma_lower=sigma_lower,
            sigma_upper=sigma_upper,
            axis=0,
            maxiters=maxiters,
            cenfunc=xp_cenfunc,
            stdfunc=xp_stdfunc,
            xp=xp,
        )
    expected = _sigma_clip_reference(
        np_data,
        sigma_lower=sigma_lower,
        sigma_upper=sigma_upper,
        axis=0,
        maxiters=maxiters,
        cenfunc=ref_cenfunc,
        stdfunc=ref_stdfunc,
    )

    assert array_api_compat.array_namespace(result) is array_api_compat.array_namespace(
        data
    )
    assert array_api_compat.device(result) == array_api_compat.device(data)
    assert result.dtype == xp.bool
    assert result.shape == data.shape
    assert bool(xp.all(result == xp.asarray(expected, device=xp_device)))


def test_sigma_clip_mask_argument_handling():
    """
    Argument handling of _sigma_clip_mask that the differential grid does
    not reach: numpy-scalar thresholds are converted before they meet the
    data (a strict namespace rejects them in arithmetic), ``xp=None``
    resolves the namespace from the data, a negative axis counts from the
    end, and ``maxiters=0`` and unknown ``cenfunc``/``stdfunc`` strings
    raise. Axis validation itself is `_nanfuncs._setup`'s and is covered
    by ``test_nanfuncs.py::test_bad_axis``.
    """
    data = xp.asarray(_sigma_clip_datasets()["normal"], device=xp_device)

    expected = _sigma_clip_mask(data, sigma_lower=2, sigma_upper=2.5, xp=xp)
    result = _sigma_clip_mask(
        data, sigma_lower=np.int64(2), sigma_upper=np.float64(2.5), xp=xp
    )
    assert bool(xp.all(result == expected))

    # No xp= here: the helper resolves the namespace from the data.
    assert bool(xp.all(_sigma_clip_mask(data) == _sigma_clip_mask(data, xp=xp)))

    # A negative axis is normalised like numpy's.
    expected = _sigma_clip_mask(data, axis=2, xp=xp)
    assert bool(xp.all(_sigma_clip_mask(data, axis=-1, xp=xp) == expected))

    with pytest.raises(ValueError, match="maxiters"):
        _sigma_clip_mask(data, maxiters=0, xp=xp)

    with pytest.raises(ValueError, match="cenfunc must be one of"):
        _sigma_clip_mask(data, cenfunc="mode", xp=xp)
    with pytest.raises(ValueError, match="stdfunc must be one of"):
        _sigma_clip_mask(data, stdfunc="var", xp=xp)


# Axis forms beyond a single integer: _nanfuncs._setup flattens the data
# for ``axis=None`` and merges a tuple of axes into one, and the mask must
# come back in the shape and layout of the input on every backend.
@pytest.mark.parametrize("axis", [None, (0, 1), (1, 2), (0, -1)], ids=str)
def test_sigma_clip_mask_axis_forms(axis):
    data = xp.asarray(_sigma_clip_datasets()["normal"], device=xp_device)
    np_data = _to_numpy(data)

    result = _sigma_clip_mask(
        data, sigma_lower=2, sigma_upper=2, axis=axis, maxiters=2, xp=xp
    )

    expected = _sigma_clip_reference(
        np_data,
        sigma_lower=2,
        sigma_upper=2,
        axis=axis,
        maxiters=2,
        cenfunc="median",
        stdfunc="std",
    )

    assert result.shape == data.shape
    assert bool(xp.all(result == xp.asarray(expected, device=xp_device)))


def _std_nan_below_four(values, axis=None, *, xp):
    """
    ``nanstd``, but NaN for a slice with fewer than four values left.

    Notes
    -----
    A stand-in for the kind of user callable Copilot raised on #1009: one
    that returns NaN for a slice that still holds values, rather than only
    for the empty slice that ``_sigma_clip_mask``'s freeze block is named
    for. ``ddof`` is the realistic reason (``nanstd(..., ddof=1)`` on one
    remaining sample); a count threshold pins the same behaviour without
    depending on how many values a given iteration happens to leave.
    """
    remaining = xp.sum(xp.astype(~xp.isnan(values), xp.int32), axis=axis)
    deviation = nanstd(values, axis=axis, xp=xp)
    nan = xp.asarray(
        xp.nan, dtype=deviation.dtype, device=array_api_compat.device(values)
    )
    return xp.where(remaining < 4, nan, deviation)


def test_sigma_clip_mask_callable_nan_statistic():
    """
    A callable statistic that goes NaN on a slice that is *not* empty
    leaves that slice with exactly the earlier iterations' rejections
    masked, on every backend.

    Notes
    -----
    ``_sigma_clip_mask`` freezes a slice's bounds as soon as an iteration's
    statistics come back NaN. For the string options that only happens once
    an iteration has rejected every remaining value, but a callable may do
    it while values are left. Here ``stdfunc`` returns NaN once fewer than
    four values remain, so the first iteration rejects ``0.05`` and ``100``
    and iterations 2-5 keep the bounds that did it: the frozen bounds
    reject nothing more, because every value still in the slice survived
    them, so the two outliers stay masked and the three survivors do not.

    That ``F F F T T`` is the union of every iteration's rejections, which
    is what astropy's python loop masks from 8.1 (astropy#19858). Astropy
    8.0 and earlier applied the last iteration's bounds with ``copy=False``
    and so returned ``F F F F F``, and that is still what the numpy path of
    `~ccdproc.Combiner.sigma_clipping` gives for a callable on an astropy
    before 8.1, since it hands numpy data to astropy whatever the
    statistics are; this test therefore calls ``_sigma_clip_mask`` itself
    on every backend, numpy included.

    It also pins the answer to the simplification declined on #1009:
    replacing the freeze block with a ``| xp.isnan(lower)`` term in the
    final mask would mask all five values here, matching no astropy
    version, and detecting emptiness from the filtered data instead would
    leave the NaN bounds in place and unmask the two outliers.
    """
    data = xp.asarray(
        np.reshape([0.0, 0.0, 0.0, 0.05, 100.0], (5, 1, 1)), device=xp_device
    )

    result = _sigma_clip_mask(
        data,
        sigma_lower=1,
        sigma_upper=1,
        axis=0,
        maxiters=5,
        cenfunc="mean",
        stdfunc=partial(_std_nan_below_four, xp=xp),
        xp=xp,
    )

    expected = np.reshape([False, False, False, True, True], (5, 1, 1))
    assert bool(xp.all(result == xp.asarray(expected, device=xp_device)))


def _sigma_clip_ccd_list():
    """
    The ``normal`` set of `_sigma_clip_datasets` as a list of `CCDData`,
    one per slice along axis 0, as arrays of the backend under test.
    """
    data = _sigma_clip_datasets()["normal"]
    return [CCDData(xp.asarray(image, device=xp_device), unit=u.adu) for image in data]


@pytest.mark.parametrize("force_fallback", [False, True])
def test_sigma_clipping_dispatch(monkeypatch, force_fallback):
    """
    ``Combiner.sigma_clipping`` sends numpy data to astropy and everything
    else to ``_sigma_clip_mask``, with ``axis``/``maxiters``/``copy``
    reaching astropy correctly, an astropy-only kwarg such as ``grow``
    raising off the numpy path, the ``use_astropy`` deprecation warning
    raised on both paths, and a pre-existing mask preserved either way.
    ``force_fallback`` forces the array-API branch on every backend, numpy
    included, so the numpy coverage job sees it too.
    """
    if force_fallback:
        # This also flips _default_median/_default_std (combiner.py:31,
        # :76), which read the same predicate, so on numpy this clips with
        # array_api_compat.numpy.nanmedian/nanstd instead of bottleneck;
        # only the dispatch is under test here, not those reductions.
        monkeypatch.setattr(array_api_compat, "is_numpy_namespace", lambda _xp: False)

    calls, real = [], combiner_module.sigma_clip
    monkeypatch.setattr(
        combiner_module,
        "sigma_clip",
        lambda *a, **k: calls.append(k) or real(*a, **k),
    )

    c = Combiner(_sigma_clip_ccd_list())
    # A pixel that sigma clipping would not reject on its own.
    c._data_arr_mask = xpx.at(c._data_arr_mask)[4, 2, 3].set(True)
    with pytest.warns(AstropyDeprecationWarning, match="use_astropy"):
        c.sigma_clipping(
            low_thresh=2,
            high_thresh=2.5,
            func="median",
            dev_func="mad_std",
            axis=0,
            maxiters=2,
            copy=False,
            use_astropy=True,
        )

    # Reads the (possibly patched) predicate sigma_clipping itself just
    # used, so this reflects which path the call above actually took.
    uses_astropy = array_api_compat.is_numpy_namespace(xp)
    assert (len(calls) == 1) is uses_astropy
    if uses_astropy:
        # numpy data must keep going to astropy, with the same arguments
        # as before, so that its compiled fast path is used.
        assert calls[0]["masked"] is True
        assert calls[0]["maxiters"] == 2
        assert calls[0]["copy"] is False
        assert calls[0]["axis"] == 0

    expected = _sigma_clip_reference(
        _to_numpy(c._data_arr),
        via_sigma_clipping=True,
        sigma_lower=2,
        sigma_upper=2.5,
        axis=0,
        maxiters=2,
        cenfunc="median",
        stdfunc="mad_std",
    )
    expected[4, 2, 3] = True  # the pre-existing mask stays set
    assert array_api_compat.array_namespace(
        c._data_arr_mask
    ) is array_api_compat.array_namespace(c._data_arr)
    assert array_api_compat.device(c._data_arr_mask) == array_api_compat.device(
        c._data_arr
    )
    assert bool(xp.all(c._data_arr_mask == xp.asarray(expected, device=xp_device)))

    # masked and return_bounds are rejected on every namespace: the method
    # always requests the mask itself from astropy.
    with pytest.raises(TypeError, match="masked"):
        c.sigma_clipping(masked=True, return_bounds=True)

    if uses_astropy:
        # Forwarded to astropy as before.
        c.sigma_clipping(grow=1)
    else:
        with pytest.raises(TypeError, match="grow"):
            c.sigma_clipping(grow=1)


@pytest.mark.filterwarnings("ignore::astropy.utils.exceptions.AstropyUserWarning")
@pytest.mark.filterwarnings("ignore:invalid value encountered:RuntimeWarning")
def test_sigma_clipping_emptied_slice():
    """
    A slice that an iteration rejects entirely comes back fully masked from
    `~ccdproc.Combiner.sigma_clipping` on every backend but numpy, and on
    numpy too once astropy masks it (8.0.2, `_ASTROPY_MASKS_EMPTIED_SLICE`).

    Notes
    -----
    This is the string-``func``/``dev_func`` case, the one most callers
    hit, and the divergence the public Notes of ``sigma_clipping`` now
    record: ``mad_std`` of ``[0., 1., 1.]`` is zero, so the first iteration
    collapses the bounds onto the mean and rejects all three values. The
    array API path stops there and keeps those bounds, masking everything.
    Astropy's compiled path kept iterating on the emptied slice until
    astropy/astropy#20331 was fixed (PR #20393, in 8.0.2), reading out of
    bounds and returning NaN bounds that mask nothing, so numpy data get
    that instead on any older astropy. ``maxiters=2`` is the smallest count
    that reaches the second iteration and so the divergence; at
    ``maxiters=1`` every version masks all three.

    The ``collapse`` data set empties a slice the same way, but only for
    ``_sigma_clip_mask`` called directly; nothing else pins what
    ``Combiner.sigma_clipping`` does with one.
    """
    ccd_list = [
        CCDData(xp.asarray(np.full((1, 1), value), device=xp_device), unit=u.adu)
        for value in (0.0, 1.0, 1.0)
    ]
    c = Combiner(ccd_list)
    c.sigma_clipping(func="mean", dev_func="mad_std", axis=0, maxiters=2)

    masked = _ASTROPY_MASKS_EMPTIED_SLICE or not array_api_compat.is_numpy_namespace(xp)
    expected = np.full((3, 1, 1), masked)
    assert bool(xp.all(c._data_arr_mask == xp.asarray(expected, device=xp_device)))


def test_combine_sigma_clip_on_any_backend():
    # combine() forwards the namespace's mean and std as callables to
    # sigma_clipping; check that the clipping happens on every backend.
    ccd_list = _sigma_clip_ccd_list()
    result = combine(
        ccd_list,
        method="average",
        sigma_clip=True,
        sigma_clip_low_thresh=2,
        sigma_clip_high_thresh=2,
    )
    np_data = np.stack([_to_numpy(ccd.data) for ccd in ccd_list])
    mask = _sigma_clip_reference(
        np_data,
        via_sigma_clipping=True,
        sigma_lower=2,
        sigma_upper=2,
        axis=0,
        maxiters=1,
        cenfunc=np.mean,
        stdfunc=np.std,
    )
    assert mask.any()
    expected = np.ma.average(np.ma.array(np_data, mask=mask), axis=0)
    assert_allclose(_to_numpy(result.data), expected)
    assert not np.allclose(_to_numpy(result.data), np_data.mean(axis=0))


@pytest.mark.filterwarnings("ignore::astropy.utils.exceptions.AstropyUserWarning")
@pytest.mark.parametrize("axis", [None, (1, 2)], ids=str)
def test_sigma_clipping_axis_forms_any_backend(axis):
    # astropy's sigma_clip accepts axis=None and a tuple of axes;
    # Combiner.sigma_clipping must honor them off the numpy path too,
    # with the mask coming back in the data's own shape.
    c = Combiner(_sigma_clip_ccd_list())
    c.sigma_clipping(
        low_thresh=2,
        high_thresh=2,
        func="median",
        dev_func="std",
        axis=axis,
        maxiters=2,
    )

    expected = _sigma_clip_reference(
        _to_numpy(c._data_arr),
        via_sigma_clipping=True,
        sigma_lower=2,
        sigma_upper=2,
        axis=axis,
        maxiters=2,
        cenfunc="median",
        stdfunc="std",
    )

    assert c._data_arr_mask.shape == c._data_arr.shape
    assert bool(xp.all(c._data_arr_mask == xp.asarray(expected, device=xp_device)))
