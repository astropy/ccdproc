# Licensed under a 3-clause BSD style license - see LICENSE.rst

"""This module implements the base CCDPROC functions"""

import inspect
import logging
import math
import numbers
import operator
import sys
import warnings
from functools import partial

import array_api_compat
import array_api_extra as xpx
import numpy as np
from astropy import nddata, stats
from astropy import units as u
from astropy.modeling import fitting
from astropy.nddata import CCDData, NDData, StdDevUncertainty
from astropy.nddata.bitmask import (
    bitfield_to_boolean_mask as _bitfield_to_boolean_mask,
)
from astropy.units.quantity import Quantity
from astropy.utils import deprecated, deprecated_renamed_argument
from astropy.utils.exceptions import AstropyUserWarning
from astropy.wcs.utils import proj_plane_pixel_area
from numpy import mgrid as np_mgrid
from numpy.ma import nomask as np_ma_nomask
from packaging import version as pkgversion
from scipy import ndimage

from . import _blocks
from ._ccddata_wrapper_for_array_api import (
    _copy_ccddata,
    _set_mask,
    _slice_ccddata,
    _unwrap_ccddata_for_array_api,
    _wrap_ccddata_for_array_api,
)
from ._nanfuncs import _promote_to_real
from ._nanfuncs import median as _nanfuncs_median
from ._nanfuncs import nanmad as _nanfuncs_nanmad
from ._nanfuncs import nanmedian as _nanfuncs_nanmedian
from ._windowfilters import _window_any, _window_rank, _window_reduce
from .log_meta import log_to_metadata
from .utils.slices import slice_from_string

logger = logging.getLogger(__name__)

__all__ = [
    "background_deviation_box",
    "background_deviation_filter",
    "ccd_process",
    "cosmicray_median",
    "cosmicray_lacosmic",
    "create_deviation",
    "flat_correct",
    "gain_correct",
    "rebin",
    "sigma_func",
    "subtract_bias",
    "subtract_dark",
    "subtract_overscan",
    "transform_image",
    "trim_image",
    "wcs_project",
    "Keyword",
    "median_filter",
    "ccdmask",
    "bitfield_to_boolean_mask",
    "HostCopyWarning",
]

# The dictionary below is used to translate actual function names to names
# that are FITS compliant, i.e. 8 characters or less.
_short_names = {
    "background_deviation_box": "bakdevbx",
    "background_deviation_filter": "bakdfilt",
    "ccd_process": "ccdproc",
    "cosmicray_median": "crmedian",
    "create_deviation": "creatvar",
    "flat_correct": "flatcor",
    "gain_correct": "gaincor",
    "subtract_bias": "subbias",
    "subtract_dark": "subdark",
    "subtract_overscan": "suboscan",
    "trim_image": "trimim",
    "transform_image": "tranim",
    "wcs_project": "wcsproj",
}


def _is_array(arr):
    """
    Check whether an object is an array by tring to find a namespace
    for it.

    Parameters
    ----------
    arr : object
        Object to be tested.

    Returns
    -------
    is_array : bool
        ``True`` if arr is an array, ``False`` otherwise.
    """
    try:
        array_api_compat.array_namespace(arr)
    except TypeError:
        return False
    return True


def _native_numpy(arr):
    """
    Return a NumPy array with the same data in native byte order.

    Parameters
    ----------
    arr : `numpy.ndarray`
        A NumPy array, possibly in non-native byte order.

    Returns
    -------
    `numpy.ndarray`
        ``arr`` converted to its dtype's native scalar type. No copy is made
        if one is not required.

    Notes
    -----
    Data read from a FITS file is big-endian (e.g. dtype ``>f8``), a byte
    order that only NumPy understands; other array namespaces reject such
    an array outright. Requesting ``dtype=arr.dtype.type`` from
    ``xp.asarray`` works around that in NumPy and JAX but hands a NumPy
    type object to the namespace, which ``array_api_strict`` warns about.
    Converting to native byte order in NumPy first and handing the
    resulting plain array to ``xp.asarray`` with no ``dtype`` avoids both
    problems.
    """
    return arr.astype(arr.dtype.type, copy=False)


def _to_numpy(arr):
    """
    Return ``arr`` as a NumPy array, copying only when that is required.

    Parameters
    ----------
    arr : array-like
        An array from any array-API namespace, on any device.

    Returns
    -------
    `numpy.ndarray`
        A NumPy array with the same shape, dtype and values as ``arr``.

    Notes
    -----
    This is the deliberate host-side conversion for code that requires
    NumPy, such as writing a FITS file through `astropy.io.fits`. Callers
    must not hand the result back to the user in place of the input: the
    input stays in its own array namespace.

    ``np.asarray`` only works for arrays on the namespace's default device,
    so the array is first moved there, asking for that device through the
    standard ``__array_namespace_info__().default_device()``. The move is a
    no-op when the array is already there, and is skipped when the
    namespace reports `None` as its default device (as JAX does), since
    there is then nothing to move to.

    CuPy arrays are copied with ``.get()`` instead, because CuPy's default
    device is the GPU and it refuses ``np.asarray``.
    """
    if array_api_compat.is_cupy_array(arr):  # pragma: no cover
        # CuPy refuses np.asarray; .get() is its explicit device-to-host copy.
        # Not covered because no CI job has a GPU.
        return arr.get()
    xp = array_api_compat.array_namespace(arr)
    default_device = xp.__array_namespace_info__().default_device()
    if default_device is not None:
        arr = array_api_compat.to_device(arr, default_device)
    return np.asarray(arr)


class HostCopyWarning(AstropyUserWarning):
    """
    A non-NumPy array was copied to the host CPU to run a NumPy-only
    operation. Results are returned in the namespace and on the device of
    the primary input.

    Silence it with::

        import warnings
        import ccdproc

        warnings.filterwarnings("ignore", category=ccdproc.HostCopyWarning)
    """


def _from_numpy(arr, like=None, *, xp=None):
    """
    Return ``arr`` in the array namespace and on the device of ``like``, or
    on the default device of ``xp`` if there is no ``like``.

    Parameters
    ----------
    arr : `numpy.ndarray` or None
        The NumPy array to convert. `None` is passed through unchanged, so
        that an absent mask needs no special case at the call site.
    like : array or None, optional
        The array whose namespace and device the result should have. If
        `None`, the result is on the default device of ``xp``, which must
        then be given.
    xp : array namespace, optional
        Array namespace to convert into. If not provided, the namespace is
        determined from ``like``.

    Returns
    -------
    array or None
        ``arr`` as an array of ``xp`` on the device of ``like`` (on the
        default device of ``xp`` if ``like`` is `None`), or `None` if
        ``arr`` is `None`. If ``arr`` and ``like`` both have a real
        floating dtype, the result has the dtype of ``like``; otherwise,
        including when there is no ``like``, it has the dtype of ``arr``,
        unless ``xp`` cannot represent it: JAX without 64-bit mode
        silently converts float64 to float32.

    Notes
    -----
    This is the inverse of `_to_numpy`: it returns the result of a
    NumPy-only operation to the caller's array namespace and device, so
    that the caller never receives a NumPy array in place of what it
    passed in.

    The NumPy-only libraries decide the dtype of their own output:
    ``reproject`` and ``astropy.modeling`` always return float64 and
    astroscrappy always returns float32. Floating input keeps its dtype
    instead (#1023), so a floating result is cast to the floating dtype of
    ``like``. A boolean result, such as a mask, and the result for integer
    input keep their own dtype: casting a floating result back to an
    integer dtype would wrap negative values and could not hold the NaN
    that ``wcs_project`` needs.
    """
    if arr is None:
        return None
    xp = xp or array_api_compat.array_namespace(like)
    device = None
    dtype = None
    if like is not None:
        device = array_api_compat.device(like)
        if np.isdtype(arr.dtype, "real floating") and xp.isdtype(
            like.dtype, "real floating"
        ):
            dtype = like.dtype
    return xp.asarray(arr, dtype=dtype, device=device)


def _ccddata_from_numpy(ccd, like=None, *, xp=None):
    """
    Convert the data and uncertainty of a NumPy-backed CCDData into ``xp``.

    Parameters
    ----------
    ccd : `~astropy.nddata.CCDData`
        An image whose data and uncertainty are NumPy arrays, such as one
        just read from a FITS file. It is changed in place.
    like : array or None, optional
        As for `_from_numpy`.
    xp : array namespace, optional
        As for `_from_numpy`.

    Returns
    -------
    `~astropy.nddata.CCDData`
        ``ccd``, its data and uncertainty now arrays of ``xp`` on the device
        of ``like`` (on the default device of ``xp`` if ``like`` is `None`),
        each with the dtype it had.

    Notes
    -----
    Arrays read from a FITS file may be big-endian, which only NumPy
    accepts, so each is put in native byte order with `_native_numpy`
    before it is converted.

    The conversion does not go through `_from_numpy`, whose floating dtype
    rule is for results computed from ``like`` (#1023). A file is not such
    a result, so its arrays keep the dtype they were read with: a
    ``float64`` file combined with a ``float32`` image in memory must not
    lose precision before ``combine`` casts it to its ``dtype``.

    The mask is left in NumPy: astropy's `~astropy.nddata.CCDData` mask
    setter converts any mask to NumPy, so a caller that needs the mask in
    ``xp`` moves it there itself.
    """
    xp = xp or array_api_compat.array_namespace(like)
    device = None if like is None else array_api_compat.device(like)
    ccd.data = xp.asarray(_native_numpy(ccd.data), device=device)
    if ccd.uncertainty is not None:
        ccd.uncertainty.array = xp.asarray(
            _native_numpy(ccd.uncertainty.array), device=device
        )
    return ccd


def _is_internal_frame(frame):
    """
    Return `True` if ``frame`` belongs to ccdproc's own internal machinery.

    A frame counts as internal when it is not in ``ccdproc.tests`` and its
    module either is, or is inside, plain ``ccdproc``, or is astropy's
    ``deprecated_renamed_argument``/``deprecated`` decorator wrapper module
    (``cosmicray_lacosmic`` is wrapped by it).
    """
    module = frame.f_globals.get("__name__", "")
    if module.startswith("ccdproc.tests"):
        return False
    return (
        module == "ccdproc" or module.startswith("ccdproc.")
    ) or module == "astropy.utils.decorators"


def _caller_stacklevel():
    """
    Compute a `warnings.warn` ``stacklevel`` that reaches the user's code.

    Walk the call stack, starting one frame above the caller of this
    function, until the first frame outside ccdproc's internal machinery
    (see `_is_internal_frame`) is found. The returned level is counted
    relative to the `warnings.warn` call itself, so it can be passed to it
    directly as ``stacklevel``.

    Notes
    -----
    A fixed ``stacklevel`` breaks as soon as a public function is called
    through another layer of ccdproc, such as ``ccd_process`` calling
    ``subtract_overscan``, or wrapped by a decorator, such as
    ``cosmicray_lacosmic``'s ``@deprecated_renamed_argument``: the constant
    that is right for a direct call points at the wrong line, or even the
    wrong file, once there is an extra frame in between. Walking the stack
    instead finds the real caller regardless of how many such frames sit
    between it and the ``warnings.warn`` call. ``ccdproc.tests`` is
    deliberately *not* treated as internal, since the test suite calls these
    functions directly and expects the warning attributed to the test's own
    call site, not to pytest or unittest machinery further up the stack.
    """
    # Frame 0 is this function; frame 1 is its caller, the function that
    # calls `warnings.warn`. ``stacklevel=1`` in `warnings.warn` means "the
    # call to `warn` itself", so start counting from there.
    frame = sys._getframe(1)
    level = 1
    while frame is not None:
        if not _is_internal_frame(frame):
            return level
        frame = frame.f_back
        level += 1
    return level


def _warn_host_copy(function_name, *arrays):
    """
    Warn once if any of ``arrays`` is not NumPy.

    Parameters
    ----------
    function_name : str
        Name of the public function doing the copy, as it appears in the
        warning message.
    *arrays : array or None
        Every array the caller is about to copy to the host. Entries that
        are `None`, or that are not arrays at all (such as a bare Python
        scalar), are skipped. A NumPy scalar counts as a NumPy array.
        Nothing is warned about when all of them are NumPy, since no copy
        happens then.

    Notes
    -----
    Call this before converting any of ``arrays``. Exactly one warning is
    issued per call of the public function, naming the namespace of the
    first non-NumPy array, however many arrays end up crossing to the host.
    Python's own once-per-location default filter then collapses repeated
    calls from the same place in the user's code.

    The decision is made from the arrays that actually cross, not from the
    namespace of the main input, because those can differ: a NumPy ``ccd``
    can come with a non-NumPy ``inbkg`` or ``invar``.

    The ``stacklevel`` is computed by `_caller_stacklevel` rather than
    passed in as a constant, because the right value depends on how the
    public function was reached: directly, through another ccdproc
    function such as ``ccd_process``, or through astropy's
    ``deprecated_renamed_argument`` decorator on ``cosmicray_lacosmic``.
    Walking the stack finds the actual caller in every case, including
    calls made from ``ccdproc.tests``, which are treated as external so
    that the test suite's own call sites get the warning, not pytest.
    """
    for arr in arrays:
        if not _is_array(arr):
            continue
        xp = array_api_compat.array_namespace(arr)
        if array_api_compat.is_numpy_namespace(xp):
            continue
        warnings.warn(
            f"{function_name} runs on the host CPU, so {xp.__name__} array "
            "data was copied to numpy.",
            HostCopyWarning,
            stacklevel=_caller_stacklevel(),
        )
        return


def _namespace_dtype(dtype, xp):
    """
    Return the dtype object of an array namespace that corresponds to ``dtype``.

    Parameters
    ----------
    dtype : dtype-like
        Anything NumPy accepts as a dtype (a builtin such as ``int``, a
        string such as ``"float32"``, a NumPy scalar type or `numpy.dtype`),
        or a dtype object of ``xp`` itself.
    xp : array namespace
        The namespace whose dtype is wanted.

    Returns
    -------
    dtype
        The dtype of ``xp`` with the same name as NumPy's reading of
        ``dtype``, or ``dtype`` itself if NumPy cannot interpret it (it is
        then presumably already a dtype of ``xp``) or ``xp`` has no dtype of
        that name.

    Notes
    -----
    ``xp.asarray`` and ``xp.astype`` require the namespace's own dtype
    objects. A builtin type such as ``int`` is a valid NumPy dtype, but
    array-api-strict rejects it, so NumPy is used here only to resolve the
    name and the dtype is then looked up on ``xp``.
    """
    try:
        name = np.dtype(dtype).name
    except TypeError:
        return dtype
    return getattr(xp, name, dtype)


def _namespace_from_module(module):
    """
    Normalise a user-supplied array namespace or module.

    Parameters
    ----------
    module : array namespace or module
        A raw module such as `numpy` or ``dask.array``, or an
        array-api-compat namespace.

    Returns
    -------
    array namespace
        The array-api-compat namespace of ``module``.

    Notes
    -----
    A raw module may lack array-API spellings this package relies on
    (``xp.bool``, the ``device`` keyword), so it is round-tripped through
    one of its own arrays to get the array-api-compat namespace. A namespace
    that is already a compat one comes back unchanged.
    """
    return array_api_compat.array_namespace(module.asarray(0))


def _library_name(xp):
    """Return the name of the array library behind the array namespace ``xp``."""
    return xp.__name__.removeprefix("array_api_compat.")


def _namespace_of(**arrays):
    """
    Return the array namespace shared by ``arrays``, checking that they agree.

    Parameters
    ----------
    **arrays : array, scalar or None
        The array inputs of one call, keyed by the argument names to use in
        an error message. `None` and scalars are skipped; see Notes. At
        least one must be an array.

    Returns
    -------
    array namespace
        The array namespace of the arrays.

    Raises
    ------
    TypeError
        If the arrays belong to different array namespaces, or if none of
        ``arrays`` is an array.
    ValueError
        If the arrays are on different devices.

    Notes
    -----
    Depending on the pair of libraries, an array operation mixing two
    namespaces or devices silently converts one array to the other's
    library, possibly through NumPy on the host, keeps whichever library
    happens to be on the left, or fails with an error that names neither
    argument. Checking up front replaces all of those with one error that
    names the arguments.

    A scalar broadcasts against an array of any namespace, so it is not
    checked. Scalars are Python numbers, NumPy scalars and 0-d NumPy arrays,
    including a scalar `~astropy.units.Quantity`: each holds a single value,
    such as ``np.std`` of a NumPy array returns.

    Only the data arrays are meant to be passed in. astropy's
    `~astropy.nddata.CCDData` converts any mask it is given to NumPy
    whatever the library of its data, so checking masks would reject
    ordinary input; uncertainties are not checked either.
    """
    present = {
        name: arr
        for name, arr in arrays.items()
        if _is_array(arr)
        and not (isinstance(arr, np.generic | np.ndarray) and np.ndim(arr) == 0)
    }
    if not present:
        raise TypeError(
            f"none of {', '.join(arrays)} is an array; at least one must be."
        )
    names = list(present)
    first = names[0]
    xp = array_api_compat.array_namespace(present[first])
    device = array_api_compat.device(present[first])
    for name in names[1:]:
        other_xp = array_api_compat.array_namespace(present[name])
        if other_xp is not xp:
            raise TypeError(
                f"{name} comes from {_library_name(other_xp)} but {first} comes "
                f"from {_library_name(xp)}; all array inputs must come from the "
                "same array library."
            )
        other_device = array_api_compat.device(present[name])
        if other_device != device:
            raise ValueError(
                f"{name} is on device {other_device} but {first} is on device "
                f"{device}; all array inputs must be on the same device."
            )
    return xp


def _percentile_fallback(array, percentiles, xp=None):
    """
    Try calculating percentile using namespace, otherwise fall back to
    an implmentation that uses sort. As of the 2023 version of the array API
    there is no percentile function in the API but there is a sort function.

    Parameters
    ----------
    array : array_like
        Array from which to calculate the percentile.

    percentiles : float or list-like
        Percentile to calculate.

    xp : array namespace, optional
        Array namespace to use for calculations. If not provided, the
        namespace will be determined from the array.

    Returns
    -------
    percentile : float or list-like
        Calculated percentile.
    """
    xp = xp or array_api_compat.array_namespace(array)
    try:
        return xp.percentile(array, percentiles)
    except AttributeError:
        pass

    percentile_array = xp.asarray(
        percentiles,
        dtype=xp.float64,
        device=array_api_compat.device(array),
    )
    if bool(xp.any((percentile_array < 0) | (percentile_array > 100))):
        raise ValueError("Percentiles must be in the range [0, 100]")

    # Fall back to using sort
    sorted_array = xp.sort(array)

    indexes = xp.astype(
        sorted_array.shape[0] * percentile_array / 100,
        xp.int64,
    )
    indexes = xp.minimum(
        indexes,
        xp.asarray(
            sorted_array.shape[0] - 1,
            dtype=xp.int64,
            device=array_api_compat.device(sorted_array),
        ),
    )
    return sorted_array[indexes]


def _median_impl(xp, *, ignore_nan=False):
    """Return ``xp``'s native median when it matches NumPy semantics, else ``None``."""
    # median and nanmedian are not in the array API standard, so only the
    # libraries whose versions are known to behave like numpy's are trusted.
    trusted = (
        array_api_compat.is_numpy_namespace(xp)
        or array_api_compat.is_dask_namespace(xp)
        or array_api_compat.is_jax_namespace(xp)
        or array_api_compat.is_cupy_namespace(xp)
    )
    if not trusted:
        return None
    return getattr(xp, "nanmedian" if ignore_nan else "median", None)


def _median_fallback(array, axis, xp=None):
    """
    Try calculating the median using the namespace, otherwise fall back to
    `ccdproc._nanfuncs.median`. As of the 2023 version of the array API
    there is no median function in the API.

    Parameters
    ----------
    array : array_like
        Array from which to calculate the median.

    axis : int
        Axis along which to calculate the median.

    xp : array namespace, optional
        Array namespace to use for calculations. If not provided, the
        namespace will be determined from the array.

    Returns
    -------
    median : array
        Median of ``array`` along ``axis``.
    """
    xp = xp or array_api_compat.array_namespace(array)
    med = _median_impl(xp, ignore_nan=False)
    if med is not None:
        return med(array, axis=axis)
    # median is not part of the array API standard; fall back to an
    # implementation built on nanmedian, which also matches
    # numpy.median's NaN-propagating semantics.
    return _nanfuncs_median(array, axis=axis, xp=xp)


# ---------------------------------------------------------------------------
# Window-filter dispatch
#
# scipy.ndimage's window filters are numpy-only, so numpy input keeps going
# to them -- unchanged, and with ndimage's own selection algorithm -- while
# every other namespace is served by ccdproc._windowfilters, which is written
# purely in terms of the array API. The four ``_dispatch_*`` below are the only
# places that choice is made, so that the call sites read the same whichever
# backend they run on.
#
# The two implementations agree exactly on finite input. They part company on
# NaN: ndimage sorts NaNs in with the rest of a window, the native rank
# filters exclude them. That difference is what issue #984 will use to drop
# masked pixels out of the median, at which point these wrappers grow a mask
# argument and numpy input with a mask starts taking the native path too.
# ---------------------------------------------------------------------------


def _namespace_or_numpy(data):
    """
    Resolve the array namespace of ``data``, treating array-likes as numpy.

    Parameters
    ----------
    data : array or array-like
        An array from any array API namespace, or a plain array-like such
        as a nested list or tuple that `numpy.asarray` accepts.

    Returns
    -------
    array namespace
        ``array_api_compat.array_namespace(data)`` for an array, `numpy`
        for anything ``array_namespace`` rejects.

    Raises
    ------
    TypeError
        If ``data`` defines ``__array_namespace__`` but its namespace
        lookup fails anyway, so that a broken array is reported rather
        than coerced through numpy.

    Notes
    -----
    A bare ``array_namespace`` raises ``TypeError: list is not a supported
    array type`` for the nested lists and tuples that `scipy.ndimage`
    accepts and that every earlier ccdproc therefore accepted too, so those
    fall back to numpy. The ``__array_namespace__`` gate cannot come
    *first*, because array_api_compat recognises dask arrays by module and
    they have no such attribute.
    """
    try:
        return array_api_compat.array_namespace(data)
    except TypeError:
        if hasattr(data, "__array_namespace__"):
            raise
        return np


def _dispatch(ndimage_func, native_func, data, *args, xp, mode="reflect"):
    """
    Run one window filter: `scipy.ndimage` on numpy input, native otherwise.

    Parameters
    ----------
    ndimage_func : callable
        The `scipy.ndimage` filter, called as
        ``ndimage_func(data, *extra, size=size, mode=mode)``.
    native_func : callable
        Its `ccdproc._windowfilters` counterpart, called as
        ``native_func(data, size, *extra, mode=mode, xp=xp)``.
    data : array
        Array to filter, belonging to ``xp``.
    *args
        ``(*extra, size)``: the filter's own positional arguments, if any
        (a percentile, a reduction callable), followed by the window size,
        in ndimage's argument order.
    xp : array namespace
        Namespace of ``data``; a numpy namespace selects ``ndimage_func``.
    mode : str, optional
        Boundary mode, ``'reflect'`` by default as in ndimage.

    Returns
    -------
    array
        The filtered array, in ``data``'s namespace.

    Notes
    -----
    ndimage calls a ``generic_filter`` callable once per window with the
    values flattened, where `ccdproc._windowfilters._window_reduce` calls
    it as ``func(stack, axis=-1)`` on a band at a time; a reduction taking
    an ``axis`` keyword, as `sigma_func` does, suits both.
    """
    *extra, size = args
    if array_api_compat.is_numpy_namespace(xp):
        return ndimage_func(data, *extra, size=size, mode=mode)
    return native_func(data, size, *extra, mode=mode, xp=xp)


# Module globals, one per filter, so that a test can monkeypatch one.
_dispatch_median_filter = partial(
    _dispatch, ndimage.median_filter, partial(_window_rank, percentile=50.0)
)
_dispatch_percentile_filter = partial(
    _dispatch, ndimage.percentile_filter, _window_rank
)
_dispatch_maximum_filter = partial(_dispatch, ndimage.maximum_filter, _window_any)
_dispatch_generic_filter = partial(_dispatch, ndimage.generic_filter, _window_reduce)


def _mad_fallback(data, axis, ignore_nan, xp=None):
    """
    Median absolute deviation written purely in terms of the array API.

    This is the non-numpy branch of `sigma_func`;
    `astropy.stats.median_absolute_deviation` is numpy-only, so any other
    namespace computes the deviation here, on the device of ``data``.

    Parameters
    ----------
    data : array
        Array whose median absolute deviation is to be calculated. Integer
        and boolean input is promoted to the namespace's default real
        floating dtype.

    axis : int, tuple of int, list of int or None
        Axis or axes along which the deviation is computed. ``None``
        flattens ``data`` first; a tuple or list reduces over all the
        listed axes. Negative values count from the last axis.

    ignore_nan : bool
        If `True`, NaNs are ignored; otherwise a NaN anywhere in a reduced
        slice makes that slice's result NaN, as `numpy.median` does.

    xp : array namespace, optional
        Namespace to use. If not provided, it is determined from ``data``.

    Returns
    -------
    mad : array
        Median absolute deviation of ``data`` along ``axis``, with the
        reduced axes removed (0-d when ``axis`` is `None`), in the namespace
        and on the device of ``data``.

    Raises
    ------
    ValueError
        If a tuple or list ``axis`` is out of bounds for ``data`` or lists
        an axis more than once (including via a negative alias).
    TypeError
        If a tuple or list ``axis`` contains a bool or a non-integer entry.

    Notes
    -----
    The namespace's own ``nanmedian``/``median`` is used when it has one;
    otherwise the sort-based fallbacks from `ccdproc._nanfuncs` are used
    instead, which cost O(n log n) along the reduced axes rather than the
    O(n) of a native median, and yield NaN for an entirely NaN slice
    without the ``RuntimeWarning`` numpy emits.
    """
    xp = xp or array_api_compat.array_namespace(data)

    def med(d, axis):
        native = _median_impl(xp, ignore_nan=ignore_nan)
        if native is not None:
            return native(d, axis=axis)
        fallback = _nanfuncs_nanmedian if ignore_nan else _nanfuncs_median
        return fallback(d, axis=axis, xp=xp)

    # The deviation itself is _nanfuncs.nanmad, the same computation
    # Combiner._nanmadstd uses; only the median tier passed in differs.
    # nanmad's _setup owns the axis handling (``None`` flattens, a tuple
    # or list is merged into a single trailing axis) and the promotion to
    # the namespace's default real floating dtype, so ``med`` only ever
    # sees a single integer axis.
    return _nanfuncs_nanmad(data, axis=axis, xp=xp, median=med)


@log_to_metadata
def ccd_process(
    ccd,
    oscan=None,
    trim=None,
    error=False,
    master_bias=None,
    dark_frame=None,
    master_flat=None,
    bad_pixel_mask=None,
    gain=None,
    readnoise=None,
    oscan_median=True,
    oscan_model=None,
    min_value=None,
    dark_exposure=None,
    data_exposure=None,
    exposure_key=None,
    exposure_unit=None,
    dark_scale=False,
    gain_corrected=True,
):
    """Perform basic processing on ccd data.

    The following steps can be included:

    * overscan correction (:func:`subtract_overscan`)
    * trimming of the image (:func:`trim_image`)
    * create deviation frame (:func:`create_deviation`)
    * gain correction (:func:`gain_correct`)
    * add a mask to the data
    * subtraction of master bias (:func:`subtract_bias`)
    * subtraction of a dark frame (:func:`subtract_dark`)
    * correction of flat field (:func:`flat_correct`)

    The task returns a processed `~astropy.nddata.CCDData` object.

    Parameters
    ----------
    ccd : `~astropy.nddata.CCDData`
        Frame to be reduced.

    oscan : `~astropy.nddata.CCDData`, str or None, optional
        For no overscan correction, set to None. Otherwise provide a region
        of ccd from which the overscan is extracted, using the FITS
        conventions for index order and index start, or a
        slice from ccd that contains the overscan.
        Default is ``None``.

    trim : str or None, optional
        For no trim correction, set to None. Otherwise provide a region
        of ccd from which the image should be trimmed, using the FITS
        conventions for index order and index start.
        Default is ``None``.

    error : bool, optional
        If True, create an uncertainty array for ccd.
        Default is ``False``.

    master_bias : `~astropy.nddata.CCDData` or None, optional
        A master bias frame to be subtracted from ccd. The unit of the
        master bias frame should match the unit of the image **after
        gain correction** if ``gain_corrected`` is True.
        Default is ``None``.

    dark_frame : `~astropy.nddata.CCDData` or None, optional
        A dark frame to be subtracted from the ccd. The unit of the
        master dark frame should match the unit of the image **after
        gain correction** if ``gain_corrected`` is True.
        Default is ``None``.

    master_flat : `~astropy.nddata.CCDData` or None, optional
        A master flat frame to be divided into ccd. The unit of the
        master flat frame should match the unit of the image **after
        gain correction** if ``gain_corrected`` is True.
        Default is ``None``.

    bad_pixel_mask : `numpy.ndarray` or None, optional
        A bad pixel mask for the data. The bad pixel mask should be in given
        such that bad pixels have a value of 1 and good pixels a value of 0.
        Default is ``None``.

    gain : `~astropy.units.Quantity` or None, optional
        Gain value to multiple the image by to convert to electrons.
        Default is ``None``.

    readnoise : `~astropy.units.Quantity` or None, optional
        Read noise for the observations. The read noise should be in
        electrons.
        Default is ``None``.

    oscan_median : bool, optional
        If true, takes the median of each line. Otherwise, uses the mean.
        Default is ``True``.

    oscan_model : `~astropy.modeling.Model` or None, optional
        Model to fit to the data. If None, returns the values calculated
        by the median or the mean.
        Default is ``None``.

    min_value : float or None, optional
        Minimum value for flat field. The value can either be None and no
        minimum value is applied to the flat or specified by a float which
        will replace all values in the flat by the min_value.
        Default is ``None``.

    dark_exposure : `~astropy.units.Quantity` or None, optional
        Exposure time of the dark image; if specified, must also provided
        ``data_exposure``.
        Default is ``None``.

    data_exposure : `~astropy.units.Quantity` or None, optional
        Exposure time of the science image; if specified, must also provided
        ``dark_exposure``.
        Default is ``None``.

    exposure_key : `~ccdproc.Keyword`, str or None, optional
        Name of key in image metadata that contains exposure time.
        Default is ``None``.

    exposure_unit : `~astropy.units.Unit` or None, optional
        Unit of the exposure time if the value in the meta data does not
        include a unit.
        Default is ``None``.

    dark_scale : bool, optional
        If True, scale the dark frame by the exposure times.
        Default is ``False``.

    gain_corrected : bool, optional
        If True, the ``master_bias``, ``master_flat``, and ``dark_frame``
        have already been gain corrected.  Default is ``True``.

    Raises
    ------
    TypeError
        If ``ccd`` is not a `~astropy.nddata.CCDData`, or if the data of the
        images given as ``ccd``, ``oscan``, ``master_bias``, ``dark_frame``
        and ``master_flat`` come from different array libraries.

    ValueError
        If the data of those images are on different devices.

    Returns
    -------
    occd : `~astropy.nddata.CCDData`
        Reduded ccd.

    Examples
    --------
    1. To overscan, trim and gain correct a data set::

        >>> import numpy as np
        >>> from astropy import units as u
        >>> from astropy.nddata import CCDData
        >>> from ccdproc import ccd_process
        >>> ccd = CCDData(np.ones([100, 100]), unit=u.adu)
        >>> nccd = ccd_process(ccd, oscan='[1:10,1:100]',
        ...                    trim='[10:100, 1:100]', error=False,
        ...                    gain=2.0*u.electron/u.adu)
    """
    if not isinstance(ccd, CCDData):
        raise TypeError("ccd is not a CCDData object.")

    # make a copy of the object
    nccd = _copy_ccddata(ccd)

    # Check the images here, rather than leaving it to the step functions,
    # so that an error names the arguments of ccd_process.
    _namespace_of(
        **{
            name: image.data if isinstance(image, CCDData) else None
            for name, image in [
                ("ccd", nccd),
                ("oscan", oscan),
                ("master_bias", master_bias),
                ("dark_frame", dark_frame),
                ("master_flat", master_flat),
            ]
        }
    )

    # apply the overscan correction
    if isinstance(oscan, CCDData):
        nccd = subtract_overscan(
            nccd, overscan=oscan, median=oscan_median, model=oscan_model
        )
    elif isinstance(oscan, str):
        nccd = subtract_overscan(
            nccd, fits_section=oscan, median=oscan_median, model=oscan_model
        )
    elif oscan is None:
        pass
    else:
        raise TypeError("oscan is not None, a string, or CCDData object.")

    # apply the trim correction
    if isinstance(trim, str):
        nccd = trim_image(nccd, fits_section=trim)
    elif trim is None:
        pass
    else:
        raise TypeError("trim is not None or a string.")

    # create the error frame
    if error and gain is not None and readnoise is not None:
        nccd = create_deviation(nccd, gain=gain, readnoise=readnoise)
    elif error and (gain is None or readnoise is None):
        raise ValueError("gain and readnoise must be specified to create error frame.")

    # apply the bad pixel mask
    if bad_pixel_mask is None:
        # Handle this simple case first....
        pass
    elif _is_array(bad_pixel_mask):
        _set_mask(nccd, bad_pixel_mask)
    else:
        raise TypeError("bad_pixel_mask is not None or an array.")

    # apply the gain correction
    if not (gain is None or isinstance(gain, Quantity)):
        raise TypeError("gain is not None or astropy.units.Quantity.")

    if gain is not None and gain_corrected:
        nccd = gain_correct(nccd, gain)

    # subtracting the master bias
    if isinstance(master_bias, CCDData):
        nccd = subtract_bias(nccd, master_bias)
    elif master_bias is None:
        pass
    else:
        raise TypeError("master_bias is not None or a CCDData object.")

    # subtract the dark frame
    if isinstance(dark_frame, CCDData):
        nccd = subtract_dark(
            nccd,
            dark_frame,
            dark_exposure=dark_exposure,
            data_exposure=data_exposure,
            exposure_time=exposure_key,
            exposure_unit=exposure_unit,
            scale=dark_scale,
        )
    elif dark_frame is None:
        pass
    else:
        raise TypeError("dark_frame is not None or a CCDData object.")

    # test dividing the master flat
    if isinstance(master_flat, CCDData):
        nccd = flat_correct(nccd, master_flat, min_value=min_value)
    elif master_flat is None:
        pass
    else:
        raise TypeError("master_flat is not None or a CCDData object.")

    # apply the gain correction only at the end if gain_corrected is False
    if gain is not None and not gain_corrected:
        nccd = gain_correct(nccd, gain)

    return nccd


@log_to_metadata
def create_deviation(ccd_data, gain=None, readnoise=None, disregard_nan=False):
    """
    Create a uncertainty frame. The function will update the uncertainty
    plane which gives the standard deviation for the data. Gain is used in
    this function only to scale the data in constructing the deviation; the
    data is not scaled.

    Parameters
    ----------
    ccd_data : `~astropy.nddata.CCDData`
        Data whose deviation will be calculated.

    gain : `~astropy.units.Quantity` or None, optional
        Gain of the CCD; necessary only if ``ccd_data`` and ``readnoise``
        are not in the same units. In that case, the units of ``gain``
        should be those that convert ``ccd_data.data`` to the same units as
        ``readnoise``.
        Default is ``None``.

    readnoise : `~astropy.units.Quantity` or None, optional
        Read noise per pixel.
        Default is ``None``.

    disregard_nan: boolean
        If ``True``, any value of nan in the output array will be replaced by
        the readnoise.

    {log}

    Raises
    ------
    UnitsError
        Raised if ``readnoise`` units are not equal to product of ``gain`` and
        ``ccd_data`` units.

    Returns
    -------
    ccd : `~astropy.nddata.CCDData`
        CCDData object with uncertainty created; uncertainty is in the same
        units as the data in the parameter ``ccd_data``.

    """
    # Get array namespace
    xp = array_api_compat.array_namespace(ccd_data.data)
    if gain is not None and not isinstance(gain, Quantity):
        raise TypeError("gain must be a astropy.units.Quantity.")

    if readnoise is None:
        raise ValueError("must provide a readnoise.")

    if not isinstance(readnoise, Quantity):
        raise TypeError("readnoise must be a astropy.units.Quantity.")

    if gain is None:
        gain = 1.0 * u.dimensionless_unscaled

    if gain.unit * ccd_data.unit != readnoise.unit:
        raise u.UnitsError("units of data, gain and readnoise do not match.")

    # Need to convert Quantity to plain number because NDData data is not
    # a Quantity. All unit checking should happen prior to this point.
    gain_value = float(gain / gain.unit)
    readnoise_value = float(readnoise / readnoise.unit)

    # remove values that might be negative or treat as nan
    data = gain_value * ccd_data.data
    mask = data < 0

    if disregard_nan:
        data = data * xp.astype(~mask, data.dtype)
    else:
        # data[mask] = xp.nan
        logging.warning("Negative values in array will be replaced with nan")

    # calculate the deviation
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="invalid value encountered in sqrt",
            category=RuntimeWarning,
        )
        # The term below in which the square root of the data is calulated
        # and then squared MUST stay the way it is so that negative values
        # in the data end up as NaN. Do not replace it with an absolute
        # value.
        var = xp.sqrt(xp.sqrt(data) ** 2 + readnoise_value**2)

    # ensure uncertainty and image data have same unit
    ccd = _copy_ccddata(ccd_data)
    var /= gain_value

    ccd.uncertainty = StdDevUncertainty(var)

    return ccd


@log_to_metadata
def subtract_overscan(
    ccd,
    overscan=None,
    overscan_axis=1,
    fits_section=None,
    median=False,
    model=None,
):
    """
    Subtract the overscan region from an image.

    Parameters
    ----------
    ccd : `~astropy.nddata.CCDData`
        Data to have overscan frame corrected.

    overscan : `~astropy.nddata.CCDData` or None, optional
        Slice from ``ccd`` that contains the overscan. Must provide either
        this argument or ``fits_section``, but not both.
        Default is ``None``.

    overscan_axis : 0, 1 or None, optional
        Axis along which overscan should combined with mean or median. Axis
        numbering follows the *python* convention for ordering, so 0 is the
        first axis and 1 is the second axis.

        If overscan_axis is explicitly set to None, the axis is set to
        the shortest dimension of the overscan section (or 1 in case
        of a square overscan).
        Default is ``1``.

    fits_section : str or None, optional
        Region of ``ccd`` from which the overscan is extracted, using the FITS
        conventions for index order and index start. See Notes and Examples
        below. Must provide either this argument or ``overscan``, but not both.
        Default is ``None``.

    median : bool, optional
        If true, takes the median of each line. Otherwise, uses the mean.
        Default is ``False``.

    model : `~astropy.modeling.Model` or None, optional
        Model to fit to the data. If None, returns the values calculated
        by the median or the mean.
        Default is ``None``.

    {log}

    Raises
    ------
    TypeError
        A TypeError is raised if either ``ccd`` or ``overscan`` are not the
        correct objects, or if their data are arrays from different array
        libraries.

    ValueError
        If the data of ``ccd`` and ``overscan`` are on different devices.

    Returns
    -------
    ccd : `~astropy.nddata.CCDData`
        CCDData object with overscan subtracted.

    Notes
    -----
    The format of the ``fits_section`` string follow the rules for slices that
    are consistent with the FITS standard (v3) and IRAF usage of keywords like
    TRIMSEC and BIASSEC. Its indexes are one-based, instead of the
    python-standard zero-based, and the first index is the one that increases
    most rapidly as you move through the array in memory order, opposite the
    python ordering.

    The 'fits_section' argument is provided as a convenience for those who are
    processing files that contain TRIMSEC and BIASSEC. The preferred, more
    pythonic, way of specifying the overscan is to do it by indexing the data
    array directly with the ``overscan`` argument.

    Fitting a ``model`` goes through ``astropy.modeling``, which is
    NumPy-only, so that path runs on the host CPU. The overscan is first
    reduced along ``overscan_axis`` by the mean or median; if that reduced
    overscan is not a NumPy array it is copied to the host to be fit, and
    the copy is announced with a `HostCopyWarning`. The fitted overscan is
    then converted to the array namespace and device of ``ccd.data`` before
    it is subtracted. The median and mean paths stay in the input's array
    namespace.

    Examples
    --------
    Creating a 100x100 array containing ones just for demonstration purposes::

        >>> import numpy as np
        >>> from astropy import units as u
        >>> arr1 = CCDData(np.ones([100, 100]), unit=u.adu)

    The statement below uses all rows of columns 90 through 99 as the
    overscan::

        >>> no_scan = subtract_overscan(arr1, overscan=arr1[:, 90:100])
        >>> assert (no_scan.data == 0).all()

    This statement does the same as the above, but with a FITS-style section::

        >>> no_scan = subtract_overscan(arr1, fits_section='[91:100, :]')
        >>> assert (no_scan.data == 0).all()

    Spaces are stripped out of the ``fits_section`` string.

    """
    if not isinstance(ccd, CCDData):
        raise TypeError("ccddata is not a CCDData object.")

    if (overscan is not None and fits_section is not None) or (
        overscan is None and fits_section is None
    ):
        raise TypeError("specify either overscan or fits_section, but not both.")

    if (overscan is not None) and (not isinstance(overscan, CCDData)):
        raise TypeError("overscan is not a CCDData object.")

    if fits_section is not None and not isinstance(fits_section, str):
        raise TypeError("overscan is not a string.")

    if fits_section is not None:
        overscan = _slice_ccddata(
            ccd, slice_from_string(fits_section, fits_convention=True)
        )

    xp = _namespace_of(ccd=ccd.data, overscan=overscan.data)

    if overscan_axis is None:
        overscan_axis = 0 if overscan.shape[1] > overscan.shape[0] else 1

    # Promote an integer or boolean overscan to the namespace's default
    # real floating dtype before reducing it: the array API standard
    # allows the mean only of floating data, and the median fallback
    # promotes the same way, so both paths reduce to the same dtype
    # (#1034). Floating data, including float32, passes through unchanged.
    overscan_data = overscan.data
    if xp.isdtype(overscan_data.dtype, ("integral", "bool")):
        overscan_data = _promote_to_real(
            overscan_data, xp, array_api_compat.device(overscan_data)
        )
    if median:
        oscan = _median_fallback(overscan_data, overscan_axis, xp=xp)
    else:
        oscan = xp.mean(overscan_data, axis=overscan_axis)

    if model is not None:
        # astropy.modeling is numpy-only, so the copy to the host is made
        # explicitly here and the fitted overscan converted back below.
        _warn_host_copy("subtract_overscan", oscan)
        oscan_np = _to_numpy(oscan)
        of = fitting.LinearLSQFitter()
        yarr = np.arange(oscan_np.shape[0])
        fitted = of(model, yarr, oscan_np)
        # Convert like the reduced overscan rather than like ccd.data: it is
        # always floating, so the fit comes back in the dtype the median and
        # mean paths subtract, including for integer data, where that dtype
        # depends on the array library (for example float64 for uint16 on
        # NumPy, float32 on JAX).
        oscan = _from_numpy(fitted(yarr), like=oscan, xp=xp)
        if overscan_axis == 1:
            oscan = xp.reshape(oscan, (oscan.size, 1))
        else:
            oscan = xp.reshape(oscan, (1, oscan.size))
    else:
        if overscan_axis == 1:
            oscan = xp.reshape(oscan, oscan.shape + (1,))
        else:
            oscan = xp.reshape(oscan, (1,) + oscan.shape)

    subtracted = _copy_ccddata(ccd)

    # Subtract the overscan. Integer or boolean data are first cast to the
    # reduced overscan's floating dtype, because the array API standard
    # does not promote integer and floating arrays together (#1034); the
    # result then has the dtype the mean or median path already gave on
    # NumPy. Floating data keep the usual promotion with the overscan.
    data = ccd.data
    if xp.isdtype(data.dtype, ("integral", "bool")):
        data = xp.astype(data, oscan.dtype)
    subtracted.data = data - oscan
    return subtracted


@log_to_metadata
def trim_image(ccd, fits_section=None):
    """
    Trim the image to the dimensions indicated.

    Parameters
    ----------
    ccd : `~astropy.nddata.CCDData`
        CCD image to be trimmed, sliced if desired.

    fits_section : str or None, optional
        Region of ``ccd`` from which the overscan is extracted; see
        `~ccdproc.subtract_overscan` for details.
        Default is ``None``.

    {log}

    Returns
    -------
    trimmed_ccd : `~astropy.nddata.CCDData`
        Trimmed image.

    Examples
    --------
    Given an array that is 100x100,

        >>> import numpy as np
        >>> from astropy import units as u
        >>> arr1 = CCDData(np.ones([100, 100]), unit=u.adu)

    the syntax for trimming this to keep all of the first index but only the
    first 90 rows of the second index is

        >>> trimmed = trim_image(arr1[:, :90])
        >>> trimmed.shape
        (100, 90)
        >>> trimmed.data[0, 0] = 2
        >>> float(arr1.data[0, 0])
        1.0

    This both trims *and makes a copy* of the image.

    Indexing the image directly does *not* do the same thing, quite:

        >>> not_really_trimmed = arr1[:, :90]
        >>> not_really_trimmed.data[0, 0] = 2
        >>> float(arr1.data[0, 0])
        2.0

    In this case, ``not_really_trimmed`` is a view of the underlying array
    ``arr1``, not a copy.
    """
    if fits_section is not None and not isinstance(fits_section, str):
        raise TypeError("fits_section must be a string.")
    trimmed = _wrap_ccddata_for_array_api(ccd).copy()
    if fits_section:
        python_slice = slice_from_string(fits_section, fits_convention=True)
        trimmed = trimmed[python_slice]
    trimmed = _unwrap_ccddata_for_array_api(trimmed)
    return trimmed


@log_to_metadata
def subtract_bias(ccd, master):
    """
    Subtract master bias from image.

    Parameters
    ----------
    ccd : `~astropy.nddata.CCDData`
        Image from which bias will be subtracted.

    master : `~astropy.nddata.CCDData`
        Master image to be subtracted from ``ccd``.

    {log}

    Raises
    ------
    TypeError
        If the data of ``ccd`` and ``master`` are arrays from different
        array libraries.

    ValueError
        If the data of ``ccd`` and ``master`` are on different devices.

    Returns
    -------
    result : `~astropy.nddata.CCDData`
        CCDData object with bias subtracted.
    """
    _ccd = _wrap_ccddata_for_array_api(ccd)
    _master = _wrap_ccddata_for_array_api(master)
    # Check after wrapping so that a bare array gets the wrapper's error
    # about its missing unit rather than an AttributeError here.
    xp = _namespace_of(ccd=_ccd.data, master=_master.data)
    try:
        _result = _ccd.subtract(_master, handle_mask=xp.logical_or)
    except ValueError as err:
        if "operand units" in str(err):
            raise u.UnitsError(
                f"Unit '{ccd.unit}' of the uncalibrated image does not "
                f"match unit '{master.unit}' of the calibration "
                "image"
            ) from err
        else:
            raise err
    result = _unwrap_ccddata_for_array_api(_result)
    result.meta = ccd.meta.copy()
    return result


@log_to_metadata
def subtract_dark(
    ccd,
    master,
    dark_exposure=None,
    data_exposure=None,
    exposure_time=None,
    exposure_unit=None,
    scale=False,
):
    """
    Subtract dark current from an image.

    Parameters
    ----------
    ccd : `~astropy.nddata.CCDData`
        Image from which dark will be subtracted.

    master : `~astropy.nddata.CCDData`
        Dark image.

    dark_exposure : `~astropy.units.Quantity` or None, optional
        Exposure time of the dark image; if specified, must also provided
        ``data_exposure``. Required if ``scale`` is True and ``exposure_time``
        is not specified.
        Default is ``None``.

    data_exposure : `~astropy.units.Quantity` or None, optional
        Exposure time of the science image; if specified, must also provided
        ``dark_exposure``. Required if ``scale`` is True and ``exposure_time``
        is not specified.
        Default is ``None``.

    exposure_time : str or `~ccdproc.Keyword` or None, optional
        Name of key in image metadata that contains exposure time.
        Required if ``scale`` is True and explicit exposure times are not
        provided.
        Default is ``None``.

    exposure_unit : `~astropy.units.Unit` or None, optional
        Unit of the exposure time if the value in the meta data does not
        include a unit.
        Default is ``None``.

    scale: bool, optional
        If True, scale the dark frame by the exposure times. Exposure-time
        arguments are not required when False.
        Default is ``False``.

    {log}

    Raises
    ------
    TypeError
        If the data of ``ccd`` and ``master`` are arrays from different
        array libraries.

    ValueError
        If the data of ``ccd`` and ``master`` are on different devices.

    Returns
    -------
    result : `~astropy.nddata.CCDData`
        Dark-subtracted image.
    """
    if ccd.shape != master.shape:
        err_str = (
            f"operands could not be subtracted with "
            f"shapes {ccd.shape} {master.shape}"
        )
        raise ValueError(err_str)

    if not (isinstance(ccd, CCDData) and isinstance(master, CCDData)):
        raise TypeError("ccd and master must both be CCDData objects.")

    # Do this after the type check above
    xp = _namespace_of(ccd=ccd.data, master=master.data)

    _ccd = _wrap_ccddata_for_array_api(ccd)
    _master = _wrap_ccddata_for_array_api(master)
    if scale:
        if (
            data_exposure is not None
            and dark_exposure is not None
            and exposure_time is not None
        ):
            raise TypeError(
                "specify either exposure_time or "
                "(dark_exposure and data_exposure), not both."
            )

        if data_exposure is None and dark_exposure is None:
            if exposure_time is None:
                raise TypeError(
                    "must specify either exposure_time or both "
                    "dark_exposure and data_exposure."
                )
            if isinstance(exposure_time, Keyword):
                data_exposure = exposure_time.value_from(ccd.header)
                dark_exposure = exposure_time.value_from(master.header)
            else:
                data_exposure = ccd.header[exposure_time]
                dark_exposure = master.header[exposure_time]

        if not (
            isinstance(dark_exposure, Quantity) and isinstance(data_exposure, Quantity)
        ):
            if exposure_time:
                try:
                    data_exposure *= exposure_unit
                    dark_exposure *= exposure_unit
                except TypeError as err:
                    raise TypeError("must provide unit for exposure time.") from err
            else:
                raise TypeError(
                    "exposure times must be astropy.units.Quantity objects."
                )

    try:
        if scale:
            _master_scaled = _master.copy()
            # data_exposure and dark_exposure are both quantities,
            # so we can just have subtract do the scaling
            # Make sure we have just a number for the scaling, or we will
            # be forced to use numpy by astropy Quantity.
            # The cast to float is needed because the result will be a np.float,
            # which will mess up the array namespace.
            scale_factor = float((data_exposure / dark_exposure).decompose().value)
            # The xp.asarray ensures that even the scale factor is an instance
            # of the array class. Using a plain float leads (because of a conversion
            # to numpy float) to numpy being used for the calculation.
            _master_scaled = _master_scaled.multiply(
                xp.asarray(
                    scale_factor, device=array_api_compat.device(_master_scaled.data)
                )
            )
            _result = _ccd.subtract(_master_scaled, handle_mask=xp.logical_or)
        else:
            _result = _ccd.subtract(_master, handle_mask=xp.logical_or)
    except (u.UnitsError, u.UnitConversionError) as err:
        # Make the error message a little more explicit than what is returned
        # by default.
        raise u.UnitsError(
            f"Unit '{ccd.unit}' of the uncalibrated image does not "
            f"match unit '{master.unit}' of the calibration "
            "image"
        ) from err

    result = _unwrap_ccddata_for_array_api(_result)
    result.meta = ccd.meta.copy()
    return result


@log_to_metadata
def gain_correct(ccd, gain, gain_unit=None):
    """Correct the gain in the image.

    Parameters
    ----------
    ccd : `~astropy.nddata.CCDData`
      Data to have gain corrected.

    gain : `~astropy.units.Quantity` or `~ccdproc.Keyword`
      gain value for the image expressed in electrons per adu.

    gain_unit : `~astropy.units.Unit` or None, optional
        Unit for the ``gain``; used only if ``gain`` itself does not provide
        units.
        Default is ``None``.

    {log}

    Returns
    -------
    result : `~astropy.nddata.CCDData`
      CCDData object with gain corrected.
    """
    _ccd = _wrap_ccddata_for_array_api(ccd)

    xp = array_api_compat.array_namespace(_ccd.data)
    if isinstance(gain, Keyword):
        gain_value = gain.value_from(_ccd.header)
    elif isinstance(gain, numbers.Number) and gain_unit is not None:
        gain_value = gain * u.Unit(gain_unit)
    else:
        gain_value = gain

    # By this point, gain should have a unit, so separate it out
    gain_unit = gain_value.unit if isinstance(gain_value, Quantity) else None
    gain_value = (
        gain_value.decompose().value if isinstance(gain_value, Quantity) else gain_value
    )
    if isinstance(gain_value, numbers.Real):
        # The array API standard does not promote integer arrays with
        # floating-point arrays, so make sure a plain-number gain is a float.
        gain_value = float(gain_value)
    _result = _ccd.multiply(
        xp.asarray(gain_value, device=array_api_compat.device(_ccd.data)),
        xp=xp,
        handle_mask=xp.logical_or,
    )
    if gain_unit:
        # Set unit of the data
        _result.unit = _ccd.unit * gain_unit
        if _result.uncertainty is not None:
            # Set unit of the uncertainty
            _result.uncertainty.unit = (
                _result.uncertainty._data_unit_to_uncertainty_unit(_result.unit)
            )
    result = _unwrap_ccddata_for_array_api(_result)
    result.meta = _ccd.meta.copy()
    return result


@log_to_metadata
def flat_correct(ccd, flat, min_value=None, norm_value=None):
    """Correct the image for flat fielding.

    The flat field image is normalized by its mean or a user-supplied value
    before flat correcting.

    Parameters
    ----------
    ccd : `~astropy.nddata.CCDData`
        Data to be transformed.

    flat : `~astropy.nddata.CCDData`
        Flatfield to apply to the data.

    min_value : float or None, optional
        Minimum value for flat field. The value can either be None and no
        minimum value is applied to the flat or specified by a float which
        will replace all values in the flat by the min_value.
        Default is ``None``.

    norm_value : float or None, optional
        If not ``None``, normalize flat field by this argument rather than the
        mean of the image. This allows fixing several different flat fields to
        have the same scale. If this value is negative or 0, a ``ValueError``
        is raised. Default is ``None``.

    {log}

    Raises
    ------
    TypeError
        If the data of ``ccd`` and ``flat`` are arrays from different
        array libraries.

    ValueError
        If the data of ``ccd`` and ``flat`` are on different devices.

    Returns
    -------
    ccd : `~astropy.nddata.CCDData`
        CCDData object with flat corrected.
    """

    _ccd = _wrap_ccddata_for_array_api(ccd)
    _flat = _wrap_ccddata_for_array_api(flat)
    # Get the array namespace
    xp = _namespace_of(ccd=_ccd.data, flat=_flat.data)

    # Use the min_value to replace any values in the flat
    _use_flat = _flat
    if min_value is not None:
        _flat_min = _flat.copy()
        _flat_min.data = xpx.at(_flat_min.data)[_flat_min.data < min_value].set(
            min_value
        )
        _use_flat = _flat_min

    # If a norm_value was input and is positive, use it to scale the flat
    if norm_value is not None and norm_value > 0:
        flat_mean = (
            norm_value if hasattr(norm_value, "unit") else norm_value * _use_flat.unit
        )
        flat_mean_unit = flat_mean.unit
        flat_mean = float(flat_mean.decompose().value)
    elif norm_value is not None:
        # norm_value was set to a bad value
        raise ValueError("norm_value must be greater than zero.")
    else:
        # norm_value was not set, use mean of the image. Do NOT multiply this value by a
        # unit. This converts the data to a numpy array somewhere in the Quantity
        # machinery.
        # TODO: Fix this when astropy supports array namespaces
        flat_mean = xp.mean(_use_flat.data)
        flat_mean_unit = _use_flat.unit

    # Normalize the flat.
    # Make sure flat_mean is a plain python float so that we
    # can use it with the array namespace. -- actually, we need to cast
    # flat_mean to the array namespace.
    _flat_normed = _use_flat.divide(
        xp.asarray(flat_mean, device=array_api_compat.device(_use_flat.data)),
        xp=xp,
    )

    # We need to fix up the unit now since we stripped the unit from
    # the flat_mean above.
    result_unit = ((1 * _use_flat.unit) / (1 * flat_mean_unit)).decompose().unit
    _flat_normed.unit = result_unit

    # Set masked values to unity; the array element remains masked, but the data
    # value is set to unity to avoid runtime divide-by-zero errors that are due
    # to a masked value being set to 0.
    if _flat_normed.mask is not None and xp.any(_flat_normed.mask):
        _flat_normed.data = xpx.at(_flat_normed.data)[_flat_normed.mask].set(1.0)

    # divide through the flat
    _flat_corrected = _ccd.divide(_flat_normed, xp=xp, handle_mask=xp.logical_or)

    flat_corrected = _unwrap_ccddata_for_array_api(_flat_corrected)
    # TODO: Workaround for the fact that CCDData currently uses numpy
    # for arithmetic operations.

    flat_corrected.meta = _ccd.meta.copy()
    return flat_corrected


@log_to_metadata
def transform_image(ccd, transform_func, **kwargs):
    """Transform the image.

    Using the function specified by transform_func, the transform will
    be applied to data, uncertainty, and mask in ccd.

    Parameters
    ----------
    ccd : `~astropy.nddata.CCDData`
        Data to be transformed.

    transform_func : callable
        Function to be used to transform the data, mask and uncertainty.

    kwargs :
        Additional keyword arguments to be used by the transform_func.

    {log}

    Returns
    -------
    ccd : `~astropy.nddata.CCDData`
        A transformed CCDData object.

    Notes
    -----
    At this time, transform will be applied to the uncertainty data but it
    will only transform the data. This will not properly handle uncertainties
    that arise due to correlation between the pixels.

    These should only be geometric transformations of the images. Other
    methods should be used if the units of ccd need to be changed.

    Examples
    --------
    Given an array that is 100x100::

        >>> import numpy as np
        >>> from astropy import units as u
        >>> arr1 = CCDData(np.ones([100, 100]), unit=u.adu)

    The syntax for transforming the array using
    `scipy.ndimage.shift`::

        >>> from scipy.ndimage import shift
        >>> from ccdproc import transform_image
        >>> transformed = transform_image(arr1, shift, shift=(5.5, 8.1))
    """
    # check that it is a ccddata object
    if not isinstance(ccd, CCDData):
        raise TypeError("ccd is not a CCDData.")

    # Wrap the CCDData object to ensure it is compatible with array API
    _ccd = _wrap_ccddata_for_array_api(ccd)
    # make a copy of the object
    _nccd = _ccd.copy()

    # Set array namespace
    xp = array_api_compat.array_namespace(_nccd.data)

    # transform the image plane
    try:
        _nccd.data = transform_func(_nccd.data, **kwargs)
    except TypeError as exc:
        if "is not callable" in str(exc):
            raise TypeError("transform_func is not a callable.") from exc
        raise

    # transform the uncertainty plane if it exists
    if _nccd.uncertainty is not None:
        _nccd.uncertainty.array = transform_func(_nccd.uncertainty.array, **kwargs)

    # transform the mask plane
    if _nccd.mask is not None:
        # Cast the boolean mask to the data's dtype before transforming it;
        # most transform functions (e.g. scipy.ndimage.shift) do not accept
        # boolean input, so treat the mask as numeric and re-threshold the
        # result below.
        mask = transform_func(xp.astype(_nccd.mask, _nccd.data.dtype), **kwargs)
        _nccd.mask = mask > 0

    if _nccd.wcs is not None:
        warn = "WCS information may be incorrect as no transformation was applied to it"
        warnings.warn(warn, UserWarning, stacklevel=2)

    # Unwrap the CCDData object to ensure it is compatible with array API
    nccd = _unwrap_ccddata_for_array_api(_nccd)

    return nccd


@log_to_metadata
def wcs_project(ccd, target_wcs, target_shape=None, order="bilinear"):
    """
    Given a CCDData image with WCS, project it onto a target WCS and
    return the reprojected data as a new CCDData image.

    Any flags, weight, or uncertainty are ignored in doing the
    reprojection.

    Parameters
    ----------
    ccd : `~astropy.nddata.CCDData`
        Data to be projected.

    target_wcs : `~astropy.wcs.WCS` object
        WCS onto which all images should be projected.

    target_shape : two element list-like or None, optional
        Shape of the output image. Any sequence or array of two integers is
        accepted, including an array from ``ccd``'s namespace. If omitted,
        defaults to the shape of the input image.
        Default is ``None``.

    order : str, optional
        Interpolation order for re-projection. Must be one of:

        + 'nearest-neighbor'
        + 'bilinear'
        + 'biquadratic'
        + 'bicubic'

        Default is ``'bilinear'``.

    {log}

    Returns
    -------
    ccd : `~astropy.nddata.CCDData`
        A transformed CCDData object.

    Notes
    -----
    The reprojection is done by ``reproject``, which is NumPy-only, so this
    function runs on the host CPU. If ``ccd`` is not backed by NumPy its
    data and mask are copied to the host, and the reprojected data and mask
    are copied back to the array namespace and device of the input; the
    copy is announced with a `HostCopyWarning`.

    Floating data keeps its dtype, even though ``reproject`` works in
    float64.
    """
    from astropy.nddata.ccddata import _generate_wcs_and_update_header
    from reproject import reproject_interp

    # Set array namespace
    xp = array_api_compat.array_namespace(ccd.data)

    if not (ccd.wcs.is_celestial and target_wcs.is_celestial):
        raise ValueError("one or both WCS is not celestial.")

    if target_shape is None:
        target_shape = ccd.shape
    # A shape is metadata, not data: make it a tuple of Python ints so that
    # reproject, which needs ``len`` and elementwise comparison, accepts it
    # whatever it was given as, including an array-API array that supports
    # neither (array-api-strict has no ``len``). ``operator.index`` is used
    # rather than ``int`` so that a non-integer element, such as a float,
    # still raises ``TypeError`` instead of being silently truncated. Array
    # elements go through NumPy first because CuPy arrays have no ``__index__``.
    target_shape = tuple(
        operator.index(_to_numpy(size) if _is_array(size) else size)
        for size in target_shape
    )

    # reproject is numpy-only, so the copy to the host is made explicitly
    # here and every result is converted back below.
    _warn_host_copy("wcs_project", ccd.data, ccd.mask)

    projected_image_raw, _ = reproject_interp(
        (_to_numpy(ccd.data), ccd.wcs),
        target_wcs,
        shape_out=target_shape,
        order=order,
    )
    projected = _from_numpy(projected_image_raw, like=ccd.data, xp=xp)

    reprojected_mask = None
    if ccd.mask is not None:
        reprojected_mask, _ = reproject_interp(
            (_to_numpy(ccd.mask), ccd.wcs),
            target_wcs,
            shape_out=target_shape,
            order=order,
        )
        # Make the mask 1 if the reprojected mask pixel value is non-zero.
        # A small threshold is included to allow for some rounding in
        # reproject_interp. Threshold on the host, before the round trip:
        # reproject_interp always returns a float64 mask, so thresholding
        # first and converting the resulting bool array moves an eighth as
        # much data as converting the float64 mask and thresholding after.
        reprojected_mask = _from_numpy(reprojected_mask > 1e-8, like=ccd.data, xp=xp)

    # The reprojection will contain nan for any pixels for which the source
    # was outside the original image. Those should be masked also.
    output_mask = xp.isnan(projected)

    if reprojected_mask is not None:
        output_mask = output_mask | reprojected_mask

    # Need to scale counts by ratio of pixel areas. Make it a Python float:
    # astropy returns a numpy scalar, which strict namespaces refuse as an
    # operand.
    area_ratio = float(
        proj_plane_pixel_area(target_wcs) / proj_plane_pixel_area(ccd.wcs)
    )

    # If nothing ended up masked, don't create a mask. ``any`` is a method
    # only on numpy-like arrays, so go through the namespace.
    if not bool(xp.any(output_mask)):
        output_mask = None

    # If there are any wcs keywords in the header, remove them
    hdr, _ = _generate_wcs_and_update_header(ccd.header)

    nccd = CCDData(
        area_ratio * projected,
        wcs=target_wcs,
        header=hdr,
        unit=ccd.unit,
    )
    _set_mask(nccd, output_mask)

    return nccd


def sigma_func(arr, axis=None, ignore_nan=False):
    """
    Robust method for calculating the deviation of an array. ``sigma_func``
    uses the median absolute deviation to determine the standard deviation.

    Parameters
    ----------
    arr : `~astropy.nddata.CCDData` or array
        Array whose deviation is to be calculated.

    axis : int, tuple of ints or None, optional
        Axis or axes along which the function is performed.
        If ``None`` it is performed over all the dimensions of
        the input array. The axis argument can also be negative, in this case
        it counts from the last to the first axis.
        Default is ``None``.

    ignore_nan : bool, optional
        If `True`, NaNs are ignored when computing the medians; otherwise a
        NaN in a reduced slice makes that slice's result NaN.
        Default is ``False``.

    Returns
    -------
    uncertainty : array
        Uncertainty of the array estimated from the median absolute
        deviation, in the array namespace and on the device of the input.
        It is 0-d when ``axis`` is ``None``.

    Notes
    -----
    For numpy input the deviation is computed by
    `astropy.stats.median_absolute_deviation`, exactly as before. For every
    other array namespace it is computed by a fallback written purely in
    terms of the array API standard, on the device of the input, using the
    namespace's own ``median``/``nanmedian`` when it provides one and
    otherwise a sort-based implementation that costs O(n log n) along the
    reduced axes rather than O(n); it promotes integer and boolean input to
    the namespace's default real floating dtype, and it yields NaN silently
    for slices that are entirely NaN, where numpy would warn.

    The masked pixels of a masked `~astropy.nddata.CCDData` are excluded
    from the statistics on every backend, which implies ``ignore_nan``; a
    slice that is entirely masked gives NaN.
    """
    if isinstance(arr, CCDData):
        data = arr.data
        mask = arr.mask
    else:
        data = arr
        mask = None
    xp = array_api_compat.array_namespace(data)

    if mask is not None:
        device = array_api_compat.device(data)
        # The promotion has to happen before the ``where`` below: on
        # array-api-strict, ``xp.where(mask, float_nan, int_data)`` raises
        # rather than silently promoting the way numpy does.
        data = _promote_to_real(data, xp, device)
        nan = xp.asarray(xp.nan, dtype=data.dtype, device=device)
        data = xp.where(xp.asarray(mask, device=device), nan, data)
        ignore_nan = True

    if array_api_compat.is_numpy_namespace(xp):
        result = stats.median_absolute_deviation(data, axis=axis, ignore_nan=ignore_nan)
        return xp.asarray(result * 1.482602218505602)

    return _mad_fallback(data, axis, ignore_nan, xp=xp) * 1.482602218505602


def setbox(x, y, mbox, xmax, ymax):
    """
    Create a box of length mbox around a position x,y. If the box will
    be out of [0,len] then reset the edges of the box to be within the
    boundaries.

    Parameters
    ----------
    x : int
        Central x-position of box.

    y : int
        Central y-position of box.

    mbox : int
        Width of box.

    xmax : int
        Maximum x value.

    ymax : int
        Maximum y value.

    Returns
    -------
    x1 : int
        Lower x corner of box.

    x2 : int
        Upper x corner of box.

    y1 : int
        Lower y corner of box.

    y2 : int
        Upper y corner of box.
    """
    mbox = max(int(0.5 * mbox), 1)
    y1 = max(0, y - mbox)
    y2 = min(y + mbox + 1, ymax - 1)
    x1 = max(0, x - mbox)
    x2 = min(x + mbox + 1, xmax - 1)

    return x1, x2, y1, y2


def background_deviation_box(data, bbox):
    """
    Determine the background deviation with a box size of bbox. The algorithm
    steps through the image and calculates the deviation within each box.
    It returns an array with the pixels in each box filled with the deviation
    value.

    Parameters
    ----------
    data : `numpy.ndarray` or other array_like
        Data to measure background deviation.

    bbox : int
        Box size for calculating background deviation.

    Raises
    ------
    ValueError
        A value error is raised if bbox is less than 1.

    Returns
    -------
    background : array_like
        An array with the measured background deviation in each pixel.
    """
    # Check to make sure the background box is an appropriate size
    # If it is too small, then insufficient statistics are generated
    if bbox < 1:
        raise ValueError("bbox must be greater than 1.")

    xp = _namespace_or_numpy(data)
    if array_api_compat.is_numpy_namespace(xp):
        # A nested list or tuple, which the arithmetic below cannot use
        # as it stands; the docstring promises to take one.
        data = np.asarray(data)
    # make the background image
    barr = data * 0.0 + xp.std(data)
    ylen, xlen = data.shape
    for i in range(int(0.5 * bbox), xlen, bbox):
        for j in range(int(0.5 * bbox), ylen, bbox):
            x1, x2, y1, y2 = setbox(i, j, bbox, xlen, ylen)
            barr = xpx.at(barr)[y1:y2, x1:x2].set(float(sigma_func(data[y1:y2, x1:x2])))

    return barr


def background_deviation_filter(data, bbox):
    """
    Determine the background deviation for each pixel from a box with size of
    bbox.

    Parameters
    ----------
    data : `numpy.ndarray` or other array_like
        Data to measure background deviation.

    bbox : int
        Box size for calculating background deviation.

    Raises
    ------
    ValueError
        A value error is raised if bbox is less than 1.

    Returns
    -------
    background : array
        An array with the measured background deviation in each pixel, in
        the array namespace and on the device of ``data``.

    Notes
    -----
    For numpy input the deviation of each box is computed by
    `scipy.ndimage.generic_filter`, exactly as before. Every other namespace
    uses ``ccdproc._windowfilters._window_reduce``, which hands `sigma_func` a
    whole band of boxes at a time instead of one box at a time; integer
    input is promoted to a floating dtype there, which ndimage does not do.
    """
    # Check to make sure the background box is an appropriate size
    if bbox < 1:
        raise ValueError("bbox must be greater than 1.")

    xp = _namespace_or_numpy(data)

    return _dispatch_generic_filter(data, sigma_func, (bbox, bbox), xp=xp)


@deprecated(
    "1.1",
    message="The rebin function will be removed in ccdproc 3.0 "
    "Use block_reduce or block_replicate instead.",
)
def rebin(ccd, newshape):
    """
    Rebin an array to have a new shape.

    Parameters
    ----------
    ccd : `~astropy.nddata.CCDData` or `numpy.ndarray`
        Data to rebin.

    newshape : tuple
        Tuple containing the new shape for the array.

    Returns
    -------
    output : `~astropy.nddata.CCDData` or `numpy.ndarray`
        An array with the new shape. It will have the same type as the input
        object.

    Raises
    ------
    TypeError
        A type error is raised if data is not an `numpy.ndarray` or
        `~astropy.nddata.CCDData`.

    ValueError
        A value error is raised if the dimension of the new shape is not equal
        to the data's.

    Notes
    -----
    This is based on the scipy cookbook for rebinning:
    http://wiki.scipy.org/Cookbook/Rebinning

    If rebinning a CCDData object to a smaller shape, the masking and
    uncertainty are not handled correctly.

    Examples
    --------
    Given an array that is 100x100::

        import numpy as np
        from astropy import units as u
        arr1 = CCDData(np.ones([10, 10]), unit=u.adu)

    The syntax for rebinning an array to a shape
    of (20,20) is::

        rebin(arr1, (20,20))
    """
    # check to see that is in a nddata type
    try:
        xp = array_api_compat.array_namespace(ccd)
    except TypeError:
        try:
            # This will also raise a TypeError if ccd.data isn't an array
            # but that is fine.
            xp = array_api_compat.array_namespace(ccd.data)
        except AttributeError as e:
            raise TypeError("ccd is not an ndarray or a CCDData object.") from e

    if isinstance(ccd, CCDData):
        # check to see that the two arrays are going to be the same length
        if len(ccd.shape) != len(newshape):
            raise ValueError("newshape does not have the same dimensions as ccd.")

        nccd = ccd.copy()
        # rebin the data plane
        nccd.data = rebin(nccd.data, newshape)

        # rebin the uncertainty plane
        if nccd.uncertainty is not None:
            nccd.uncertainty.array = rebin(nccd.uncertainty.array, newshape)

        # rebin the mask plane
        if nccd.mask is not None:
            nccd.mask = rebin(nccd.mask, newshape)

        return nccd
    else:
        # check to see that the two arrays are going to be the same length
        if len(ccd.shape) != len(newshape):
            raise ValueError("newshape does not have the same dimensions as " "ccd.")

        slices = [
            slice(0, old, old / new)
            for old, new in zip(ccd.shape, newshape, strict=True)
        ]

        # Not every array package has mgrid, so we do the mgrid with
        # numpy and convert to the array package used by ccd.data.

        coordinates = xp.asarray(np_mgrid[slices], device=array_api_compat.device(ccd))
        indices = xp.astype(coordinates, xp.int32)

        try:
            result = ccd[tuple(indices)]
        except Exception as e:
            raise TypeError(
                f"The array library {xp.__name__} does not support this method of "
                "rebinning. Please use block_reduce or block_replicate instead."
            ) from e
        return result


def _block_dispatch(ccd, astropy_func, native_func, *args):
    """
    Apply one ``block_*`` operation, choosing astropy or the native version.

    Parameters
    ----------
    ccd : `~astropy.nddata.CCDData` or array-like
        The data to resample. A `~astropy.nddata.CCDData` comes back as a
        `~astropy.nddata.CCDData`; anything else comes back as an array.
    astropy_func : callable
        The `astropy.nddata` function to call for a numpy namespace, as
        ``astropy_func(ccd, *args)``.
    native_func : callable
        The `ccdproc._blocks` function to call otherwise, as
        ``native_func(ccd, *args, xp=xp)``.
    *args
        Positional arguments passed on to whichever function is called.

    Returns
    -------
    `~astropy.nddata.CCDData` or array
        The resampled data.

    Notes
    -----
    `astropy.nddata` coerces its input with `numpy.asanyarray`, which loses
    the namespace (dask, jax) or raises outright when the data are on a
    device numpy cannot reach (array-api-strict, cupy), so only numpy input
    goes there. When astropy #15073 makes ``astropy.nddata.blocks``
    array-API aware, this function and `ccdproc._blocks` are what gets
    deleted.
    """
    xp = _namespace_or_numpy(ccd.data if isinstance(ccd, NDData) else ccd)
    if array_api_compat.is_numpy_namespace(xp):
        data = astropy_func(ccd, *args)
    else:
        data = native_func(ccd, *args, xp=xp)
    if isinstance(ccd, CCDData):
        # unit and meta "should" be unaffected by the change of shape and can
        # be copied. However wcs, mask, uncertainty should not be copied!
        data = CCDData(data, unit=ccd.unit, meta=ccd.meta.copy())
    return data


def block_reduce(ccd, block_size, func=None):
    """
    Downsample data by applying a function to local blocks.

    Parameters
    ----------
    ccd : `~astropy.nddata.CCDData`, `~astropy.nddata.NDData` or array-like
        The data to be resampled. A `~astropy.nddata.CCDData` comes back as
        a `~astropy.nddata.CCDData` with its ``unit`` and ``meta`` copied
        and no ``mask``, ``uncertainty`` or ``wcs``.
    block_size : int or sequence of int
        The block size along each axis. A scalar applies to every axis.
    func : callable, optional
        Reduction applied to each block, called as
        ``func(blocks, axis=axis)``. Default is the sum in the array
        namespace of ``ccd``.

    Returns
    -------
    `~astropy.nddata.CCDData` or array
        The resampled data, in the array namespace and on the device of
        the input.

    Notes
    -----
    NumPy data go to `astropy.nddata.block_reduce`; data in any other
    namespace are reduced by ccdproc's own array-API implementation, which
    reproduces astropy's result for the same input. An axis that
    ``block_size`` does not divide evenly is trimmed from the end.
    """
    # A missing ``func`` is left to each implementation's own default sum:
    # astropy's ``numpy.sum``, and ``xp.sum`` in the native version, which
    # promotes boolean input the way ``numpy.sum`` does.
    args = (block_size,) if func is None else (block_size, func)
    return _block_dispatch(ccd, nddata.block_reduce, _blocks.block_reduce, *args)


def block_average(ccd, block_size):
    """
    Downsample data by averaging local blocks.

    Parameters
    ----------
    ccd : `~astropy.nddata.CCDData`, `~astropy.nddata.NDData` or array-like
        The data to be resampled. A `~astropy.nddata.CCDData` comes back as
        a `~astropy.nddata.CCDData` with its ``unit`` and ``meta`` copied
        and no ``mask``, ``uncertainty`` or ``wcs``.
    block_size : int or sequence of int
        The block size along each axis. A scalar applies to every axis.

    Returns
    -------
    `~astropy.nddata.CCDData` or array
        The resampled data, in the array namespace and on the device of
        the input. Always floating point.

    Notes
    -----
    NumPy data go to `astropy.nddata.block_reduce` with ``func=numpy.mean``;
    data in any other namespace are averaged by ccdproc's own array-API
    implementation, which promotes integer and boolean input to the
    namespace's default real floating dtype first and otherwise reproduces
    astropy's result for the same input. An axis that ``block_size`` does
    not divide evenly is trimmed from the end.
    """
    return _block_dispatch(
        ccd,
        partial(nddata.block_reduce, func=np.mean),
        _blocks.block_average,
        block_size,
    )


def block_replicate(ccd, block_size, conserve_sum=True):
    """
    Upsample data by block replication.

    Parameters
    ----------
    ccd : `~astropy.nddata.CCDData`, `~astropy.nddata.NDData` or array-like
        The data to be resampled. A `~astropy.nddata.CCDData` comes back as
        a `~astropy.nddata.CCDData` with its ``unit`` and ``meta`` copied
        and no ``mask``, ``uncertainty`` or ``wcs``.
    block_size : int or sequence of int
        The block size along each axis. A scalar applies to every axis.
    conserve_sum : bool, optional
        If `True` (the default), the sum of the block-replicated data
        equals the sum of the input data.

    Returns
    -------
    `~astropy.nddata.CCDData` or array
        The block-replicated data, in the array namespace and on the device
        of the input.

    Notes
    -----
    NumPy data go to `astropy.nddata.block_replicate`; data in any other
    namespace are replicated by ccdproc's own array-API implementation,
    which reproduces astropy's result for the same input except that, with
    ``conserve_sum=True``, it keeps a float32 input in float32 where
    `astropy.nddata.block_replicate` before astropy 7.2.3 and 8.0.2 upcast
    it to float64 (astropy/astropy#20360).
    """
    return _block_dispatch(
        ccd,
        nddata.block_replicate,
        _blocks.block_replicate,
        block_size,
        conserve_sum,
    )


__all__ += ["block_average", "block_reduce", "block_replicate"]


def _median_filter_array(data, args, kwargs):
    """
    The array half of `median_filter`: dispatch on the namespace of ``data``
    and, off numpy, reject the ndimage arguments the native filter has no
    equivalent for.

    Parameters
    ----------
    data : array
        Array to filter.
    args : tuple
        Positional arguments `median_filter` was called with, less ``data``.
    kwargs : dict
        Keyword arguments `median_filter` was called with.

    Returns
    -------
    array
        Same shape as ``data``.

    Raises
    ------
    TypeError
        On a non-numpy namespace, if ``size`` was not given or if any
        argument other than ``size`` and ``mode`` was. The message names
        the argument.
    """
    xp = _namespace_or_numpy(data)
    if array_api_compat.is_numpy_namespace(xp):
        # Unchanged passthrough: every ndimage argument, and ndimage's own
        # errors for the ones it does not like.
        return ndimage.median_filter(data, *args, **kwargs)

    # Let ndimage's own signature sort positional arguments from keyword
    # ones, and raise for a repeated or unknown one, rather than
    # duplicating its parameter list here.
    bound = inspect.signature(ndimage.median_filter).bind(data, *args, **kwargs)
    given = set(bound.arguments) - {"input"}

    unsupported = sorted(given - {"size", "mode"})
    if unsupported:
        raise TypeError(
            f"median_filter on a {xp.__name__} array supports only the size "
            f"and mode arguments, not "
            f"{', '.join(repr(name) for name in unsupported)}; convert the "
            f"data to numpy to use scipy.ndimage's full interface"
        )
    if "size" not in given:
        raise TypeError(
            f"median_filter on a {xp.__name__} array requires a size; "
            f"footprint is not supported"
        )

    # From ``bound``, not from ``args``: zipping positional arguments
    # against ("size", "mode") is not ndimage's order -- footprint and
    # output come between them -- so it would misassign one the moment the
    # supported set grows.
    arguments = {
        name: value for name, value in bound.arguments.items() if name != "input"
    }
    return _window_rank(
        data, arguments["size"], 50.0, mode=arguments.get("mode", "reflect"), xp=xp
    )


def median_filter(data, *args, **kwargs):
    """See `scipy.ndimage.median_filter` for arguments.

    If the ``data`` is a `~astropy.nddata.CCDData` object the result will be another
    `~astropy.nddata.CCDData` object with the median filtered data as ``data`` and
    copied ``unit`` and ``meta``.

    Notes
    -----
    numpy input is filtered by `scipy.ndimage.median_filter` and accepts
    everything that function's signature does. Input from any other array
    namespace is filtered by ``ccdproc._windowfilters._window_rank``, which
    accepts only ``size`` and ``mode`` -- anything else raises `TypeError`
    naming the argument -- implements only ndimage's ``"reflect"`` and
    ``"nearest"`` boundary modes, and promotes integer input to a floating
    dtype, which ndimage does not.
    """
    if isinstance(data, CCDData):
        out_kwargs = {"meta": data.meta.copy(), "unit": data.unit}
        result = _median_filter_array(data.data, args, kwargs)
        return CCDData(result, **out_kwargs)
    else:
        return _median_filter_array(data, args, kwargs)


# This originally used the "message" argument but that is not
# supported until astropy 5, so use alternative instead.
@deprecated_renamed_argument(
    "pssl",
    None,
    "2.3.0",
    arg_in_kwargs=True,
    alternative="The pssl keyword will be removed in "
    "ccdproc 3.0. Use inbkg instead to have astroscrappy temporarily remove the "
    "background during processing.",
)
def cosmicray_lacosmic(
    ccd,
    sigclip=4.5,
    sigfrac=0.3,
    objlim=5.0,
    gain=1.0,
    readnoise=6.5,
    satlevel=65535.0,
    pssl=0.0,
    niter=4,
    sepmed=True,
    cleantype="meanmask",
    fsmode="median",
    psfmodel="gauss",
    psffwhm=2.5,
    psfsize=7,
    psfk=None,
    psfbeta=4.765,
    verbose=False,
    gain_apply=True,
    inbkg=None,
    invar=None,
):
    r"""
    Identify cosmic rays through the L.A. Cosmic technique. The L.A. Cosmic
    technique identifies cosmic rays by identifying pixels based on a variation
    of the Laplacian edge detection. The algorithm is an implementation of the
    code describe in van Dokkum (2001) [1]_ as implemented by McCully (2014)
    [2]_. If you use this algorithm, please cite these two works.


    Parameters
    ----------
    ccd : `~astropy.nddata.CCDData` or array
        Data to have cosmic ray cleaned.

    gain_apply : bool, optional
        If ``True``, **return gain-corrected data**, with correct units,
        otherwise do not gain-correct the data. Default is ``True`` to
        preserve backwards compatibility.

    sigclip : float, optional
        Laplacian-to-noise limit for cosmic ray detection. Lower values will
        flag more pixels as cosmic rays. Default: 4.5.

    sigfrac : float, optional
        Fractional detection limit for neighboring pixels. For cosmic ray
        neighbor pixels, a Laplacian-to-noise detection limit of
        sigfrac * sigclip will be used. Default: 0.3.

    objlim : float, optional
        Minimum contrast between Laplacian image and the fine structure image.
        Increase this value if cores of bright stars are flagged as cosmic
        rays. Default: 5.0.

    inbkg : float numpy array, optional
        A pre-determined background image, to be subtracted from ``indat``
        before running the main detection algorithm.
        This is used primarily with spectroscopic data, to remove
        sky lines and the cross-section of an object continuum during
        iteration, "protecting" them from spurious rejection (see the above
        paper). This background is not removed from the final, cleaned output
        (``cleanarr``). This should be in units of "counts", the same units of indat.
        This inbkg should be free from cosmic rays. When estimating the cosmic-ray
        free noise of the image, we will treat ``inbkg`` as a constant Poisson
        contribution to the variance.

    invar : float numpy array, optional
        A pre-determined estimate of the data variance (ie. noise squared) in
        each pixel, generated by previous processing of ``indat``. If provided,
        this is used in place of an internal noise model based on ``indat``,
        ``gain`` and ``readnoise``. This still gets median filtered and cleaned
        internally, to estimate what the noise in each pixel *would* be in the
        absence of cosmic rays. This should be in units of "counts" squared.

    pssl : float, optional
        Previously subtracted sky level in ADU. We always need to work in
        electrons for cosmic ray detection, so we need to know the sky level
        that has been subtracted so we can add it back in. Default: 0.0.

    gain : float or `~astropy.units.Quantity`, optional
        Gain of the image (electrons / ADU). We always need to work in
        electrons for cosmic ray detection. Default: 1.0

    readnoise : float, optional
        Read noise of the image (electrons). Used to generate the noise model
        of the image. Default: 6.5.

    satlevel : float, optional
        Saturation level of the image (electrons). This value is used to
        detect saturated stars and pixels at or above this level are added to
        the mask. Default: 65535.0.

    niter : int, optional
        Number of iterations of the LA Cosmic algorithm to perform. Default: 4.

    sepmed : bool, optional
        Use the separable median filter instead of the full median filter.
        The separable median is not identical to the full median filter, but
        they are approximately the same, the separable median filter is
        significantly faster, and still detects cosmic rays well. Note, this is
        a performance feature, and not part of the original L.A. Cosmic.
        Default: True

    cleantype : str, optional
        Set which clean algorithm is used:

        - ``"median"``: An unmasked 5x5 median filter.
        - ``"medmask"``: A masked 5x5 median filter.
        - ``"meanmask"``: A masked 5x5 mean filter.
        - ``"idw"``: A masked 5x5 inverse distance weighted interpolation.

        Default: ``"meanmask"``.

    fsmode : str, optional
        Method to build the fine structure image:

        - ``"median"``: Use the median filter in the standard LA Cosmic \
          algorithm.
        - ``"convolve"``: Convolve the image with the psf kernel to calculate \
          the fine structure image.

        Default: ``"median"``.

    psfmodel : str, optional
        Model to use to generate the psf kernel if fsmode == 'convolve' and
        psfk is None. The current choices are Gaussian and Moffat profiles:

        - ``"gauss"`` and ``"moffat"`` produce circular PSF kernels.
        - The ``"gaussx"`` and ``"gaussy"`` produce Gaussian kernels in the x \
          and y directions respectively.

        Default: ``"gauss"``.

    psffwhm : float, optional
        Full Width Half Maximum of the PSF to use to generate the kernel.
        Default: 2.5.

    psfsize : int, optional
        Size of the kernel to calculate. Returned kernel will have size
        psfsize x psfsize. psfsize should be odd. Default: 7.

    psfk : `numpy.ndarray` (with float dtype) or None, optional
        PSF kernel array to use for the fine structure image if
        ``fsmode == 'convolve'``. If None and ``fsmode == 'convolve'``, we
        calculate the psf kernel using ``psfmodel``. Default: None.

    psfbeta : float, optional
        Moffat beta parameter. Only used if ``fsmode=='convolve'`` and
        ``psfmodel=='moffat'``. Default: 4.765.

    verbose : bool, optional
        Print to the screen or not. Default: False.

    Notes
    -----
    Implementation of the cosmic ray identification L.A.Cosmic:
    http://www.astro.yale.edu/dokkum/lacosmic/

    The detection is done by ``astroscrappy``, which is NumPy-only, so this
    function runs on the host CPU. Any of the data, mask, ``inbkg`` or
    ``invar`` that is not a NumPy array is copied to the host, even when
    ``ccd`` itself is NumPy, and the copy is announced with a
    `HostCopyWarning`. The cleaned data and cosmic-ray mask are returned in
    the array namespace and on the device of the input.

    Returns
    -------
    nccd : `~astropy.nddata.CCDData` or array
        An object of the same type as ccd is returned, in the array
        namespace and on the device of the input. If it is a
        `~astropy.nddata.CCDData`, the mask attribute will also be updated with
        areas identified with cosmic rays masked. **By default, the image is
        multiplied by the gain.** You can control this behavior with the
        ``gain_apply`` argument.

    crmask : array
        If an array is provided as ccd, a boolean array, in the same array
        namespace and on the same device as the input, with the cosmic
        rays identified will also be returned.

    References
    ----------
    .. [1] van Dokkum, P; 2001, "Cosmic-Ray Rejection by Laplacian Edge
       Detection". The Publications of the Astronomical Society of the
       Pacific, Volume 113, Issue 789, pp. 1420-1427.
       doi: 10.1086/323894

    .. [2] McCully, C., 2014, "Astro-SCRAPPY",
       https://github.com/astropy/astroscrappy

    Examples
    --------
    1) Given an numpy.ndarray object, the syntax for running
       cosmicrar_lacosmic would be:

       >>> newdata, mask = cosmicray_lacosmic(data, sigclip=5)  #doctest: +SKIP

       where the error is an array that is the same shape as data but
       includes the pixel error. This would return a data array, newdata,
       with the bad pixels replaced by the local median from a box of 11
       pixels; and it would return a mask indicating the bad pixels.

    2) Given an `~astropy.nddata.CCDData` object with an uncertainty frame, the syntax
       for running cosmicrar_lacosmic would be:

       >>> newccd = cosmicray_lacosmic(ccd, sigclip=5)   # doctest: +SKIP

       The newccd object will have bad pixels in its data array replace and the
       mask of the object will be created if it did not previously exist or be
       updated with the detected cosmic rays.
    """
    from astroscrappy import __version__ as asy_version

    # If we didn't get a quantity, put them in, with unit specified by the
    # documentation above.
    if not isinstance(gain, u.Quantity):
        # Gain will change the value, so use the proper units
        gain = gain * u.electron / u.adu

    # Set the units of readnoise to electrons, as specified in the
    # documentation, if no unit is present.
    if not isinstance(readnoise, u.Quantity):
        readnoise = readnoise * u.electron

    # Handle transition from old astroscrappy interface to new
    old_astroscrappy_interface = pkgversion.parse(asy_version) < pkgversion.parse(
        "1.1.0"
    )

    # The astroscrappy arguments that are the same for both kinds of input.
    detect_kwargs = dict(
        sigclip=sigclip,
        sigfrac=sigfrac,
        objlim=objlim,
        readnoise=readnoise.value,
        satlevel=satlevel,
        niter=niter,
        sepmed=sepmed,
        cleantype=cleantype,
        fsmode=fsmode,
        psfmodel=psfmodel,
        psffwhm=psffwhm,
        psfsize=psfsize,
        psfk=psfk,
        psfbeta=psfbeta,
        verbose=verbose,
    )

    # This is for handling the transition in astroscrappy versions
    data_offset = 0.0

    # Handle setting up the keyword arguments for both interfaces
    if old_astroscrappy_interface:  # pragma: no cover
        new_args = dict(inbkg=inbkg, invar=invar)
        bad_args = []
        for k, v in new_args.items():
            if v is not None:
                bad_args.append(k)

        if bad_args:
            s = "s" if len(bad_args) > 1 else ""
            bads = ", ".join(bad_args)
            raise TypeError(
                f"The argument{s} {bads} only valid for astroscrappy "
                "1.1.0 or higher."
            )

        if pssl != 0:
            detect_kwargs["pssl"] = pssl

    else:
        if pssl != 0:
            if (inbkg is not None) or (invar is not None):
                raise ValueError("Cannot set both pssl and inbkg")

            # The old version of astroscrappy added the bkg back in
            # if pssl was provided. The new one does not, so set an offset
            # here that we later add in then take out. A Python float, so
            # that adding it to integer data promotes to floating point
            # instead of wrapping, and so that a NumPy scalar pssl is not
            # used as an operand in a strict array-API namespace.
            data_offset = float(pssl)

    if isinstance(ccd, CCDData):
        # Start with a check for a special case: ccd is in electron, and
        # gain and readnoise have no units. In that case we issue a warning
        # instead of raising an error to avoid crashing user's pipelines.
        if ccd.unit.is_equivalent(u.electron) and gain.value != 1.0:
            warnings.warn(
                "Image unit is electron but gain value "
                "is not 1.0. Data maybe end up being gain "
                "corrected twice.",
                stacklevel=_caller_stacklevel(),
            )

        else:
            if (
                (readnoise.unit == u.electron)
                and (ccd.unit == u.electron)
                and (gain.value == 1.0)
            ):
                gain = gain.value * u.one
            # Check unit consistency before taking the time to check for
            # cosmic rays.
            # Check this using the units, not the data, to avoid both an unnecessary
            # array multiplication and a possible change of array namespace.
            if not ((1.0 * gain.unit) * (1.0 * ccd.unit)).unit.is_equivalent(
                readnoise.unit
            ):
                raise ValueError(
                    f"Inconsistent units for gain ({gain.unit}) "
                    + f" ccd ({ccd.unit}) and readnoise ({readnoise.unit})."
                )

        xp = array_api_compat.array_namespace(ccd.data)
        cleanarr, crmask = _lacosmic_on_host(
            ccd.data,
            ccd.mask,
            data_offset=data_offset,
            gain=float(gain.value),
            inbkg=inbkg,
            invar=invar,
            detect_kwargs=detect_kwargs,
        )
        cleanarr = _astroscrappy_gain_apply_helper(
            cleanarr, float(gain.value), gain_apply, old_astroscrappy_interface
        )

        # create the new ccd data object
        # Wrap the CCDData object to ensure it is compatible with array API
        _ccd = _wrap_ccddata_for_array_api(ccd)
        nccd = _ccd.copy()

        if gain_apply:
            if nccd.uncertainty is not None:
                # Give the gain the uncertainty's dtype so that multiplying
                # by it does not change that dtype.
                gain_value = xp.asarray(
                    float(gain.value),
                    dtype=xp.result_type(nccd.uncertainty.array.dtype, xp.float32),
                    device=array_api_compat.device(_ccd.data),
                )
                # Only the scaled uncertainty is kept from this multiply;
                # the cleaned data replace the data below. Integer or
                # boolean data are cast to the gain's floating dtype first,
                # because the array API standard does not promote integer
                # and floating arrays together (#1034).
                to_scale = _ccd
                if xp.isdtype(_ccd.data.dtype, ("integral", "bool")):
                    to_scale = _ccd.copy()
                    to_scale.data = xp.astype(_ccd.data, gain_value.dtype)
                gain_corrected = to_scale.multiply(
                    gain_value, xp=xp, handle_mask=xp.logical_or
                )
                nccd.uncertainty = gain_corrected.uncertainty
            nccd.unit = _ccd.unit * gain.unit

        nccd.data = cleanarr
        # Wrapping moved any existing mask to the data's namespace and device.
        if nccd.mask is None:
            nccd.mask = crmask
        else:
            nccd.mask = xp.logical_or(nccd.mask, crmask)

        # Unwrap the CCDData object to ensure it is compatible with array API
        nccd = _unwrap_ccddata_for_array_api(nccd)
        return nccd
    elif _is_array(ccd):
        cleanarr, crmask = _lacosmic_on_host(
            ccd,
            None,
            data_offset=data_offset,
            gain=float(gain.value),
            inbkg=inbkg,
            invar=invar,
            detect_kwargs=detect_kwargs,
        )
        cleanarr = _astroscrappy_gain_apply_helper(
            cleanarr, float(gain.value), gain_apply, old_astroscrappy_interface
        )
        return cleanarr, crmask

    else:
        raise TypeError("ccd is not a CCDData or ndarray object.")


def _lacosmic_on_host(
    data,
    mask,
    *,
    data_offset,
    gain,
    inbkg,
    invar,
    detect_kwargs,
):
    """
    Run astroscrappy on the host and return its results in the caller's
    namespace.

    Parameters
    ----------
    data : array
        Image to clean, in any array namespace and on any device.
    mask : array or None
        Mask of ``data``, passed to astroscrappy as ``inmask``.
    data_offset : float
        Offset added to the data before detection and removed after it.
    gain : float
        Gain of the image, in electrons per ADU.
    inbkg, invar : array, None or other
        Background and variance for astroscrappy. Arrays are copied to the
        host; anything else other than `None` is passed through unchanged.
        Either one is left out of the call when it is `None`.
    detect_kwargs : dict
        The remaining keyword arguments for ``detect_cosmics``.

    Returns
    -------
    cleanarr, crmask : array
        The cleaned data, not yet gain-corrected, and the boolean
        cosmic-ray mask, in the namespace of ``data`` and on its device.

    Notes
    -----
    This is the part of `cosmicray_lacosmic` shared by its ``CCDData`` and
    bare-array input: the `HostCopyWarning`, the copy of every input array
    to the host, the astroscrappy call, and the copy of the results back.
    Validation that should fail before any copy stays in the caller, and
    so does everything that depends on the astroscrappy version: the old
    interface's ``pssl`` goes in ``detect_kwargs``, and its ``inbkg`` and
    ``invar`` are always `None`, so they are never passed to it.
    """
    from astroscrappy import detect_cosmics

    xp = array_api_compat.array_namespace(data)
    # astroscrappy is numpy-only, so the copy to the host is made explicitly
    # here and every result is converted back below. The mask, inbkg and
    # invar cross too, possibly from a different namespace than data, so
    # they count towards the single warning.
    _warn_host_copy("cosmicray_lacosmic", data, mask, inbkg, invar)

    # Array-valued backgrounds and variances are copied to the host here,
    # after the warning above. Anything else that is not None (a bad value
    # the caller wants an error for) is passed straight through.
    background_kwargs = {
        name: _to_numpy(value) if _is_array(value) else value
        for name, value in (("inbkg", inbkg), ("invar", invar))
        if value is not None
    }
    # astroscrappy copies inbkg to float32 but not invar, and its cleaning
    # routines only accept float32, so a float64 invar would make it raise.
    if _is_array(invar):
        background_kwargs["invar"] = background_kwargs["invar"].astype(
            np.float32, copy=False
        )

    # pssl is added on the host: an integer array plus a float pssl is
    # refused by some namespaces (array-api-strict), and adding it on the
    # device would make a throwaway full-size copy there. There is no need
    # to add a zero offset just to copy the data: astroscrappy only reads
    # its input and works on a copy of its own.
    host_data = _to_numpy(data)
    if data_offset != 0:
        host_data = host_data + data_offset
    crmask, cleanarr = detect_cosmics(
        host_data,
        inmask=None if mask is None else _to_numpy(mask),
        gain=gain,
        **detect_kwargs,
        **background_kwargs,
    )

    # Back to the caller's namespace and device before any arithmetic, so
    # that everything below runs natively.
    cleanarr = _from_numpy(cleanarr, like=data, xp=xp)
    if data_offset != 0:
        cleanarr = cleanarr - data_offset
    crmask = _from_numpy(crmask, like=data, xp=xp)
    return cleanarr, crmask


def _astroscrappy_gain_apply_helper(cleaned_data, gain, gain_apply, old_interface):
    """
    Helper function for logic determining how to apply gain to cleaned
    data. In the old astroscrappy interface cleaned data was always
    gain-corrected. In the new interface it is not. This function works out
    the Right Thing to do given the inputs. It only multiplies and divides,
    so it works in any array namespace.

    cleaned_data : array
        The cleaned data, in the caller's array namespace.

    gain: float
        The gain to (maybe) be applied. A Python float: a numpy scalar is
        not a valid operand for a strict array-API namespace.

    gain_apply : bool
        If ``True``, the cleaned data should have the gain applied, otherwise
        the gain should be applied.

    old_interface : bool
        If ``True`` the old, i.e. pre-1.1.0, astroscrappy interface is being
        used. The old interface always gain corrected the cleaned data, the
        new one does not.
    """
    if gain != 1.0:
        if gain_apply:
            if not old_interface:
                # New interface does not gain correct, old one did.
                return cleaned_data * gain
        else:
            # Do not want gain correct
            if old_interface:  # pragma: no cover
                # Old interface gain corrected always so take it out
                return cleaned_data / gain
    return cleaned_data


def cosmicray_median(ccd, error_image=None, thresh=5, mbox=11, gbox=0, rbox=0):
    """
    Identify cosmic rays through median technique. The median technique
    identifies cosmic rays by identifying pixels by subtracting a median image
    from the initial data array.

    Parameters
    ----------
    ccd : `~astropy.nddata.CCDData` or array-like
        Data to have cosmic ray cleaned. If the input has a mask (the ``mask``
        of a `~astropy.nddata.CCDData`, or a `numpy.ma.MaskedArray`), masked
        pixels are never flagged as cosmic rays; see Notes.

    thresh : float, optional
        Threshold for detecting cosmic rays.
        Default is ``5``.

    error_image : `numpy.ndarray`, float or None, optional
        Error level. If None, the task will use the uncertainty of a
        `~astropy.nddata.CCDData` if it has one, and otherwise the standard
        deviation of the data. If an ndarray, it should have the same shape
        as data.
        Default is ``None``.

    mbox : int, optional
        Median box for detecting cosmic rays.
        Default is ``11``.

    gbox : int, optional
        Box size to grow cosmic rays. If zero, no growing will be done.
        Default is ``0``.

    rbox : int, optional
        Median box for calculating replacement values. If zero, no pixels will
        be replaced.
        Default is ``0``.

    Raises
    ------
    TypeError
        If ``error_image`` is an array from a different array library than
        the data of ``ccd``.

    ValueError
        If ``error_image`` is an array on a different device than the data
        of ``ccd``.

    Notes
    -----
    Similar implementation to crmedian in iraf.imred.crutil.crmedian.

    If ``ccd`` is a `~astropy.nddata.CCDData` with a mask, or a
    `numpy.ma.MaskedArray`, the masked pixels are never flagged as cosmic
    rays (including by the ``gbox`` growth step), they are returned unchanged
    in the output data, and, when ``error_image`` is `None`, they are excluded
    from the noise estimate. They are *not* excluded from the median filter
    itself, so very bright masked pixels can still influence the local median
    of their unmasked neighbors. For a `~astropy.nddata.CCDData` the returned
    mask is the union of the input mask and the detected cosmic rays.

    Returns
    -------
    nccd : `~astropy.nddata.CCDData` or array
        An object of the same type as ccd is returned, in the array
        namespace and on the device of the input. If it is a
        `~astropy.nddata.CCDData`, the mask attribute will also be updated with
        areas identified with cosmic rays masked.

    nccd : array
        If an array is provided as ccd, a boolean array, in the same array
        namespace and on the same device as the input, with the cosmic
        rays identified will also be returned.

    Examples
    --------
    1) Given an numpy.ndarray object, the syntax for running
       cosmicray_median would be:

       >>> newdata, mask = cosmicray_median(data, error_image=error,
       ...                                  thresh=5, mbox=11,
       ...                                  rbox=11, gbox=5)   # doctest: +SKIP

       where error is an array that is the same shape as data but
       includes the pixel error. This would return a data array, newdata,
       with the bad pixels replaced by the local median from a box of 11
       pixels; and it would return a mask indicating the bad pixels.

    2) Given an `~astropy.nddata.CCDData` object with an uncertainty frame, the syntax
       for running cosmicray_median would be:

       >>> newccd = cosmicray_median(ccd, thresh=5, mbox=11,
       ...                           rbox=11, gbox=5)   # doctest: +SKIP

       The newccd object will have bad pixels in its data array replace and the
       mask of the object will be created if it did not previously exist or be
       updated with the detected cosmic rays.
    """
    if _is_array(ccd):
        xp = _namespace_of(ccd=ccd, error_image=error_image)

        # Masked arrays are not part of the array API, so split the input
        # into a plain data array and a boolean mask (if any). Note that
        # ``xp.asarray`` on a ``numpy.ma.MaskedArray`` silently drops the mask,
        # so the mask must be extracted before converting.
        in_mask = getattr(ccd, "mask", None)
        if in_mask is None or in_mask is np_ma_nomask:
            in_mask = None
            data = xp.asarray(ccd)
        else:
            data = xp.asarray(ccd.data)

        return _cosmicray_median_array(
            data, in_mask, error_image, thresh, mbox, gbox, rbox, xp
        )
    elif isinstance(ccd, CCDData):
        # Checked before error_image falls back to the uncertainty, which
        # like the mask may legitimately be NumPy whatever the data are.
        xp = _namespace_of(ccd=ccd.data, error_image=error_image)

        # set up the error image
        if error_image is None and ccd.uncertainty is not None:
            error_image = ccd.uncertainty.array
            if isinstance(error_image, np.ndarray):
                # Not every array library accepts a NumPy operand, and JAX
                # rejects the big-endian arrays read from a FITS file.
                error_image = _from_numpy(_native_numpy(error_image), like=ccd.data)
        # Only an error map has to match the data. A scalar is one error
        # level for every pixel, and None (no uncertainty either) leaves
        # the noise estimate to _cosmicray_median_array.
        if getattr(error_image, "ndim", 0) > 0 and ccd.data.shape != error_image.shape:
            raise ValueError("error_image is not the same shape as data.")

        # Pass the CCDData mask along so that masked pixels are excluded from
        # the detection rather than merely OR-ed into the output mask.
        data, crarr = _cosmicray_median_array(
            ccd.data, ccd.mask, error_image, thresh, mbox, gbox, rbox, xp
        )

        # create the new ccd data object. The copy moves any existing mask,
        # typically NumPy, to the data's namespace and device, so that it
        # can be combined with ``crarr``.
        nccd = _copy_ccddata(ccd)
        nccd.data = data
        _set_mask(nccd, crarr if nccd.mask is None else nccd.mask | crarr)
        return nccd

    else:
        raise TypeError("ccd is not an numpy.ndarray or a CCDData object.")


def _cosmicray_median_array(data, in_mask, error_image, thresh, mbox, gbox, rbox, xp):
    """
    Implementation of `cosmicray_median` for a plain data array plus an
    optional boolean mask. See `cosmicray_median` for the meaning of the
    arguments; ``in_mask`` may be `None`.
    """
    # Integer frames are the normal case out of a FITS file, and the median
    # filter below promotes them off numpy where ndimage does not, which
    # left ``data - marr`` mixing kinds: numpy answered int16, dask float64
    # and array-api-strict raised. ``rarr`` is a true division anyway, so
    # promote once here and let every backend agree.
    data = _blocks._promote_for_division(data, xp)

    if in_mask is not None:
        in_mask = xp.asarray(
            in_mask, dtype=xp.bool, device=array_api_compat.device(data)
        )
        if in_mask.shape != data.shape:
            raise ValueError("mask is not the same shape as data.")

    if in_mask is not None and not bool(xp.any(~in_mask)):
        # Everything is masked, so nothing can be a cosmic ray.
        return xp.asarray(data, copy=True), xp.zeros_like(in_mask)

    if error_image is None:
        # Estimate the noise from the unmasked pixels only, so that bright
        # masked pixels (e.g. a saturated column) do not inflate the
        # detection threshold.
        if in_mask is None:
            error_image = xp.std(data)
        else:
            error_image = xp.std(data[~in_mask])
    elif isinstance(error_image, float):
        # A NumPy float64 is a float, but not every array library accepts
        # one as an operand (array-api-strict does not); a Python float
        # works with all of them.
        error_image = float(error_image)
    elif isinstance(error_image, np.ndarray) and error_image.ndim == 0:
        # Also one error level for every pixel. CuPy accepts NumPy scalars
        # as operands but not NumPy arrays, even 0-d ones.
        error_image = float(error_image)
    elif not _is_array(error_image):
        raise TypeError("error_image is not a float or ndarray.")

    # create the median image. Note that neither filter knows anything about
    # masks, so masked pixels are included in the median like any other; that
    # is issue #984.
    marr = _dispatch_median_filter(data, (mbox, mbox), xp=xp)

    # Find the residual image
    rarr = (data - marr) / error_image

    # identify all sources
    crarr = rarr > thresh

    if in_mask is not None:
        # Masked input pixels are never flagged as cosmic rays, and must not
        # seed the growth step below.
        crarr = crarr & ~in_mask

    # grow the pixels
    if gbox > 0:
        crarr = _dispatch_maximum_filter(crarr, gbox, xp=xp)
        if in_mask is not None:
            # Growth must not extend into masked pixels either.
            crarr = crarr & ~in_mask

    # replace bad pixels in the image
    ndata = xp.asarray(data, copy=True)
    if rbox > 0:
        mdata = _dispatch_median_filter(data, rbox, xp=xp)
        ndata = xp.where(crarr, mdata, data)

    return ndata, crarr


def ccdmask(
    ratio,
    findbadcolumns=False,
    byblocks=False,
    ncmed=7,
    nlmed=7,
    ncsig=15,
    nlsig=15,
    lsigma=9,
    hsigma=9,
    ngood=5,
):
    """
    Uses method based on the IRAF ccdmask task to generate a mask based on the
    given input.

    .. note::
        This function uses ``lines`` as synonym for the first axis and
        ``columns`` the second axis. Only two-dimensional ``ratio`` is
        currently supported.

    Parameters
    ----------
    ratio : `~astropy.nddata.CCDData`
        Data to used to form mask.  Typically this is the ratio of two flat
        field images.

    findbadcolumns : `bool`, optional
        If set to True, the code will search for bad column sections.  Note
        that this treats columns as special and breaks symmetry between lines
        and columns and so is likely only appropriate for detectors which have
        readout directions.
        Default is ``False``.

    byblocks : `bool`, optional
        If set to true, the code will divide the image up in to blocks of size
        nlsig by ncsig and determine the standard deviation estimate in each
        block (as described in the original IRAF task, see Notes below).  If
        set to False, then the code will use `scipy.ndimage.percentile_filter`
        to generate a running box version of the standard
        deviation estimate and use that value for the standard deviation at
        each pixel.
        Default is ``False``.

    ncmed, nlmed : `int`, optional
        The column and line size of the moving median rectangle used to
        estimate the uncontaminated local signal. The column median size should
        be at least 3 pixels to span single bad columns.
        Default is ``7``.

    ncsig, nlsig : `int`, optional
        The column and line size of regions used to estimate the uncontaminated
        local sigma using a percentile. The size of the box should contain of
        order 100 pixels or more.
        Default is ``15``.

    lsigma, hsigma : `float`, optional
        Positive sigma factors to use for selecting pixels below and above the
        median level based on the local percentile sigma.
        Default is ``9``.

    ngood : `int`, optional
        Gaps of undetected pixels along the column direction of length less
        than this amount are also flagged as bad pixels, if they are between
        pixels masked in that column.
        Default is ``5``.

    Returns
    -------
    mask : `numpy.ndarray`
        A boolean ndarray where the bad pixels have a value of 1 (True) and
        valid pixels 0 (False), following the numpy convention for masking.

    Notes
    -----
    Similar implementation to IRAF's ccdmask task.
    The Following documentation is copied directly from:
    http://stsdas.stsci.edu/cgi-bin/gethelp.cgi?ccdmask

    The input image is first subtracted by a moving box median. The median is
    unaffected by bad pixels provided the median size is larger that twice the
    size of a bad region. Thus, if 3 pixel wide bad columns are present then
    the column median box size should be at least 7 pixels. The median box can
    be a single pixel wide along one dimension if needed. This may be
    appropriate for spectroscopic long slit data.

    The median subtracted image is then divided into blocks of size nclsig by
    nlsig. In each block the pixel values are sorted and the pixels nearest the
    30.9 and 69.1 percentile points are found; this would be the one sigma
    points in a Gaussian noise distribution. The difference between the two
    count levels divided by two is then the local sigma estimate. This
    algorithm is used to avoid contamination by the bad pixel values. The block
    size must be at least 10 pixels in each dimension to provide sufficient
    pixels for a good estimate of the percentile sigma. The sigma uncertainty
    estimate of each pixel in the image is then the sigma from the nearest
    block.

    The deviant pixels are found by comparing the median subtracted residual to
    a specified sigma threshold factor times the local sigma above and below
    zero (the lsigma and hsigma parameters). This is done for individual pixels
    and then for column sums of pixels (excluding previously flagged bad
    pixels) from two to the number of lines in the image. The sigma of the sums
    is scaled by the square root of the number of pixels summed so that
    statistically low or high column regions may be detected even though
    individual pixels may not be statistically deviant. For the purpose of this
    task one would normally select large sigma threshold factors such as six or
    greater to detect only true bad pixels and not the extremes of the noise
    distribution.

    As a final step each column is examined to see if there are small segments
    of unflagged pixels between bad pixels. If the length of a segment is less
    than that given by the ngood parameter all the pixels in the segment are
    also marked as bad.
    """
    try:
        nlines, ncols = ratio.data.shape
    except (TypeError, ValueError) as err:
        # shape is not iterable or has more or less than two values
        raise ValueError('"ratio" must be two-dimensional.') from err
    except AttributeError as err:
        # No data attribute or data has no shape attribute.
        raise ValueError('"ratio" should be a "CCDData".') from err

    # Get array namespace
    xp = array_api_compat.array_namespace(ratio.data)

    def _sigma_mask(baseline, one_sigma_value, lower_sigma, upper_sigma):
        """Helper function to mask values outside of the specified sigma range."""
        return (baseline < -lower_sigma * one_sigma_value) | (
            baseline > upper_sigma * one_sigma_value
        )

    mask = ~xp.isfinite(ratio.data)
    medsub = ratio.data - _dispatch_median_filter(ratio.data, (nlmed, ncmed), xp=xp)

    if byblocks:
        nlinesblock = int(math.ceil(nlines / nlsig))
        ncolsblock = int(math.ceil(ncols / ncsig))
        for i in range(nlinesblock):
            for j in range(ncolsblock):
                l1 = i * nlsig
                l2 = min((i + 1) * nlsig, nlines)
                c1 = j * ncsig
                c2 = min((j + 1) * ncsig, ncols)
                block = medsub[l1:l2, c1:c2]
                # The array API has no percentile function, so we use a small
                # function that first tries percentile in case a particular
                # array package has it but otherwise falls back to a sort.
                # This is the case at least as of the 2023.12 API.
                high = _percentile_fallback(xp.reshape(block, (-1,)), 69.1)
                low = _percentile_fallback(xp.reshape(block, (-1,)), 30.9)
                block_sigma = (high - low) / 2.0
                block_mask = _sigma_mask(block, block_sigma, lsigma, hsigma)
                # mblock = np.ma.MaskedArray(block, mask=block_mask, copy=False)

                if findbadcolumns:
                    # Not clear yet what the right solution to masking is in the array
                    # API, so we'll use a boolean index to get the elements we want
                    # and sum them....unfortunately, we'll need to do this in a loop
                    # as far as I can tell.
                    csum = []
                    all_masked = []
                    for k in range(block.shape[1]):
                        subset = block[:, k]
                        csum.append(xp.sum(subset[~block_mask[:, k]]))
                        all_masked.append(xp.all(block_mask[:, k]))
                    csum = xp.stack(csum)
                    all_masked = xp.stack(all_masked)
                    csum = xpx.at(csum)[csum <= 0].set(0)
                    csum_sigma = xp.asarray(xp.sqrt(c2 - c1 - csum))
                    # The prior code filled the csum array with the value 1, which
                    # only affects those cases where all of the input values to
                    # the csum were masked, so we fill those with 1.
                    csum = xpx.at(csum)[all_masked].set(1)
                    colmask = _sigma_mask(csum, csum_sigma, lsigma, hsigma)
                    block_mask = xp.logical_or(block_mask, colmask[xp.newaxis, :])

                mask = xpx.at(mask)[l1:l2, c1:c2].set(block_mask)
    else:
        high = _dispatch_percentile_filter(medsub, 69.1, (nlsig, ncsig), xp=xp)
        low = _dispatch_percentile_filter(medsub, 30.9, (nlsig, ncsig), xp=xp)
        sigmas = (high - low) / 2.0
        mask |= _sigma_mask(medsub, sigmas, lsigma, hsigma)

    if findbadcolumns:
        # Loop through columns and look for short segments (<ngood pixels long)
        # which are unmasked, but are surrounded by masked pixels and mask them
        # under the assumption that the column region is bad.
        for col in range(0, ncols):
            for line in range(0, nlines - ngood - 1):
                if mask[line, col]:
                    for i in range(2, ngood + 2):
                        lend = line + i
                        if mask[lend, col] and not xp.all(mask[line : lend + 1, col]):
                            mask = xpx.at(mask)[line:lend, col].set(True)
    return mask


def bitfield_to_boolean_mask(bitfield, ignore_bits=0, flip_bits=None):
    """Convert an integer bit field to a boolean mask.

    Parameters
    ----------
    bitfield : `numpy.ndarray` of integer dtype
        The array of bit flags.

    ignore_bits : int, None or str, optional
        The bits to ignore when converting the bitfield.

        - If it's an integer it's binary representation is interpreted as the
          bits to ignore. ``0`` means that all bit flags are taken into
          account while a binary representation of all ``1`` means that all
          flags would be ignored.
        - If it's ``None`` then all flags are ignored
        - If it's a string then it must be a ``,`` or ``+`` separated string
          of integers that bits to ignore. If the string starts with an ``~``
          the integers are interpreted as **the only flags** to take into
          account.

        Default is ``0``.

    Returns
    -------
    mask : `numpy.ndarray` of boolean dtype
        The bitfield converted to a boolean mask.

    Examples
    --------
    Bitfields (or data quality arrays) are integer arrays where the binary
    representation of the values indicates whether a specific flag is set or
    not. The convention is that a value of ``0`` represents a **good value**
    and a value that is ``!= 0`` represents a value that is in some (or
    multiple) ways considered a **bad value**. The ``bitfield_to_boolean_mask``
    function can be used by default to create a boolean mask wherever any bit
    flag is set::

        >>> import ccdproc
        >>> import numpy as np
        >>> ccdproc.bitfield_to_boolean_mask(np.arange(8))
        array([False,  True,  True,  True,  True,  True,  True,  True]...)

    To ignore all bit flags ``ignore_bits=None`` can be used::

        >>> ccdproc.bitfield_to_boolean_mask(np.arange(8), ignore_bits=None)
        array([False, False, False, False, False, False, False, False]...)

    To ignore only specific bit flags one can use a ``list`` of bits flags to
    ignore::

        >>> ccdproc.bitfield_to_boolean_mask(np.arange(8), ignore_bits=[1, 4])
        array([False, False,  True,  True, False, False,  True,  True]...)

    There are some equivalent ways::

        >>> # pass in the sum of the "ignore_bits" directly
        >>> ccdproc.bitfield_to_boolean_mask(np.arange(8), ignore_bits=5)  # 1 + 4
        array([False, False,  True,  True, False, False,  True,  True]...)
        >>> # use a comma seperated string of integers
        >>> ccdproc.bitfield_to_boolean_mask(np.arange(8), ignore_bits='1, 4')
        array([False, False,  True,  True, False, False,  True,  True]...)
        >>> # use a + seperated string of integers
        >>> ccdproc.bitfield_to_boolean_mask(np.arange(8), ignore_bits='1+4')
        array([False, False,  True,  True, False, False,  True,  True]...)

    Instead of directly specifying the **bits flags to ignore** one can also
    pass in the **only bits that shouldn't be ignored** by prepending a ``~``
    to the string of ``ignore_bits`` (or if it's not a string in
    ``ignore_bits`` one can set ``flip_bits=True``)::

        >>> # ignore all bit flags except the one for 2.
        >>> ccdproc.bitfield_to_boolean_mask(np.arange(8), ignore_bits='~(2)')
        array([False, False,  True,  True, False, False,  True,  True]...)
        >>> # ignore all bit flags except the one for 1, 8 and 32.
        >>> ccdproc.bitfield_to_boolean_mask(np.arange(8), ignore_bits='~(1, 8, 32)')
        array([False,  True, False,  True, False,  True, False,  True]...)

        >>> # Equivalent for a list using flip_bits.
        >>> ccdproc.bitfield_to_boolean_mask(np.arange(8), ignore_bits=[1, 8, 32],
        ...                                  flip_bits=True)
        array([False,  True, False,  True, False,  True, False,  True]...)

    """
    return _bitfield_to_boolean_mask(
        bitfield, ignore_bits, flip_bits=flip_bits, good_mask_value=False, dtype=bool
    )


class Keyword:
    """ """

    def __init__(self, name, unit=None, value=None):
        self._name = name
        self._unit = unit
        self.value = value

    @property
    def name(self):
        return self._name

    @property
    def unit(self):
        return self._unit

    @property
    def value(self):
        return self._value

    @value.setter
    def value(self, value):
        if value is None:
            self._value = value
        elif isinstance(value, Quantity):
            self._unit = value.unit
            self._value = value
        elif isinstance(value, str):
            if self.unit is not None:
                raise ValueError("keyword with a unit cannot have a " "string value.")
            else:
                self._value = value
        else:
            if self.unit is None:
                raise ValueError(
                    "no unit provided. Set value with " "an astropy.units.Quantity."
                )
            self._value = value * self.unit

    def value_from(self, header):
        """
        Set value of keyword from FITS header.

        Parameters
        ----------
        header : `~astropy.io.fits.Header`
            FITS header containing a value for this keyword.
        """
        value_from_header = header[self.name]
        self.value = value_from_header
        return self.value
