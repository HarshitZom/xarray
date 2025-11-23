from contextlib import suppress

import numpy as np
import pandas as pd
import pytest

import xarray as xr
from xarray.coding import variables
from xarray.conventions import decode_cf_variable, encode_cf_variable

from . import assert_allclose, assert_equal, assert_identical, requires_dask

with suppress(ImportError):
    import dask.array as da


def test_CFMaskCoder_decode():
    original = xr.Variable(("x",), [0, -1, 1], {"_FillValue": -1})
    expected = xr.Variable(("x",), [0, np.nan, 1])
    coder = variables.CFMaskCoder()
    encoded = coder.decode(original)
    assert_identical(expected, encoded)


encoding_with_dtype = {
    "dtype": np.dtype("float64"),
    "_FillValue": np.float32(1e20),
    "missing_value": np.float64(1e20),
}
encoding_without_dtype = {
    "_FillValue": np.float32(1e20),
    "missing_value": np.float64(1e20),
}
CFMASKCODER_ENCODE_DTYPE_CONFLICT_TESTS = {
    "numeric-with-dtype": ([0.0, -1.0, 1.0], encoding_with_dtype),
    "numeric-without-dtype": ([0.0, -1.0, 1.0], encoding_without_dtype),
    "times-with-dtype": (pd.date_range("2000", periods=3), encoding_with_dtype),
}


@pytest.mark.parametrize(
    ("data", "encoding"),
    CFMASKCODER_ENCODE_DTYPE_CONFLICT_TESTS.values(),
    ids=list(CFMASKCODER_ENCODE_DTYPE_CONFLICT_TESTS.keys()),
)
def test_CFMaskCoder_encode_missing_fill_values_conflict(data, encoding):
    original = xr.Variable(("x",), data, encoding=encoding)
    encoded = encode_cf_variable(original)

    assert encoded.dtype == encoded.attrs["missing_value"].dtype
    assert encoded.dtype == encoded.attrs["_FillValue"].dtype

    with pytest.warns(variables.SerializationWarning):
        roundtripped = decode_cf_variable("foo", encoded)
        assert_identical(roundtripped, original)


def test_CFMaskCoder_missing_value():
    expected = xr.DataArray(
        np.array([[26915, 27755, -9999, 27705], [25595, -9999, 28315, -9999]]),
        dims=["npts", "ntimes"],
        name="tmpk",
    )
    expected.attrs["missing_value"] = -9999

    decoded = xr.decode_cf(expected.to_dataset())
    encoded, _ = xr.conventions.cf_encoder(decoded, decoded.attrs)

    assert_equal(encoded["tmpk"], expected.variable)

    decoded.tmpk.encoding["_FillValue"] = -9940
    with pytest.raises(ValueError):
        encoded, _ = xr.conventions.cf_encoder(decoded, decoded.attrs)


@requires_dask
def test_CFMaskCoder_decode_dask():
    original = xr.Variable(("x",), [0, -1, 1], {"_FillValue": -1}).chunk()
    expected = xr.Variable(("x",), [0, np.nan, 1])
    coder = variables.CFMaskCoder()
    encoded = coder.decode(original)
    assert isinstance(encoded.data, da.Array)
    assert_identical(expected, encoded)


# TODO(shoyer): port other fill-value tests


# TODO(shoyer): parameterize when we have more coders
def test_coder_roundtrip():
    original = xr.Variable(("x",), [0.0, np.nan, 1.0])
    coder = variables.CFMaskCoder()
    roundtripped = coder.decode(coder.encode(original))
    assert_identical(original, roundtripped)


@pytest.mark.parametrize("dtype", "u1 u2 i1 i2 f2 f4".split())
def test_scaling_converts_to_float32(dtype):
    original = xr.Variable(
        ("x",), np.arange(10, dtype=dtype), encoding=dict(scale_factor=10)
    )
    coder = variables.CFScaleOffsetCoder()
    encoded = coder.encode(original)
    assert encoded.dtype == np.float32
    roundtripped = coder.decode(encoded)
    assert_identical(original, roundtripped)
    assert roundtripped.dtype == np.float32


@pytest.mark.parametrize("scale_factor", (10, [10]))
@pytest.mark.parametrize("add_offset", (0.1, [0.1]))
def test_scaling_offset_as_list(scale_factor, add_offset):
    # test for #4631
    encoding = dict(scale_factor=scale_factor, add_offset=add_offset)
    original = xr.Variable(("x",), np.arange(10.0), encoding=encoding)
    coder = variables.CFScaleOffsetCoder()
    encoded = coder.encode(original)
    roundtripped = coder.decode(encoded)
    assert_allclose(original, roundtripped)


def test_unsigned_integer_coder_unsigned_false():
    # Test decoding unsigned bytes with _Unsigned=false to signed bytes
    # This handles the OPeNDAP/THREDDS convention for signed bytes
    # See: https://github.com/Unidata/netcdf-c/pull/1317
    unsigned_data = np.array([128, 255, 0, 1, 2, 127], dtype="u1")
    attrs = {"_Unsigned": "false"}
    original = xr.Variable(("x",), unsigned_data, attrs)

    coder = variables.UnsignedIntegerCoder()
    decoded = coder.decode(original)

    # 128 -> -128, 255 -> -1, others unchanged
    expected_data = np.array([-128, -1, 0, 1, 2, 127], dtype="i1")
    expected = xr.Variable(("x",), expected_data)

    assert_identical(expected, decoded)
    assert decoded.dtype == np.dtype("i1")
    assert "_Unsigned" not in decoded.attrs


def test_unsigned_integer_coder_unsigned_false_with_fill_value():
    # Test that _FillValue is properly converted when decoding
    unsigned_data = np.array([128, 255, 0, 1], dtype="u1")
    attrs = {"_Unsigned": "false", "_FillValue": np.uint8(255)}
    original = xr.Variable(("x",), unsigned_data, attrs)

    coder = variables.UnsignedIntegerCoder()
    decoded = coder.decode(original)

    # _FillValue should be converted from 255 (uint8) to -1 (int8)
    assert decoded.attrs["_FillValue"] == np.int8(-1)
    assert decoded.dtype == np.dtype("i1")


def test_unsigned_integer_coder_unsigned_true():
    # Test the existing functionality for _Unsigned=true
    signed_data = np.array([-128, -1, 0, 1, 2, 127], dtype="i1")
    attrs = {"_Unsigned": "true"}
    original = xr.Variable(("x",), signed_data, attrs)

    coder = variables.UnsignedIntegerCoder()
    decoded = coder.decode(original)

    # -128 -> 128, -1 -> 255, others unchanged
    expected_data = np.array([128, 255, 0, 1, 2, 127], dtype="u1")
    expected = xr.Variable(("x",), expected_data)

    assert_identical(expected, decoded)
    assert decoded.dtype == np.dtype("u1")
    assert "_Unsigned" not in decoded.attrs


def test_unsigned_integer_coder_non_integer_warns():
    # Test that non-integer types with _Unsigned attribute generate a warning
    float_data = np.array([1.0, 2.0, 3.0], dtype="f4")
    attrs = {"_Unsigned": "true"}
    original = xr.Variable(("x",), float_data, attrs)

    coder = variables.UnsignedIntegerCoder()
    with pytest.warns(variables.SerializationWarning, match="not of integer type"):
        decoded = coder.decode(original, name="test_var")

    # Data should remain unchanged
    assert_identical(original, decoded)
    assert "_Unsigned" not in decoded.attrs


@requires_dask
def test_unsigned_integer_coder_unsigned_false_dask():
    # Test that dask arrays work correctly with _Unsigned=false
    unsigned_data = da.from_array(
        np.array([128, 255, 0, 1, 2, 127], dtype="u1"), chunks=3
    )
    attrs = {"_Unsigned": "false"}
    original = xr.Variable(("x",), unsigned_data, attrs)

    coder = variables.UnsignedIntegerCoder()
    decoded = coder.decode(original)

    assert isinstance(decoded.data, da.Array)

    # Compute and check the result
    expected_data = np.array([-128, -1, 0, 1, 2, 127], dtype="i1")
    expected = xr.Variable(("x",), expected_data)

    assert_identical(expected, decoded)
    assert decoded.dtype == np.dtype("i1")
