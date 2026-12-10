import pandas as pd
import pytest

from data_science.input_validator import validate_input, InputValidationError


# basic test data, 5 readings with timestamps in order
def make_data():
    return pd.DataFrame(
        {"s1": [1.0, 2.0, 3.0, 4.0, 5.0]},
        index=pd.date_range("2026-01-01", periods=5, freq="h"),
    )


# normal data  passes
def test_valid_data_passes():
    result = validate_input(make_data())
    assert len(result) == 5


# missing values get rejected
def test_missing_value_rejected():
    df = make_data()
    df.iloc[2, 0] = None
    with pytest.raises(InputValidationError):
        validate_input(df)


# text instead of numbers should get rejected
def test_text_column_rejected():
    df = make_data()
    df["s1"] = ["a", "b", "c", "d", "e"]
    with pytest.raises(InputValidationError):
        validate_input(df)


# true/false column used to pass as 0s and 1s now gets reject
def test_boolean_column_rejected():
    df = make_data()
    df["s1"] = [True, False, True, False, True]
    with pytest.raises(InputValidationError):
        validate_input(df)


# infinity used to get through and crash the detector now rejected
def test_infinite_value_rejected():
    df = make_data()
    df.iloc[2, 0] = float("inf")
    with pytest.raises(InputValidationError):
        validate_input(df)


# out of order timestamps still get sorted if require_sorted is off (default)
def test_out_of_order_sorted_by_default():
    df = make_data().iloc[[0, 2, 1, 3, 4]]
    result = validate_input(df)
    assert result.index.is_monotonic_increasing


# with require_sorted on out of order timestamps get rejected
def test_out_of_order_rejected_when_strict():
    df = make_data().iloc[[0, 2, 1, 3, 4]]
    with pytest.raises(InputValidationError):
        validate_input(df, require_sorted=True)


# same check but when timestamps are a column instead of the index
def test_out_of_order_timestamp_column_rejected_when_strict():
    df = make_data().reset_index().rename(columns={"index": "timestamp"})
    df = df.iloc[[0, 2, 1, 3, 4]]
    with pytest.raises(InputValidationError):
        validate_input(df, require_sorted=True)


# in order data should still pass with require_sorted on
def test_in_order_passes_when_strict():
    result = validate_input(make_data(), require_sorted=True)
    assert len(result) == 5


# two readings with the same timestamp should get rejected
def test_duplicate_timestamps_rejected():
    df = make_data()
    df.index = [df.index[0]] * 5
    with pytest.raises(InputValidationError):
        validate_input(df)