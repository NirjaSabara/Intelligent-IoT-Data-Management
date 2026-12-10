import pandas as pd
import pytest

from data_science.input_validator import validate_input, InputValidationError


def make_data():
    # 5 clean readings with timestamps in order
    return pd.DataFrame(
        {"s1": [1.0, 2.0, 3.0, 4.0, 5.0]},
        index=pd.date_range("2026-01-01", periods=5, freq="h"),
    )


def test_valid_data_passes():
    result = validate_input(make_data())
    assert len(result) == 5


# --- nulls ---
def test_missing_value_rejected():
    df = make_data()
    df.iloc[2, 0] = None
    with pytest.raises(InputValidationError):
        validate_input(df)


# --- non-numeric ---
def test_text_column_rejected():
    df = make_data()
    df["s1"] = ["a", "b", "c", "d", "e"]
    with pytest.raises(InputValidationError):
        validate_input(df)


def test_boolean_column_rejected():
    df = make_data()
    df["s1"] = [True, False, True, False, True]
    with pytest.raises(InputValidationError):
        validate_input(df)


def test_infinite_value_rejected():
    df = make_data()
    df.iloc[2, 0] = float("inf")
    with pytest.raises(InputValidationError):
        validate_input(df)


# --- timestamp ordering ---
def test_out_of_order_sorted_by_default():
    df = make_data().iloc[[0, 2, 1, 3, 4]]
    result = validate_input(df)
    assert result.index.is_monotonic_increasing


def test_out_of_order_rejected_when_strict():
    df = make_data().iloc[[0, 2, 1, 3, 4]]
    with pytest.raises(InputValidationError):
        validate_input(df, require_sorted=True)


def test_out_of_order_timestamp_column_rejected_when_strict():
    df = make_data().reset_index().rename(columns={"index": "timestamp"})
    df = df.iloc[[0, 2, 1, 3, 4]]
    with pytest.raises(InputValidationError):
        validate_input(df, require_sorted=True)


def test_in_order_passes_when_strict():
    result = validate_input(make_data(), require_sorted=True)
    assert len(result) == 5


def test_duplicate_timestamps_rejected():
    df = make_data()
    df.index = [df.index[0]] * 5
    with pytest.raises(InputValidationError):
        validate_input(df)