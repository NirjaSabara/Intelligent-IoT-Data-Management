import pytest
from data_science.stream_validation import to_frame, check_batch
from data_science.input_validator import InputValidationError


# 24 hourly readings like the publisher sends
def make_messages():
    messages = []
    for hour in range(24):
        messages.append({
            "created_at": f"16/11/2026 {hour}:00",
            "entry_id": hour + 1,
            "field1": 15 + hour * 0.1,
            "field2": 60 + hour,
            "field3": 1020 - hour * 0.1,
            "field4": 20 + hour % 5,
        })
    return messages


# 16/11 should be 16 Nov not something else
def test_dates_read_day_first():
    df = to_frame(make_messages())
    assert df["timestamp"].iloc[0].day == 16
    assert df["timestamp"].iloc[0].month == 11


def test_normal_batch_runs():
    check_batch(make_messages())


def test_out_of_order_rejected():
    messages = make_messages()
    messages[3], messages[4] = messages[4], messages[3]
    with pytest.raises(InputValidationError):
        check_batch(messages)


def test_missing_value_rejected():
    messages = make_messages()
    messages[5]["field1"] = None
    with pytest.raises(InputValidationError):
        check_batch(messages)