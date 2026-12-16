# runs the Models detectors on the Avalon weather data
# replay: python -m data_science.stream_validation
# live:   python -m data_science.stream_validation live
import sys
import json
import pandas as pd
import paho.mqtt.client as mqtt

from data_science.input_validator import validate_input
from data_science.detector_runner import run_detector

DETECTORS = ["isolationforest", "lof", "ocsvm", "ecod", "copod"]


# turn the stream messages into table
def to_frame(messages):
    df = pd.DataFrame(messages)
    df = df.rename(columns={"field1": "temp", "field2": "rhum", "field3": "pres", "field4": "wspd"})
    # dates are day first eg 16/11/2026
    df["timestamp"] = pd.to_datetime(df["created_at"], dayfirst=True)
    return df[["timestamp", "temp", "rhum", "pres", "wspd"]]


# check the batch then run each detector on it
def check_batch(messages):
    df = to_frame(messages)
    clean = validate_input(df, require_sorted=True)
    for name in DETECTORS:
        result = run_detector(name, clean)
        flagged = result["anomaly_flag"].sum()
        print(name, result["status"], "flagged:", flagged)


# replay mode gos through the csv one day 24 readings at a time
def replay():
    df = pd.read_csv("datasets/avalon.csv")

    # make messages the same way the mqtt publisher does
    messages = []
    for i in range(len(df)):
        row = df.iloc[i]
        messages.append({
            "created_at": row["time"],
            "field1": row["temp"],
            "field2": row["rhum"],
            "field3": row["pres"],
            "field4": row["wspd"],
        })

    for start in range(0, len(messages), 24):
        print("batch", start // 24 + 1)
        check_batch(messages[start:start + 24])


# live mode top listen to the mqtt topic and check every 24 readings
def live():
    buffer = []

    def on_connect(client, userdata, flags, reason_code, properties):
        print("connected")
        client.subscribe("iiotdm/replay/avalon_airport")

    def on_message(client, userdata, msg):
        buffer.append(json.loads(msg.payload))
        print("received", len(buffer))
        if len(buffer) == 24:
            try:
                check_batch(buffer)
            except Exception as e:
                print("batch rejected:", e)
            buffer.clear()

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    client.on_connect = on_connect
    client.on_message = on_message
    client.connect("broker.emqx.io", 1883)
    client.loop_forever()


if __name__ == "__main__":
    if "live" in sys.argv:
        live()
    else:
        replay()