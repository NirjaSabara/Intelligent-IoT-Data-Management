import pandas as pd

from data_science.detectors.iforest_detector import IsolationForestDetector
from data_science.detectors.lof_detector import LOFDetector
from data_science.detectors.ocsvm_detector import OCSVMDetector
from data_science.detectors.ecod_detector import ECODDetector
from data_science.detectors.copod_detector import COPODDetector

def run_detector(detector_name, dataframe, parameters=None):

    if parameters is None:
        parameters = {}

    detector_name = detector_name.lower()
    try:
        if detector_name == "isolationforest":

            detector = IsolationForestDetector(**parameters)
        elif detector_name == "lof":
            detector = LOFDetector(**parameters)

        elif detector_name == "ocsvm":
            detector = OCSVMDetector(**parameters)

        elif detector_name == "ecod":
            detector = ECODDetector(**parameters)

        elif detector_name == "copod":
            detector = COPODDetector(**parameters)

        elif detector_name == "ruptures":
            from data_science.detectors.ruptures_detector import RupturesDetector
            detector = RupturesDetector(**parameters)

        else:
            return {
                "status": "failed",
                "error": f"Detector '{detector_name}' is not supported"
            }

    

        result = detector.detect(dataframe)

        return {
            "status": "success",
            "model_name": result["model_name"],
            "anomaly_flag": result["anomaly_flag"],
            "score": result["score"],
            "timestamp": result["timestamp"],
            "runtime": result["runtime"]
        }

    except Exception as e:

        return {
            "status": "failed",
            "model_name": detector_name,
            "error": str(e)
        }
