import cv2
import cv2.aruco as aruco
from pyparsing import results

DICT = aruco.getPredefinedDictionary(aruco.DICT_6X6_250)
PARAMS = aruco.DetectorParameters()

# NEW detector object
DETECTOR = aruco.ArucoDetector(DICT, PARAMS)

def detect_markers(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    corners, ids, rejected = DETECTOR.detectMarkers(gray)

    results = {}
    if ids is None:
        return results

    for cid, corner in zip(ids.flatten(), corners):
        results[int(cid)] = corner.reshape(4, 2)

    print('Detected markers:')
    print(results)

    return results
