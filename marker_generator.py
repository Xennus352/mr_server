import cv2
from cv2 import aruco
import os

# Create output folder
os.makedirs("aruco_table_markers", exist_ok=True)

# Dictionary
aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_6X6_250)

marker_ids = [42, 43, 44, 45, 46 , 47]
marker_size_px = 800

for marker_id in marker_ids:
    marker_img = aruco.generateImageMarker(
        aruco_dict,
        marker_id,
        marker_size_px
    )

    filename = f"aruco_table_markers/marker_{marker_id}.png"
    cv2.imwrite(filename, marker_img)
    print(f"Saved {filename}")
