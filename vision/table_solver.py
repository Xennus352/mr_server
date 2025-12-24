import numpy as np

def solve_table(markers_2d, config):
    """
    markers_2d: {id: np.array([[x,y] * 4])}
    """
    required = config["table"]["markers"].keys()

    if not all(int(k) in markers_2d for k in required):
        return None

    # Extract marker centers
    centers = []
    for mid in required:
        pts = markers_2d[int(mid)]
        center = pts.mean(axis=0)
        centers.append([float(center[0]), float(center[1])])  # convert to float

    centers = np.array(centers, dtype=float)

    # Table center = average of all markers
    table_center = centers.mean(axis=0)

    # Fake depth (Z) since this is planar
    table_pose = {
        "position": [float(table_center[0]), float(table_center[1]), 0.0],
        "rotation": [0, 0, 0, 1],
        "confidence": 1.0
    }

    return table_pose
