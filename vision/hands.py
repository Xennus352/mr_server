import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=2)

def detect_hands(frame):
    rgb = frame[:, :, ::-1]
    result = hands.process(rgb)

    data = []
    if not result.multi_hand_landmarks:
        return data

    for hand in result.multi_hand_landmarks:
        lm = hand.landmark
        # Landmark 4 is Thumb Tip, Landmark 8 is Index Tip
        thumb = np.array([lm[4].x, lm[4].y])
        index = np.array([lm[8].x, lm[8].y])
        pinch = np.linalg.norm(thumb - index) < 0.04

        data.append({
            "pointer": [index[0], index[1]],
            "thumb_pointer": [thumb[0], thumb[1]],
            "pinch": pinch
        })

    return data