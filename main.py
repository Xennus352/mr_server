import json
import asyncio
import cv2
import base64
import numpy as np
from vision.camera import open_camera
from vision.aruco_detector import detect_markers
from vision.hands import detect_hands
from transport.ws_server import start_server, broadcast
import pyautogui

def to_serializable(obj):
    if isinstance(obj, (np.ndarray, np.generic)):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [to_serializable(v) for v in obj]
    return obj

async def main():
    # Try index 1, fallback to 0 if it fails
    try:
        cap = open_camera(1)
    except:
        print("Camera index 1 failed, trying 0...")
        cap = open_camera(0)

    server = await start_server()
    print("🚀 Server started on ws://127.0.0.1:8765")

    async with server:
        while True:
            ret, frame = cap.read()
            if not ret: break

            h, w = frame.shape[:2]

            # 1. Send Video Frame
            _, buffer = cv2.imencode('.jpg', frame)
            jpg_as_text = base64.b64encode(buffer).decode()
            await broadcast({"type": "frame", "data": jpg_as_text})

            # 2. Detect Markers & Send raw points (IDs 42-45)
            markers = detect_markers(frame)
            target_ids = [42, 43, 44, 45]
            marker_points = {}

            for mid in target_ids:
                if mid in markers:
                    center = np.mean(markers[mid], axis=0)
                    # Normalize to [-1, 1] for Three.js
                    nx = (center[0] / w) * 2 - 1
                    ny = 1 - (center[1] / h) * 2
                    marker_points[mid] = [float(nx), float(ny)]

            if marker_points:
                await broadcast({
                    "type": "marker_lines",
                    "points": to_serializable(marker_points)
                })

            # 3. Detect Hands
            hands = detect_hands(frame)
            if hands:
                hand = hands[0]
                idx_lm = hand.get("pointer")
                thm_lm = hand.get("thumb_pointer")  # Get the real thumb position
                is_pinching = hand.get("pinch")

                if idx_lm and thm_lm:

                    # --- ADD THESE 4 LINES TO CONTROL THE MOUSE ---
                    screen_w, screen_h = pyautogui.size()
                    # Convert 0-1 range from MediaPipe to screen pixels
                    mouse_x = int(idx_lm[0] * screen_w)
                    mouse_y = int(idx_lm[1] * screen_h)

                    # Move the actual OS cursor
                    pyautogui.moveTo(mouse_x, mouse_y, _pause=False)

                    # If hands.py detects a pinch, perform a click
                    if is_pinching:
                        pyautogui.click()
                    # ----------------------------------------------
                    # Convert Index: 0 to 1 -> -1 to 1
                    hx = (idx_lm[0] * 2 - 1)
                    hy = (1 - idx_lm[1] * 2)

                    # Convert Thumb: 0 to 1 -> -1 to 1
                    tx = (thm_lm[0] * 2 - 1)
                    ty = (1 - thm_lm[1] * 2)

                    await broadcast({
                        "type": "hand_tips",
                        "tips": {
                            "index": [hx, hy, 0.2],
                            "thumb": [tx, ty, 0.2]  # Now using real coordinates
                        }
                    })

            #cv2.imshow("Server View", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'): break
            await asyncio.sleep(0.01)

if __name__ == "__main__":
    asyncio.run(main())