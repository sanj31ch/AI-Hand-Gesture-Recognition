"""Render skeleton screenshots from synthetic landmark data, labelled by the real classifier."""
import sys, os
sys.path[:0] = [os.path.join(os.path.dirname(__file__), "..", "src"), os.path.dirname(__file__)]
import cv2, numpy as np
from mediapipe.python.solutions.hands import HAND_CONNECTIONS
from gesture import classify
from synthetic import hand
from test_gesture import CASES
COL = {"Open Hand": (0, 200, 0), "Fist": (0, 0, 255), "Thumbs Up": (255, 150, 0), "Victory": (200, 0, 200)}
tiles = []
for label, kw in CASES.items():
    P = hand(origin=(260, 420), **kw); pred = classify(P)
    img = np.full((520, 520, 3), 30, np.uint8)
    for a, b in HAND_CONNECTIONS: cv2.line(img, tuple(map(int, P[a])), tuple(map(int, P[b])), (230, 230, 230), 3)
    for p in P: cv2.circle(img, tuple(map(int, p)), 6, (0, 0, 255), -1)
    cv2.putText(img, f"Detected: {pred}", (15, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.1, COL[pred], 3, cv2.LINE_AA)
    cv2.putText(img, f"expected: {label}", (15, 495), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.imwrite(f"screenshots/classifier_{label.replace(' ', '_').lower()}.png", img); tiles.append(img)
cv2.imwrite("screenshots/classifier_all_gestures.png", np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]))
