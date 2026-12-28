"""Real-time hand gesture recognition from a webcam (or a still image).

Usage:
    python src/app.py                    # webcam, press q to quit, s to save screenshot
    python src/app.py --image hand.jpg   # classify one image, writes hand_out.jpg
"""
import argparse, time, sys, os
sys.path.insert(0, os.path.dirname(__file__))
import cv2
import mediapipe as mp
from gesture import classify, Smoother

mp_hands, mp_draw = mp.solutions.hands, mp.solutions.drawing_utils
COLORS = {"Open Hand": (0, 200, 0), "Fist": (0, 0, 255), "Thumbs Up": (255, 150, 0),
          "Victory": (200, 0, 200), "Unknown": (150, 150, 150)}


def annotate(frame, hands, results, smoothers):
    h, w = frame.shape[:2]
    if not results.multi_hand_landmarks:
        smoothers.clear()
        return frame
    for i, hl in enumerate(results.multi_hand_landmarks):
        lm = [(p.x * w, p.y * h) for p in hl.landmark]
        label = smoothers.setdefault(i, Smoother()).update(classify(lm))
        mp_draw.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)
        x, y = int(min(p[0] for p in lm)), int(min(p[1] for p in lm)) - 15
        cv2.putText(frame, label, (max(x, 5), max(y, 30)), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                    COLORS[label], 3, cv2.LINE_AA)
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image"); ap.add_argument("--camera", type=int, default=0)
    a = ap.parse_args()
    if a.image:
        img = cv2.imread(a.image)
        with mp_hands.Hands(static_image_mode=True, max_num_hands=2, min_detection_confidence=0.5) as hands:
            res = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        out = annotate(img, hands, res, {})
        path = os.path.splitext(a.image)[0] + "_out.jpg"; cv2.imwrite(path, out); print("saved", path); return
    cap = cv2.VideoCapture(a.camera)
    if not cap.isOpened():
        sys.exit("Could not open webcam")
    smoothers, prev = {}, time.time()
    with mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.6, min_tracking_confidence=0.5) as hands:
        while True:
            ok, frame = cap.read()
            if not ok: break
            frame = cv2.flip(frame, 1)                       # mirror view
            res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            frame = annotate(frame, hands, res, smoothers)
            now = time.time(); fps = 1 / max(now - prev, 1e-6); prev = now
            cv2.putText(frame, f"FPS {fps:.0f}  |  q: quit  s: screenshot", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.imshow("Hand Gesture Recognition", frame)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"): break
            if k == ord("s"):
                n = f"screenshot_{int(now)}.png"; cv2.imwrite(n, frame); print("saved", n)
    cap.release(); cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
