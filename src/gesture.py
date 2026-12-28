"""Rule-based hand gesture classifier working on MediaPipe's 21 hand landmarks."""
import math
from collections import Counter, deque

# MediaPipe landmark indices
WRIST = 0
THUMB_MCP, THUMB_IP, THUMB_TIP = 2, 3, 4
FINGERS = {  # name: (MCP, PIP, TIP)
    "index": (5, 6, 8), "middle": (9, 10, 12), "ring": (13, 14, 16), "pinky": (17, 18, 20),
}
PINKY_MCP = 17


def _d(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def finger_states(lm):
    """lm: list of 21 (x, y) points (image coords, y grows downward).
    Returns dict finger -> bool (True = extended). Distance based => works for any hand rotation."""
    st = {}
    for name, (mcp, pip, tip) in FINGERS.items():
        st[name] = _d(lm[tip], lm[WRIST]) > _d(lm[pip], lm[WRIST]) * 1.05 and _d(lm[tip], lm[WRIST]) > _d(lm[mcp], lm[WRIST])
    # thumb: tip must be clearly farther from the pinky base than the thumb's IP joint
    st["thumb"] = _d(lm[THUMB_TIP], lm[PINKY_MCP]) > _d(lm[THUMB_IP], lm[PINKY_MCP]) * 1.0 and _d(lm[THUMB_TIP], lm[PINKY_MCP]) > _d(lm[THUMB_MCP], lm[PINKY_MCP]) * 0.95
    return st


def classify(lm):
    """Return one of: Open Hand, Fist, Thumbs Up, Victory, Unknown."""
    s = finger_states(lm)
    four = [s["index"], s["middle"], s["ring"], s["pinky"]]
    if all(four):
        return "Open Hand" if s["thumb"] else "Unknown"
    if not any(four):
        if s["thumb"]:
            # thumbs up: thumb tip above (smaller y) both thumb base and the index knuckle
            if lm[THUMB_TIP][1] < lm[THUMB_MCP][1] and lm[THUMB_TIP][1] < lm[5][1]:
                return "Thumbs Up"
            return "Unknown"
        return "Fist"
    if s["index"] and s["middle"] and not s["ring"] and not s["pinky"]:
        return "Victory"
    return "Unknown"


class Smoother:
    """Majority vote over the last n frames to stop the label from flickering."""
    def __init__(self, n=7):
        self.buf = deque(maxlen=n)

    def update(self, label):
        self.buf.append(label)
        return Counter(self.buf).most_common(1)[0][0]
