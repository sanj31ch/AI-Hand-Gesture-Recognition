import sys, os, math, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src")); sys.path.insert(0, os.path.dirname(__file__))
from gesture import classify, Smoother
from synthetic import hand

def rot(P, deg, c=(300, 400)):
    a = math.radians(deg); ca, sa = math.cos(a), math.sin(a)
    return [(c[0] + (x-c[0])*ca - (y-c[1])*sa, c[1] + (x-c[0])*sa + (y-c[1])*ca) for x, y in P]

CASES = {
    "Open Hand": dict(thumb="out"),
    "Fist": dict(index=0, middle=0, ring=0, pinky=0, thumb="in"),
    "Thumbs Up": dict(index=0, middle=0, ring=0, pinky=0, thumb="up"),
    "Victory": dict(index=1, middle=1, ring=0, pinky=0, thumb="in"),
}

def test_basic():
    for label, kw in CASES.items():
        assert classify(hand(**kw)) == label, label

def test_noise_and_scale():
    random.seed(0)
    for label, kw in CASES.items():
        for s in (60, 100, 180):
            P = hand(scale=s, **kw)
            P = [(x + random.gauss(0, s*0.01), y + random.gauss(0, s*0.01)) for x, y in P]
            assert classify(P) == label, (label, s)

def test_rotation_for_non_thumbs_up():
    for label in ("Open Hand", "Fist", "Victory"):
        for deg in (-30, 20, 40):
            assert classify(rot(hand(**CASES[label]), deg)) == label, (label, deg)

def test_unknown_and_smoother():
    assert classify(hand(index=1, middle=0, ring=0, pinky=0, thumb="in")) == "Unknown"
    sm = Smoother(5)
    out = [sm.update(x) for x in ["Fist", "Fist", "Victory", "Fist", "Fist"]]
    assert out[-1] == "Fist"

if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("PASS", n)
