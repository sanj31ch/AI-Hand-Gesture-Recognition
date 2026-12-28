"""Build synthetic 21-point hands (upright, right hand, image coords) for testing the classifier."""
import math

def hand(index=1, middle=1, ring=1, pinky=1, thumb="out", scale=100, origin=(300, 400)):
    """finger args: 1 = extended, 0 = curled. thumb: 'out' (sideways), 'up' (pointing up), 'in' (tucked)."""
    ox, oy = origin; P = [(0, 0)] * 21
    P[0] = (ox, oy)
    xs = {"index": -0.35, "middle": -0.12, "ring": 0.12, "pinky": 0.35}
    ids = {"index": 5, "middle": 9, "ring": 13, "pinky": 17}
    lens = {"index": 1.0, "middle": 1.1, "ring": 1.0, "pinky": 0.8}
    ext = dict(index=index, middle=middle, ring=ring, pinky=pinky)
    for f, i in ids.items():
        bx, by = xs[f] * scale, -0.9 * scale
        L = lens[f] * scale * 0.33
        P[i] = (ox + bx, oy + by)
        if ext[f]:
            P[i+1] = (ox + bx, oy + by - L); P[i+2] = (ox + bx, oy + by - 2*L); P[i+3] = (ox + bx, oy + by - 3*L)
        else:  # curled: finger folds back toward the palm
            P[i+1] = (ox + bx, oy + by - L); P[i+2] = (ox + bx, oy + by - L*0.4); P[i+3] = (ox + bx, oy + by + L*0.3)
    # thumb
    bx, by = -0.4 * scale, -0.25 * scale
    P[1] = (ox + bx, oy + by); P[2] = (ox + bx - 0.15*scale, oy + by - 0.15*scale)
    if thumb == "out":
        P[3] = (P[2][0] - 0.3*scale, P[2][1] - 0.2*scale); P[4] = (P[3][0] - 0.3*scale, P[3][1] - 0.2*scale)
    elif thumb == "up":
        P[3] = (P[2][0] - 0.1*scale, P[2][1] - 0.4*scale); P[4] = (P[3][0] - 0.05*scale, P[3][1] - 0.4*scale)
        # fingers' knuckles (idx 5) are at y = oy-0.9*scale; thumb tip must clear them
        P[4] = (P[4][0], min(P[4][1], oy - 1.2 * scale))
    else:  # tucked across the palm
        P[3] = (P[2][0] + 0.25*scale, P[2][1] - 0.15*scale); P[4] = (P[3][0] + 0.2*scale, P[3][1] + 0.05*scale)
    return P
