"""Six smooth head deformations, as displacement fields on world coordinates (metres).
Head faces -Y, up is +Z, X is left/right. A weight of +1 / -1 is the maximum deviation."""
import numpy as np

NAMES = ["cranium_depth", "cheekbone_width", "jaw_width",
         "chin_length", "nose_length", "eye_spacing"]
MAX_MM = [23, 10, 11, 13, 7, 6]  # nominal size of a full (+/-1) deviation
EYE_C = (0.032, 0.268)           # eye centre (|x|, z)


def ramp(v, a, b):
    """Smoothly 0 at a -> 1 at b (a may be larger than b)."""
    t = np.clip((v - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def bump(v, c, s):
    return np.exp(-0.5 * ((v - c) / s) ** 2)


def fields(P):
    """(6, N, 3) displacement of points P (N, 3) for weight +1 of each deformation."""
    x, y, z = P.T
    ax, side = np.abs(x), np.sign(x)
    D = np.zeros((6, len(P), 3))
    D[0, :, 1] = 0.35 * np.maximum(y + 0.01, 0) * ramp(z, 0.20, 0.28)
    D[1, :, 0] = side * 0.010 * ramp(ax, 0.025, 0.065) * bump(z, 0.245, 0.016) * bump(y, -0.075, 0.024)
    D[2, :, 0] = side * 0.011 * ramp(ax, 0.015, 0.050) * bump(z, 0.182, 0.017) * bump(y, -0.065, 0.030)
    D[3, :, 2] = -0.013 * ramp(z, 0.202, 0.160) * ramp(z, 0.112, 0.135) * ramp(y, -0.060, -0.110)
    D[4, :, 2] = (-0.007 * ramp(z, 0.272, 0.232) * ramp(z, 0.200, 0.222)
                  * ramp(ax, 0.032, 0.014) * ramp(y, -0.115, -0.135))
    r = np.hypot(ax - EYE_C[0], z - EYE_C[1])
    D[5, :, 0] = side * 0.006 * ramp(r, 0.034, 0.014) * ramp(y, -0.040, -0.075)
    return D


def eye_fields(P):
    """Same, for an eyeball: moves rigidly so it stays round."""
    c = P.mean(0, keepdims=True)
    return np.repeat(fields(c), len(P), axis=1)


def apply(P, D, w):
    return P + np.tensordot(np.asarray(w, float), D, axes=1)
