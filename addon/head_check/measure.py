"""The 15 measurements: names, wording, order of work, and how to read them from landmarks."""
import numpy as np
#        key                  label                  too small         too big          stage  what to do when small / big             landmarks to colour
INFO = [("skull_width", "Skull width", "too narrow", "too wide", 1, "Widen the skull", "Narrow the skull", ("skull_l", "skull_r")),
        ("skull_depth", "Skull depth", "too shallow", "too deep", 1, "Pull the skull back out", "Push the skull back in", ("back",)),
        ("skull_height", "Skull height", "too low", "too high", 1, "Raise the top of the skull", "Lower the top of the skull", ("crown",)),
        ("cheekbone_width", "Cheekbone width", "too narrow", "too wide", 1, "Widen the cheekbones", "Narrow the cheekbones", ("cheekbone_l", "cheekbone_r")),
        ("jaw_width", "Jaw width", "too narrow", "too wide", 1, "Widen the jaw", "Narrow the jaw", ("jaw_l", "jaw_r")),
        ("chin_length", "Chin length", "too short", "too long", 2, "Lengthen the chin", "Shorten the chin", ("menton",)),
        ("nose_length", "Nose length", "too short", "too long", 2, "Lengthen the nose", "Shorten the nose", ("tip", "subnasale")),
        ("nose_projection", "Nose projection", "too flat", "sticks out", 2, "Pull the nose tip forward", "Push the nose tip back", ("tip",)),
        ("nose_width", "Nose width", "too narrow", "too wide", 3, "Widen the nostrils", "Narrow the nostrils", ("ala_l", "ala_r")),
        ("eye_spacing", "Eye spacing", "too close", "too wide", 2, "Move the eyes apart", "Move the eyes closer", ("eye_l", "eye_r")),
        ("mouth_width", "Mouth width", "too narrow", "too wide", 3, "Widen the mouth", "Narrow the mouth", ("corner_l", "corner_r")),
        ("mouth_projection", "Lip projection", "too flat", "stick out", 3, "Pull the lips forward", "Push the lips back", ("upper_lip", "lower_lip")),
        ("chin_projection", "Chin position", "too far in", "too far out", 2, "Pull the chin forward", "Push the chin back", ("chin",)),
        ("forehead_slope", "Forehead slope", "too steep", "too sloped", 2, "Slope the forehead back", "Bring the forehead forward", ("forehead",)),
        ("upper_lip_length", "Nose to mouth", "too short", "too long", 3, "Lower the mouth", "Raise the mouth", ("upper_lip",))]
NAMES = [i[0] for i in INFO]
STAGE = {1: "Big shapes", 2: "Placement", 3: "Details"}
LIFE = 187.0           # mm: size of an average adult head, cube root of width x depth x height


def measure(R):
    """dict of landmarks -> (15 lengths in input units, head size)."""
    x, y, z = 0, 1, 2; g = lambda a, b, k: R[a][..., k] - R[b][..., k]; eye = (R["eye_l"] + R["eye_r"]) / 2
    W, D, H = g("skull_l", "skull_r", x), g("back", "glabella", y), g("crown", "menton", z)
    m = [W, D, R["crown"][..., z] - eye[..., z], g("cheekbone_l", "cheekbone_r", x), g("jaw_l", "jaw_r", x), g("stomion", "menton", z), g("nasion", "subnasale", z),
         g("subnasale", "tip", y), g("ala_l", "ala_r", x), g("eye_l", "eye_r", x), g("corner_l", "corner_r", x),
         (R["subnasale"][..., y] + R["chin"][..., y]) / 2 - (R["upper_lip"][..., y] + R["lower_lip"][..., y]) / 2, g("nasion", "chin", y), g("forehead", "glabella", y), g("subnasale", "stomion", z)]
    return np.stack(m, -1), np.cbrt(np.maximum(W * D * H, 1e-12))
