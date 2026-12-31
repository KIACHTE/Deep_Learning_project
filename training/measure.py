"""Landmarks on the MB-Lab templates and the 15 head measurements. Units: mm, eyes at the origin, face along -Y, up +Z."""
import json, os
import numpy as np
D = os.path.expandvars(r"%APPDATA%\Blender Foundation\Blender\5.3\scripts\addons\MB-Lab-master\data")
J = lambda p: json.load(open(D + "/" + p))
NAMES = ["skull_width", "skull_depth", "skull_height", "cheekbone_width", "jaw_width", "chin_length", "nose_length", "nose_projection",
         "nose_width", "eye_spacing", "mouth_width", "mouth_projection", "chin_projection", "forehead_slope", "upper_lip_length"]

_K = ("nasion", "tip", "subnasale", "upper_lip", "stomion", "lower_lip", "fold", "chin", "menton")
PROFILE = {"male": dict(zip(_K, (2785, 2831, 2803, 2805, 2807, 2811, 2819, 2850, 2838))), "female": dict(zip(_K, (2547, 2594, 2565, 2567, 2569, 2573, 2582, 2597, 2601)))}


class Template:
    """One MB-Lab topology (male or female), cropped to the head."""
    def __init__(s, sex):
        t = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates.npz")); s.sex = sex
        T, mat = t[sex + "_T"], t[sex + "_mat"]; V = np.array(J(f"vertices/{sex[0]}_ca01_verts.json"))
        e = np.unique(T[mat == 3]); s.origin = np.array([0, V[e, 1].max(), (V[e, 2].max() + V[e, 2].min()) / 2]); P = (V - s.origin) * 1000
        keep = (P[T][:, :, 2] > -175).all(1) & np.isin(mat, (3, 4, 6, 7, 8)) & (np.abs(P[T][:, :, 0]) < 130).all(1)      # no lashes
        T, mat = T[keep], mat[keep]; s.ids, inv = np.unique(T, return_inverse=True); s.T = inv.reshape(-1, 3); s.mat = mat
        s.V0 = P = P[s.ids]; vm = np.zeros(len(P), int); vm[s.T.ravel()] = np.repeat(mat, 3); s.vmat = vm; s.eye = np.isin(vm, (3, 4)); s.inner = np.isin(vm, (7, 8))
        skin = vm == 6; x, y, z = P.T; mid = skin & (np.abs(x) < .1)
        def best(mask, score): i = np.where(mask)[0]; return i[np.argmin(score[i])]
        L = s.L = {}
        L.update(PROFILE[sex]); zt, yt = z[L["tip"]], y[L["tip"]]                # read off the midline profile, checked in landmarks.png
        front = mid & (y < 0); L["glabella"] = best(front & (z > 10) & (z < 30), y); L["forehead"] = best(front & (z > 45), np.abs(z - 62))
        mz = z[L["stomion"]]
        ear = np.zeros(len(P), bool); mo = J(f"morphs/{sex[0]}_ca01_morphs.json"); loc = np.full(len(V), -1); loc[s.ids] = np.arange(len(s.ids))
        for k, d in mo.items():
            if k.startswith("Ears_Loc") or k.startswith("Ears_SizeX"):
                d = np.array(d); q = d[np.linalg.norm(d[:, 1:], axis=1) > .0008, 0].astype(int); q = loc[q]; ear[q[q >= 0]] = 1
        s.ear = ear & (y > 30); no = skin & ~s.ear
        ey = y[s.ear].min(); S = s.S = {}                      # sets: a width is the extent of a patch
        S["skull"] = np.where(no & (z > 25))[0]; S["cheekbone"] = np.where(no & (z < -8) & (z > -32) & (y < ey - 6))[0]
        S["jaw"] = np.where(no & (z < mz - 2) & (z > mz - 20) & (y < ey - 4))[0]
        S["back"] = np.where(no & (y > 60) & (z > -20))[0]; S["crown"] = np.where(skin & (z > 70))[0]
        # mouth corner: where the upper and lower lip meet = most sunken vertex in the corner patch, chosen from the SizeX morph centre
        d = np.array(mo["Mouth_CornersPosZ_max"]); q = loc[d[:, 0].astype(int)]; a = np.linalg.norm(d[:, 1:], axis=1)
        for side, n in ((1, "corner_l"), (-1, "corner_r")):
            k = (q >= 0) & (x[q] * side > 10) & no[q]; L[n] = q[k][np.argmax(a[k])]
        d = np.array(mo["Nose_NostrilSizeX_max"]); q = loc[d[:, 0].astype(int)]          # wing of the nose: moved most by the nostril width shape
        for side, n in ((1, "ala_l"), (-1, "ala_r")):
            k = (q >= 0) & (x[q] * side > 8) & no[q]; w = d[:, 1] * side; L[n] = q[k][np.argmax(w[k])]
        c = [np.where(s.vmat == 3)[0]]; s.eyeball = [c[0][x[c[0]] > 0], c[0][x[c[0]] < 0]]

    def landmarks(s, P):
        R = {k: P[..., i, :] for k, i in s.L.items()}
        for n, e in zip(("eye_l", "eye_r"), s.eyeball): R[n] = (P[..., e, :].min(-2) + P[..., e, :].max(-2)) / 2
        for k in ("cheekbone", "jaw", "skull"):
            q = P[..., s.S[k], :]; R[k + "_l"] = np.take_along_axis(q, q[..., 0].argmax(-1)[..., None, None], -2)[..., 0, :]; R[k + "_r"] = np.take_along_axis(q, q[..., 0].argmin(-1)[..., None, None], -2)[..., 0, :]
        q = P[..., s.S["back"], :]; R["back"] = np.take_along_axis(q, q[..., 1].argmax(-1)[..., None, None], -2)[..., 0, :]
        q = P[..., s.S["crown"], :]; R["crown"] = np.take_along_axis(q, q[..., 2].argmax(-1)[..., None, None], -2)[..., 0, :]
        return R


def measure(R):
    """dict of landmarks -> (15 lengths in input units, head size S)."""
    x, y, z = 0, 1, 2; g = lambda a, b, k: R[a][..., k] - R[b][..., k]; eye = (R["eye_l"] + R["eye_r"]) / 2
    W, De, H = g("skull_l", "skull_r", x), g("back", "glabella", y), g("crown", "menton", z)
    m = [W, De, R["crown"][..., z] - eye[..., z], g("cheekbone_l", "cheekbone_r", x), g("jaw_l", "jaw_r", x), g("stomion", "menton", z), g("nasion", "subnasale", z),
         g("subnasale", "tip", y), g("ala_l", "ala_r", x), g("eye_l", "eye_r", x), g("corner_l", "corner_r", x),
         (R["subnasale"][..., y] + R["chin"][..., y]) / 2 - (R["upper_lip"][..., y] + R["lower_lip"][..., y]) / 2, g("nasion", "chin", y), g("forehead", "glabella", y), g("subnasale", "stomion", z)]
    return np.stack(m, -1), np.cbrt(np.maximum(W * De * H, 1e-9))


if __name__ == "__main__":
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    fig, A = plt.subplots(2, 2, figsize=(20, 20))
    for r, sx in enumerate(("male", "female")):
        t = Template(sx); P = t.V0; R = t.landmarks(P); M, S = measure(R); print(sx, len(P), "S %.1f" % S, dict(zip(NAMES, M.round(1).tolist())))
        T = t.T[t.mat != 8]; N = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); N /= np.linalg.norm(N, axis=1)[:, None] + 1e-9; C = P[T].mean(1)
        for a, (u, v, d, sg) in zip(A[r], ((0, 2, 1, -1), (1, 2, 0, 1))):
            o = np.argsort(sg * C[:, d]); o = o[N[o, d] * sg > 0]; a.add_collection(PolyCollection(P[T[o]][:, :, [u, v]], facecolors=plt.cm.gray(np.clip(N[o, d] * sg * .5 + N[o, 2] * .25 + .3, 0, 1)), edgecolors="none"))
            a.autoscale(); a.set_aspect("equal")
            for k, p in R.items(): a.plot(p[u], p[v], "r.", ms=9); a.text(p[u], p[v], k, color="b", fontsize=11)
    plt.tight_layout(); plt.savefig("landmarks.png", dpi=55)
