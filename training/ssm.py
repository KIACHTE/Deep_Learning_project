"""Statistical head model: 1,600 matching surface points on every natural head -> mean + main ways people differ (ssm.npz)."""
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree
from heads import *
FRAME = np.array([0, -.091, .268])        # mm around the eyes -> the add-on's training frame in metres
TEST_TYPES = ("nordid", "south_asian", "bantuid", "silvid", "mediterranid", "central_asian"); VAL_TYPES = ("alpinid", "sudanid", "amazonid", "north_asian")


def split(B):
    n = [x[1] for x in B.types]; te = [i for i, k in enumerate(n) if k in TEST_TYPES]; va = [i for i, k in enumerate(n) if k in VAL_TYPES]
    return [i for i in range(len(n)) if i not in te and i not in va], va, te


def tri_points(t, mask, n, rng):
    T = t.T[mask]; A, B, C = (t.V0[T[:, k]] for k in range(3)); N = np.cross(B - A, C - A); a = np.linalg.norm(N, axis=1); w = a * np.where((A + B + C)[:, 1] / 3 < 30, 2.5, 1)
    i = rng.choice(len(T), n, p=w / w.sum()); u, v = rng.random((2, n)); f = u + v > 1; u[f], v[f] = 1 - u[f], 1 - v[f]
    return T[i], np.c_[1 - u - v, u, v], N[i] / (a[i, None] + 1e-12)


def anchors(B, rng, n=1600):
    """The same n places on the male and the female mesh, as (triangle, weights)."""
    out = {}; m, f = B.t["male"], B.t["female"]
    for t in (m, f):
        v = np.load(f"vis_{t.sex}.npz")["vis"]; c = t.V0[t.T].mean(1); t.use = v & (t.mat == 6) & ~t.ear[t.T].any(1) & (c[:, 2] > -138 + .35 * (c[:, 1] + 91 - 115 + 0) + 0) & (np.abs(c[:, 0]) < 90)
    T, w, N = tri_points(m, m.use, 40000, rng); P = (m.V0[T] * w[:, :, None]).sum(1); keep = [0]; d = np.linalg.norm(P - P[0], axis=1); dens = np.where(P[:, 1] < 30, 1., .55)
    for _ in range(n - 1): i = int(np.argmax(d * dens)); keep.append(i); d = np.minimum(d, np.linalg.norm(P - P[i], axis=1))
    out["male"] = (T[keep], w[keep]); Nm = N[keep]; P = P[keep]
    a, b = m.landmarks(m.V0), f.landmarks(f.V0); K = [k for k in a if k not in ("eye_l", "eye_r")]; X, Y = np.array([a[k] for k in K]), np.array([b[k] for k in K])
    Q = RBFInterpolator(X, Y, kernel="thin_plate_spline", smoothing=1.)(P); T, w, N = tri_points(f, f.use, 120000, rng); G = (f.V0[T] * w[:, :, None]).sum(1); k = cKDTree(np.c_[G, N * 12]); dist, i = k.query(np.c_[Q, Nm * 12])
    print("female anchor distance mm q50/95/max", np.quantile(dist, [.5, .95, 1]).round(1)); out["female"] = (T[i], w[i]); return out, Nm


def points(an, t, P): T, w = an[t.sex]; return (P[T] * w[:, :, None]).sum(1)


def procrustes(X, R, extra=None):
    xm, rm = X.mean(0), R.mean(0); U, S, Vt = np.linalg.svd((R - rm).T @ (X - xm)); Q = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    k = (S * [1, 1, np.linalg.det(U @ Vt)]).sum() / ((X - xm) ** 2).sum(); go = lambda q: (q - xm) @ Q.T * k + rm
    return go(X) if extra is None else go(extra)


if __name__ == "__main__":
    B = Bank(); rng = np.random.default_rng(5); an, N = anchors(B, rng); tr, va, te = split(B); print("types train/val/test", len(tr), len(va), len(te))
    def draw(types, n):                                          # surface points, then the landmarks in the same rows
        q = [(points(an, t, P), t.landmarks(P)) for t, P, _, _ in (B.sample(rng, types, 0, .3) for _ in range(n))]; draw.names = sorted(q[0][1]); draw.L = np.array([[l[k] for k in draw.names] for _, l in q]); return np.array([a for a, _ in q])
    X = draw(tr, 2500); LM = draw.L; M = X[0]
    for _ in range(4): Y = np.array([procrustes(x, M) for x in X]); M = Y.mean(0)
    M = M - M.mean(0) + X.mean((0, 1)); M[:, 0] -= M[:, 0].mean() * 0; Y = np.array([procrustes(x, M) for x in X]); U, S, Vt = np.linalg.svd((Y - M).reshape(len(Y), -1), full_matrices=False)
    sd = S / np.sqrt(len(Y)); e = np.cumsum(sd ** 2) / (sd ** 2).sum(); print("shape directions for 90/95/98% of variation", [int((e < q).sum()) + 1 for q in (.9, .95, .98)])
    k = 50; b = (Y - M).reshape(len(Y), -1) @ Vt[:k].T / sd[:k]; LA = np.array([procrustes(x, M, l) for x, l in zip(X, LM)]); names = draw.names; W = np.linalg.lstsq(np.c_[np.ones(len(b)), b], LA.reshape(len(b), -1), rcond=None)[0].reshape(k + 1, -1, 3); print("landmarks from shape, mm error", np.linalg.norm(LA - np.tensordot(np.c_[np.ones(len(b)), b], W, 1), axis=2).mean().round(2))
    Z = np.array([procrustes(x, M) for x in draw(te, 200)]).reshape(200, -1) - M.ravel(); r = Z - Z @ Vt[:k].T @ Vt[:k]; r = np.linalg.norm(r.reshape(200, -1, 3), axis=2); print("unseen ethnic types: distance from the model, mm mean / q95 per head", r.mean().round(2), np.quantile(r, .95, 1).mean().round(2))
    np.savez_compressed("ssm.npz", lm_names=np.array(names), lm_mean=(W[0] / 1000 + FRAME).astype("f"), lm_modes=(W[1:] / 1000).astype("f"), mean=(M / 1000 + FRAME).astype("f"), normal=N.astype("f"), modes=(Vt[:k] * sd[:k, None] / 1000).reshape(k, -1, 3).astype("f"), male_T=an["male"][0], male_w=an["male"][1], female_T=an["female"][0], female_w=an["female"][1]); print("mean box", (M / 1000 + FRAME).min(0).round(3), (M / 1000 + FRAME).max(0).round(3), "asymmetry", abs((M[:, 0]).mean()).round(3))
