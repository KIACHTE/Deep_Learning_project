"""Training data: random heads -> add-on alignment -> 2,048 visible points + normals + measured labels. Usage: make_data.py out n_train n_val n_test"""
import os; os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, types, time
import numpy as np
from multiprocessing import Pool
from scipy.spatial import cKDTree
H = os.path.dirname(os.path.abspath(__file__)); fake = types.ModuleType("mathutils"); fk = types.ModuleType("mathutils.kdtree"); fk.KDTree = None; fake.kdtree = fk
sys.modules.setdefault("mathutils", fake); sys.modules.setdefault("mathutils.kdtree", fk); sys.path.append(H + "/../addon/head_check")
import align                                                    # the add-on's own alignment, with a faster nearest-point search
align.tree = cKDTree; align.nearest = lambda k, Q: k.query(Q)[::-1]
from heads import *
from ssm import split, FRAME
G = {}


def init():
    B = G["B"] = Bank(); G["split"] = split(B); G["ref"] = np.load(H + "/ssm.npz")["mean"].astype(float)
    for t in B.t.values():
        v = np.load(f"{H}/vis_{t.sex}.npz"); er = t.ear[t.T].any(1); t.vT = [t.T[v["vis"]], t.T[v["vis_noeyes"]], t.T[v["vis"] & ~er], t.T[v["vis_noeyes"] & ~er]]


def sample_points(V, T, n, rng):
    """Same density as the add-on: neck cropped away, front of the face three times denser."""
    A, B, C = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]; M = (A + B + C) / 3; N = np.cross(B - A, C - A); a = np.linalg.norm(N, axis=1)
    p = a * (M[:, 2] > .130 + .35 * (M[:, 1] + .115)) * np.where(M[:, 1] < -.06, 3., 1.); c = np.cumsum(p); i = np.minimum(np.searchsorted(c, rng.random(n) * c[-1]), len(T) - 1)
    u, v = rng.random((2, n, 1)); f = u + v > 1; u, v = np.where(f, 1 - u, u), np.where(f, 1 - v, v); return A[i] + u * (B[i] - A[i]) + v * (C[i] - A[i]), N[i] / (a[i, None] + 1e-20)


def one(rng, types, train):
    B = G["B"]; t, P, bad, rough = B.sample(rng, types); L = t.landmarks(P); m, S = measure(L); V = P / 1000 + FRAME
    eyes = rng.random() > .2; ears = rng.random() > .12; T = t.vT[(not eyes) + 2 * (not ears)]
    R0 = align.rotation(rng.normal(0, 7), 0); s0 = np.exp(rng.normal(0, .06)); A = R0 * s0; t0 = np.array([0, rng.normal(0, .008), rng.normal(0, .008)]) + FRAME - A @ FRAME     # imperfect start
    Q = align.surface_points(V, T, 4000, rng); A, tt, fit = align.icp_tilt(cKDTree(Q), Q, G["ref"], A, t0, 25)
    if train: J = align.rotation(rng.normal(0, 2), rng.normal(0, 2)) * np.exp(rng.normal(0, .015)); c = np.array([0, -.045, .26]); A = J @ A; tt = J @ (tt - c) + c + rng.normal(0, .0015, 3)
    X, N = sample_points(V @ A.T + tt, T, 2048, rng); s = np.cbrt(np.linalg.det(A)); return X.astype("f"), N.astype(np.float16), np.r_[m / S, S * s], [bad, rough, eyes, ears, fit]


def work(a):
    seed, n, part = a; rng = np.random.default_rng(seed); return [one(rng, G["split"][part], part == 0) for _ in range(n)]


if __name__ == "__main__":
    out, ns = sys.argv[1], list(map(int, sys.argv[2:5])); t0 = time.time(); D_ = {}
    with Pool(6, init) as p:
        for part, (name, n) in enumerate(zip(("tr", "va", "te"), ns)):
            jobs = [(1000 * part + k, 50, part) for k in range(n // 50)]; r = [x for q in p.imap(work, jobs) for x in q]
            for k, j in (("X", 0), ("N", 1), ("Y", 2), ("I", 3)): D_[k + name] = np.array([q[j] for q in r], np.float32 if k != "N" else np.float16)
        G.clear(); 
    init(); rng = np.random.default_rng(99); q = np.array([(lambda m, S: m / S)(*measure(t.landmarks(P))) for t, P, _, _ in (G["B"].sample(rng, G["split"][0], 0, 0) for _ in range(3000))])
    np.savez(out, mu=q.mean(0), sd=q.std(0), corr=np.corrcoef(q.T), **D_); z = (D_["Ytr"][:, :15] - q.mean(0)) / q.std(0)
    print("heads", ns, "%.0fs" % (time.time() - t0), "| |z|>3 in %.0f%% of heads" % (100 * (abs(z) > 3).any(1).mean()), "| fit mm natural %.2f, all q95 %.2f max %.2f" % (np.median(D_["Itr"][D_["Itr"][:, 0] == 0, 4]), *np.quantile(D_["Itr"][:, 4], [.95, 1])), "| aligned size mean/sd", D_["Ytr"][:, 15].mean().round(1), D_["Ytr"][:, 15].std().round(1))
