"""Shape check on people from unseen ethnic types: natural, blockout and mistakes; also landmarks from the fit as a classical baseline."""
import make_data as md, numpy as np, time, sys, importlib.util
from make_data import *
import types as ty
pk = ty.ModuleType("hcx"); pk.__path__ = [H + "/../addon/head_check"]; sys.modules["hcx"] = pk; pk.align = align; sys.modules["hcx.align"] = align
sp = importlib.util.spec_from_file_location("hcx.shape", H + "/../addon/head_check/shape.py"); shape = importlib.util.module_from_spec(sp); sp.loader.exec_module(shape)
def job(a):
    seed, kind, n = a; rng = np.random.default_rng(seed); B = G["B"]; S = dict(np.load(H + "/ssm.npz")); out = []; d = np.load("data.npz"); mu, sd = d["mu"], d["sd"]
    for _ in range(n):
        t, P, bad, rough = B.sample(rng, G["split"][2], *((0, 0), (0, 1), (1, .5))[kind]); m, s0 = measure(t.landmarks(P)); V = P / 1000 + FRAME; Q = align.surface_points(V, t.vT[0], 6000, rng)
        A, tt, f = align.icp_tilt(cKDTree(Q), Q, G["ref"], align.rotation(rng.normal(0, 5), 0), np.zeros(3), 25); t0 = time.time(); X, N, r, L, b = shape.fit(Q @ A.T + tt, S); dt = time.time() - t0
        m2, s2 = measure({k: v * 1000 for k, v in L.items()}); z = (m / s0 - mu) / sd; ar = np.abs(r); out.append(np.r_[kind, np.abs(z).max(), f, ar.mean(), np.quantile(ar, .9), shape.score(r, S), np.quantile(ar, .99), np.sqrt((b ** 2).mean()), dt, np.abs((m2 / s2 - m / s0) / sd)])
    return out
if __name__ == "__main__":
    with Pool(4, init) as p: R = np.array([x for q in p.imap_unordered(job, [(k * 10 + j, k, 15) for k in range(3) for j in range(4)]) for x in q])
    for k, n in enumerate(("natural", "blockout", "mistake")): q = R[R[:, 0] == k]; print(f"{n:9s} n={len(q)} | mm residual mean/q90/SCORE/q99, median then worst-5%:", np.median(q[:, 3:7], 0).round(2), np.quantile(q[:, 3:7], .95, 0).round(2), "| coef rms %.2f" % q[:, 7].mean(), "| %.2fs" % q[:, 8].mean(), "| landmark error SD %.2f" % q[:, 9:].mean())
    q = R[R[:, 0] == 2]; big = q[:, 1] > 4; print("mistakes with a big measured error: residual q95 median", np.median(q[big, 5]).round(2), " others", np.median(q[~big, 5]).round(2)); print("per measurement SD error (natural)", dict(zip(NAMES, R[R[:, 0] == 0, 9:].mean(0).round(2).tolist())))
