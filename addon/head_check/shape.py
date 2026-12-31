"""Bend a statistical head within normal human limits to match a sculpt. What it cannot explain is unusual anatomy."""
import numpy as np
from . import align

LIMIT = 2.5            # each way of varying may go this many standard deviations from the average


def face_mask(S): M = S["mean"]; return ~((M[:, 2] < .200) & (M[:, 1] > -.075)) & (M[:, 2] > .150)      # head without the neck


def score(res, S): return float(np.quantile(np.abs(res[face_mask(S)]), .95))      # 95% of the head is closer than this (mm)


def worst_spot(res, X, S, n=8):
    """Largest local error on the front of the face: (mm averaged over the n points around one place, sign, position)."""
    M = S["mean"]; i = np.where(face_mask(S) & (M[:, 1] < -.095) & (M[:, 2] < .30))[0]; d2 = ((M[i, None] - M[i][None]) ** 2).sum(-1); q = res[i][np.argsort(d2, 1)[:, :n]].mean(1); k = int(np.argmax(np.abs(q)))
    return float(abs(q[k])), float(np.sign(q[k])), X[i[k]]


def fit(P, S, steps=18, noise=.0015, seed=0):
    """P: aligned surface points (metres). Returns model points, their normals, signed distance in mm (+ = sculpt sticks out), landmarks, coefficients."""
    M, N, D = S["mean"].astype(float), S["normal"].astype(float), S["modes"].astype(float); K = len(D); k = align.tree(P); b = np.zeros(K); R, s, t = np.eye(3), 1., np.zeros(3); c = M.mean(0)
    for i in range(steps + 1):
        X0 = M + np.tensordot(b, D, 1); X = (X0 - c) @ R.T * s + c + t; n = N @ R.T
        j, d = align.nearest(k, X); r = ((P[j] - X) * n).sum(1)
        if i == steps: break
        off = np.maximum(d ** 2 - r ** 2, 0); cap = .012 if i < 5 else .005; w = 1 / (1 + (r / cap) ** 2) ** 2 / (1 + off / .004 ** 2)     # ignore what clearly does not match
        J = np.concatenate([np.einsum("kpc,pc->pk", D @ R.T * s, n), np.cross(X - c - t, n), n, ((X - c - t) * n).sum(1)[:, None]], 1)
        lam = noise ** 2 * (8 if i < 5 else 2); reg = np.r_[np.full(K, lam), np.full(7, 1e-9)]; act = np.ones(K + 7, bool); act[[K + 1, K + 2, K + 3]] = False     # left/right is already solved: no turn, roll or sideways shift
        for _ in range(3):                                       # stay inside the human range: freeze what hits the limit
            H = (J[:, act] * w[:, None]).T @ J[:, act] + np.diag(reg[act]); g = (J[:, act] * w[:, None]).T @ r - (reg * np.r_[b, np.zeros(7)])[act]; x = np.zeros(K + 7); x[act] = np.linalg.solve(H, g)
            over = np.abs(b + x[:K]) > LIMIT; new = act[:K] & over
            if not new.any(): break
            act[:K] &= ~(over & (np.abs(b) >= LIMIT - 1e-6))
            if not (new & ~act[:K]).any(): break
        b = np.clip(b + x[:K], -LIMIT, LIMIT); q = x[K:K + 3]; a = np.linalg.norm(q) + 1e-12; u = q / a; C = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
        R = (np.eye(3) + np.sin(a) * C + (1 - np.cos(a)) * C @ C) @ R; t = t + x[K + 3:K + 6]; s *= np.exp(x[K + 6])
    L = S["lm_mean"] + np.tensordot(b, S["lm_modes"], 1); L = (L - c) @ R.T * s + c + t
    return X, n, 1000 * np.where(d > .02, np.sign(r) * d, r), dict(zip(S["lm_names"].tolist(), L)), b
