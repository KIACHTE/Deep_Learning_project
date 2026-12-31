"""Numpy only: crop, surface sampling, numpy PointNet."""
import numpy as np

N_POINTS = 1024
SCALE = 0.12


def sample_surface(V, T, n, rng, normals=False):
    """n random surface points, neck cropped away, front of the face sampled 3x denser."""
    A, B, C = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    M = (A + B + C) / 3
    N = np.cross(B - A, C - A); p = np.linalg.norm(N, axis=1); size = p
    p = p * (M[:, 2] > 0.130 + 0.35 * (M[:, 1] + 0.115)) * np.where(M[:, 1] < -0.06, 3.0, 1.0)
    c = np.cumsum(p)
    i = np.minimum(np.searchsorted(c, rng.random(n) * c[-1]), len(T) - 1)
    u, v = rng.random((2, n, 1))
    f = u + v > 1
    u, v = np.where(f, 1 - u, u), np.where(f, 1 - v, v)
    P = A[i] + u * (B[i] - A[i]) + v * (C[i] - A[i])
    return (P, N[i] / (size[i, None] + 1e-20)) if normals else P


_g = (np.arange(26) + .5) / 26; _a = np.arange(26) * 2.39996; _z = 1 - 2 * _g; _r = np.sqrt(1 - _z * _z)
DIRS = np.c_[_r * np.cos(_a), _r * np.sin(_a), _z]
DIRS = DIRS[DIRS[:, 2] > -0.3]     # never look up through an open neck
DIRS = DIRS[np.argsort(DIRS[:, 1])]


def visible(P, N, hit):
    """+1 / -1 where a point can be seen from outside (-1: its normal points inwards), 0 where it is hidden.
    hit(origin, direction) -> bool is a ray cast. Hidden inner surfaces vanish when a sculpt is remeshed."""
    out = np.zeros(len(P), int); D = N @ DIRS.T
    for i in range(len(P)):
        for j in np.where(np.abs(D[i]) > 0.15)[0]:
            if not hit(P[i] + DIRS[j] * 2e-5, DIRS[j]):
                out[i] = 1 if D[i, j] > 0 else -1; break
    return out


def sample_visible(V, T, n, rng, hit):
    """n visible surface points and their outward normals."""
    pts, nor, tries = [], [], 0
    while sum(map(len, pts)) < n:
        tries += 1
        if tries > 12: raise ValueError("could not find enough visible surface; is this a head facing the chosen direction?")
        P, N = sample_surface(V, T, n // 2 + 64, rng, normals=True); q = visible(P, N, hit); pts.append(P[q != 0]); nor.append((N * q[:, None])[q != 0])
    P, N = np.concatenate(pts), np.concatenate(nor); i = rng.permutation(len(P))[:n]; return P[i], N[i]


def normalise(X):
    return (X - X.mean(-2, keepdims=True)) / SCALE


def numpy_predict(W, X):
    """PointNet forward pass. W: exported weights, X: (B, N, 3) normalised points."""
    h = X.astype(np.float32)
    for k in range(int(W["n_point"])):
        h = np.maximum(h @ W[f"p{k}w"].T + W[f"p{k}b"], 0)
    h = h.max(1)
    for k in range(int(W["n_head"])):
        h = h @ W[f"h{k}w"].T + W[f"h{k}b"]
        if k < int(W["n_head"]) - 1:
            h = np.maximum(h, 0)
    return h
