"""Find the position and uniform scale that bring any head into the training frame."""
import numpy as np
from mathutils.kdtree import KDTree

CROWN = np.array([0.0, -0.035, 0.383])


def surface_points(V, T, n, rng):
    A, B, C = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    c = np.cumsum(np.linalg.norm(np.cross(B - A, C - A), axis=1))
    i = np.minimum(np.searchsorted(c, rng.random(n) * c[-1]), len(T) - 1)
    u, v = rng.random((2, n, 1)); f = u + v > 1
    u, v = np.where(f, 1 - u, u), np.where(f, 1 - v, v)
    return A[i] + u * (B[i] - A[i]) + v * (C[i] - A[i])


def tree(P):
    k = KDTree(len(P))
    for i, p in enumerate(P): k.insert(p, i)
    k.balance(); return k


def nearest(k, Q):
    r = [k.find(q) for q in Q]
    return np.array([x[1] for x in r]), np.array([x[2] for x in r])


def rotation(pitch, yaw):
    a, b = np.radians((pitch, yaw))
    X = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    Z = np.array([[np.cos(b), -np.sin(b), 0], [np.sin(b), np.cos(b), 0], [0, 0, 1]])
    return X @ Z


def icp(k, P, ref, A, t, steps, trim=.8):
    """Refine aligned = P @ A.T + t (rotation, uniform scale, offset), ignoring the worst-fitting 20%."""
    for step in range(steps + 1):
        Q = (ref - t) @ np.linalg.inv(A).T; i, d = nearest(k, Q); d = d * np.cbrt(np.linalg.det(A))
        keep = d <= np.quantile(d, trim); err = 1000 * float(d[keep].mean())
        if step == steps: return A, t, err
        a, r = P[i[keep]], ref[keep]; am, rm = a.mean(0), r.mean(0); a, r = a - am, r - rm
        U, S, Vt = np.linalg.svd(r.T @ a); D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
        A = (U @ D @ Vt) * (np.trace(np.diag(S) @ D) / (a ** 2).sum()); t = rm - A @ am


def rough(P, k, ref, front, yaws=(-28, 0, 28)):
    """Best size and position for each tilt/turn guess, found by matching the crown."""
    q = ref[::25]; rt = ref[ref[:, 2] > 0.323]; rc = (rt.min(0) + rt.max(0)) / 2; starts = []
    for pitch in (-45, -22, 0, 22, 45):
        for yaw in yaws:
            R = rotation(pitch, yaw) @ front; Z = P @ R.T; best = None; top = Z[:, 2].max(); H = top - Z[:, 2].min()
            for h in np.geomspace(0.2, 2.2, 32):   # total height if the head were life-size
                s = h / H; S = Z[Z[:, 2] > top - 0.06 / s]; c = (S.min(0) + S.max(0)) / 2
                t = np.array([rc[0] - c[0] * s, rc[1] - c[1] * s, 0.383 - top * s])
                e = np.sort(nearest(k, (q - t) @ R / s)[1] * s)[:int(.8 * len(q))].mean()
                if best is None or e < best[0]: best = (e, s, R, t)
            starts.append(best)
    return starts


def mirror_plane(P, k, front, eyes, rng):
    """Left/right symmetry plane of the head: normal n, offset d, and mean mismatch / head size."""
    x0 = front.T[:, 0]; starts = [(rotation(0, y) @ front).T[:, 0] for y in (0, 12, -12, 25, -25)]
    if eyes is not None:                           # the line between the eyes is the best first guess
        e = eyes[1] - eyes[0]; e = e / (np.linalg.norm(e) + 1e-12); e = e * np.sign(e @ x0 or 1)
        if e @ x0 > .75: starts.insert(0, e)
    Q = P[rng.choice(len(P), 500, replace=False)]; mid = P.mean(0); size = np.ptp(P, axis=0).max(); best = None
    for n in starts:
        d = n @ (mid if eyes is None else eyes.mean(0))
        for step in range(16):
            i, r = nearest(k, Q - 2 * np.outer(Q @ n - d, n)); keep = r <= np.quantile(r, .85); err = r[keep].mean() / size
            if step == 15: break
            a, b = Q[keep], P[i[keep]]; am, bm = a.mean(0), b.mean(0); M = (b - bm).T @ (a - am)
            w, U = np.linalg.eigh(M + M.T); m = U[:, np.argmin(np.abs(w - w.min()))]; m = m * np.sign(m @ n or 1)
            if m @ x0 < .7: break                  # drifted to a front/back or top/bottom plane
            n = m; d = n @ (am + bm) / 2
        score = err * (1 + np.degrees(np.arccos(np.clip(n @ x0, -1, 1))) / 60)     # trust the chosen front axis
        if best is None or score < best[0]: best = (score, n, d, err)
    return best[1:]


def icp_tilt(k, P, ref, A, t, steps, trim=.8):
    """ICP with left/right already solved: only forward/back tilt, size, height and depth."""
    for step in range(steps + 1):
        s = np.cbrt(np.linalg.det(A)); i, d = nearest(k, (ref - t) @ np.linalg.inv(A).T); d = d * s
        keep = d <= np.quantile(d, trim); err = 1000 * float(d[keep].mean())
        if step == steps: return A, t, err
        a, r = P[i[keep]], ref[keep]; am, rm = a.mean(0), r.mean(0); am[0] = rm[0] = 0; a, r = a - am, r - rm
        M = r[:, 1:].T @ a[:, 1:]; q = np.arctan2(M[1, 0] - M[0, 1], M[0, 0] + M[1, 1])
        R = rotation(np.degrees(q), 0); A = R * ((r * (a @ R.T)).sum() / (a ** 2).sum()); t = rm - A @ am


def align(V, T, ref, front, eyes=None, seed=0):
    """front: rotation that turns the chosen front axis to -Y. eyes: optional (2, 3) eyeball centres.
    Returns A, t with aligned = V @ A.T + t, and the fit error in mm at life size."""
    rng = np.random.default_rng(seed)
    P = surface_points(V, T, 9000, rng); k = tree(P); starts = rough(P, k, ref, front)
    _, s, R, t = min(starts, key=lambda x: x[0])   # zoom in: a body or bust would take most of the points
    c = R.T @ (np.array([0, -0.045, 0.26]) - t) / s; M = V[T].mean(1)
    near = T[((M - c) ** 2).sum(1) < (0.20 / s) ** 2]
    if len(near) > 50: P = surface_points(V, near, 9000, rng); k = tree(P)
    n, d, err = mirror_plane(P, k, front, eyes, rng)
    if err < 0.025:                                # symmetric enough: solve left/right from symmetry
        z = front.T[:, 2]; z = z - n * (z @ n); z /= np.linalg.norm(z); F = np.array([n, np.cross(z, n), z])
        P = P @ F.T - [d, 0, 0]; k = tree(P); tries = []
        for e, s, R, t in rough(P, k, ref, np.eye(3), yaws=(0,)):
            t[0] = 0; A, t, f = icp_tilt(k, P, ref[::4], s * R, t, 25)
            tries.append((f * (1 + abs(np.degrees(np.arctan2(A[2, 1], A[1, 1]))) / 150), A, t))
        _, A, t = min(tries, key=lambda x: x[0]); A, t, f = icp_tilt(k, P, ref, A, t, 20)
        return A @ F, t - A[:, 0] * d, f
    tries = [icp(k, P, ref[::8], s * R, t, 15) for _, s, R, t in starts]
    tries = [icp(k, P, ref[::3], A, t, 45) for A, t, _ in sorted(tries, key=lambda x: x[2])[:3]]
    A, t, _ = min(tries, key=lambda x: x[2])
    return icp(k, P, ref, A, t, 12)
