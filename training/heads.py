"""Random heads from MB-Lab shapes: natural people, and sculpting mistakes. Labels are measured on the final shape."""
import glob, os, json
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from measure import D, J, NAMES, Template, measure

CHARS = ["m_ca01", "m_as01", "m_af01", "m_la01", "f_ca01", "f_as01", "f_af01", "f_la01"]
SEX = {"m": "male", "f": "female"}


class Bank:
    def __init__(s):
        s.t = {k: Template(k) for k in SEX.values()}; s.c = {}; s.types = []
        for c in CHARS:
            t = s.t[SEX[c[0]]]; n = len(t.ids); loc = np.full(20000, -1); loc[t.ids] = np.arange(n)
            V = (np.array(J(f"vertices/{c}_verts.json"))[t.ids]); e = t.eyeball[0]
            o = np.array([0, V[np.r_[t.eyeball[0], t.eyeball[1]], 1].max(), (V[e, 2].max() + V[e, 2].min()) / 2])
            mo = {k: v for k, v in J(f"morphs/human_{t.sex}_morphs.json").items() if k.startswith(("Head_Size", "Neck_"))}; mo.update(J(f"morphs/{c}_morphs.json"))
            par = sorted({k.rsplit("_", 1)[0] for k in mo if not k.startswith(("Neck_Mass", "Cheeks_Mass"))} ); M = np.zeros((len(par), 2, n, 3), "f")
            for i, k in enumerate(par):
                for j, e in enumerate(("_min", "_max")):
                    if k + e in mo:
                        d = np.array(mo[k + e]); q = loc[d[:, 0].astype(int)]; M[i, j, q[q >= 0]] = d[q >= 0, 1:]
            s.c[c] = ((V - o) * 1000, par, M.reshape(len(par), 2, -1) * 1000)
            for f in sorted(glob.glob(f"{D}/phenotypes/{c}_ptypes/*.json")):
                v = json.load(open(f))["structural"]; s.types.append((c, os.path.basename(f)[:-5], np.array([v.get(k, .5) for k in par])))
        for t in s.t.values():                                  # smoothing kernels = blockout versions
            sk = np.where((t.vmat == 6))[0]; P = t.V0[sk]; area = np.bincount(t.T.ravel(), np.repeat(np.linalg.norm(np.cross(t.V0[t.T[:, 1]] - t.V0[t.T[:, 0]], t.V0[t.T[:, 2]] - t.V0[t.T[:, 0]]), axis=1), 3), len(t.V0))[sk]
            t.K = []; k = cKDTree(P)
            nv = np.zeros((len(t.V0), 3)); fn = np.cross(t.V0[t.T[:, 1]] - t.V0[t.T[:, 0]], t.V0[t.T[:, 2]] - t.V0[t.T[:, 0]])
            for a in range(3): np.add.at(nv, t.T[:, a], fn)
            nv = nv[sk] / (np.linalg.norm(nv[sk], axis=1)[:, None] + 1e-9)
            for r in (3., 5., 8.):
                m = k.sparse_distance_matrix(k, 2.5 * r, output_type="coo_matrix"); same = (nv[m.row] * nv[m.col]).sum(1) > -.2       # not across thin parts or inner walls
                w = np.exp(-.5 * (m.data / r) ** 2) * area[m.col] * same; q = sparse.csr_matrix((w, (m.row, m.col)), (len(sk),) * 2) + sparse.diags(area + 1e-6)
                t.K.append(sparse.diags(1 / np.asarray(q.sum(1)).ravel()) @ q)
            t.skin = sk
            t.fronty = np.where((t.vmat == 6) & (t.V0[:, 1] < 0) & (t.V0[:, 2] > -115))[0]

    def shape(s, c, v):
        V, par, M = s.c[c]; w = 2 * np.stack([np.maximum(.5 - v, 0), np.maximum(v - .5, 0)], 1).astype("f")
        return V + np.tensordot(w, M, 2).reshape(-1, 3)


    def natural(s, rng, types, sigma=.10):
        """A plausible person: ethnic type at random strength + small independent changes of every face slider."""
        c, name, p = s.types[rng.choice(types)]; v = .5 + (p - .5) * rng.uniform(0, 1.0)
        par = s.c[c][1]; q = np.array([.55 if k.startswith(('Head_', 'Forehead_', 'Neck_')) else 1. for k in par])      # skulls vary less than faces
        return c, np.clip(v + rng.normal(0, sigma, len(p)) * q, .02, .98)

    def mistake(s, rng, t, c, v, P):
        """Exaggerate sliders and push or stretch regions, symmetrically, like a sculpt that went wrong."""
        kind = rng.random(3) < (.6, .6, .5)
        if not kind.any(): kind[rng.integers(3)] = True
        if kind[0]:
            i = rng.choice(len(v), rng.integers(2, 9), replace=False); v = v.copy(); v[i] = .5 + rng.choice([-1, 1], len(i)) * rng.uniform(.5, 1.5, len(i)); P = s.shape(c, v)
        if kind[1]:                                             # smooth local pushes, 8-35 mm wide, up to 18 mm
            n = rng.integers(1, 6); C = P[rng.choice(t.fronty if rng.random() < .75 else t.skin, n)]; w = np.exp(rng.uniform(np.log(8), np.log(35), n)); a = rng.normal(0, 1, (n, 3)); a *= (rng.uniform(3, 18, n) / np.linalg.norm(a, axis=1))[:, None]
            Q = P.copy()
            for q, r, d in zip(C, w, a):
                for m in (1, -1):
                    f = np.array([m, 1, 1]); g = np.exp(-.5 * (((P - q * f) / r) ** 2).sum(1)) * (.5 + .5 * min(abs(q[0]) / r, 1)); Q = Q + g[:, None] * d * f
            P = Q
        if kind[2]:                                             # stretch the whole head, or only the part below / above the eyes
            k = np.exp(rng.normal(0, .11, 3)); z = P[:, 2]; m = rng.integers(3); h = np.ones(len(P)) if m == 0 else 1 / (1 + np.exp((z if m == 1 else -z) / 12)); P = P * (1 + (k - 1) * h[:, None])
        return P

    def rigid_eyes(s, t, P, P0):
        """Eyeballs stay round: move and scale them with their sockets instead of deforming them."""
        P = P.copy()
        for sd in (1, -1):
            e = np.where(t.eye & (t.V0[:, 0] * sd > 0))[0]; a = P0[e]; b = P[e]; am, bm = a.mean(0), b.mean(0); P[e] = (a - am) * np.sqrt(((b - bm) ** 2).sum() / ((a - am) ** 2).sum()) + bm
        return P

    def blockout(s, rng, t, P, level=None):
        r = rng.integers(3) if level is None else level; a = rng.uniform(.4, 1) if level is None else 1.; P = P.copy(); q = P[t.skin]; P[t.skin] = q + a * (t.K[r] @ q - q)
        return P

    def sample(s, rng, types, p_bad=.6, p_rough=.5):
        c, v = s.natural(rng, types); t = s.t[SEX[c[0]]]; P0 = P = s.shape(c, v); bad = rng.random() < p_bad
        if bad: P = s.rigid_eyes(t, s.mistake(rng, t, c, v, P), P0)
        rough = rng.random() < p_rough
        if rough: P = s.blockout(rng, t, P)
        return t, P, bad, rough
