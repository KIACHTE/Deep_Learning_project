"""blender -b --factory-startup --python vis.py -- male : which triangles can be seen from outside, with and without eyeballs."""
import os, sys
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, H + "/../addon/head_check"]
import numpy as np
from mathutils.bvhtree import BVHTree
from common import visible
from measure import Template
sx = sys.argv[-1]; t = Template(sx); V = t.V0 / 1000; T = t.T; A, B, C = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
N = np.cross(B - A, C - A); N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-20; out = {}
for name, m in (("vis", np.ones(len(T), bool)), ("vis_noeyes", ~np.isin(t.mat, (3, 4)))):
    b = BVHTree.FromPolygons(V.tolist(), T[m].tolist()); q = np.zeros(len(T), bool); q[m] = visible(((A + B + C) / 3)[m], N[m], lambda o, d: b.ray_cast(o, d)[0] is not None); out[name] = q
np.savez(f"{H}/vis_{sx}.npz", **out); print("VIS", sx, [int(x.sum()) for x in out.values()], "of", len(T), "teeth/tongue visible", int((out["vis"] & np.isin(t.mat, (7, 8))).sum()))
