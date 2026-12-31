"""Classical baseline: fit the statistical head, read the measurements off its landmarks. No neural network."""
from test_shape import *
def cj(a):
    p, lo, hi = a; d = np.load("data.npz"); X = d["X" + p][lo:hi].astype(float); S = dict(np.load("ssm.npz")); out = []
    for x in X:
        _, _, r, L, b = shape.fit(x, S); m, s = measure({k: v * 1000 for k, v in L.items()}); out.append(np.r_[m / s, s, shape.score(r, S)])
    return out
if __name__ == "__main__":
    d = np.load("data.npz"); o = {}
    with Pool(4) as p:
        for q in ("va", "te"): o[q] = np.array([x for c in p.imap(cj, [(q, i, i + 50) for i in range(0, 600, 50)]) for x in c])
    np.savez("classical.npz", **o); e = np.abs((o["te"][:, :15] - d["Yte"][:, :15]) / d["sd"]); I = d["Ite"]
    print("classical TEST error SD %.3f natural %.3f mistakes %.3f" % (e.mean(), e[I[:, 0] == 0].mean(), e[I[:, 0] == 1].mean())); print(dict(zip(NAMES, e.mean(0).round(2).tolist())))
    s = o["te"][:, 16]; z = np.abs((d["Yte"][:, :15] - d["mu"]) / d["sd"]).max(1); print("shape score natural q50/95/99/max", np.quantile(s[I[:, 0] == 0], [.5, .95, .99, 1]).round(2), "| mistakes q10/25/50/75", np.quantile(s[I[:, 0] == 1], [.1, .25, .5, .75]).round(2))
    print("natural: largest true |z| q50/90/95/99", np.quantile(z[I[:, 0] == 0], [.5, .9, .95, .99]).round(2))
