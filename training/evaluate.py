"""Pick how to combine network and shape fit on VALIDATION heads, then report once on TEST heads."""
import json, os, numpy as np, torch
from train import PointNet, predict
from measure import NAMES
best = lambda r: r + ("/model_recal.pt" if os.path.exists(r + "/model_recal.pt") else "/model.pt")
d = np.load("data.npz"); mu, sd = d["mu"], d["sd"]; torch.set_num_threads(6); c = np.load("classical.npz"); Z = lambda q: (q[:, :15] - mu) / sd; R = {}
for r in ("run_xyz", "run_nrm"):
    n = int("nrm" in r); net = PointNet(6 if n else 3); net.load_state_dict(torch.load(best(r)))
    for p in ("va", "te"): R[r, p] = predict(net, torch.tensor(d["X" + p]), torch.tensor(d["N" + p]), n).numpy()[:, :15]
Tv, Tt, Cv, Ct = Z(d["Yva"]), Z(d["Yte"]), Z(c["va"]), Z(c["te"]); g = np.linspace(0, 1, 21)
w = np.array([g[np.argmin([np.abs(a * R["run_nrm", "va"][:, i] + (1 - a) * Cv[:, i] - Tv[:, i]).mean() for a in g])] for i in range(15)]); mix = w * R["run_nrm", "te"] + (1 - w) * Ct
bad = d["Ite"][:, 0] == 1; s = c["te"][:, 16]
for n, P in (("classical", Ct), ("net points", R["run_xyz", "te"]), ("net +normals", R["run_nrm", "te"]), ("combined", mix)):
    e = np.abs(P - Tt); print(f"{n:13s} error {e.mean():.3f} SD | natural {e[~bad].mean():.3f} mistakes {e[bad].mean():.3f}", end=" | ")
    for lim in (2.5, 3.): tr, pr = (np.abs(Tt) > lim).any(1) | (s > 2), (np.abs(P) > lim).any(1) | (s > 2); print(f"limit {lim}: agree {(tr == pr).mean():.0%}, natural denied {((np.abs(P) > lim + .75).any(1) | (s > 3.5))[~bad].mean():.1%}, clear mistakes (>4 SD) flagged {pr[(np.abs(Tt) > 4).any(1)].mean():.1%}", end=" | ")
    print()
print("network weight", dict(zip(NAMES, w.round(2).tolist()))); print("combined mm", dict(zip(NAMES, (np.abs(mix - Tt).mean(0) * sd * 187).round(1).tolist()))); np.save("mix.npy", w)
for r in ("run_xyz", "run_nrm"):          # numbers for the charts, from the recalibrated network
    e = np.abs(R[r, "te"] - Tt).mean(0); b = np.abs(Tt - Z(d["Ytr"]).mean(0)).mean(0); np.savez(r + "/test.npz", P=R[r, "te"], T=Tt, I=d["Ite"]); q = json.load(open(r + "/results.json"))
    q.update(mae_sd=float(e.mean()), baseline_sd=float(b.mean()), per={n: dict(mae_mm=float(e[i] * sd[i] * 187), baseline_mm=float(b[i] * sd[i] * 187)) for i, n in enumerate(NAMES)}, recalibrated=os.path.exists(r + "/model_recal.pt")); json.dump(q, open(r + "/results.json", "w"), indent=1)
