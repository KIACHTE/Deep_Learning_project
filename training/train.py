"""PointNet: 1,024 surface points -> 15 head measurements + head size. train.py out_dir [epochs] [normals 0/1] [n_train] [threads]"""
import json, os, sys, time
import numpy as np, torch, torch.nn as nn
from measure import NAMES
torch.manual_seed(0); NP = 1024; SCALE = .12


class PointNet(nn.Module):
    def __init__(s, cin, pt=(64, 96, 160, 640), hd=(256, 128), out=16):
        super().__init__(); c = [cin, *pt]
        s.point = nn.Sequential(*[m for a, b in zip(c, c[1:]) for m in (nn.Linear(a, b), nn.BatchNorm1d(b), nn.ReLU())]); c = [pt[-1], *hd]
        s.head = nn.Sequential(*[m for a, b in zip(c, c[1:]) for m in (nn.Linear(a, b), nn.BatchNorm1d(b), nn.ReLU())], nn.Linear(c[-1], out))

    def forward(s, x): return s.head(s.point(x.reshape(-1, x.shape[-1])).view(len(x), x.shape[1], -1).amax(1))


def export(net, path, **extra):
    """Fold batch norm into the linear layers so numpy can run the model inside Blender."""
    W = {}
    for tag, seq in (("p", net.point), ("h", net.head)):
        L = list(seq); k = 0
        for i, m in enumerate(L):
            if not isinstance(m, nn.Linear): continue
            w, b = m.weight.detach(), m.bias.detach()
            if i + 1 < len(L): n = L[i + 1]; s = (n.weight / (n.running_var + n.eps).sqrt()).detach(); w, b = w * s[:, None], (b - n.running_mean) * s + n.bias.detach()
            W[f"{tag}{k}w"], W[f"{tag}{k}b"] = w.numpy(), b.numpy(); k += 1
        W["n_point" if tag == "p" else "n_head"] = k
    np.savez(path, **W, **extra)


def features(X, N, idx, nrm, noise=0.):
    x = X[idx]; c = x.mean(1, keepdim=True); x = (x - c) / SCALE
    if noise: x = x + noise * torch.randn_like(x)
    if not nrm: return x
    n = N[idx].float()
    if noise: n = n + .1 * torch.randn_like(n)
    return torch.cat([x, n], -1)


def predict(net, X, N, nrm, reps=2):
    net.eval(); out = 0
    with torch.no_grad():
        for r in range(reps): out = out + torch.cat([net(features(X[:, r * NP:(r + 1) * NP], N[:, r * NP:(r + 1) * NP], i, nrm)) for i in torch.arange(len(X)).split(100)])
    return out / reps


if __name__ == "__main__":
    a = sys.argv; out, EP, nrm, NT, th = a[1], int(a[2]), int(a[3]), int(a[4]), int(a[5]); torch.set_num_threads(th); os.makedirs(out, exist_ok=True)
    d = np.load(a[6] if len(a) > 6 else "data.npz"); mu, sd = np.r_[d["mu"], 178.], np.r_[d["sd"], 8.]; Z = lambda p: torch.tensor((d["Y" + p] - mu) / sd, dtype=torch.float32)
    X, N, Y = torch.tensor(d["Xtr"][:NT]), torch.tensor(d["Ntr"][:NT]), Z("tr")[:NT]; NT = len(X); Xv, Nv, Yv = torch.tensor(d["Xva"]), torch.tensor(d["Nva"]), Z("va"); Xt, Nt, Yt = torch.tensor(d["Xte"]), torch.tensor(d["Nte"]), Z("te")
    net = PointNet(6 if nrm else 3); B = 32; opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=EP * (NT // B), pct_start=.2)
    print(out, "parameters", sum(p.numel() for p in net.parameters()), "heads", NT, flush=True); t0 = time.time(); hist = []; best = 9e9
    for ep in range(EP):
        net.train(); tot = 0
        for i in torch.randperm(NT).split(B):
            if len(i) < B: continue
            o = int(torch.randint(0, 2048 - NP + 1, (1,))); loss = nn.functional.smooth_l1_loss(net(features(X[:, o:o + NP], N[:, o:o + NP], i, nrm, .008)), Y[i], beta=.5); opt.zero_grad(); loss.backward(); opt.step(); sch.step(); tot += loss.item()
        v = (predict(net, Xv, Nv, nrm) - Yv).abs()[:, :15].mean().item(); hist.append((tot / (NT // B), v))
        if v < best: best = v; torch.save(net.state_dict(), out + "/model.pt")
        print(f"{out} epoch {ep + 1}/{EP} loss {hist[-1][0]:.4f} val error {v:.3f} SD {time.time() - t0:.0f}s", flush=True)
    net.load_state_dict(torch.load(out + "/model.pt")); P, T = predict(net, Xt, Nt, nrm).numpy(), Yt.numpy(); e = np.abs(P - T)[:, :15]; base = np.abs(T - Yv.numpy().mean(0) * 0 - Y.numpy().mean(0))[:, :15]; mm = sd[:15] * 187; I = d["Ite"]
    r = dict(epochs=EP, normals=nrm, n_train=NT, minutes=(time.time() - t0) / 60, mae_sd=float(e.mean()), baseline_sd=float(base.mean()), per={n: dict(mae_mm=float(e[:, k].mean() * mm[k]), baseline_mm=float(base[:, k].mean() * mm[k]), sd_mm=float(mm[k]), r=float(np.corrcoef(P[:, k], T[:, k])[0, 1])) for k, n in enumerate(NAMES)},
             groups={g: float(e[m].mean()) for g, m in dict(natural=I[:, 0] == 0, mistakes=I[:, 0] == 1, detailed=I[:, 1] == 0, blockout=I[:, 1] == 1, no_eyes=I[:, 2] == 0, no_ears=I[:, 3] == 0).items()}, history=hist)
    json.dump(r, open(out + "/results.json", "w"), indent=1); np.savez(out + "/test.npz", P=P, T=T, I=I); export(net, out + "/model.npz", mu=mu, sd=sd, normals=nrm)
    print(out, "TEST error %.3f SD (always-average %.3f)" % (r["mae_sd"], r["baseline_sd"]), {k: round(v, 2) for k, v in r["groups"].items()})
    print(out, {n: f"{q['mae_mm']:.1f}/{q['baseline_mm']:.1f}mm r={q['r']:.2f}" for n, q in r["per"].items()})
