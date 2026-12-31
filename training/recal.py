"""recal.py run_dir [threads]: recompute batch-norm averages on 1,600 TRAINING heads with the weights fixed; compare on validation heads."""
import sys, numpy as np, torch, torch.nn as nn
from train import PointNet, predict, features, NP


def recalibrate(net, X, N, nrm, n=1600):
    for m in net.modules():
        if isinstance(m, nn.BatchNorm1d): m.reset_running_stats(); m.momentum = None        # plain average over all batches
    net.train()
    with torch.no_grad():
        for i in torch.arange(n).split(32): net(features(X[:, :NP], N[:, :NP], i, nrm, .008))
    return net.eval()


if __name__ == "__main__":
    r = sys.argv[1]; torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 2); nrm = int("nrm" in r); d = np.load("data.npz")
    net = PointNet(6 if nrm else 3); net.load_state_dict(torch.load(r + "/model.pt")); T = lambda k, n=None: torch.tensor(d[k][:n]); mu, sd = d["mu"], d["sd"]
    Xv, Nv, Yv = T("Xva"), T("Nva"), torch.tensor((d["Yva"][:, :15] - mu) / sd); err = lambda: (predict(net, Xv, Nv, nrm)[:, :15] - Yv).abs().mean().item()
    a = err(); recalibrate(net, T("Xtr", 1600), T("Ntr", 1600), nrm); b = err(); print(f"{r}: validation error {a:.3f} -> {b:.3f} SD after recalibration")
    if b < a and "--save" in sys.argv: torch.save(net.state_dict(), r + "/model_recal.pt"); print("saved")
