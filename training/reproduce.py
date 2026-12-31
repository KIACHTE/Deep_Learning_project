"""Prints the main results table of the paper from the saved test heads and trained models: python reproduce.py"""
import os
import numpy as np, torch
from train import PointNet, predict
from measure import NAMES
os.chdir(os.path.dirname(os.path.abspath(__file__)))
d = np.load("test_data.npz"); mu, sd = d["mu"], d["sd"]; T = (d["Yte"][:, :15] - mu) / sd; bad = d["Ite"][:, 0] == 1
P = {"Always the average": np.tile(d["train_mean"], (len(T), 1)), "Classical shape fit": (np.load("classical.npz")["te"][:, :15] - mu) / sd}
for name, run, normals in (("PointNet, points only", "run_xyz", 0), ("PointNet, points + direction", "run_nrm", 1)):
    net = PointNet(6 if normals else 3); net.load_state_dict(torch.load(run + "/model_recal.pt"))
    P[name] = predict(net, torch.tensor(d["Xte"]), torch.tensor(d["Nte"]), normals).numpy()[:, :15]
print(f"Mean absolute error on {len(T)} test heads, in standard deviations\n{'Method':30s}   All  Natural  Mistakes")
for name, p in P.items(): e = np.abs(p - T); print(f"{name:30s} {e.mean():5.2f}  {e[~bad].mean():7.2f}  {e[bad].mean():8.2f}")
print("\nPointNet, points + direction, mm at life size")
for n, v in zip(NAMES, np.abs(P["PointNet, points + direction"] - T).mean(0) * sd * 187): print(f"  {n:18s} {v:.1f}")
