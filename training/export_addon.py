"""export_addon.py run_dir : put a trained network and the head model into the add-on."""
import os, sys, numpy as np, torch
from train import PointNet, export
r = sys.argv[1]; nrm = int("nrm" in r); d = np.load("data.npz"); n = PointNet(6 if nrm else 3); n.load_state_dict(torch.load(r + ("/model_recal.pt" if os.path.exists(r + "/model_recal.pt") else "/model.pt"))); export(n, "../addon/head_check/model.npz", mu=np.r_[d["mu"], 178.], sd=np.r_[d["sd"], 8.], normals=nrm)
s = np.load("ssm.npz"); np.savez_compressed("../addon/head_check/ssm.npz", **{k: s[k] for k in ("mean", "normal", "modes", "lm_names", "lm_mean", "lm_modes")}); print("exported", r)
