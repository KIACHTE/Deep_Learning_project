"""Charts for the talk and the paper -> figures/"""
import json, os
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from measure import NAMES
BL, OR, INK, MUT, GRID, SURF = "#257de0", "#f47230", "#191919", "#666666", "#efefef", "#ffffff"
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRID, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUT, "ytick.color": INK, "figure.facecolor": SURF, "axes.facecolor": SURF})
os.makedirs("figures", exist_ok=True); L = [n.replace("_", " ") for n in NAMES]; d = np.load("data.npz"); mm = d["sd"] * 187
r = {k: json.load(open(f"run_{k}/results.json")) for k in ("nrm", "xyz")}; t = np.load("run_nrm/test.npz"); P, T = t["P"][:, :15], t["T"][:, :15]; c = (np.load("classical.npz")["te"][:, :15] - d["mu"]) / d["sd"]
f, a = plt.subplots(figsize=(8, 4.5))
for k, n, col in (("nrm", "points + surface direction", BL), ("xyz", "points only", OR)): h = np.array(r[k]["history"])[:, 1]; a.plot(range(1, len(h) + 1), h, color=col, lw=2, label=n)
a.set(xlabel="epoch", ylabel="validation error (standard deviations)", title="Training: error on unseen ethnic types", ylim=0); a.grid(axis="y", color=GRID); a.legend(frameon=False); f.tight_layout(); f.savefig("figures/training.png", dpi=160)
f, a = plt.subplots(figsize=(9, 8.5)); y = np.arange(15); base = [r["nrm"]["per"][n]["baseline_mm"] for n in NAMES]
for k, (v, n, col) in enumerate(((base, "always guess the average", "#c3c2b7"), (np.abs(c - T).mean(0) * mm, "classical shape fit", OR), (np.abs(P - T).mean(0) * mm, "PointNet", BL))): b = a.barh(y + (k - 1) * .28, v, .24, color=col, label=n)
a.bar_label(b, fmt="%.1f", padding=3, fontsize=10); a.set(yticks=y, yticklabels=L, xlabel="mean error, mm at life size", title="Error per measurement, 600 unseen test heads"); a.invert_yaxis(); a.grid(axis="x", color=GRID); a.set_axisbelow(True); a.legend(frameon=False, loc="lower right"); f.tight_layout(); f.savefig("figures/error_per_measurement.png", dpi=160)
f, A = plt.subplots(3, 5, figsize=(14, 9), sharex=True, sharey=True)
for i, a in enumerate(A.flat): a.plot([-6, 6], [-6, 6], color=MUT, lw=1); a.scatter(T[:, i], P[:, i], s=9, color=BL, alpha=.5, lw=0); a.set(title=L[i], xlim=(-6, 6), ylim=(-6, 6), aspect="equal")
f.supxlabel("measured (0 = average adult, standard deviations)"); f.supylabel("predicted"); f.tight_layout(); f.savefig("figures/predicted_vs_measured.png", dpi=130)
s, I = np.load("classical.npz")["te"][:, 16], d["Ite"]; f, a = plt.subplots(figsize=(8, 4.5)); b = np.linspace(.8, 6, 40)
for m, n, col in ((I[:, 0] == 0, "natural people", BL), (I[:, 0] == 1, "sculpting mistakes", OR)): a.hist(np.clip(s[m], 0, 6), b, weights=np.full(m.sum(), 100 / m.sum()), histtype="stepfilled", alpha=.55, color=col, label=n)
a.axvline(2, color=INK, lw=1); a.text(2.05, a.get_ylim()[1] * .92, "limit 2 mm"); a.set(xlabel="overall shape score, mm (6 = 6 or more)", ylabel="% of heads", title="Shape check separates people from mistakes"); a.legend(frameon=False); f.tight_layout(); f.savefig("figures/shape_score.png", dpi=160)
