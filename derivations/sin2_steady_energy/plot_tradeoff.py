"""Plot floor vs cooling time (Pareto fronts) for step and sin^2, from tradeoff_*.npy."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e7e7e7", "grid.linewidth": 0.7})
COL = {"step": "#3d3d3d", "sin2": "#257de0"}
LAB = {"step": "step", "sin2": r"$\sin^2$"}


def load(shape):
    g, t, C, H = np.load(f"tradeoff_{shape}.npy").T
    tau = t / -np.log1p(-(C + H))          # 1/e time of (1-C-H)^n, in units of 1/|wS|
    E = H / (C + H)                        # floor / |wS|
    return g, t, tau, E


def front(tau, E):
    o = np.argsort(tau); tf, Ef = [], []
    best = np.inf
    for i in o:
        if E[i] < best:
            best = E[i]; tf.append(tau[i]); Ef.append(E[i])
    return np.array(tf), np.array(Ef)


fig, ax = plt.subplots(figsize=(6.4, 4.3))
out = {}
for sh in ("step", "sin2"):
    g, t, tau, E = load(sh)
    gs = np.unique(g)
    for k, gv in enumerate(gs):           # thin lines: fixed gamma_pk, t_M increasing
        m = g == gv
        ax.loglog(tau[m], E[m], color=COL[sh], lw=0.6, alpha=0.35)
    ax.scatter(tau, E, s=9, color=COL[sh], alpha=0.6, lw=0)
    tf, Ef = front(tau, E)
    ax.loglog(tf, Ef, color=COL[sh], lw=2.2, label=LAB[sh] + " (lowest floor at given time)")
    out[sh] = (tf, Ef)
    for gv in (gs[0], gs[-1]):
        m = g == gv; i = np.argmax(t[m])
        ax.annotate(rf"$\gamma_{{\rm pk}}={gv:.2f}$", (tau[m][i], E[m][i]), fontsize=7, color=COL[sh],
                    xytext=(4, 0), textcoords="offset points", va="center")
ax.set_xlabel(r"cooling time $\tau=t_M/[-\ln(1-C-H)]$  (units of $1/|\omega_{\rm S}|$)")
ax.set_ylabel(r"floor $E_{\rm S,\infty}/|\omega_{\rm S}|$")
h = [Line2D([], [], color=COL[s], lw=2.2, label=LAB[s] + ": Pareto front") for s in ("step", "sin2")]
h += [Line2D([], [], color="#888888", lw=0.6, label=r"fixed $\gamma_{\rm pk}$, $t_M=5\ldots100$")]
ax.legend(handles=h, frameon=False, fontsize=8, loc="lower left")
fig.tight_layout(); fig.savefig("fig_tradeoff.pdf"); fig.savefig("fig_tradeoff.png", dpi=180)
# print a few front values for the text
for sh, (tf, Ef) in out.items():
    for T in (1e2, 3e2, 1e3, 3e3, 1e4):
        i = np.searchsorted(tf, T, side="right") - 1
        print(sh, f"tau<={T:.0e}: best floor {Ef[i]:.2e}" if i >= 0 else f"tau<={T:.0e}: none")
