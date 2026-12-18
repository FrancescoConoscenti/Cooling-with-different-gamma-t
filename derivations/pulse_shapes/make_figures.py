"""Figures and numbers for pulse_shapes.tex: trajectory data of the repo vs the first-order model."""
import glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from first_order_model import chain, rates, floor, g_abs2, area_and_f2

DATA = "../../protocol_different_gamma_t/gamma"
SHAPES = ["step", "ramp5", "ramp10", "sin2", "blackman"]
FILETAG = {"step": "step", "ramp5": "ramp5pct", "ramp10": "ramp10pct", "sin2": "sin2", "blackman": "blackman"}
LABEL = {"step": "step", "ramp5": "ramp 5 %", "ramp10": "ramp 10 %", "sin2": r"$\sin^2$", "blackman": "Blackman",
         "sin4": r"$\sin^4$ (prediction)"}
COLOR = {"step": "#3d3d3d", "ramp5": "#f47230", "ramp10": "#00b894", "sin2": "#257de0", "blackman": "#6a4ce2",
         "sin4": "#ee7fac"}
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e7e7e7", "grid.linewidth": 0.7, "legend.frameon": False})


def load(folder, gname, norm, shape):
    norm_ = "peak" if shape == "step" else norm
    files = sorted(glob.glob(f"{DATA}/{folder}/Naux1_{gname}_same_{norm_}_{FILETAG[shape]}_seed*.npz"))
    E = np.array([np.load(f)["eE"] for f in files]); F = np.array([np.load(f)["eF"] for f in files])
    par = json.loads(str(np.load(files[0])["params"]))
    return E, F, par


def floor_stats(data):
    W = data.shape[1] // 4
    last, prev = data[:, -W:].mean(1), data[:, -2 * W:-W].mean(1)
    se = last.std(ddof=1) / np.sqrt(len(data)); dse = (last - prev).std(ddof=1) / np.sqrt(len(data))
    return last.mean(), se, abs(last.mean() - prev.mean()) < 3 * dse


E_lv, M_lv = chain()
gap = E_lv[1] - E_lv[0]; W_band = E_lv[-1] - E_lv[0]

# ---------- Fig. 1: pulse shapes
s = np.linspace(0, 1, 801)
def f_of(shape, s):
    if shape == "step": return np.ones_like(s)
    if shape.startswith("ramp"): r = float(shape[4:]) / 100; return np.clip(np.minimum(s, 1 - s) / r, 0, 1)
    a = {"sin2": (0.5, 0.5, 0), "blackman": (0.42, 0.5, 0.08), "sin4": (0.375, 0.5, 0.125)}[shape]
    return a[0] - a[1] * np.cos(2 * np.pi * s) + a[2] * np.cos(4 * np.pi * s)
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
for ax, norm in zip(axs, ("peak", "area")):
    for sh in SHAPES:
        pk = 1.0 if norm == "peak" else 1 / area_and_f2(sh)[0]
        ax.plot(s, pk * f_of(sh, s), color=COLOR[sh], lw=1.8, label=LABEL[sh])
    ax.set_xlabel(r"$t/t_M$"); ax.set_title("same peak" if norm == "peak" else "same area", fontsize=10, loc="left")
axs[0].set_ylabel(r"$\gamma(t)/\gamma$")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, fontsize=8, loc="lower center", ncol=5)
fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig("fig_shapes.pdf")

# ---------- Fig. 2: spectral envelopes at tM = 30 (fast sin^2(w tM/2) factor averaged to 1/2)
tM = 30.0
w = np.geomspace(0.8, 40, 4000)
def envelope(w, sh, tM):
    # |g|^2 / (4 sin^2(w L/2)) * 2, i.e. the fast oscillation replaced by its mean 1/2
    if sh.startswith("ramp"):
        r = float(sh[4:]) / 100; L = (1 - r) * tM
        return g_abs2(w, sh, 1.0, tM) / np.maximum(4 * np.sin(w * L / 2) ** 2, 1e-300) * 2
    return g_abs2(w, sh, 1.0, tM) / np.maximum(4 * np.sin(w * tM / 2) ** 2, 1e-300) * 2
fig, ax = plt.subplots(figsize=(6.4, 3.6))
ax.axvspan(gap, gap + 10, color="#f4e9e4", lw=0, zorder=0)
ax.text(np.sqrt(gap * (gap + 10)), 1.5e-2, "heating window\n" + r"$\omega=E_b-E_0+\delta$", ha="center", fontsize=8, color="#7a4a35")
for sh in SHAPES + ["sin4"]:
    y = envelope(w, sh, tM) / tM ** 2
    ax.loglog(w, y, color=COLOR[sh], lw=1.6 if sh != "sin4" else 1.2, ls="-" if sh != "sin4" else "--", label=LABEL[sh])
for p, x0, y0, lab in ((2, 20, 2.2 * 2 / 400 / 900, r"$\omega^{-2}$"),):
    pass
ax.set_ylim(1e-15, 1e-1); ax.set_xlim(0.8, 40)
ax.set_xlabel(r"$\omega$  (units of $J_x$)"); ax.set_ylabel(r"envelope of $|\tilde g(\omega)|^2/(\gamma_{\rm pk}t_M)^2$")
ax.legend(fontsize=7.5, loc="lower left", ncol=2)
fig.tight_layout(); fig.savefig("fig_spectra.pdf")

# ---------- numbers: floors (data vs model) and speeds
runs = [("trajectory_results", "gamma0.04", 20.0, 0.04), ("trajectory_results_tM30", "gamma0.03", 30.0, 0.03)]
rows = []
for folder, gname, tM_, g in runs:
    for norm in ("peak", "area"):
        for sh in SHAPES:
            if sh == "step" and norm == "area": continue
            E, F, par = load(folder, gname, norm, sh)
            fl, se, stat = floor_stats(E)
            Wm = rates(E_lv, M_lv, sh, par["gammapk"], tM_)
            fm = floor(E_lv, Wm)[0]
            rows.append(dict(tM=tM_, g=g, norm=norm, shape=sh, gpk=par["gammapk"], floor=float(fl), se=float(se), stat=bool(stat), model=float(fm)))
            print(f"tM={tM_:.0f} g={g} {norm:4s} {sh:8s} gpk={par['gammapk']:.4f}  data={fl:.3e}+-{se:.1e} "
                  f"{'stat' if stat else 'NOT stationary'}  model={fm:.3e}  ratio={fl/fm:.3f}")
json.dump(rows, open("floors.json", "w"), indent=1)

# ---------- Fig. 3: floors, data vs first-order model
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
for ax, (folder, gname, tM_, g) in zip(axs, runs):
    for i, sh in enumerate(SHAPES):
        for j, norm in enumerate(("peak", "area")):
            r = [x for x in rows if x["tM"] == tM_ and x["shape"] == sh and x["norm"] == (norm if sh != "step" else "peak")][0]
            if sh == "step" and norm == "area": continue
            x = i + (j - 0.5) * 0.28 if sh != "step" else i
            mk = "o" if norm == "peak" else "s"
            ax.plot(x, r["model"], "_", color="#191919", ms=14, mew=1.5, zorder=2)
            ax.plot(x, r["floor"], mk, color=COLOR[sh], ms=6.5, mfc=COLOR[sh] if r["stat"] else "white", mew=1.5, zorder=3)
            if not r["stat"]:
                ax.annotate("", xy=(x, r["floor"] / 6), xytext=(x, r["floor"] / 1.3), arrowprops=dict(arrowstyle="->", color=COLOR[sh], lw=1.2))
    ax.set_yscale("log"); ax.set_xticks(range(len(SHAPES))); ax.set_xticklabels([LABEL[s] for s in SHAPES], fontsize=8.5)
    ax.set_title(rf"$t_M={tM_:.0f}$, $\gamma={g}$", fontsize=10, loc="left")
axs[0].set_ylabel(r"floor of $\varepsilon_E$")
from matplotlib.lines import Line2D
h = [Line2D([], [], marker="o", ls="", color="#666666", label="trajectories, same peak"),
     Line2D([], [], marker="s", ls="", color="#666666", label="trajectories, same area"),
     Line2D([], [], marker="o", ls="", color="#666666", mfc="white", label="not stationary (upper bound)"),
     Line2D([], [], marker="_", ls="", color="#191919", ms=12, mew=1.5, label="first-order model")]
fig.legend(handles=h, loc="lower center", ncol=4, fontsize=8)
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig("fig_floors.pdf")

# ---------- Fig. 4: cooling curves, tM = 30, gamma = 0.06
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
for ax, norm in zip(axs, ("peak", "area")):
    for sh in SHAPES:
        E, F, par = load("trajectory_results_tM30", "gamma0.06", norm, sh)
        m = E.mean(0); n = np.arange(len(m)); sel = n >= 1
        ax.loglog(30 * n[sel], m[sel], color=COLOR[sh], lw=1.6, label=LABEL[sh])
    for th in (0.05, 0.01): ax.axhline(th, color="#8a8a8a", lw=0.8, ls="--")
    ax.set_xlabel(r"time $t=n\,t_M$"); ax.set_title("same peak" if norm == "peak" else "same area", fontsize=10, loc="left")
axs[0].set_ylabel(r"$\varepsilon_E$ (mean of 16 trajectories)")
axs[1].legend(fontsize=8, loc="lower left")
fig.tight_layout(); fig.savefig("fig_curves.pdf")
print("sin4 area, int f^2:", area_and_f2("sin4"))
