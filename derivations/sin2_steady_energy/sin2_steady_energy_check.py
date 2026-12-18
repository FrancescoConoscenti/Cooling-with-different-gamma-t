"""Numerical checks of the steady-state energy of a qubit cooled with a sin^2 coupling pulse.

Single qubit, XX coupling H_SM = gamma(t)/2 sigma_x tau_x, gamma(t) = gpk sin^2(pi t/tM),
meter splitting omega_M uniform on [0, wmax] (Langbehn et al., App. C).
Both invariant blocks are two-level problems H = x/2 sz + gamma(t)/2 sx, so everything
follows from the transition probability F_tM(x) of that problem (P(delta) in this code), computed here by
piecewise-constant exponentials at segment midpoints. hbar = 1, energies in units of |omega_S|.

Produces fig_P.pdf (cooling/heating probability vs meter splitting)
and fig_Egamma.pdf (steady-state energy vs |omega_S| tM, sin^2 vs step).
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import j0
from scipy.integrate import quad

# constants of the large-area asymptote, from the single-endpoint problem (see notes)
KAPPA, R_OSC, PHI_OSC = 1.3754, 0.7220, 2.6305


def P_pulse(delta, gpk, tM, nsteps, shape="sin2"):
    """Exact |<up|U(tM)|down>|^2 for H = delta/2 sz + gamma(t)/2 sx, vectorized in delta."""
    delta = np.atleast_1d(np.asarray(delta, float))
    dt = tM / nsteps
    a = np.zeros_like(delta, dtype=complex)
    b = np.ones_like(delta, dtype=complex)
    for k in range(nsteps):
        g = gpk * (np.sin(np.pi * (k + 0.5) / nsteps) ** 2 if shape == "sin2" else 1.0)
        E = np.sqrt(delta**2 + g**2)
        Es = np.where(E > 0, E, 1.0)
        c, s = np.cos(E * dt / 2), np.sin(E * dt / 2)
        nz, nx = delta / Es, g / Es
        a, b = (c - 1j * s * nz) * a - 1j * s * nx * b, -1j * s * nx * a + (c + 1j * s * nz) * b
    return np.abs(a) ** 2


def P_first_order(delta, gpk, tM):
    """First-order (in gpk) transition probability of the sin^2 pulse, Eq. (P1) of the notes."""
    Om = 2 * np.pi / tM
    return gpk**2 / 4 * np.sin(delta * tM / 2) ** 2 * Om**4 / (delta**2 * (Om**2 - delta**2) ** 2)


def G_num(x):
    """G(x) = tM * int_R P(delta) d delta, at tM = 1, x = gpk tM."""
    D = max(60.0, 8 * (np.pi**2 * x) ** (1 / 3))
    d = np.linspace(0, D, 6000)
    return 2 * np.trapezoid(P_pulse(d, x, 1.0, nsteps=int(12 * max(D, x)) + 200), d)


def G_small(x):
    return 3 * np.pi * x**2 / 16


def G_large(x):
    return KAPPA * (np.pi**2 * x) ** (1 / 3) * (1 + R_OSC * np.cos(x / 2 - PHI_OSC))


def T_first_order(gpk, tM, wS=1.0):
    d = np.linspace(wS, 80 * wS, 800001)
    d = d[np.abs(d - 2 * np.pi / tM) > 1e-9]
    return np.trapezoid(P_first_order(d, gpk, tM), d)


def T_asym(gpk, tM, wS=1.0):
    y = wS * tM
    phase = wS * tM + 3 * gpk**2 * tM / (16 * wS)
    return 2 * np.pi**4 / 5 * gpk**2 / (wS**5 * tM**4) * (1 + 5 * np.sin(phase) / y)


def E_exact_map(gpk, tM, wS=1.0, wmax=8.0):
    """|omega_S| H/(C+H) from the exact averaged populations, uniform omega_M on [0, wmax]."""
    d = np.linspace(-wS, wmax + wS, int(300 * tM) + 1)
    P = P_pulse(d, gpk, tM, nsteps=int(12 * (wmax + wS) * tM) + 200)
    mC, mH = d <= wmax - wS, d >= wS
    C = np.trapezoid(P[mC], d[mC]) / wmax
    H = np.trapezoid(P[mH], d[mH]) / wmax
    return wS * H / (C + H)


def E_rect_eq20(g, tM):
    return g / (np.pi * quad(j0, 0, g * tM, limit=400)[0])


C1, C2, C3, GREY = "#257de0", "#f47230", "#00b894", "#666666"


def fig_G():
    """Fig. 1: universal cooling area G(x)."""
    xs = np.unique(np.concatenate([np.geomspace(0.1, 8, 40), np.linspace(8, 300, 300)]))
    G = np.array([G_num(x) for x in xs])
    rect = np.array([np.pi / 2 * x * quad(j0, 0, x, limit=400)[0] for x in xs])
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.loglog(xs, G, color=C1, lw=2, label=r"$\sin^2$ pulse, exact")
    ax.loglog(xs[xs < 3], G_small(xs[xs < 3]), color=GREY, lw=1.2, ls="--", label=r"$3\pi \xi^2/16$")
    xl = xs[xs > 15]
    ax.loglog(xl, G_large(xl), color=C2, lw=1.2, ls=":", label=r"large-$\xi$ asymptote")
    ax.loglog(xs, rect, color=C3, lw=2, label=r"rectangular, $(\pi/2)\,\xi\,\mathcal{J}(\xi)$")
    ax.set_xlabel(r"$\xi=\gamma_{\rm pk}t_M$  (rectangular: $\gamma t_M$)")
    ax.set_ylabel(r"$G(\xi)=t_M\int dx\,F_{t_M}(x)$")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig("fig_G.pdf"); fig.savefig("fig_G.png", dpi=180)


def fig_E():
    """Fig. 2: steady-state energy vs tM, exact averaged map vs formulas."""
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 4.0), sharey=True)
    for ax, gpk in zip(axs, [0.1, 0.3]):
        tMs = np.geomspace(8, 120, 50)
        E_formula = np.array([T_first_order(gpk, t) / (G_num(gpk * t) / t) for t in tMs])
        E_as_small = T_asym(gpk, tMs) / (G_small(gpk * tMs) / tMs)
        E_as_large = T_asym(gpk, tMs) / (G_large(gpk * tMs) / tMs)
        tm_pts = np.array([10, 15, 20, 30, 45, 60])
        E_pts = np.array([E_exact_map(gpk, t) for t in tm_pts])
        ax.loglog(tMs, [E_rect_eq20(gpk, t) for t in tMs], color=C3, lw=2, label="rectangular, Eq. (20), same peak")
        ax.loglog(tMs, [E_rect_eq20(gpk / 2, t) for t in tMs], color=C3, lw=1.2, ls="--", label="rectangular, same area")
        ax.loglog(tMs, E_formula, color=C1, lw=2, label=r"$\sin^2$: $T/(2I)$ with exact $G$")
        x = gpk * tMs
        ax.loglog(tMs[x < 1.5], E_as_small[x < 1.5], color=GREY, lw=1.2, ls="--", label=r"$\sin^2$: small-$\xi$ closed form")
        ax.loglog(tMs[x > 6], E_as_large[x > 6], color=C2, lw=1.2, ls=":", label=r"$\sin^2$: large-$\xi$ closed form")
        ax.plot(tm_pts, E_pts, "o", ms=5, mfc="white", mec=C1, mew=1.5, label=r"$\sin^2$: exact averaged map")
        ax.set_title(rf"$\gamma_{{\rm pk}}=${gpk}$\,|\omega_S|$", fontsize=10)
        ax.set_xlabel(r"$|\omega_S|\,t_M$")
    axs[0].set_ylabel(r"$E_{S,\infty}/|\omega_S|$")
    h, l = axs[1].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8, loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, 0.17, 1, 1)); fig.savefig("fig_E.pdf"); fig.savefig("fig_E.png", dpi=180)
    print("exact-map points:", dict(zip(tm_pts.tolist(), E_pts.tolist())))


def fig_P(gpk=0.1, tM=20.0, wS=1.0):
    """Fig.: cooling and heating probability per collision vs meter splitting, sin^2 and step."""
    wM = np.linspace(0.0, 4.0, 4001) * wS
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    out = {}
    for ax, shape, title in zip(axs, ("step", "sin2"), ("step", r"$\sin^2$")):
        nst = int(12 * 5 * tM) + 200
        Pc = P_pulse(wM - wS, gpk, tM, nsteps=nst, shape=shape)
        Ph = P_pulse(wM + wS, gpk, tM, nsteps=nst, shape=shape)
        ax.semilogy(wM / wS, Pc, color=C1, lw=1.5, label=r"$P_{\rm cool}=F_{t_M}(\omega_{\rm M}-|\omega_{\rm S}|)$")
        ax.semilogy(wM / wS, Ph, color=C2, lw=1.5, label=r"$P_{\rm heat}=F_{t_M}(\omega_{\rm M}+|\omega_{\rm S}|)$")
        Ac, Ah = np.trapezoid(Pc, wM) / wS, np.trapezoid(Ph, wM) / wS
        ax.text(0.97, 0.96, f"cooling area {Ac:.3f}\nheating area {Ah:.1e}\nratio {Ac/Ah:.0f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=8,
                bbox=dict(facecolor="white", edgecolor="#c2c2c2", boxstyle="round,pad=0.3"))
        ax.set_ylim(1e-12, 2); ax.set_xlim(0, 4)
        ax.set_title(title + rf", $\gamma_{{\rm pk}}={gpk}|\omega_{{\rm S}}|$, $|\omega_{{\rm S}}|t_M={tM:.0f}$", fontsize=9.5, loc="left")
        ax.set_xlabel(r"$\omega_{\rm M}/|\omega_{\rm S}|$")
        out[shape] = (np.trapezoid(Pc, wM), np.trapezoid(Ph, wM))
    axs[0].set_ylabel("probability per collision")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8, loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig("fig_P.pdf"); fig.savefig("fig_P.png", dpi=180)
    print("areas (cool, heat) on [0, 4|wS|]:", out)


def fig_Egamma(wS=1.0):
    """Fig.: steady energy vs |wS| tM for several peak couplings, sin^2 vs step."""
    gammas = (0.03, 0.1, 0.3); cols = (C1, C2, C3)
    tMs = np.geomspace(8, 150, 45)
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for g, c in zip(gammas, cols):
        Es = np.array([T_first_order(g, t) / (G_num(g * t) / t) for t in tMs])
        Er = np.array([E_rect_eq20(g, t) for t in tMs])
        ax.loglog(tMs, Er, color=c, lw=1.4, ls="--")
        ax.loglog(tMs, Es, color=c, lw=1.8, label=rf"$\gamma_{{\rm pk}}={g}\,|\omega_{{\rm S}}|$")
        tm_pts = np.array([10, 15, 20, 30, 45, 60])
        E_pts = np.array([E_exact_map(g, t) for t in tm_pts])
        print(f"gamma={g}: exact map", dict(zip(tm_pts.tolist(), E_pts.tolist())))
        ax.plot(tm_pts, E_pts, "D", color=c, ms=4.5, zorder=4)
        for xi, mk in ((1.0, "o"), (np.pi, "s")):
            t = xi / g
            if tMs[0] <= t <= tMs[-1]:
                ax.plot(t, np.interp(np.log(t), np.log(tMs), Es), mk, color=c, ms=5, mfc="white", mew=1.3)
                ax.plot(t, E_rect_eq20(g, t), mk, color=c, ms=5, mfc="white", mew=1.3)
    from matplotlib.lines import Line2D
    extra = [Line2D([], [], color="#666666", lw=1.8, label=r"$\sin^2$, $t_M T/G(\xi)$"),
             Line2D([], [], color="#666666", lw=1.4, ls="--", label="step, Eq. (20) of Ref. [1]"),
             Line2D([], [], marker="o", ls="", color="#666666", mfc="white", label=r"$\xi=1$"),
             Line2D([], [], marker="s", ls="", color="#666666", mfc="white", label=r"$\xi=\pi$"),
             Line2D([], [], marker="D", ls="", color="#666666", ms=4.5, label=r"$\sin^2$, exact averaged map")]
    h, l = ax.get_legend_handles_labels()
    ax.legend(h + extra, l + [e.get_label() for e in extra], frameon=False, fontsize=8, loc="lower left", ncol=2)
    ax.set_xlabel(r"$|\omega_{\rm S}|\,t_M$"); ax.set_ylabel(r"$E_{\rm S,\infty}/|\omega_{\rm S}|$")
    fig.tight_layout(); fig.savefig("fig_Egamma.pdf"); fig.savefig("fig_Egamma.png", dpi=180)


if __name__ == "__main__":
    import sys
    which = sys.argv[1] if len(sys.argv) > 1 else "all"   # "G", "E" or "all"
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    if which == "G":            # older figure, no longer used in main.tex
        fig_G()
    if which == "E":            # older figure, no longer used in main.tex
        fig_E()
    if which in ("P", "all"):
        fig_P()
    if which in ("Eg", "all"):
        fig_Egamma()
