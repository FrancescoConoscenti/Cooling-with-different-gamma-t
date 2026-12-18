"""Floor vs cooling time for the step and sin^2 pulses (single qubit, XX coupling).

For omega_M uniform on [0, wmax] the averaged map gives cooling and heating probabilities
    C = (1/wmax) int_0^wmax F(wM - |wS|) dwM,   H = (1/wmax) int_0^wmax F(wM + |wS|) dwM,
the floor E = |wS| H/(C+H) (Eq. 18 of the paper) and the relaxation q_n - q* = (1-C-H)^n (q0-q*)
(Eq. 19), whose 1/e time is tau = tM / (-ln(1-C-H)) ~ tM/(C+H).
Step: F is the closed form (C37). sin^2: F from the exact block propagator (P_pulse).
Units: |wS| = 1.
"""
import sys
import numpy as np
from sin2_steady_energy_check import P_pulse

WMAX = 8.0


def F_step(x, g, tM):
    nu = np.sqrt(g ** 2 + x ** 2)
    return g ** 2 / nu ** 2 * np.sin(tM * nu / 2) ** 2


def CH(shape, g, tM, wS=1.0, wmax=WMAX):
    n = int(200 * tM * (wmax + 2 * wS) / 9) + 2001
    d = np.linspace(-wS, wmax + wS, n)
    if shape == "step":
        P = F_step(d, g, tM)
    else:
        P = P_pulse(d, g, tM, nsteps=int(12 * (wmax + wS + g) * tM) + 200)
    mC, mH = d <= wmax - wS, d >= wS
    return np.trapezoid(P[mC], d[mC]) / wmax, np.trapezoid(P[mH], d[mH]) / wmax


if __name__ == "__main__":
    shape = sys.argv[1]
    gs = np.geomspace(0.01, 0.6, 10)
    tMs = np.geomspace(5, 100, 15)
    rows = []
    for g in gs:
        for t in tMs:
            C, H = CH(shape, g, t)
            rows.append((g, t, C, H))
        print(shape, f"gamma_pk={g:.3f} done", flush=True)
    np.save(f"tradeoff_{shape}.npy", np.array(rows))
