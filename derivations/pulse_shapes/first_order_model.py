"""First-order (golden-rule-like) model of passive cooling for different pulse shapes.

N = 4 open XYZ chain (Jx, Jy, Jz) = (1, 1.2, 0.7), one auxiliary on site 1, coupling
gamma(t)/2 (n . sigma_1) (x) sigma_x^aux, n isotropic, delta ~ U[0, delta_max].
To first order in gamma, one collision moves population a -> b with probability
    P_ab(delta) = |<b|A|a>|^2 |g(w)|^2 / 4,  w = E_b - E_a + delta,  g(w) = int_0^tM gamma(t) e^{iwt} dt.
Averaging over delta and over isotropic n gives a classical rate matrix; its fixed point is the
first-order (secular) estimate of the floor. Coherences between levels are neglected.
"""
import numpy as np

SX = np.array([[0, 1], [1, 0]], complex); SY = np.array([[0, -1j], [1j, 0]]); SZ = np.diag([1.0 + 0j, -1])


def op(o, k, n):
    return np.kron(np.kron(np.eye(2 ** k), o), np.eye(2 ** (n - k - 1)))


def chain(N=4, J=(1.0, 1.2, 0.7)):
    H = sum(Jv * op(s, k, N) @ op(s, k + 1, N) for Jv, s in zip(J, (SX, SY, SZ)) for k in range(N - 1))
    E, Vec = np.linalg.eigh(H)
    # isotropic average of |<b| n.sigma_1 |a>|^2 = (1/3) sum_alpha |<b|sigma_1^alpha|a>|^2
    M = sum(np.abs(Vec.conj().T @ op(s, 0, N) @ Vec) ** 2 for s in (SX, SY, SZ)) / 3
    return E, M


# pulse shapes f(s), s = t/tM, as cosine sums or trapezoids
COS = {"step": None, "sin2": (0.5, 0.5, 0.0), "blackman": (0.42, 0.5, 0.08), "sin4": (0.375, 0.5, 0.125)}


def g_abs2(w, shape, gpk, tM):
    """|g(w)|^2 for g(w) = int_0^tM gamma(t) e^{iwt} dt (closed forms)."""
    w = np.asarray(w, float)
    if shape == "step":
        return gpk ** 2 * 4 * np.sin(w * tM / 2) ** 2 / w ** 2
    if shape.startswith("ramp"):
        r = float(shape[4:]) / 100
        tau, L = r * tM, (1 - r) * tM          # box of length L convolved with unit-area box of length tau
        return gpk ** 2 * 4 * np.sin(w * L / 2) ** 2 / w ** 2 * np.sinc(w * tau / (2 * np.pi)) ** 2
    a0, a1, a2 = COS[shape]
    Om = 2 * np.pi / tM
    br = a0 / w - a1 * w / (w ** 2 - Om ** 2) + a2 * w / (w ** 2 - 4 * Om ** 2)
    return gpk ** 2 * 4 * np.sin(w * tM / 2) ** 2 * br ** 2


def area_and_f2(shape):
    s = (np.arange(200000) + 0.5) / 200000
    if shape == "step": f = np.ones_like(s)
    elif shape.startswith("ramp"):
        r = float(shape[4:]) / 100; f = np.clip(np.minimum(s, 1 - s) / r, 0, 1)
    else:
        a0, a1, a2 = COS[shape]; f = a0 - a1 * np.cos(2 * np.pi * s) + a2 * np.cos(4 * np.pi * s)
    return f.mean(), (f ** 2).mean()


def rates(E, M, shape, gpk, tM, dmax=10.0, nd=4000):
    """W[b, a]: mean probability per collision for a -> b (delta- and direction-averaged), first order."""
    d = (np.arange(nd) + 0.5) * dmax / nd
    n = len(E); W = np.zeros((n, n))
    for a in range(n):
        for b in range(n):
            if a == b or M[b, a] < 1e-14: continue
            w = E[b] - E[a] + d
            w = np.where(np.abs(w) < 1e-9, 1e-9, w)
            W[b, a] = M[b, a] / 4 * g_abs2(w, shape, gpk, tM).mean()
    return W


def floor(E, W):
    n = len(E)
    G = W - np.diag(W.sum(0))
    A = np.vstack([G, np.ones(n)]); rhs = np.zeros(n + 1); rhs[-1] = 1
    p = np.linalg.lstsq(A, rhs, rcond=None)[0]
    E0 = E[0]
    return (p @ (E - E0)) / abs(E0), 1 - p[0], p


if __name__ == "__main__":
    E, M = chain()
    print("E0, gap, W:", E[0], E[1] - E[0], E[-1] - E[0])
    for tM, gs in ((20, 0.04), (30, 0.03)):
        print(f"--- tM={tM}, gamma={gs}")
        for shape in ("step", "ramp5", "ramp10", "sin2", "blackman", "sin4"):
            ar, f2 = area_and_f2(shape)
            for norm, gpk in (("peak", gs), ("area", gs / ar)):
                W = rates(E, M, shape, gpk, tM)
                eE, iF, p = floor(E, W)
                heat0 = W[1:, 0].sum()
                print(f"{shape:9s} {norm:4s} gpk={gpk:.4f}  heat_from_gs={heat0:.3e}  floor eE={eE:.3e}  1-F={iF:.3e}")
