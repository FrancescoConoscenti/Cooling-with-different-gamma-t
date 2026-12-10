# Written with Claude Opus 5.5 (claude-opus-5-5), an AI coding agent by Anthropic.
"""Core routines for protocol_comparison.ipynb.

Passive cooling of an open XYZ chain by repeated collisions with auxiliary
qubits, for different time profiles gamma(t) of the coupling pulse.

Conventions (same as Passive_cooling.ipynb):
- Qubit 1 is the leftmost Kronecker factor; qubits 1..Nchain are the system,
  Nchain+1..Nchain+Naux the auxiliaries. Auxiliary i couples to site i.
- sigma_z = diag(1, -1). Haux = sum_i delta_i/2 sigma_z^(aux i), so the
  auxiliary ground state is basis index 1 (sigma_z = -1).
- Hint(t) = gamma(t)/2 * sum_i A(n)_i (x) sigma_x^(aux i), A(n) = n . sigma.
- hbar = 1, energies in units of Jx.

Method: the mean over random schedules of any linear quantity (<Hsys>,
ground-state population) after n collisions is Tr[O Phi^n(rho0)], where Phi is
the collision channel averaged over (delta, n), because the draws are
independent from collision to collision. Phi is estimated by randomized
quasi-Monte Carlo (scrambled Sobol) and stored as a superoperator.

Symmetry used: Pi_z = prod_sites sigma_z commutes with Hsys and maps A(n) to
A(n') with n' = (-nx, -ny, nz). The direction distribution is invariant under
n -> n', so the averaged channel is Pi_z-covariant. The initial state commutes
with Pi_z, hence rho stays block diagonal in the two Pi_z sectors and only the
2 * 32^2 = 2048 dimensional block-diagonal Liouville subspace is needed.
Restricting the sample average to that subspace is exactly the average over
the antithetic pairs (n, n'), i.e. the estimator is symmetrized for free.
"""
import numpy as np
import scipy.linalg
from scipy.stats import qmc

SIGMA_X = np.array([[0, 1], [1, 0]], dtype=complex)
SIGMA_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
SIGMA_Z = np.array([[1, 0], [0, -1]], dtype=complex)


def op_on(op, k, n_qubits):
    """op acting on qubit k (1-indexed) of n_qubits qubits."""
    return np.kron(np.kron(np.eye(2 ** (k - 1)), op), np.eye(2 ** (n_qubits - k)))


def xyz_chain(Nchain, Jx, Jy, Jz, n_qubits):
    """Open XYZ chain on qubits 1..Nchain of an n_qubits register."""
    return sum(J * op_on(s, k, n_qubits) @ op_on(s, k + 1, n_qubits)
               for J, s in ((Jx, SIGMA_X), (Jy, SIGMA_Y), (Jz, SIGMA_Z))
               for k in range(1, Nchain))


def build_model(Nchain, Naux, Jx, Jy, Jz):
    """All fixed operators for a chain of Nchain spins and Naux auxiliaries."""
    L = Nchain + Naux
    ds, da = 2 ** Nchain, 2 ** Naux
    Hsys = xyz_chain(Nchain, Jx, Jy, Jz, Nchain)                    # (ds, ds)
    Hsys_full = np.kron(Hsys, np.eye(da))                           # (ds*da, ds*da)
    assert np.allclose(Hsys_full, xyz_chain(Nchain, Jx, Jy, Jz, L))
    w, v = np.linalg.eigh(Hsys)
    E0 = w[0]
    assert w[1] - w[0] > 1e-6, "ground state degenerate: fidelity definition must be changed"
    psi0 = v[:, 0]
    # Pi_z parity of each system basis state: (-1)^(number of down spins).
    parity = np.array([(-1) ** bin(s).count("1") for s in range(ds)])
    assert np.allclose(Hsys * np.outer(parity, parity), Hsys), "Hsys does not commute with Pi_z"
    assert np.allclose(psi0[parity < 0], 0) or np.allclose(psi0[parity > 0], 0), \
        "ground state has no definite Pi_z parity"
    return dict(
        Nchain=Nchain, Naux=Naux, L=L, ds=ds, da=da,
        Hsys=Hsys, Hsys_full=Hsys_full, E0=E0, psi0=psi0, parity=parity,
        Zaux=[op_on(SIGMA_Z, Nchain + i, L) for i in range(1, Naux + 1)],
        # (sigma_alpha on site i) x (sigma_x on aux i), alpha = x, y, z
        Vterms=[[op_on(s, i, L) @ op_on(SIGMA_X, Nchain + i, L) for s in (SIGMA_X, SIGMA_Y, SIGMA_Z)]
                for i in range(1, Naux + 1)],
        # columns of the full space with the auxiliaries in their ground state |1...1>
        in_cols=np.arange(ds) * da + (da - 1),
    )


# ----------------------------------------------------------------------------
# Pulse shapes
# ----------------------------------------------------------------------------
def pulse_profile(shape, s):
    """gamma(t)/gamma_pk as a function of s = t/tM in [0, 1] (for plotting)."""
    s = np.asarray(s, dtype=float)
    if shape["kind"] == "step":
        return np.ones_like(s)
    if shape["kind"] == "sin2":
        return np.sin(np.pi * s) ** 2
    if shape["kind"] == "ramp":
        r = shape["r"]
        return np.clip(np.minimum(s, 1 - s) / r, 0, 1)
    raise ValueError(f"unknown shape {shape}")


def pulse_area_exact(shape, tM):
    """Integral of gamma(t)/gamma_pk over the collision."""
    if shape["kind"] == "step":
        return tM
    if shape["kind"] == "sin2":
        return tM / 2
    if shape["kind"] == "ramp":
        return tM * (1 - shape["r"])
    raise ValueError(f"unknown shape {shape}")


def pulse_segments(shape, tM, n_smooth, n_ramp):
    """Piecewise-constant approximation of gamma(t)/gamma_pk.

    Returns a list of (f, dt) in time order, f evaluated at the segment
    midpoint (exponential midpoint rule, second order). n_smooth segments for
    the sin^2 pulse, n_ramp segments per linear ramp; plateaus are exact.
    """
    if shape["kind"] == "step":
        segs = [(1.0, tM)]
    elif shape["kind"] == "sin2":
        dt = tM / n_smooth
        segs = [(np.sin(np.pi * (k + 0.5) / n_smooth) ** 2, dt) for k in range(n_smooth)]
    elif shape["kind"] == "ramp":
        r = shape["r"]
        assert 0 < r <= 0.5
        dt = r * tM / n_ramp
        up = [((k + 0.5) / n_ramp, dt) for k in range(n_ramp)]
        plateau = [(1.0, (1 - 2 * r) * tM)] if r < 0.5 else []
        segs = up + plateau + up[::-1]
    else:
        raise ValueError(f"unknown shape {shape}")
    # The midpoint rule integrates sin^2 and linear ramps exactly.
    area = sum(f * dt for f, dt in segs)
    assert abs(area - pulse_area_exact(shape, tM)) < 1e-9 * tM, (shape, area)
    assert abs(sum(dt for _, dt in segs) - tM) < 1e-9 * tM
    return segs


# ----------------------------------------------------------------------------
# Random draws
# ----------------------------------------------------------------------------
def draw_samples(Naux, delta_max, m_log2, seed):
    """Scrambled-Sobol draws of (delta_1..delta_Naux, direction n), 2**m_log2 of them.

    delta_i uniform in [0, delta_max]; n uniform on the sphere (u = cos theta
    uniform in [-1, 1], phi uniform in [0, 2 pi]), as in the notebooks.
    """
    x = qmc.Sobol(d=Naux + 2, scramble=True, seed=seed).random_base2(m_log2)
    delta = delta_max * x[:, :Naux]
    u = 2 * x[:, Naux] - 1
    phi = 2 * np.pi * x[:, Naux + 1]
    st = np.sqrt(1 - u ** 2)
    n = np.column_stack([st * np.cos(phi), st * np.sin(phi), u])
    return delta, n


# ----------------------------------------------------------------------------
# One collision
# ----------------------------------------------------------------------------
def collision_isometries(model, delta, n, gamma_pk, tM, shapes, n_smooth, n_ramp):
    """For one draw (delta, n): Y = U(tM) restricted to aux-ground inputs, per shape.

    Returns {shape name: Y} with Y of shape (ds*da, ds). The Kraus operators of
    the collision + reset channel are K_a = Y.reshape(ds, da, ds)[:, a, :].
    """
    H0 = model["Hsys_full"] + sum(delta[i] / 2 * model["Zaux"][i] for i in range(model["Naux"]))
    V = sum(0.5 * (n[0] * vt[0] + n[1] * vt[1] + n[2] * vt[2]) for vt in model["Vterms"])
    eig_cache = {}   # f -> eigendecomposition of H0 + f*gamma_pk*V (shared by all shapes)
    Y0 = np.eye(H0.shape[0], dtype=complex)[:, model["in_cols"]]
    out = {}
    for name, shape in shapes.items():
        Y = Y0
        for f, dt in pulse_segments(shape, tM, n_smooth, n_ramp):
            key = round(f, 14)
            if key not in eig_cache:
                eig_cache[key] = np.linalg.eigh(H0 + f * gamma_pk * V)
            e, Q = eig_cache[key]
            Y = Q @ (np.exp(-1j * e * dt)[:, None] * (Q.conj().T @ Y))
        out[name] = Y
    return out


# ----------------------------------------------------------------------------
# Superoperator on the Pi_z block-diagonal Liouville subspace
# ----------------------------------------------------------------------------
def liouville_indices(parity):
    """Index bookkeeping for the block-diagonal Liouville subspace.

    Reduced basis: operators |i><j| with parity[i] == parity[j], ordered row-major.
    The 'Choi-like' accumulator T[(i,k),(j,l)] = sum_a K_a[i,k] conj(K_a[j,l]) is
    only needed where parity[i]*parity[k] == parity[j]*parity[l]; the index
    pairs (i,k) are split into the groups q = parity[i]*parity[k] = +1 / -1.
    """
    ds = len(parity)
    I, J = np.nonzero(np.equal.outer(parity, parity))      # reduced basis (row-major)
    q_flat = np.multiply.outer(parity, parity).ravel()      # q of flattened (i,k)
    groups = {+1: np.nonzero(q_flat > 0)[0], -1: np.nonzero(q_flat < 0)[0]}
    pos = np.empty(ds * ds, dtype=np.int64)                 # position of (i,k) inside its group
    for g in groups.values():
        pos[g] = np.arange(len(g))
    return dict(I=I, J=J, groups=groups, pos=pos, q_flat=q_flat, ds=ds)


def accumulate_T(T, Ys, model, lidx):
    """T[q] += sum over the given isometries and over a of Z^T conj(Z)."""
    ds, da = model["ds"], model["da"]
    Z = np.concatenate([Y.reshape(ds, da, ds).transpose(1, 0, 2).reshape(da, ds * ds) for Y in Ys])
    for q, g in lidx["groups"].items():
        Zg = Z[:, g]
        T[q] += Zg.T @ Zg.conj()


def T_to_superop(T, lidx, n_samples):
    """Reduced superoperator S[(i,j),(k,l)] = (1/M) sum K[i,k] conj K[j,l] on the block-diagonal subspace."""
    I, J, pos, q_flat, ds = lidx["I"], lidx["J"], lidx["pos"], lidx["q_flat"], lidx["ds"]
    rows = pos[I[:, None] * ds + I[None, :]]     # position of (i,k)
    cols = pos[J[:, None] * ds + J[None, :]]     # position of (j,l)
    q = q_flat[I[:, None] * ds + I[None, :]]
    S = np.where(q > 0, T[+1][rows, cols], T[-1][rows, cols]) / n_samples
    return S


def check_superop(S, lidx, tol):
    """Trace preservation and Hermiticity preservation of the reduced superoperator."""
    I, J = lidx["I"], lidx["J"]
    diag = I == J
    tr_row = S[diag].sum(axis=0)                 # trace of the image of each basis operator
    assert np.allclose(tr_row, diag.astype(float), atol=tol), \
        f"not trace preserving: {np.max(np.abs(tr_row - diag)):.2e}"
    # Hermiticity preservation: S[(j,i),(l,k)] = conj S[(i,j),(k,l)]
    index = {(i, j): r for r, (i, j) in enumerate(zip(I, J))}
    swap = np.array([index[(j, i)] for i, j in zip(I, J)])
    assert np.allclose(S[np.ix_(swap, swap)], S.conj(), atol=tol), "not Hermiticity preserving"


# ----------------------------------------------------------------------------
# Repeated application of the averaged channel
# ----------------------------------------------------------------------------
def observables_reduced(model, lidx):
    """Linear functionals on the reduced vector: Tr[Hsys rho] and Tr[|psi0><psi0| rho]."""
    I, J = lidx["I"], lidx["J"]
    P = np.outer(model["psi0"], model["psi0"].conj())
    # Tr[O rho] = sum_{ij} O[j,i] rho[i,j]
    return model["Hsys"][J, I], P[J, I]


def rho0_reduced(lidx, ds):
    """Initial system state |0...0> (all spins up, basis index 0), as in the notebooks."""
    r = np.zeros(len(lidx["I"]), dtype=complex)
    r[(lidx["I"] == 0) & (lidx["J"] == 0)] = 1.0
    return r


def errors(vec, h, p, E0):
    """(energy error (<H>-E0)/|E0|, infidelity 1 - F) of a reduced state vector (or a stack)."""
    E = np.real(vec @ h)
    F = np.real(vec @ p)
    return (E - E0) / abs(E0), 1 - F


def steady_state(S, lidx):
    """Fixed point of the reduced channel with unit trace."""
    n = S.shape[0]
    A = S - np.eye(n)
    tr = (lidx["I"] == lidx["J"]).astype(complex)
    A[0] = tr
    b = np.zeros(n, dtype=complex)
    b[0] = 1.0
    x = np.linalg.solve(A, b)
    res = np.linalg.norm(S @ x - x)
    assert res < 1e-9, f"steady state residual {res:.2e}"
    return x


def cooling_run(S, rho0, h, p, E0, n_max, block_log2, thresholds):
    """Apply the averaged channel up to n_max collisions.

    Records every collision for n <= 2**block_log2, then every 2**block_log2
    collisions (blocks computed with S^(2^block_log2) from repeated squaring).
    For each threshold th and error kind, n_reach is the first collision after
    which the error stays <= th at all later recorded points (refined to single
    collisions); None if the error is still > th at n_max.
    """
    B = 2 ** block_log2
    assert n_max % B == 0
    SB = S.copy()
    for _ in range(block_log2):
        SB = SB @ SB
    ns, vecs = [0], [rho0]
    v = rho0
    for n in range(1, B + 1):
        v = S @ v
        ns.append(n)
        vecs.append(v)
    block_start = {B: v}
    for n in range(2 * B, n_max + 1, B):
        v = SB @ v
        ns.append(n)
        vecs.append(v)
        block_start[n] = v
    ns = np.array(ns)
    eE, eF = errors(np.array(vecs), h, p, E0)
    out = dict(n=ns, eE=eE, eF=eF, n_reach={})
    for kind, err in (("E", eE), ("F", eF)):
        for th in thresholds:
            above = np.nonzero(err > th)[0]
            if len(above) and above[-1] == len(ns) - 1:
                out["n_reach"][(kind, th)] = None
                continue
            k = above[-1] if len(above) else -1
            if k < 0:
                out["n_reach"][(kind, th)] = 0
                continue
            n_lo, n_hi = ns[k], ns[k + 1]
            if n_hi - n_lo == 1:
                out["n_reach"][(kind, th)] = int(n_hi)
                continue
            # refine inside the block (n_lo, n_hi] with single collisions
            w = block_start[n_lo]
            n_found = None
            for n in range(n_lo + 1, n_hi + 1):
                w = S @ w
                e = errors(w, h, p, E0)[0 if kind == "E" else 1]
                if e <= th:
                    n_found = n
                    break
            assert n_found is not None, "block refinement inconsistent"
            out["n_reach"][(kind, th)] = n_found
    return out
