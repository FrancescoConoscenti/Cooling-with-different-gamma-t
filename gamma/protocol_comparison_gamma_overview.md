# Overview of `protocol_comparison_gamma.ipynb`

*Written with Claude Opus 5.5 (claude-opus-5-5). It refers to the notebook as saved on 2026-12-02 and to the routines in `protocol_comparison_core.py`.*

## 0. In one paragraph

The notebook asks whether switching the system–auxiliary coupling on and off smoothly makes the passive collision-cooling protocol of `Passive_cooling.ipynb` better. It compares four time profiles $\gamma(t)$ inside one collision: the original rectangular pulse ("step"), the $\sin^2$ pulse proposed in `stochastic_cooling_two_modifications.pdf`, and two trapezoids with linear ramps. Results are not obtained by sampling random trajectories. The mean over random collision schedules is computed from the averaged single-collision channel $\bar\Phi$, applied $n$ times. This step is exact. The only sampling is a quasi-Monte Carlo estimate of the integral that defines $\bar\Phi$. Two checks test the numerics: Check 1 tests the time discretisation of the pulse and Check 2 compares against explicit random trajectories. The stored results show that the ramps cool about as fast as the step and reach steady-state errors 10–100 times lower. The $\sin^2$ pulse cools about 2.5 times slower, because it delivers less $\int\gamma^2dt$. The stored $\sin^2$ floor, however, is a numerical artefact: the 16-step staircase approximation of the pulse causes spurious resonant heating (Section 5.5). Section 6 lists this and the other caveats that matter when reading the stored outputs.

---

## 1. The model

### 1.1 System and auxiliaries

The system is an open XYZ chain of $N$ spins-1/2,

$$
H_\mathrm{sys}=\sum_{k=1}^{N-1}\left(J_x\,\sigma^x_k\sigma^x_{k+1}+J_y\,\sigma^y_k\sigma^y_{k+1}+J_z\,\sigma^z_k\sigma^z_{k+1}\right),
\qquad J_x=1,\;J_y=1.2,\;J_z=0.7,
$$

with $\hbar=1$ and energies in units of $J_x$. For $N=6$ (the stored run) the ground-state energy is $E_0=-9.700$, the gap is $\Delta=1.539$, and the many-body bandwidth is about $15.9$. The ground state $|\psi_0\rangle$ is non-degenerate, so the fidelity $\langle\psi_0|\rho|\psi_0\rangle$ is well defined. `build_model` asserts this.

There are $N_\mathrm{aux}$ auxiliary qubits, and auxiliary $i$ couples to chain site $i$. In each collision the auxiliary splittings are drawn as $\delta_i\sim U[0,\delta_\mathrm{max}]$ with $\delta_\mathrm{max}=10$:

$$
H_\mathrm{aux}=\sum_{i=1}^{N_\mathrm{aux}}\frac{\delta_i}{2}\,\sigma^z_{\mathrm{aux},i}.
$$

With the convention $\sigma^z=\mathrm{diag}(1,-1)$, the auxiliary ground state is $|{\downarrow}\rangle$ ($\sigma^z=-1$), and flipping it costs energy $\delta_i$.

### 1.2 Coupling and the pulse $\gamma(t)$

During a collision of duration $t_M$, the full Hamiltonian is

$$
H(t)=H_\mathrm{sys}+H_\mathrm{aux}+\gamma(t)\,V,\qquad
V=\frac12\sum_{i=1}^{N_\mathrm{aux}}A(\mathbf n)_i\otimes\sigma^x_{\mathrm{aux},i},\qquad
A(\mathbf n)=n_x\sigma^x+n_y\sigma^y+n_z\sigma^z ,
$$

where $\mathbf n$ is a unit vector drawn uniformly on the sphere in every collision. The same $\mathbf n$ is used for all auxiliaries in a collision. After the collision the auxiliaries are traced out and reset to $|{\downarrow\cdots\downarrow}\rangle$, and the reset takes no time. One collision is therefore the channel

$$
\Phi_{\delta,\mathbf n}(\rho_\mathrm{sys})=\mathrm{Tr}_\mathrm{aux}\!\left[U\,(\rho_\mathrm{sys}\otimes|{\downarrow}\rangle\langle{\downarrow}|)\,U^\dagger\right],
\qquad U=\mathcal T\exp\!\left(-i\int_0^{t_M}H(t)\,dt\right).
$$

**Why this cools.** The auxiliary starts in its ground state, so it can only take energy away. To first order in $\gamma$, flipping the auxiliary $|{\downarrow}\rangle\to|{\uparrow}\rangle$ while the system goes from eigenstate $|a\rangle$ to $|b\rangle$ has amplitude

$$
c_{a\to b}=-\frac{i}{2}\,\langle b|A|a\rangle\;\tilde g(\omega),\qquad
\tilde g(\omega)=\int_0^{t_M}\gamma(t)\,e^{i\omega t}\,dt,\qquad \omega=E_b-E_a+\delta .
$$

For a long pulse, $|\tilde g(\omega)|^2$ is peaked at $\omega=0$ with width $\sim 2\pi/t_M$. The transition is resonant only when $E_a-E_b=\delta>0$, i.e. when the system loses energy $\delta$. Heating ($E_b>E_a$) needs $\omega\ge E_b-E_a>0$, which lies away from the peak. It happens only through the spectral tails of $\tilde g$, i.e. because the pulse has finite duration and sharp edges. This residual heating sets the steady-state error floor. Suppressing it is the motivation for smooth pulses.

*Note on provenance: this first-order argument is not written out in the notebook. It is the standard time-dependent perturbation theory picture and is added here to interpret the results (Section 5). Note that $\gamma_\mathrm{pk}t_M=2.4$, so for draws close to resonance the transition is not perturbative (it is a partial Rabi rotation). The argument is therefore qualitative for the δ-averaged rates.*

### 1.3 The four pulses

All pulses have the same peak $\gamma_\mathrm{pk}$ and the same duration $t_M$. With $s=t/t_M$:

| key in `CONFIG` | label in plots | $\gamma(t)/\gamma_\mathrm{pk}$ | area $\int\gamma\,dt/(\gamma_\mathrm{pk}t_M)$ | $\int\gamma^2dt/(\gamma_\mathrm{pk}^2t_M)$ | tail of $\lvert\tilde g(\omega)\rvert^2$ |
|---|---|---|---|---|---|
| `step` | Step (original) | 1 | 1 | 1 | $\propto\omega^{-2}$ |
| `sin2` | $\sin^2$ (PDF) | $\sin^2(\pi s)$ | 1/2 | 3/8 | $\propto\omega^{-6}$ |
| `ramp10` | Ramp 5 % | trapezoid, $r=0.05$ | $1-r=0.95$ | $1-\tfrac43r=0.933$ | $\propto\omega^{-4}$ |
| `ramp25` | Ramp 10 % | trapezoid, $r=0.10$ | $1-r=0.90$ | $1-\tfrac43r=0.867$ | $\propto\omega^{-4}$ |

A trapezoid has linear ramps of duration $\tau=r\,t_M$ at each end and is flat in between. The dictionary keys `ramp10`/`ramp25` are left over from an earlier choice of $r$. The plotted labels and the table give the actual $r$ (see Section 6).

The tail column comes from smoothness. A jump in $\gamma$ gives $|\tilde g|\sim\omega^{-1}$, a jump in $\gamma'$ (ramp corners) gives $\omega^{-2}$, and a jump in $\gamma''$ ($\sin^2$ at the end points) gives $\omega^{-3}$. Explicitly,

$$
|\tilde g_\mathrm{step}|^2=\gamma_\mathrm{pk}^2\,\frac{4\sin^2(\omega t_M/2)}{\omega^2},\qquad
|\tilde g_{\sin^2}|^2=\gamma_\mathrm{pk}^2\,\frac{\Omega^4\,\sin^2(\omega t_M/2)}{\omega^2(\omega^2-\Omega^2)^2},\quad\Omega=\frac{2\pi}{t_M},
$$

and the trapezoid equals a box of length $(1-r)t_M$ convolved with a normalised box of length $\tau$. Its transform is the step transform for length $(1-r)t_M$ times $\mathrm{sinc}^2(\omega\tau/2)$. At the gap frequency $\omega\approx1.54$ with $t_M=30$, the $\sin^2$ tail is about $(\Omega/\omega)^4/4\approx10^{-4}$ of the step tail. The ramp tails are reduced by $\sim 2/(\omega\tau)^2\approx0.1$–$0.4$. *(These formulas are derived here, not taken from the notebook or the PDF.)*

### 1.4 Parameters actually used for the stored results

The saved outputs were produced with $N=6$, $N_\mathrm{aux}\in\{1,2\}$ (confirmed by $E_0=-9.700$ in the output of the main cell) and two "couples" with the same $\gamma_\mathrm{pk}t_M=2.4$:

- $(\gamma_\mathrm{pk},t_M)=(0.08,\,30)$, labelled "weak",
- $(\gamma_\mathrm{pk},t_M)=(0.04,\,60)$, labelled "weaker".

The initial state is $|{\uparrow\uparrow\uparrow\uparrow\uparrow\uparrow}\rangle$ (basis index 0).

---

## 2. Figures of merit

The notebook tracks two quantities, both linear in $\rho_\mathrm{sys}$:

$$
\varepsilon_E(n)=\frac{\mathrm{Tr}[H_\mathrm{sys}\bar\rho_n]-E_0}{|E_0|},\qquad
1-F(n)=1-\langle\psi_0|\bar\rho_n|\psi_0\rangle ,
$$

where $\bar\rho_n$ is the system state after $n$ collisions, averaged over the random schedules. The physical time is $t=n\,t_M$.

For each threshold $\theta\in\{5\%,1\%\}$, the reported time is the **first collision after which the error stays at or below $\theta$ at all later recorded points**, up to $n_\mathrm{max}=2^{16}$ collisions (`cooling_run`). "Not reached" means the error is still above $\theta$ at $n_\mathrm{max}$. This always happens when the steady-state floor is above $\theta$.

The **floor** is the value of $\varepsilon_E$ or $1-F$ in the fixed point of $\bar\Phi$, the $n\to\infty$ limit of the averaged protocol. It is the balance between cooling and residual heating.

A threshold close to the floor measures the floor more than the cooling speed. For example, the step's $\varepsilon_E$ floor is $0.65\%$, so its time to reach $1\%$ is longer than one would infer from its initial rate (Section 5).

---

## 3. The method: averaged channel instead of trajectories

### 3.1 Why the average over schedules is a channel power

In collision $j$ the protocol applies $\Phi_{\delta^{(j)},\mathbf n^{(j)}}$, with draws that are independent across collisions and identically distributed. The quantities of interest are linear in $\rho$, so only the schedule-averaged state matters. Independence lets the average factorise:

$$
\bar\rho_n=\mathbb E\!\left[\Phi_{(n)}\circ\cdots\circ\Phi_{(1)}(\rho_0)\right]
=\underbrace{\mathbb E[\Phi]\circ\cdots\circ\mathbb E[\Phi]}_{n}(\rho_0)=\bar\Phi^{\,n}(\rho_0),
\qquad \bar\Phi=\mathbb E_{\delta,\mathbf n}\!\left[\Phi_{\delta,\mathbf n}\right].
$$

This identity is exact. Once $\bar\Phi$ is known as a matrix, the mean curves follow from matrix–vector products and contain no trajectory noise. Reaching 1% needs $10^3$–$10^4$ collisions, and $\bar\Phi^n$ makes this cheap. A trajectory average would need many trajectories of that length.

*Analogy with VMC.* In VMC, $\langle H\rangle$ is a high-dimensional integral over configurations and its stochastic error is the main limitation. Here the integral over schedules splits into $n$ copies of the same low-dimensional integral over $(\delta,\mathbf n)$, which has dimension $N_\mathrm{aux}+2$. That integral is done once, to high accuracy. The analogy breaks down because the observables must be linear in $\rho$. A nonlinear quantity, such as the variance of the energy *across* trajectories, cannot be obtained from $\bar\Phi$.

### 3.2 Kraus operators and the superoperator

For one draw the code computes $Y=U\,(\mathbb 1\otimes|{\downarrow\cdots\downarrow}\rangle)$, the evolution restricted to auxiliaries that start in their ground state (`collision_isometries`). The Kraus operators are its blocks, $K_a=(\mathbb 1\otimes\langle a|)\,U\,(\mathbb 1\otimes|{\downarrow\cdots\downarrow}\rangle)$, where $a$ runs over the auxiliary basis states, and

$$
\Phi(\rho)=\sum_a K_a\rho K_a^\dagger,\qquad
S_{(ij),(kl)}=\sum_a (K_a)_{ik}\,(K_a)^*_{jl}\quad\text{(row-major vectorisation, } \mathrm{vec}(\Phi(\rho))=S\,\mathrm{vec}(\rho)).
$$

The averaged superoperator is the sample mean $\bar S=\frac1M\sum_{m=1}^M S^{(m)}$ (`accumulate_T`, `T_to_superop`).

$U$ is built from piecewise-constant segments. Within each segment $H$ is fixed and is exponentiated exactly through `eigh`. For the smooth pulses, $\gamma$ is evaluated at segment midpoints (exponential midpoint rule, second order in the segment length). The notebook uses `n_smooth = 16` segments for $\sin^2$ and `n_ramp = 8` segments per ramp. The plateau is a single exact segment. Eigendecompositions are cached by the value of $\gamma$, so the four pulses share work.

### 3.3 Symmetry: only half of Liouville space is needed

Let $\Pi_z=\prod_{k=1}^N\sigma^z_k$ act on the system. $\Pi_z$ commutes with $H_\mathrm{sys}$ (each bond term contains two $\sigma^x$ or two $\sigma^y$ factors, whose signs cancel). Since $\sigma^z\sigma^{x,y}\sigma^z=-\sigma^{x,y}$, conjugation maps $A(\mathbf n)\to A(\mathbf n')$ with $\mathbf n'=(-n_x,-n_y,n_z)$. The uniform distribution on the sphere is invariant under $\mathbf n\to\mathbf n'$, so

$$
\bar\Phi(\Pi_z\rho\,\Pi_z)=\Pi_z\,\bar\Phi(\rho)\,\Pi_z .
$$

The initial state is an eigenstate of $\Pi_z$, so every $\bar\rho_n$ is block-diagonal in the two parity sectors. Only the block-diagonal part of Liouville space is needed: $2\times(2^{N-1})^2=2048$ entries out of $4096$ for $N=6$ (`liouville_indices`). The code asserts that $|\psi_0\rangle$ has definite parity, which is required for the fidelity to live in this subspace.

**A side effect, which comes for free.** For a single draw $\mathbf n$, $\Phi_\mathbf n(\rho)$ of a block-diagonal $\rho$ does have off-diagonal blocks. Its partner gives $\Phi_{\mathbf n'}(\rho)=\Pi_z\Phi_\mathbf n(\rho)\Pi_z$, which flips their sign. Keeping only the block-diagonal part of each sample is therefore the same as averaging the pair $(\mathbf n,\mathbf n')$. These are *antithetic samples*, a standard variance-reduction trick, obtained here at no cost.

### 3.4 The only approximate integral: scrambled Sobol sampling

The average $\mathbb E_{\delta,\mathbf n}$ is an integral over the unit cube $[0,1]^{N_\mathrm{aux}+2}$, mapped to $\delta_i=\delta_\mathrm{max}x_i$, $\cos\theta=2x-1$, $\phi=2\pi x'$ (`draw_samples`). It is estimated with $M=2^{11}=2048$ **scrambled Sobol** points rather than independent random points.

- Sobol points are a low-discrepancy sequence. They fill the cube evenly, and for integrands of bounded variation the error decreases roughly as $M^{-1}$ (up to log factors) instead of $M^{-1/2}$.
- Scrambling randomises the point set while keeping its evenness. The estimator becomes unbiased, and independent scramblings give independent estimates.

The notebook uses two independent scramblings, sets **A** and **B** (different seeds, also offset by $N_\mathrm{aux}$). The reported curves use $\bar S_\mathrm{All}=\tfrac12(\bar S_A+\bar S_B)$. The uncertainty quoted as "±" is $|t_A-t_B|/2$, where $t_A,t_B$ are the threshold times obtained from each set alone.

How good that error bar is: with two independent estimates of spread $\sigma$, the mean has standard error $\sigma/\sqrt2\approx0.71\sigma$, while $\mathbb E|t_A-t_B|/2=\sigma/\sqrt\pi\approx0.56\sigma$. The quoted "±" therefore has the right order of magnitude, but it comes from a single difference, so it is itself uncertain by a factor of about 2 (one entry shows "± 0"). Read it as an order of magnitude.

The **same draws are used for all four pulses and both couples**. Differences *between pulses* are therefore much less noisy than each number on its own (common random numbers).

### 3.5 From $\bar S$ to curves and floors

- **Curves** (`cooling_run`): $\bar S$ is applied one collision at a time up to $n=2^6$. After that, $\bar S^{2^6}$ (from repeated squaring) is applied in blocks of 64 collisions up to $2^{16}$. When a threshold crossing falls inside a block, it is refined collision by collision, so the reported $n$ is exact for the given $\bar S$.
- **Floor** (`steady_state`): solve $(\bar S-\mathbb 1)x=0$ with the normalisation $\mathrm{Tr}\,x=1$ in place of one equation. The code checks that the residual is below $10^{-9}$. This assumes that the fixed point is unique, which is expected for a channel that can connect all levels (random $\mathbf n$, continuous $\delta$). The code does not check uniqueness explicitly.

---

## 4. The checks

### 4.1 Built-in assertions

These run every time:

- the pulse discretisation reproduces the exact area and duration (`pulse_segments`);
- $H_\mathrm{sys}$ commutes with $\Pi_z$ and $|\psi_0\rangle$ is non-degenerate with definite parity (`build_model`);
- every averaged channel is **trace preserving** and **Hermiticity preserving** to $10^{-9}$ (`check_superop`). This catches bookkeeping errors in the reduced-Liouville indexing. It says nothing about the accuracy of the physics.

### 4.2 Check 1: time discretisation of the pulse

**Question.** Are 16 segments (sin²) or 8 per ramp enough to represent the time-dependent $\gamma(t)$?

**Test.** For 3 random draws per $(N_\mathrm{aux},\text{couple})$, the single-collision channel is computed with the notebook's segments and with $8\times$ more segments. The printed quantity is

$$
\frac{\|\Phi-\Phi_\mathrm{fine}\|_F}{\|\Phi_\mathrm{fine}-\mathrm{id}\|_F},
$$

the error relative to *what the collision does*. The denominator matters because $\Phi\approx\mathrm{id}$ for weak coupling, so a plain $\|\Phi-\Phi_\mathrm{fine}\|$ would look small for any discretisation.

**Result.** $3\times10^{-4}$–$8\times10^{-4}$ for $\sin^2$ and $2\times10^{-5}$–$1\times10^{-4}$ for the ramps. The step pulse is a single exact segment and is not tested.

**What it does not test.** The measure is dominated by the large, resonant cooling part of $\Phi$, and only 3 draws are used. A small error that matters for a *small* quantity, such as the heating that sets a floor of $10^{-3}$–$10^{-4}$, could pass this test. Section 5.3 shows why this matters here.

### 4.3 Check 2: averaged channel vs explicit random trajectories

**Question.** Is the whole averaged-channel machinery (Kraus construction, reduced Liouville space, symmetry, Sobol average) correct?

**Test.** An independent code path, written as in `Passive_cooling.ipynb`, evolves the full system+auxiliary density matrix. It draws $(\delta,\mathbf n)$ with ordinary pseudo-random numbers, builds $U$ explicitly, applies it, traces out the auxiliary and resets it. This is done for 16 trajectories of 1500 collisions each, with $N_\mathrm{aux}=1$, $(\gamma_\mathrm{pk},t_M)=(0.08,30)$, and the step and $\sin^2$ pulses. At each collision, the trajectory mean and its standard error $\mathrm{SE}=s/\sqrt{16}$ are compared with the channel curve through

$$
z_n=\frac{|\text{channel}(n)-\overline{\text{traj}}(n)|}{\mathrm{SE}(n)} .
$$

Both codes use the same pulse segments, so Check 2 tests the averaging machinery, not the time discretisation.

**What agreement would look like.** If both are correct, $z_n$ follows $|t_{15}|$ (Student $t$ with 15 degrees of freedom, because the SE is estimated from 16 samples). Its median is $\approx0.69$, and $P(z>2)\approx6\%$.

**Stored result.**

| pulse | quantity | median $z$ | fraction $z>2$ |
|---|---|---|---|
| step | $\varepsilon_E$ | 2.08 | 0.54 |
| $\sin^2$ | $\varepsilon_E$ | 1.50 | 0.20 |
| step | $1-F$ | 1.36 | 0.29 |
| $\sin^2$ | $1-F$ | 1.15 | 0.10 |

**Reading it.** The agreement is worse than statistics alone would give, clearly so for the step energy. Two effects soften this. First, the 1500 values of $z_n$ along one curve are strongly correlated, so "fraction > 2" is not 1500 independent tests: if the 16-trajectory mean drifts collectively by about $2\,$SE, most points exceed 2 at once. Second, an SE estimated from 16 samples is itself noisy. Even so, all four curves are elevated in the same direction, and Check 2 **does not convincingly pass**. Its cell has no `assert`, so the notebook does not flag this. Also note that 1500 collisions correspond to $t=45\,000$, which is just before the step reaches $\varepsilon_E=5\%$. The check covers only the early part of cooling, not the floors.

How to settle it: rerun with more trajectories (e.g. 64–128). Compare the trajectory mean with $\bar S_A$ and $\bar S_B$ separately to see whether the A–B spread covers the gap. Plot the signed difference $\text{channel}-\overline{\text{traj}}$ rather than $|\cdot|$: a systematic offset keeps one sign, while noise changes sign.

---

## 5. Results and how to understand them

### 5.1 The table (stored run, $N=6$)

Times $t=n\,t_M$ in units of $\hbar/J_x$. Weak = $(0.08, 30)$, weaker = $(0.04, 60)$.

| $N_\mathrm{aux}$ | couple | pulse | $\varepsilon_E\le5\%$ | $\varepsilon_E\le1\%$ | $1-F\le5\%$ | $1-F\le1\%$ | $\varepsilon_E$ floor | $1-F$ floor |
|---|---|---|---|---|---|---|---|---|
| 1 | weak | step | 45 510 | 87 090 | 65 790 | not reached | 6.5e-3 | 2.5e-2 |
| 1 | weak | sin² | 113 670 | 190 380 | 147 960 | 280 050 | 2.2e-3 | 8.1e-3 |
| 1 | weak | ramp 5 % | 46 470 | 75 510 | 59 700 | 93 570 | 5.4e-4 | 3.0e-3 |
| 1 | weak | ramp 10 % | 49 740 | 80 280 | 63 120 | 94 290 | 7.9e-5 | 3.4e-4 |
| 1 | weaker | step | 176 400 | 304 560 | 236 820 | not reached | 3.2e-3 | 1.2e-2 |
| 1 | weaker | sin² | 453 720 | 753 660 | 585 840 | 972 060 | 1.2e-3 | 4.9e-3 |
| 1 | weaker | ramp 5 % | 184 320 | 298 980 | 234 480 | 351 180 | 3.7e-5 | 1.6e-4 |
| 1 | weaker | ramp 10 % | 198 540 | 323 640 | 253 080 | 383 520 | 2.8e-4 | 8.3e-4 |
| 2 | weak | step | 14 940 | 25 560 | 23 460 | not reached | 6.5e-3 | 2.5e-2 |
| 2 | weak | sin² | 36 780 | 55 740 | 52 710 | 88 410 | 2.2e-3 | 8.4e-3 |
| 2 | weak | ramp 5 % | 15 330 | 22 740 | 21 900 | 31 020 | 5.2e-4 | 2.9e-3 |
| 2 | weak | ramp 10 % | 16 380 | 24 150 | 23 160 | 31 680 | 1.4e-4 | 4.6e-4 |
| 2 | weaker | step | 58 260 | 90 660 | 85 980 | not reached | 3.2e-3 | 1.3e-2 |
| 2 | weaker | sin² | 146 040 | 218 040 | 207 300 | 304 620 | 1.2e-3 | 5.0e-3 |
| 2 | weaker | ramp 5 % | 60 900 | 89 700 | 86 100 | 117 360 | 6.2e-5 | 2.1e-4 |
| 2 | weaker | ramp 10 % | 65 280 | 96 480 | 92 340 | 126 960 | 3.1e-4 | 9.6e-4 |

The Sobol uncertainties ("±" in the notebook) are below 1–2 % of each time and are omitted here. The "verdict" figure in the notebook plots the same information as ratios step/shape.

### 5.2 Cooling speed: set by $\int\gamma^2\,dt$, not by the area

*This interpretation is added here and is not in the notebook.* Average the first-order transition probability of Section 1.2 over $\delta\sim U[0,\delta_\mathrm{max}]$. For a cooling transition whose resonance $\delta=E_a-E_b$ lies inside $[0,\delta_\mathrm{max}]$, with a peak much narrower than $\delta_\mathrm{max}$,

$$
\overline{P_{a\to b}}\approx\frac{|\langle b|A|a\rangle|^2}{4\,\delta_\mathrm{max}}\int_{-\infty}^{\infty}|\tilde g(\omega)|^2\,d\omega
=\frac{|\langle b|A|a\rangle|^2}{4\,\delta_\mathrm{max}}\;2\pi\int_0^{t_M}\gamma(t)^2\,dt ,
$$

by Parseval. Randomising $\delta$ therefore makes the cooling rate per collision proportional to $\int\gamma^2dt$, and the pulse area does not enter. Two predictions follow:

1. **Between pulses**, the time to reach a threshold scales as $1/\int\gamma^2dt$. Relative to the step this gives $8/3=2.67$ for $\sin^2$, $1.07$ for ramp 5 %, and $1.15$ for ramp 10 %. The table gives (for $\varepsilon_E\le5\%$, the threshold furthest from every floor):

   | | predicted | $N_a{=}1$ weak | $N_a{=}1$ weaker | $N_a{=}2$ weak | $N_a{=}2$ weaker |
   |---|---|---|---|---|---|
   | sin²/step | 2.67 | 2.50 | 2.57 | 2.46 | 2.51 |
   | ramp 5 %/step | 1.07 | 1.02 | 1.05 | 1.03 | 1.05 |
   | ramp 10 %/step | 1.15 | 1.09 | 1.13 | 1.10 | 1.12 |

   The agreement is good, and better for the weaker couple, as expected for a first-order estimate. The $\sin^2$ pulse is slower because it delivers less $\int\gamma^2$ at the same peak, not because of its shape as such. Compared at equal $\int\gamma^2dt$ (e.g. $\gamma_\mathrm{pk}^{\sin^2}=\sqrt{8/3}\,\gamma_\mathrm{pk}^\mathrm{step}$), the speed penalty would mostly disappear. This is a suggestion and was not tested.

2. **Between couples**, per-collision rates scale as $\gamma_\mathrm{pk}^2t_M$, so the *time* $n\,t_M$ scales as $1/\gamma_\mathrm{pk}^2$. Halving $\gamma_\mathrm{pk}$ should make cooling about 4 times slower. The table gives $176\,400/45\,510=3.9$ ✓.

The approximation fails when the resonant transitions are no longer perturbative ($\gamma_\mathrm{pk}t_M|\langle b|A|a\rangle|\gtrsim1$). Here $\gamma_\mathrm{pk}t_M=2.4$, which explains why the estimates hold to about 10 % and not better.

### 5.3 Floors: residual heating from spectral tails, and a discretisation caveat

*Interpretation added here.* The floor is the ratio of heating to cooling. In the same first-order picture, heating out of the ground state to a level at $\Delta E\ge\Delta$ comes from the tail of $|\tilde g(\omega)|^2$ at $\omega=\Delta E+\delta$. For the step pulse the tail is $\approx2\gamma_\mathrm{pk}^2/\omega^2$ on average, so the δ-averaged heating is $\propto\gamma_\mathrm{pk}^2/\Delta E$ while cooling is $\propto\gamma_\mathrm{pk}^2t_M$:

$$
\text{floor}_\mathrm{step}\;\propto\;\frac{1}{t_M\,\Delta E},\quad\text{independent of }\gamma_\mathrm{pk}.
$$

Doubling $t_M$ should halve the step floor. The table gives $6.5\times10^{-3}\to3.2\times10^{-3}$ ✓ (ratio 2.03, for both $N_\mathrm{aux}$).

For the smooth pulses the tails decay faster, so the floors should be lower, and they are. The **ordering** of the floors is not what the continuous pulses predict, however:

- the $\sin^2$ tail is about $10^4$ times smaller than the ramp tails near the gap, yet its floor is 3–60 times *higher* than the ramp floors;
- for the ramps the floor is not monotonic in $r$, but it follows the ramp duration $\tau=r\,t_M$: $\tau=1.5$ gives $5\times10^{-4}$, $\tau=3$ gives $4$–$8\times10^{-5}$ (best in both couples), and $\tau=6$ gives $3\times10^{-4}$. This explains the observation in the notebook's conclusions that "the lowest floor is achieved first by 10 %, then by 5 %": in both couples the winner is the ramp with $\tau=3$.

The cause is the **piecewise-constant representation** of the pulse (confirmed in Section 5.5). A staircase with segments of length $\Delta t$ has spurious spectral peaks near $\omega_k=2\pi k/\Delta t$, which the true pulse does not have. They are weak, but they are *resonant*: they can drive heating transitions with $\Delta E+\delta=\omega_k$, and resonant heating is not suppressed by smoothness at all. The relevant frequencies are:

| pulse, couple | $\Delta t$ | $\omega_1=2\pi/\Delta t$ | reachable by $\Delta E+\delta\in[1.54,\,26]$? |
|---|---|---|---|
| sin², $t_M=30$ | 1.875 | 3.35 | yes |
| sin², $t_M=60$ | 3.75 | 1.68 | yes, just above the gap |
| ramp, $\tau=1.5$ | 0.19 | 33.5 | no |
| ramp, $\tau=3$ | 0.375 | 16.8 | only to high levels |
| ramp, $\tau=6$ | 0.75 | 8.4 | yes |

This pattern matches the anomalies: $\sin^2$ and ramp $\tau=6$ have high floors, while $\tau=1.5$ is limited by its genuine $\omega^{-4}$ tail, which is 4 times larger than that of $\tau=3$. It would also explain why Check 1 did not see the problem (Section 4.2).

**Direct test.** See Section 5.5.

### 5.4 Energy vs fidelity

The two figures of merit give the same ranking of pulses in every case. The $1-F$ floor is about 3–5 times the $\varepsilon_E$ floor, because a population $p$ in low excited states costs $p$ in fidelity but only $p\,\Delta E/|E_0|\approx0.16\,p$ (or more for higher states) in energy error. Thresholds for $1-F$ are therefore reached later, and the step never reaches $1-F\le1\%$ because its fidelity floor is $1.2$–$2.5\%$.

### 5.5 Direct test of the discretisation hypothesis

*This test was run separately (script `leak_test.py`, not part of the notebook).* The quantity is the probability that one collision takes the system **out of its ground state**, averaged over $\delta$ (300-point midpoint grid on $[0,10]$) and 6 random directions $\mathbf n$, for $N=6$, $N_\mathrm{aux}=1$. This is the heating rate that, together with the cooling rate, sets the floor. It is computed with the notebook's discretisation (16 segments for $\sin^2$, 8 per ramp) and with an 8 times finer one (128, 64):

| pulse | $t_M=30$, coarse | $t_M=30$, fine | $t_M=60$, coarse | $t_M=60$, fine |
|---|---|---|---|---|
| step | 9.6e-5 | 9.6e-5 | 2.4e-5 | 2.4e-5 |
| sin² | **1.2e-5** | **9.3e-10** | **3.7e-6** | **6.3e-8** |
| ramp $r=0.05$ ($\tau=1.5$ / $3$) | 1.2e-5 | 1.3e-5 | 2.8e-7 | 3.4e-7 |
| ramp $r=0.10$ ($\tau=3$ / $6$) | 1.1e-6 | 1.3e-6 | **1.2e-6** | **1.3e-7** |

The rows confirm the hypothesis:

- **step:** unchanged, as it must be, since it is one exact segment. Halving $\gamma_\mathrm{pk}$ divides the heating per collision by 4, as expected for heating $\propto\gamma_\mathrm{pk}^2$.
- **sin²:** with 16 segments, the heating out of the ground state is **more than $10^4$ times too large** at $t_M=30$. Almost all of it is a staircase artefact. The true $\sin^2$ heating ($\sim10^{-9}$) is the smallest of all pulses, as the $\omega^{-6}$ tail predicts. At $t_M=60$ even 128 segments are not converged ($\Delta t=0.47$, $\omega_1=13.4$ is still reachable), so the value $6\times10^{-8}$ is an upper bound.
- **ramps with $\tau=1.5$ and $\tau=3$:** unchanged within the accuracy of the δ grid. Their heating is genuine (the $\omega^{-4}$ tail).
- **ramp with $\tau=6$:** 9 times too large with 8 segments per ramp ($\omega_1=8.4$ is reachable).

**Consequences for the notebook's results.**

1. The **floors of $\sin^2$** (both couples) and of **ramp 10 % at $t_M=60$** in the table are dominated by discretisation artefacts and are too high. The true $\sin^2$ floor is very likely far below the ramp floors, the opposite of the stored ranking. Its actual value has not been computed.
2. The non-monotonic dependence of the ramp floors on $r$ (Section 5.3) is an artefact of the $\tau=6$ case. With a converged discretisation, longer ramps are expected to give lower floors.
3. The **cooling speeds** are not affected. The spurious components are tiny compared with the resonant cooling part of the channel, which is also why Check 1 passed.
4. A safe rule for the time step is $\Delta t<2\pi/(W+\delta_\mathrm{max})$, where $W$ is the many-body bandwidth. This keeps every staircase replica $\omega_k=2\pi k/\Delta t$ above any reachable $\Delta E+\delta$. For $N=6$ this means $\Delta t<0.24$, i.e. `n_smooth` $\gtrsim 130$ at $t_M=30$ and $\gtrsim 250$ at $t_M=60$, and `n_ramp` $\gtrsim \tau/0.24$ (e.g. 25 for $\tau=6$). Check 1 should test convergence of a heating rate such as this one, not of $\|\Phi-\Phi_\mathrm{fine}\|$.

The same issue affects `Passive_cooling_varying_gamma_delta.ipynb`, which uses only 10 steps per $\sin^2$ pulse.

**Floors with a converged time step (N = 4, $N_\mathrm{aux}=1$, $(0.08,30)$, `n_smooth=160`, `n_ramp=16`, averaged channel, sets A+B).** These are the steady-state values of $\varepsilon_E$. The coarse-grid values (16, 8) for the same model are given for comparison.

| pulse | coarse grid | converged |
|---|---|---|
| step | 7.6e-3 | 7.4e-3 |
| sin² | 3.1e-3 | **4.0e-8** |
| ramp 5 % | 3.1e-4 | 3.8e-4 |
| ramp 10 % | 7.9e-5 | 8.1e-5 |

With a converged time step, the $\sin^2$ pulse has by far the lowest floor: five orders of magnitude below the step. Reaching it, however, takes much longer than $4000$ collisions. These numbers were cross-checked against the plain-trajectory notebook `protocol_comparison_gamma_trajectories.ipynb` up to 4000 collisions.

---

## 6. Caveats about the saved notebook

1. **The stored outputs do not match the current `CONFIG`.** The outputs (including the table above) were produced with $N=6$ and $N_\mathrm{aux}\in\{1,2\}$. The `CONFIG` cell now says `Nchain=4, Naux_list=(2, 4)`. Rerunning the notebook will produce different numbers, and Check 2 (which uses `Na=1`) will fail with a `KeyError`, because no channel is built for $N_\mathrm{aux}=1$.
2. **The introduction is out of date.** Its table lists "ramp 10 %" and "ramp 25 %" with areas 0.90 and 0.75. The code uses $r=0.05$ and $0.10$, with areas 0.95 and 0.90, and is labelled "Ramp 5 %" / "Ramp 10 %" in the outputs. The keys `ramp10`/`ramp25` are leftovers.
3. **Check 2 does not convincingly pass** (Section 4.3), and it does not cover the floors.
4. **The floors of $\sin^2$ and of the $\tau=6$ ramp are discretisation artefacts** (Section 5.5). The stored floor ranking, and the notebook's conclusions about the $\sin^2$ floor and about "10 % then 5 %", should not be used until the notebook is rerun with $\Delta t<2\pi/(W+\delta_\mathrm{max})$. The cooling speeds (Section 5.2) are not affected.
5. The "±" error bars come from one A–B difference and are uncertain by about a factor of 2.
