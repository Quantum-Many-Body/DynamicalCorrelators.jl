# Dynamical Correlations

This page describes zero-temperature real-time correlation functions computed
with TDVP time evolution. The same numerical primitive is used for spin
responses, normal fermionic Green's functions, and Gorkov Green's functions:
apply a source operator to the ground state, evolve that charged state, and
measure overlaps with operator-applied ground states during the time evolution.

Throughout this page, `|0>` is the ground state, `E0 = <0|H|0>`, and

```math
O_i(t) = e^{iHt} O_i e^{-iHt}.
```

`dcorrelator` stores data only for the real-time grid `times`, usually with
`times[1] == 0`.

## Source Channels

For a chain of length `N = length(H)`, a source id chooses both a site and one
of the greater/lesser source contributions:

| Source id | Site | Contribution | Phase used by `dcorrelator` |
|-----------|------|--------------|------------------------------|
| `j in 1:N` | `j` | greater | `exp(+im * E0 * t)` |
| `N+j` | `j` | lesser term in the retarded combination | `exp(-im * E0 * t)` and complex conjugation |

For a single local operator `op`, the greater source contribution evolves

```math
|\psi_j(t)\rangle = e^{-iHt} op_j |0\rangle
```

and computes

```math
-i e^{+iE_0t}
\langle op_i 0 | e^{-iHt} op_j 0\rangle,
```

where `|op_i 0>` denotes `op_i|0>`. The source id `N+j` computes the lesser
term in the retarded combination:

```math
-i e^{-iE_0t}
\overline{\langle op_i 0 | e^{-iHt} op_j 0\rangle}.
```

This second quantity is the lesser contribution with the sign used inside the
retarded anticommutator. With the common convention
`G^<(t) = +i <c_j^\dagger(0)c_i(t)>`, the value returned by this source channel
is `-G^<(t)`, so a retarded Green's function is assembled as
`G^>(t) - G^<(t)`.

## Basic One-Operator Correlators

For spin, charge, or other one-operator responses, pass a single operator and
one source id or a collection of source ids:

```julia
using TensorKit
using MPSKit
using MPSKitModels: FiniteChain
using DynamicalCorrelators

N = 24
filling = (1, 1)
H = hubbard(Float64, SU2Irrep, U1Irrep, FiniteChain(N);
    t = -1.0, U = 8.0, filling = filling)

psi0 = randFiniteMPS(ComplexF64, SU2Irrep, U1Irrep, N; filling)
gs, envs, eps = dmrg2(psi0, H, [128, 256, 512])

times = 0:0.05:20
tdvp_cbe = myTDVP1_CBE(D = 512)
sp = S_plus(Float64, SU2Irrep, U1Irrep; filling)

gf_spin = dcorrelator(gs, H, sp, 1:N;
    times,
    tdvp1 = tdvp_cbe,
    tdvp2 = tdvp_cbe,
    gf_path = "gf_spin",
)
```

For `indices::AbstractArray`, the result has size

```julia
(length(H), length(indices), length(record_indices))
```

The first dimension is the measured site `i`, the second is the source channel
`j`, and the third is time. For a single integer source id, the result has size

```julia
(length(H), length(record_indices))
```

and avoids distributed `SharedArray` scheduling.

## Normal Fermionic Green's Function

The normal retarded fermion Green's function is

```math
G_{ij}(t)
= -i \langle \{ c_i(t), c_j^\dagger(0) \} \rangle .
```

With `cre = c^\dagger` and `ann = c`, the two terms are

```math
G_{ij}(t)
= -i \left[
e^{+iE_0t}
\langle c_i^\dagger 0 | e^{-iHt} c_j^\dagger 0\rangle
+
e^{-iE_0t}
\overline{\langle c_i 0 | e^{-iHt} c_j 0\rangle}
\right].
```

The greater term is produced by the creation source channel:

```julia
cre = e_plus(Float64, SU2Irrep, U1Irrep; side = :L, filling)
ann = e_min(Float64, SU2Irrep, U1Irrep; side = :L, filling)

G_greater = dcorrelator(gs, H, cre, 1:N;
    times,
    tdvp1 = tdvp_cbe,
    tdvp2 = tdvp_cbe,
    gf_path = "gf_cre_greater",
)
```

The lesser term in the retarded combination is produced by the annihilation
source channel:

```julia
G_lesser_term = dcorrelator(gs, H, ann, N+1:2N;
    times,
    tdvp1 = tdvp_cbe,
    tdvp2 = tdvp_cbe,
    gf_path = "gf_ann_lesser",
)

G_normal = G_greater .+ G_lesser_term
```

This two-call structure is intentional: the two expensive TDVP evolutions are
`e^{-iHt} c_j^\dagger |0>` and `e^{-iHt} c_j |0>`. The overlaps for all
measured sites are then obtained in sweeps.

### Spin and charge SU(2): one irreducible-operator source family

For a Hubbard Hamiltonian with both spin and charge SU(2) symmetry, the local
electron operator is the four-component irreducible operator (IROP)

```math
\Psi_i =
\begin{pmatrix}
s_i c^\dagger_{i\uparrow} &
c_{i\downarrow} &
s_i c^\dagger_{i\downarrow} &
-c_{i\uparrow}
\end{pmatrix}^T ,
```

where `phases = eta_phases(lattice; s = :auto)` gives the staggering phases
`phases[i] = s_i = ±1`. The tensor `e_plus(..., SU2Irrep, SU2Irrep; s = s_i)`
represents this complete IROP, not an individual creation operator. Its dual
`e_min(...)` is not an independent annihilation source family.

Consequently, only one charged-state family is evolved for the normal retarded
Green's function:

```math
|\Psi_j(t)\rangle = e^{-iHt}\Psi_j|0\rangle,\qquad
K_{ij}(t) = \langle\Psi_i0|\Psi_j(t)\rangle
= \langle\Psi_i0|e^{-iHt}\Psi_j|0\rangle .
```

For a charge-SU(2)-singlet ground state and the current real staggering phases,
the **spin-summed** retarded Green's function is assembled as

```math
\boxed{
G^R_{\Sigma,ij}(t) = -\frac{i}{2}
\left[
s_i s_j e^{+iE_0t}K_{ij}(t)
+ e^{-iE_0t}\overline{K_{ij}(t)}
\right],\qquad t\geq 0 .
}
```

Here `G^R_Σ = G^R_↑ + G^R_↓`, so the physical single-spin result is

```math
G^R_{\sigma,ij}(t) = \frac12 G^R_{\Sigma,ij}(t).
```

The phase and normalization follow from the two ordinary charged-state
overlaps. With the spin sums understood, define

```math
C_{ij}(t) = \langle c_i0|e^{-iHt}c_j^\dagger0\rangle,\qquad
A_{ij}(t) = \langle c_i0|e^{-iHt}c_j0\rangle .
```

The IROP components give `K_ij = s_i s_j C_ij + A_ij`, while particle-hole
symmetry of the charge-singlet ground state gives `A_ij = s_i s_j C_ij`.
Substitution into the two-term normal formula above yields the boxed assembly.
In particular, neither `-i K_ij(t)` nor a single `e^{+iE_0t}` phase applied to
`K_ij(t)` is the full retarded function. The factor `s_i s_j` multiplies only
the first term.

The time-split `block = :single` returns only the single-family quantity

```math
Q_{ij}(t) = -i e^{+iE_0t}K_{ij}(t).
```

Since `-conj(Q_ij) = -i e^{-iE_0t} conj(K_ij)`, the retarded assembly reduces to
`GΣ_ij = (s_i*s_j*Q_ij - conj(Q_ij))/2`. This is implemented by
[`su2su2_retarded`](@ref). A function operator constructs the site-specific
IROP from its eta phase:

```julia
phases = eta_phases(lattice; s = :auto)
Ψ = s -> e_plus(Float64, SU2Irrep, SU2Irrep; side = :L, s = s)

Q = dcorrelator(gs, H, Ψ;
    block = :single,
    phases,
    times,
    tdvp1 = tdvp2,
    tdvp2,
)

GΣ = su2su2_retarded(Q, phases)
Gσ = GΣ / 2
```

This organization evolves `L` forward sources instead of the `2L` creation and
annihilation sources used in the SU2U1 direct method. In the time-split scheme,
it uses `2L` forward/backward states rather than `4L`. Passing the IROP and its
dual as the two ordinary operators of the two-source `:normal` interface would
mix the channels and double-count them.

Weichselbaum's fully contracted four-component IROP convention,
`G_σ = ⟨Ψ†‖Ψ⟩/4`, describes the same single-spin spectrum: that full
contraction equals `4 G_σ = 2 G_Σ` in the present normalization.

## Gorkov Green's Function

For Hamiltonians with pairing terms, particle number is not conserved and the
normal Green's function is only one block of the Nambu, or Gorkov, Green's
function:

```math
\mathcal{G}_{ij}(t)
= -i
\begin{pmatrix}
\langle \{ c_i(t), c_j^\dagger(0) \} \rangle &
\langle \{ c_i(t), c_j(0) \} \rangle \\
\langle \{ c_i^\dagger(t), c_j^\dagger(0) \} \rangle &
\langle \{ c_i^\dagger(t), c_j(0) \} \rangle
\end{pmatrix}.
```

The package labels the four matrix positions as `G11`, `G12`, `G21`, and
`G22`:

```math
\mathcal{G}_{ij}(t)
=
\begin{pmatrix}
G11_{ij}(t) & G12_{ij}(t) \\
G21_{ij}(t) & G22_{ij}(t)
\end{pmatrix}.
```

Written in terms of the two independently evolved source states, the blocks are

```math
\begin{aligned}
G11_{ij}(t)
&= -i \left[
e^{+iE_0t}
\langle c_i^\dagger 0 | e^{-iHt} c_j^\dagger 0\rangle
+
e^{-iE_0t}
\overline{\langle c_i 0 | e^{-iHt} c_j 0\rangle}
\right], \\
G12_{ij}(t)
&= -i \left[
e^{+iE_0t}
\langle c_i^\dagger 0 | e^{-iHt} c_j 0\rangle
+
e^{-iE_0t}
\overline{\langle c_i 0 | e^{-iHt} c_j^\dagger 0\rangle}
\right], \\
G21_{ij}(t)
&= -i \left[
e^{+iE_0t}
\langle c_i 0 | e^{-iHt} c_j^\dagger 0\rangle
+
e^{-iE_0t}
\overline{\langle c_i^\dagger 0 | e^{-iHt} c_j 0\rangle}
\right], \\
G22_{ij}(t)
&= -i \left[
e^{+iE_0t}
\langle c_i 0 | e^{-iHt} c_j 0\rangle
+
e^{-iE_0t}
\overline{\langle c_i^\dagger 0 | e^{-iHt} c_j^\dagger 0\rangle}
\right].
\end{aligned}
```

The `anomalous` keyword lets one TDVP source evolution produce all four Gorkov
matrix-position contributions associated with that source. If the main operator
is `cre`, pass `anomalous = ann`:

`anomalous` is not inferred automatically: pass the opposite Nambu operator
explicitly. For pairing Hamiltonians, also choose MPS and operator symmetries
compatible with the Hamiltonian, for example fermion parity rather than a
particle-number `U(1)` sector when particle number is broken.

```julia
g_cre = dcorrelator(gs, H, cre, 1:N;
    anomalous = ann,
    times,
    tdvp1 = tdvp_cbe,
    tdvp2 = tdvp_cbe,
    gf_path = "gf_gorkov_cre",
)
```

This evolves only `e^{-iHt} c_j^\dagger |0>`. At each time, it measures both
`cre` and `ann` projections, returning

```julia
g_cre.G11
g_cre.G12
g_cre.G21
g_cre.G22
```

For `indices = 1:N`, each array has size

```julia
(length(H), length(indices), length(record_indices))
```

The complementary source evolution is obtained by swapping the operators and
using ids `N+1:2N`:

```julia
g_ann = dcorrelator(gs, H, ann, N+1:2N;
    anomalous = cre,
    times,
    tdvp1 = tdvp_cbe,
    tdvp2 = tdvp_cbe,
    gf_path = "gf_gorkov_ann",
)
```

A complete retarded Gorkov anticommutator is then assembled block by block:

```julia
G11 = g_cre.G11 .+ g_ann.G11
G12 = g_cre.G12 .+ g_ann.G12
G21 = g_cre.G21 .+ g_ann.G21
G22 = g_cre.G22 .+ g_ann.G22
```

This organization avoids repeated TDVP work. The only independent source
evolutions are `c_j^\dagger |0>` and `c_j |0>`; the four Gorkov positions are
formed from cheap projection sweeps and phase/conjugation factors.

## Choosing TDVP Algorithms

The standard pattern is:

```julia
dcorrelator(gs, H, op, indices;
    times,
    n = 3,
    tdvp1 = myTDVP1(),
    tdvp2 = myTDVP2(; trunc = truncrank(512)),
)
```

The first `n` steps use two-site TDVP and later steps use one-site TDVP. In
long-time calculations, CBE-TDVP1 is often the preferred path:

```julia
tdvp_cbe = myTDVP1_CBE(D = 512, delta = 0.1)

dcorrelator(gs, H, op, indices;
    times,
    tdvp1 = tdvp_cbe,
    tdvp2 = tdvp_cbe,
)
```

With this choice, bond growth is controlled by `D` in the CBE algorithm.

The time evolution runs in place on the fast finite engine, so its
environments follow the lazy `N+O(1)` memory model and can be offloaded to
disk with `disk = true` (or a directory path) at large bond dimensions; see
[The Finite Engine](finite_engine.md).

## Time-Split Scheme and Production Runs

All methods above evolve one charged ket through the full time grid — the
direct scheme. For production-size runs, a `dcorrelator` call with the required
`block` keyword selects the time-split (meet-in-the-middle) scheme instead:
both sides of the operator sandwich are evolved to `t/2`, so every state is only
evolved up to `tmax/2`, halving the peak entanglement and accumulated truncation
error. Two-family normal and Gorkov calls take both operators:

```julia
gfxt = dcorrelator(gs, H, cp, cm; block = :normal, times, ...)
```

The phase/conjugation conventions match the direct method exactly, so the
returned array is already the retarded Green's function — no greater/lesser
post-summation is needed. The full `length(H) × length(H)` matrix of site
pairs is computed at every recorded slice.

A one-family calculation uses `block = :single` and omits the annihilation
operator:

```julia
Q = dcorrelator(gs, H, op; block = :single, times, ...)
```

It returns `Q_ij(t) = -im*exp(im*E0*t)*K_ij(t)` for the chosen source family,
without forming a retarded electron-plus-hole combination. This covers ordinary
one-family correlations such as spin correlations. If `op` is a function, pass
`phases = phases`; the source tensor at site `i` is `op(phases[i])`. The SU2SU2
electron example above shows how to turn `Q` into its retarded Green's function
with `su2su2_retarded`.

For a full Nambu Green's function, compute the anomalous cross overlaps on top
of the same creation and annihilation state families:

```julia
gf_gorkov = dcorrelator(gs, H, cp, cm; block = :gorkov, times, ...)
```

This returns a `2length(H) × 2length(H) × length(times)` array. Normal and
anomalous overlaps reuse the same checkpoints, so no full-time anomalous source
calculation is needed. The block phases and signs match the existing LNO
direct-source assembly: `G11 = gc.G11 + ga.G11`,
`G12 = gc.G12 - ga.G12`, `G21 = -gc.G21 + ga.G21`, and
`G22 = gc.G22 + ga.G22`.

The `dcorrelator` call above is the in-process threaded implementation. For
production runs, use one independent process per state instead:

```julia
dcorrelator_state(gs, H, cp, cm;
    state = 1, block = :gorkov,
    times, workdir = "/shared/scratch/gorkov",
    n = 3, approxalg, tdvp1, tdvp2)
```

Normal and Gorkov use the same `4L` states; state IDs are creation bras `1:L`,
annihilation bras `L+1:2L`, creation kets `2L+1:3L`, and annihilation kets
`3L+1:4L`. `:single` uses `2L` states: source bras `1:L` and source kets
`L+1:2L`. The blocks differ only in which overlaps the consumer assembles:
`:normal` produces the retarded Green's function, `:gorkov` the full Nambu
matrix, and `:single` the one-family `Q` above. Each job resumes from its own
latest checkpoint and never waits for another state or for the overlap job.

Run one standalone overlap job on the same shared directory:

```julia
gf = dcorrelator_overlap("/shared/scratch/gorkov";
    gsenergy = E0, gf_path = "results", retention = 2)
```

It polls the atomic checkpoint files, computes every newly complete slice, and
saves the result under `meta/`. Only this job deletes old checkpoints; the
latest two slices of every state remain available for resume. There is no
master process, node-placement logic, or scheduling service. See the worked
SLURM example in [Basic Workflow on HPC](../index.md#Basic-Workflow-on-HPC).

## Checkpointing

Each source channel is saved to a JLD2 file under `gf_path`. Re-running the same
calculation loads completed files and recomputes incomplete ones:

```julia
gf = dcorrelator(gs, H, sp, 1:N;
    times = 0:0.05:20,
    record_indices = 1:201,
    gf_path = "gf_spin",
    tdvp1 = tdvp_cbe,
)
```

Normal calculations save files of the form

```text
gf_start=<t_start>_end=<t_end>_id=<id>.jld2
```

Gorkov calculations with `anomalous` save separate files:

```text
gf_start=<t_start>_end=<t_end>_id=<id>_gorkov.jld2
```

Use separate `gf_path` directories for calculations with different operators,
time grids, or TDVP algorithms.

## What `sweep_dot` Does

For zero-temperature calculations, `dcorrelator` uses `sweep_dot` to compute all
overlaps

```math
\langle 0 | op_i^\dagger |\psi_j(t)\rangle
=
\langle op_i 0 | \psi_j(t)\rangle
```

in one left/right environment sweep over the measured site `i`. In Gorkov mode,
the same evolved source state is swept once with `op` and once with
`anomalous`. Operators with `(1,2)` legs in the `side = :L` convention and
charge-neutral `(1,1)` operators are supported.
