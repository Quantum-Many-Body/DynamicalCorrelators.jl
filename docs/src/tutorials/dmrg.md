# Ground State with DMRG

DynamicalCorrelators.jl provides three finite-system DMRG drivers, `dmrg2`,
`dmrg1` and the hybrid `dmrg_mix`, running on the package's fast finite
engine (lazy, optionally disk-backed environments). All take explicit
`truncdims` schedules that fix the number of sweeps and the target bond
dimension of each sweep, print per-move and per-sweep diagnostics, and write
JLD2 checkpoints along the way.

Use this page to choose the ground-state workflow before computing dynamical
correlators.

## Standard Two-Site DMRG

`dmrg2` runs two-site DMRG with one sweep (a left-to-right plus right-to-left
pass) per entry of `truncdims`:

```julia
using TensorKit
using MPSKit
using MPSKitModels: FiniteChain
using DynamicalCorrelators

N = 32
filling = (1, 1)

H = hubbard(Float64, SU2Irrep, U1Irrep, FiniteChain(N);
    t = -1.0, U = 8.0, filling = filling)

ψ0 = randFiniteMPS(ComplexF64, SU2Irrep, U1Irrep, N; filling)
truncdims = [128, 256, 512, 1024]

gs, envs, E0 = dmrg2(ψ0, H, truncdims;
    filename = "dmrg2.jld2",
    verbose = true,
)
```

`dmrg2!` is the mutating version. After the `truncdims` schedule is
exhausted, tail sweeps at the final bond dimension continue until the
per-sweep energy change satisfies `|ΔE| ≤ etol` (default `1e-8`), at most
`max_tailsweeps` extra sweeps (default `20`; `0` disables them).

## One-Site DMRG with CBE

One-site DMRG is cheaper than two-site DMRG, but it cannot grow the bond space
by itself. `dmrg1` therefore runs MPSKit's one-site `DMRG` update with a bond
expansion ahead of each eigensolve. The default `alg_expand` is the factory
`D -> CBEExpand(; trunc = truncrank(ceil(Int, 0.1*D)))`: ahead of each
one-site eigensolve the moving bond is enlarged by up to 10% of the sweep
target `D = truncdims[iter]` with directions selected from the projected
two-site update — assembled channel by channel from the Jordan-MPO structure,
without materializing the two-site effective Hamiltonian — and the gauge step
truncates the enlarged bond back to `D`:

```julia
gs, envs, E0 = dmrg1(ψ0, H, truncdims;
    filename = "dmrg1.jld2",
    verbose = 2,
)
```

MPSKit's bond-expansion algorithms are drop-in alternatives to
[`CBEExpand`](@ref) through `alg_expand`, either as an instance applied at
every sweep or as a factory `D -> alg` built from the sweep target, e.g.
`alg_expand = D -> OptimalExpand(; trunc = truncrank(ceil(Int, 0.1*D)))`,
`alg_expand = D -> SketchedExpand(; trunc = truncrank(ceil(Int, 0.1*D)), oversampling = 10)`
for the randomized single-site-cost selection, or `alg_expand = RandExpand(...)`.
Pass `alg_expand = nothing` for plain single-site DMRG (which cannot grow the
bond). Note that for `CBEExpand` and MPSKit's expansion algorithms the inner
`trunc` counts the directions *added* per bond, not the resulting bond
dimension.

## Logging and Checkpoints

- `verbose = 1` prints one summary line per sweep (energy, maximal bond
  dimension, energy change, and maximal truncation error); a `TimerOutput`
  summary is printed at the end.
- `verbose = 2` additionally prints one line per local update (sweep direction,
  bond, current bond dimension, truncation error, timestamp).
- `save` controls JLD2 checkpointing (`true` by default): with `true`, the
  latest state atomically replaces the previous one in `filename` after every
  sweep (keys `ψ`, `E`, `ΔE`, `ϵ`, `ϵtrunc`, `D`, `sweep`), so a killed run
  always leaves the newest completed sweep on disk; in addition, every local
  update is checkpointed to an update-level directory (`<filename>.updates.d`,
  or under the disk root when environments are disk-backed), so rerunning the
  same call resumes the interrupted sweep at the last completed update.
  `false` writes nothing, and a vector of sweep indices (e.g.
  `save = [2, 4, 6]`) switches to history mode, appending those sweeps as
  `sweep_<i>_ψ`/… entries (no update-level checkpointing in this mode).

## Environment Memory and Disk Backing

All three drivers run on the package's fast finite engine: environments are
cached lazily, freed right after their last use within each sweep, and can be
serialized to disk when RAM is the bottleneck:

```julia
gs, envs, E0 = dmrg1(ψ0, H, truncdims;
    disk = true,                # or a directory path, e.g. "/scratch/myuser"
    manual_gc = false,          # default; set true for full GC + memory report per sweep
    verbose = 1,
)
```

See [The Finite Engine](finite_engine.md) for the memory model, the threading
layout, and the `envs` keyword (pass MPSKit's `environments(ψ, H, ψ)` to fall
back to the reference full-cache driver).

## Hybrid Two-Site + One-Site (CBE) DMRG

Two-site updates grow the bond by up to a factor of the physical dimension per
update, so they deliver fast, robust bond growth at small D where sweeps are
cheap; one-site sweeps with bond expansion are much cheaper at large D.
`dmrg_mix` combines both in a single run with continuous sweep numbering and
checkpointing:

```julia
ψ, envs, E0 = dmrg_mix(ψ0, H, [64, 128, 256], [512, 1024, 1024];
    filename = "dmrg_mix.jld2")
```

or with a single schedule and a switch point (entries `≤ switch_D` run
two-site, the rest one-site with CBE):

```julia
ψ, envs, E0 = dmrg_mix(ψ0, H, [64, 128, 256, 512, 1024, 1024]; switch_D = 256)
```

## Custom Algorithm Choices

By default the local eigensolver is a fixed one-step `Lanczos`
(`krylovdim = 16`, `tol = 1e-8`, `ModifiedGramSchmidt()`, eager early exit).
To override it, pass an explicit solver:

```julia
alg_eigsolve = Lanczos(; krylovdim = 24, maxiter = 1, tol = 1e-8,
    orth = ModifiedGramSchmidt(), eager = true, verbosity = 0)
gs, envs, E0 = dmrg1(ψ0, H, truncdims; alg_eigsolve)
```

The `my*` constructors remain available when you want a preconfigured MPSKit
algorithm object for use with `find_groundstate` or `time_evolve` directly:

```julia
alg_dmrg1 = myDMRG1(; tol = 1e-8, maxiter = 100)                    # fixed Lanczos (krylovdim = 16)
alg_dmrg2 = myDMRG2(; tol = 1e-6, maxiter = 50, trunc = truncrank(1024))
alg_cbe = myDMRG1_CBE(; tol = 1e-6, maxiter = 100, D = 1024, delta = 0.1)
alg_bigK = myDMRG1(; tol = 1e-8, maxiter = 100, krylovdim = 24)
```

## When to Use Which Method

- Use `dmrg2` for small and medium calculations, debugging, or when you want a
  conventional robust two-site warmup.
- Use `dmrg1` for larger finite systems where the one-site cost matters and
  bond growth must remain controlled.
- Use `dmrg_mix` to get both in one run: two-site growth at small D, one-site
  CBE sweeps at large D.
- Use `find_groundstate` from MPSKit directly when you need convergence-based
  stopping (`tol`/`maxiter`) instead of a fixed sweep schedule.

## Infinite DMRG

For translation-invariant systems, use MPSKit's `IDMRG`/`IDMRG2` directly:

```julia
using MPSKitModels: InfiniteChain

H∞ = hubbard(Float64, SU2Irrep, U1Irrep, InfiniteChain(2);
    t = -1.0, U = 8.0, filling = filling)

ψ∞ = randInfiniteMPS(ComplexF64, SU2Irrep, U1Irrep, 2; filling)
gs∞, envs∞, ϵ∞ = find_groundstate(ψ∞, H∞, IDMRG2(; trunc = truncrank(512)))
```

## Practical Notes

- Keep BLAS threads modest when also using Julia threads or distributed workers.
  The package sets BLAS threads to one at initialization.
- Checkpoint files are ordinary JLD2 files. You can inspect sweep energies,
  truncation errors, and saved states without rerunning the calculation.
- The CBE parameters `D` and `delta` of the `myDMRG1_CBE`/`myTDVP1_CBE`
  constructors should be chosen together: `D` is the target kept dimension,
  while `delta` controls the temporary working space.
- MPSKit's sweeps allocate their local-update scratch space from a dedicated
  allocator by default; see `MPSKit.Defaults.set_buffering!` and
  `MPSKit.Defaults.set_scheduler!` for memory/threading controls.
