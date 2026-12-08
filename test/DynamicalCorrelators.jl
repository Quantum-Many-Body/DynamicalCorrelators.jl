using Test
using LinearAlgebra
using TensorKit
using TensorKit: ⊠
using MPSKit
using DynamicalCorrelators
using MPSKitModels: contract_onesite, contract_twosite, FiniteStrip, FiniteCylinder, FiniteChain
using QuantumLattices
using ExactDiagonalization
using Printf

@testset "MomentumMPS initial state" begin
    # The public initializer constructs the A14 source and its right background
    # internally from the ground-state MPS and a local operator.
    gs = InfiniteMPS(rand, ComplexF64, [ℂ^2], [ℂ^2])
    O = isomorphism(ComplexF64, ℂ^2, ℂ^2)

    ϕ = qmps(gs, O, 0.73)
    @test ϕ isa MomentumMPS
    @test length(ϕ) == 1
    @test length(ϕ.windowmps[1]) == 2
    @test check_momentum_mps(ϕ)
    @test isapprox(norm(ϕ), norm(ϕ.windowmps[1]); atol=1e-10, rtol=1e-10)

    # The wrapper enforces the q-MPS gauge and the initializer currently
    # implements the paper's two-site linear projection at this stage.
    @test_throws ArgumentError MomentumMPS(WindowMPS(gs, [gs.AR[1], gs.AR[1]], gs), 0.73)
    @test_throws ArgumentError qmps(gs, O, 0.0)
    @test_throws ArgumentError qmps(gs, O, complex(0.73, 0.1))
end

@testset "MomentumMPS multi-site unit cell" begin
    gs = InfiniteMPS(rand, ComplexF64, [ℂ^2, ℂ^2], [ℂ^2, ℂ^2])
    O = isomorphism(ComplexF64, ℂ^2, ℂ^2)

    ϕ = qmps(gs, O, 0.37)
    @test ϕ isa MomentumMPS
    @test length(ϕ) == 2
    @test map(length, ϕ.windowmps) == [2, 2]
    @test check_momentum_mps(ϕ)
    @test ϕ.windowmps[1].left_gs.AL == gs.AL
    @test ϕ.windowmps[2].left_gs.AL == circshift(gs, 1).AL
    @test ϕ.windowmps[1].right_gs.AL == gs.AL
    @test ϕ.windowmps[2].right_gs.AL == circshift(gs, 1).AL
end

@testset "MomentumMPS symmetry sectors" begin
    @testset "U1 x U1 right-charged source" begin
        I = FermionParity ⊠ U1Irrep ⊠ U1Irrep
        O = e_plus(ComplexF64, U1Irrep, U1Irrep; side=:L)
        pspace = domain(O)[1]
        bond = Vect[I]((0, 0, 0) => 1, (1, 1, 0) => 1)
        gs = InfiniteMPS(rand, ComplexF64, [pspace], [bond])

        ϕ = qmps(gs, O, 0.73)
        @test ϕ isa MomentumMPS
        @test check_momentum_mps(ϕ)
        @test right_virtualspace(ϕ.windowmps[1], length(ϕ.windowmps[1])) ==
            right_virtualspace(ϕ.windowmps[1].right_gs, length(ϕ.windowmps[1]))
    end

    @testset "U1 x U1 right-charged two-site cell" begin
        I = FermionParity ⊠ U1Irrep ⊠ U1Irrep
        O = e_plus(ComplexF64, U1Irrep, U1Irrep; side=:L)
        pspace = domain(O)[1]
        bond = Vect[I]((0, 0, 0) => 1, (1, 1, 0) => 1)
        gs = InfiniteMPS(rand, ComplexF64, [pspace, pspace], [bond, bond])

        ϕ = qmps(gs, O, 0.37)
        @test length(ϕ) == 2
        @test check_momentum_mps(ϕ)
        charged = InfiniteMPO(fill(fZ(O), length(gs))) * gs
        for (i, window) in enumerate(ϕ.windowmps)
            shifted = circshift(charged, i - 1)
            @test window.right_gs.AL == shifted.AL
            @test right_virtualspace(window, length(window)) ==
                right_virtualspace(window.right_gs, length(window))
        end
    end

    @testset "SU2 x U1 right-charged source" begin
        I = FermionParity ⊠ SU2Irrep ⊠ U1Irrep
        O = e_plus(ComplexF64, SU2Irrep, U1Irrep; side=:L)
        pspace = domain(O)[1]
        bond = Vect[I]((0, 0, 0) => 1, (1, 1//2, 0) => 1)
        gs = InfiniteMPS(rand, ComplexF64, [pspace], [bond])

        ϕ = qmps(gs, O, 0.73)
        @test ϕ isa MomentumMPS
        @test check_momentum_mps(ϕ)
        @test right_virtualspace(ϕ.windowmps[1], length(ϕ.windowmps[1])) ==
            right_virtualspace(ϕ.windowmps[1].right_gs, length(ϕ.windowmps[1]))
    end
end

const ED_TOL_ENERGY = 1e-12
const ED_TOL_OBS = 1e-10
# The production default is a fixed one-step K=16 Lanczos.  The ED benchmark
# checks observables at 1e-10, so give its DMRG runs a larger Krylov budget
# while keeping the production default unchanged.
const ED_EIGSOLVE = DynamicalCorrelators._default_alg_eigsolve(
    24; tol=1e-12, eager=false
)

@testset "factorized CBE metadata and bidirectional update" begin
    Ly, Lx = 3, 4
    filling = (1, 1)
    coords = snake_2D([[0.0, 1.0], [sqrt(3) / 2, 1 / 2]],
        [o for j in 0:(Lx - 1) for o in (j < Lx - 1 ?
            [fill(iseven(j) ? 1 : -1, Ly - 1); 2] :
            fill(iseven(j) ? 1 : -1, Ly - 1))])
    lattice = Lattice(coords...; vectors = [[0.0, Float64(Ly)]])
    N = length(lattice)
    hilbert = Hilbert(site => Fock{:f}(1, 2) for site = 1:N)
    H = hamiltonian((Hopping(:t, -1.0, 1), Hubbard(:U, 8.0)), lattice, hilbert; filling)
    ψ = complex(randFiniteMPS(ComplexF64, U1Irrep, U1Irrep, N; filling))
    envs = HalfFiniteEnvironments(ψ, H)
    pos = N ÷ 2
    left, right = ψ.AC[pos], ψ.AR[pos + 1]
    left_c, _, _ = MPSKit.left_gauge(left)
    right_c = MPSKit._transpose_tail(right)
    GL, GR = MPSKit.leftenv(envs, pos, ψ), MPSKit.rightenv(envs, pos + 1, ψ)
    GR2 = GR[2:(end - 1)]
    channels, lA, lC, rA, rB, rows = DynamicalCorrelators._fc_channels(
        H[pos], H[pos + 1], GR2)
    @test !isempty(channels)
    @test !isempty(lA)
    @test !isempty(lC)
    @test !isempty(rA)
    @test !isempty(rB)
    @test sort!(unique!([a for m in channels for (a, _) in get(lA, m, [])])) == rows
    plan = DynamicalCorrelators._fc_graph(
        GL[2:(end - 1)], channels, lA, lC, rA, rB, rows,
        left, MPSKit._transpose_tail(right), left_c, right_c, nothing)

    # per-channel metadata: L nodes capture the inner-index-summed A1 terms
    # and the C1 block, R nodes the (b, A2, GR) terms and the B2 block
    np = DynamicalCorrelators.nonzero_pairs
    A1_of = Dict((I[1], I[4]) => b for (I, b) in np(H[pos].A))
    C1_of = Dict(I[3] => b for (I, b) in np(H[pos].C))
    A2_of = Dict((I[1], I[4]) => b for (I, b) in np(H[pos + 1].A))
    B2_of = Dict(I[1] => b for (I, b) in np(H[pos + 1].B))
    lnodes = filter(node -> node.kind == :L, plan.nodes)
    rnodes = filter(node -> node.kind == :R, plan.nodes)
    x2nodes = filter(node -> node.kind == :X2, plan.nodes)
    @test length(lnodes) == length(rnodes) == length(x2nodes) == length(channels)
    for (m, lnode, rnode) in zip(channels, lnodes, rnodes)
        for (a, A1) in getfield(lnode.apply, :aterms)
            @test A1 === A1_of[(a, m)]
        end
        C1b = getfield(lnode.apply, :C1b)
        C1b === nothing || @test C1b === C1_of[m]
        for (b, A2, GRb) in getfield(rnode.apply, :bterms)
            @test A2 === A2_of[(m, b)]
            @test GRb === GR2[b]
        end
        B2b = getfield(rnode.apply, :B2b)
        B2b === nothing || @test B2b === B2_of[m]
    end

    for rsvd in (false, true)
        alg = CBEExpand(; trunc = truncrank(2), rsvd)
        nrm = norm(ψ)
        Dr = dim(left_virtualspace(ψ, pos + 1))
        ψr = copy(ψ)
        envsr = HalfFiniteEnvironments(ψr, H)
        MPSKit.changebond!(pos, Val(:right), ψr, H, alg, envsr)
        @test norm(ψr) ≈ nrm
        @test dim(left_virtualspace(ψr, pos + 1)) == Dr + 2
        Dl = dim(left_virtualspace(ψ, pos))
        ψl = copy(ψ)
        envsl = HalfFiniteEnvironments(ψl, H)
        MPSKit.changebond!(pos, Val(:left), ψl, H, alg, envsl)
        @test norm(ψl) ≈ nrm
        @test dim(left_virtualspace(ψl, pos)) == Dl + 2
    end
end

@testset "operators" begin
    elt = Float64
    for filling in [(1,2), (1,1), (3,2)]
        @testset "U1×U1 fermions" begin
            c⁺ul = e_plus(elt, U1Irrep, U1Irrep; side=:L, spin=:up, filling=filling)
            cur = e_min(elt, U1Irrep, U1Irrep; side=:R, spin=:up, filling=filling)
            c⁺dl = e_plus(elt, U1Irrep, U1Irrep; side=:L, spin=:down, filling=filling)
            cdr = e_min(elt, U1Irrep, U1Irrep; side=:R, spin=:down, filling=filling)
            cul = e_min(elt, U1Irrep, U1Irrep; side=:L, spin=:up, filling=filling)
            c⁺ur = e_plus(elt, U1Irrep, U1Irrep; side=:R, spin=:up, filling=filling)
            cdl = e_min(elt, U1Irrep, U1Irrep; side=:L, spin=:down, filling=filling)
            c⁺dr = e_plus(elt, U1Irrep, U1Irrep; side=:R, spin=:down,filling=filling)
            @test (contract_onesite(c⁺ul, cur) - contract_onesite(cul, c⁺ur)) == isomorphism(codomain(contract_onesite(c⁺ul, cur)), domain(contract_onesite(c⁺ul, cur)))
            @test (contract_onesite(c⁺dl, cdr) - contract_onesite(cdl, c⁺dr)) == isomorphism(codomain(contract_onesite(c⁺dl, cdr)), domain(contract_onesite(c⁺dl, cdr)))
            @test number(elt, U1Irrep, U1Irrep; filling=filling) == contract_onesite(c⁺ul, cur) + contract_onesite(c⁺dl, cdr)
            @test onsiteCoulomb(elt, U1Irrep, U1Irrep; filling=filling) ≈ contract_onesite(contract_onesite(c⁺ul, cur), contract_onesite(c⁺dl, cdr))
        end
        @testset "U1×U1 spin operators" begin
            s⁺l = S_plus(elt, U1Irrep, U1Irrep; side=:L, filling=filling)
            sr = S_min(elt, U1Irrep, U1Irrep; side=:R, filling=filling)
            sl = S_min(elt, U1Irrep, U1Irrep; side=:L, filling=filling)
            s⁺r = S_plus(elt, U1Irrep, U1Irrep; side=:R, filling=filling)
            sz = S_z(elt, U1Irrep, U1Irrep; filling=filling)
            nbc1 = neiborCoulomb(elt, U1Irrep, U1Irrep, true; filling=filling)
            nbc2 = neiborCoulomb(elt, U1Irrep, U1Irrep, false; filling=filling)
            sf = spinflip(elt, U1Irrep, U1Irrep; filling=filling)
            SS1 = -nbc1/4 + nbc2/4 + sf/2
            SS2 = heisenberg(elt, U1Irrep, U1Irrep; filling=filling)
            @test (contract_onesite(s⁺l, sr) - contract_onesite(sl, s⁺r)) ≈ 2*sz
            @test SS1==SS2
        end
        @testset "SU2×U1 fermions" begin
            c⁺l = e_plus(elt, SU2Irrep, U1Irrep; side=:L, filling=filling)
            cr = e_min(elt, SU2Irrep, U1Irrep; side=:R, filling=filling)
            cl = e_min(elt, SU2Irrep, U1Irrep; side=:L, filling=filling)
            c⁺r = e_plus(elt, SU2Irrep, U1Irrep; side=:R, filling=filling)
            @test (contract_onesite(c⁺l, cr) - contract_onesite(cl, c⁺r)) ≈ 2*isomorphism(codomain(contract_onesite(c⁺l, cr)), domain(contract_onesite(c⁺l, cr)))
            @test number(elt, SU2Irrep, U1Irrep; filling=filling) ≈ contract_onesite(c⁺l, cr)
            @test onsiteCoulomb(elt, SU2Irrep, U1Irrep; filling=filling) ≈ (contract_onesite(contract_onesite(c⁺l, cr), contract_onesite(c⁺l, cr)) - contract_onesite(c⁺l, cr))/2
        end
        @testset "SU2×U1 spin operators" begin
            s⁺l = S_plus(elt, SU2Irrep, U1Irrep; side=:L, filling=filling)
            sr = S_min(elt, SU2Irrep, U1Irrep; side=:R, filling=filling)
            sq = S_square(elt, SU2Irrep, U1Irrep; filling=filling)
            @test contract_onesite(s⁺l, sr) ≈ sq
        end
    end
end

@testset "SU2×SU2 fermion IROP" begin
    for s in (1, -1, im)
        elt = typeof(s) <: Complex ? ComplexF64 : Float64
        cpl = e_plus(elt, SU2Irrep, SU2Irrep; side=:L, s=s)
        cmr = e_min(elt, SU2Irrep, SU2Irrep; side=:R, s=s)
        cml = e_min(elt, SU2Irrep, SU2Irrep; side=:L, s=s)
        cpr = e_plus(elt, SU2Irrep, SU2Irrep; side=:R, s=s)

        # Dense physical order: (s|D>, |0>, |up>, |down>). IROP order:
        # (s*c_up†, c_down, s*c_down†, -c_up).
        expected = zeros(elt, 4, 4, 4)
        expected[3, 2, 1] = s
        expected[1, 4, 1] = 1
        expected[2, 4, 2] = 1
        expected[3, 1, 2] = -s
        expected[4, 2, 3] = s
        expected[1, 3, 3] = -1
        expected[2, 3, 4] = -1
        expected[4, 1, 4] = -s
        @test convert(Array, cpl) ≈ expected

        eye = Matrix{elt}(I, 4, 4)
        for A in (expected, convert(Array, cml)), i in 1:4, j in 1:4
            Ai = A[:, :, i]
            Aj = A[:, :, j]
            @test Ai * Aj' + Aj' * Ai ≈ (i == j) * eye
        end

        n1 = contract_onesite(cpl, cmr)
        n2 = contract_onesite(cml, cpr)
        id = isomorphism(codomain(n1), domain(n1))
        @test n1 - n2 ≈ 4 * id
        @test norm(cpr) ≈ norm(cpl)
        @test norm(cmr) ≈ norm(cml)
    end
    @test_throws ArgumentError e_plus(Float64, SU2Irrep, SU2Irrep; s=0)
    @test_throws ArgumentError e_min(Float64, SU2Irrep, SU2Irrep; s=0)
    @test_throws ArgumentError e_plus(Float64, SU2Irrep, SU2Irrep; side=:X)
    @test_throws ArgumentError e_min(Float64, SU2Irrep, SU2Irrep; side=:X)

    onsite = onsiteCoulomb(Float64, SU2Irrep, SU2Irrep)
    expected = Matrix(Diagonal([0.0, 0.0, -0.5, -0.5]))
    @test convert(Array, onsite) ≈ expected
end

@testset "SU2×SU2 Hubbard construction" begin
    chain = Custom(Lattice([0.0, 0.0], [1.0, 0.0]))
    @test eta_phases(chain; s=:auto) == [1, -1]
    H = hubbard(Float64, SU2Irrep, SU2Irrep, chain; t=-1.0, U=8.0, s=:auto)
    @test length(H) == 2
    @test_throws ArgumentError hopping(Float64, SU2Irrep, SU2Irrep; s=(1, 1))
    @test_throws ArgumentError hubbard(Float64, SU2Irrep, SU2Irrep, chain;
        t=-1.0, U=8.0, mu=0.0, s=:auto)
    @test_throws ArgumentError eta_phases(chain; s=[1, 0])

    triangle = Custom(Lattice([0.0, 0.0], [1.0, 0.0], [0.5, sqrt(3)/2]))
    @test_throws ArgumentError eta_phases(triangle; s=:auto)
    chain4 = Custom(Lattice([0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]))
    @test_throws ArgumentError hubbard(Float64, SU2Irrep, SU2Irrep, chain4;
        t=-1.0, t2=-0.1, U=8.0, s=:auto)
end

@testset "Hamiltonian" begin
    unitcell = Lattice([0.0, 0.0]; vectors=[[1, 0], [0, 1]])
    lattice₁ = Lattice(unitcell, (2, 2), ('o', 'o'))
    hilbert = Hilbert(site=>Fock{:f}(1, 2) for site=1:length(lattice₁))
    t = Hopping(:t, -1.0, 1)
    U = Hubbard(:U, 8.0)
    H₁ = hamiltonian((t, U), lattice₁, hilbert; neighbors=1)
    H₂ = hubbard(Float64, U1Irrep, U1Irrep, FiniteStrip(2, 4); t=-1.0, U=8.0, mu=0.0, filling=(1,1))
    @test H₁ ≈ H₂
    lattice₂ = Lattice(unitcell, (2, 2), ('p', 'o'))
    H₃ = hamiltonian((t, U), lattice₂, hilbert; neighbors=1)
    H₄ = hubbard(Float64, U1Irrep, U1Irrep, FiniteCylinder(2, 4); t=-1.0, U=8.0, mu=0.0, filling=(1,1))
    @test H₃ ≈ H₄

    @testset "singlet pairing normalization" begin
        Δ = Pairing(:Δ, 0.16, 1, 𝕔𝕔(:, :, real(1im*σʸ));
            amplitude=bond -> real(exp(2im * azimuth(rcoordinate(bond)))))
        μ = Onsite(:μ, -1.2)
        ed = ED(lattice₁, hilbert, (t, μ, U, Δ), 𝕊ᶻ(0))
        eigensystem = eigen(ed; nev=1)
        E_ed = eigensystem.values[1]

        H = hubbard(ComplexF64, SU2Irrep, Custom(lattice₁);
            t=-1.0, U=8, mu=1.2, dw=0.16*sqrt(2))
        vs = repeat([Vect[(FermionParity ⊠ SU2Irrep)](
            (Int(!isinteger(i)), i) => 1 for i in 0:1//2:1),], length(H) - 1)
        st = FiniteMPS(rand, ComplexF64, physicalspace(H), vs)
        gs, env, E0 = dmrg2!(st, H, [64, 64, 128, 128];
            save=false, verbose=false, alg_eigsolve=ED_EIGSOLVE, etol=1e-12)
        @test isapprox(E0, E_ed; atol=ED_TOL_ENERGY)
    end
end

ed_c(i, σ) = Operator(1, 𝕔(i, 1, σ))
ed_cd(i, σ) = Operator(1, 𝕔⁺(i, 1, σ))
ed_sp(i) = ed_cd(i, 1//2) * ed_c(i, -1//2)
ed_sm(i) = ed_cd(i, -1//2) * ed_c(i, 1//2)
ed_sz(i) = (ed_cd(i, 1//2) * ed_c(i, 1//2) - ed_cd(i, -1//2) * ed_c(i, -1//2)) / 2

function ed_bond_singlet(i, j)
    return (ed_c(i, -1//2) * ed_c(j, 1//2) - ed_c(i, 1//2) * ed_c(j, -1//2)) / sqrt(2)
end
ed_onsite_singlet(i) = ed_bond_singlet(i, i)

function ed_spin_benchmark(ψ, sector, table, L)
    Czz = zeros(ComplexF64, L, L)
    Cpm = zeros(ComplexF64, L, L)
    Cmp = zeros(ComplexF64, L, L)
    for i in 1:L, j in 1:L
        Czz[i,j] = dot(ψ, matrix(ed_sz(i) * ed_sz(j), (sector, sector), table), ψ)
        Cpm[i,j] = dot(ψ, matrix(ed_sp(i) * ed_sm(j), (sector, sector), table), ψ)
        Cmp[i,j] = dot(ψ, matrix(ed_sm(i) * ed_sp(j), (sector, sector), table), ψ)
    end
    return Czz, Cpm, Cmp
end

function ed_single_particle_benchmark(ψ, sectors, table, L, σ=nothing)
    G = zeros(ComplexF64, L, L)
    A = zeros(ComplexF64, L, L)
    spins = isnothing(σ) ? (1//2, -1//2) : (σ,)
    for spin in spins
        cstates = [matrix(ed_c(i, spin), (sectors.annihilate[spin], sectors.zero), table) * ψ for i in 1:L]
        cdstates = [matrix(ed_cd(i, spin), (sectors.create[spin], sectors.zero), table) * ψ for i in 1:L]
        for i in 1:L, j in 1:L
            G[i,j] += dot(cstates[i], cstates[j])
            A[i,j] += dot(cdstates[i], cdstates[j])
        end
    end
    return G, A
end

function ed_pairing_benchmark(ψ, sectors, table, L, onsite)
    if onsite
        pairs = [(i,) for i in 1:L]
        ops = [ed_onsite_singlet(i) for (i,) in pairs]
    else
        pairs = [(i,j) for i in 1:(L - 1) for j in (i + 1):L]
        ops = [ed_bond_singlet(i,j) for (i,j) in pairs]
    end
    states = [matrix(op, (sectors.minus2, sectors.zero), table) * ψ for op in ops]
    P = [dot(states[a], states[b]) for a in eachindex(pairs), b in eachindex(pairs)]
    return pairs, P
end

function u1_pair_states(gs, L, filling, onsite)
    emu_l = e_min(ComplexF64, U1Irrep, U1Irrep; side=:L, spin=:up, filling=filling)
    emd_l = e_min(ComplexF64, U1Irrep, U1Irrep; side=:L, spin=:down, filling=filling)
    if onsite
        pairs = [(i,) for i in 1:L]
        states = [
            chargedMPS(emd_l, chargedMPS(emu_l, gs, i), i) -
            chargedMPS(emu_l, chargedMPS(emd_l, gs, i), i)
            for (i,) in pairs
        ]
    else
        pairs = [(i,j) for i in 1:(L - 1) for j in (i + 1):L]
        states = [
            chargedMPS(emd_l, chargedMPS(emu_l, gs, j), i) -
            chargedMPS(emu_l, chargedMPS(emd_l, gs, j), i)
            for (i,j) in pairs
        ]
    end
    return pairs, states
end

const BOND_ORDER_PREDICATES = [
    (i,j,k,l) -> i < j < k < l,
    (i,j,k,l) -> i < j == k < l,
    (i,j,k,l) -> i < k < j < l,
    (i,j,k,l) -> i < k < j == l,
    (i,j,k,l) -> i == k < j < l,
    (i,j,k,l) -> i == k < j == l,
    (i,j,k,l) -> i < k < l < j,
    (i,j,k,l) -> i == k < l < j,
    (i,j,k,l) -> k < i < j < l,
    (i,j,k,l) -> k < i < j == l,
    (i,j,k,l) -> k < i < l < j,
    (i,j,k,l) -> k < i == l < j,
    (i,j,k,l) -> k < l < i < j,
]

function random_bond_case(L, predicate)
    while true
        i, j, k, l = rand(1:L, 4)
        if i < j && k < l && predicate(i,j,k,l)
            return (i,j), (k,l)
        end
    end
end

function test_u1_pairing_benchmark(gs, ψed, sectors, table, L, filling)
    errors = Float64[]
    for onsite in (false, true)
        pairs, P = ed_pairing_benchmark(ψed, sectors, table, L, onsite)
        _, states = u1_pair_states(gs, L, filling, onsite)
        sd = singlet_dagger(ComplexF64, U1Irrep, U1Irrep; onsite, filling)
        sl = singlet(ComplexF64, U1Irrep, U1Irrep; onsite, side=:R, filling)
        if onsite
            P_mps = [dot(states[a], states[b]) for a in eachindex(states), b in eachindex(states)] ./ 2
            @test isapprox(P_mps, P; atol=ED_TOL_OBS)
            push!(errors, maximum(abs.(P_mps - P)))
            P_kernel = [correlator(gs, sd, sl, pairs[a], pairs[b]) for a in eachindex(pairs), b in eachindex(pairs)]
            @test isapprox(P_kernel, P; atol=ED_TOL_OBS)
            push!(errors, maximum(abs.(P_kernel - P)))
        else
            state_errors = Float64[]
            kernel_errors = Float64[]
            for predicate in BOND_ORDER_PREDICATES
                ij, kl = random_bond_case(L, predicate)
                a, b = findfirst(==(ij), pairs), findfirst(==(kl), pairs)
                value = dot(states[a], states[b]) / 2
                @test isapprox(value, P[a,b]; atol=ED_TOL_OBS)
                push!(state_errors, abs(value - P[a,b]))
                value_kernel = correlator(gs, sd, sl, ij, kl)
                @test isapprox(value_kernel, P[a,b]; atol=ED_TOL_OBS)
                push!(kernel_errors, abs(value_kernel - P[a,b]))
            end
            push!(errors, maximum(state_errors), maximum(kernel_errors))
        end
    end
    return errors
end

function test_spin_benchmark(gs, ψed, sectors, table, ops, L)
    Czz, Cpm, Cmp = ed_spin_benchmark(ψed, sectors.zero, table, L)
    Cpm_mps = [correlator(gs, ops.sp_l, ops.sm_r, (i,), (j,)) for i in 1:L, j in 1:L]
    Cmp_mps = [correlator(gs, ops.sm_l, ops.sp_r, (i,), (j,)) for i in 1:L, j in 1:L]
    Cpm_ref = isnothing(ops.sz) ? Czz + (Cpm + Cmp) / 2 : Cpm
    Cmp_ref = isnothing(ops.sz) ? Czz + (Cpm + Cmp) / 2 : Cmp
    @test isapprox(Cpm_mps, Cpm_ref; atol=ED_TOL_OBS)
    @test isapprox(Cmp_mps, Cmp_ref; atol=ED_TOL_OBS)
    if !isnothing(ops.sz)
        Czz_mps = [correlator(gs, ops.sz, ops.sz, (i,), (j,)) for i in 1:L, j in 1:L]
        @test isapprox(Czz_mps, Czz; atol=ED_TOL_OBS)
    end
    return maximum(abs.(Cpm_mps - Cpm_ref)), maximum(abs.(Cmp_mps - Cmp_ref))
end

function test_single_particle_benchmark(gs, ψed, sectors, table, ops, L, σ=nothing)
    G, A = ed_single_particle_benchmark(ψed, sectors, table, L, σ)
    G_mps = [correlator(gs, ops.cp_l, ops.cm_r, (i,), (j,)) for i in 1:L, j in 1:L]
    A_mps = [correlator(gs, ops.cm_l, ops.cp_r, (i,), (j,)) for i in 1:L, j in 1:L]
    @test isapprox(G_mps, G; atol=ED_TOL_OBS)
    @test isapprox(A_mps, -A; atol=ED_TOL_OBS)
    return maximum(abs.(G_mps - G)), maximum(abs.(A_mps + A))
end

function test_pairing_benchmark(gs, ψed, sectors, table, ops, L)
    errors = Float64[]
    for onsite in (false, true)
        pairs, P = ed_pairing_benchmark(ψed, sectors, table, L, onsite)
        sd, sl = onsite ? (ops.sd_onsite, ops.sl_onsite) : (ops.sd, ops.sl)
        if onsite
            P_mps = [correlator(gs, sd, sl, pairs[a], pairs[b]) for a in eachindex(pairs), b in eachindex(pairs)]
            @test isapprox(P_mps, P; atol=ED_TOL_OBS)
            push!(errors, maximum(abs.(P_mps - P)))
        else
            bond_errors = Float64[]
            for predicate in BOND_ORDER_PREDICATES
                ij, kl = random_bond_case(L, predicate)
                a, b = findfirst(==(ij), pairs), findfirst(==(kl), pairs)
                value = correlator(gs, sd, sl, ij, kl)
                @test isapprox(value, P[a,b]; atol=ED_TOL_OBS)
                push!(bond_errors, abs(value - P[a,b]))
            end
            push!(errors, maximum(bond_errors))
        end
    end
    return errors
end

function number_sectors(L, F)
    zero = BinaryBases(2L, ℕ(F))
    annihilate = Dict(1//2 => BinaryBases(2L, ℕ(F - 1)), -1//2 => BinaryBases(2L, ℕ(F - 1)))
    create = Dict(1//2 => BinaryBases(2L, ℕ(F + 1)), -1//2 => BinaryBases(2L, ℕ(F + 1)))
    return (zero=zero, annihilate=annihilate, create=create, minus2=BinaryBases(2L, ℕ(F - 2)))
end

function sz_sectors(L, F)
    sw, su = 1:L, (L + 1):(2L)
    sector(S) = BinaryBases(sw, su, 𝕊ᶻ(S))
    zero = sector(F)
    annihilate = Dict(1//2 => sector(F - 1//2), -1//2 => sector(F + 1//2))
    create = Dict(1//2 => sector(F + 1//2), -1//2 => sector(F - 1//2))
    return (zero=zero, annihilate=annihilate, create=create, minus2=zero)
end

function dcorrelator_ed(t, lattice, hilbert, term)
    bs = BinaryBases(8, ℕ(4))
    bs₁ =  BinaryBases(8, ℕ(3))
    bs₂ =  BinaryBases(8, ℕ(5))
    ops = OperatorGenerator(bonds(lattice, 1), hilbert, term)
    table = Table(hilbert, Metric(EDKind(hilbert), hilbert))
    Hₘ = matrix(expand(ops), (bs, bs), table) 
    vals, vecs = eigen(Matrix(Hₘ))
    Hₘ2 = matrix(expand(ops), (bs₂, bs₂), table) 
    vals2, vecs2 = eigen(Matrix(Hₘ2))
    id = sort(collect(keys(table)), by = x -> table[x])
    ops₁, ops₂ = [Operator(1, 𝕔(key[2], key[3], key[1])) for key in id], [Operator(1, 𝕔⁺(key[2], key[3], key[1])) for key in id] 
    ops₁, ops₂ = [ops₁[i] + ops₁[i+length(ops₁)÷2] for i in 1:length(ops₁)÷2], [ops₂[i] + ops₂[i+length(ops₂)÷2] for i in 1:length(ops₂)÷2]
    opm₁, opm₂ = [matrix(op, (bs₁, bs), table) for op in ops₁], [matrix(op, (bs₂, bs), table) for op in ops₂]
    ccd = zeros(ComplexF64, length(opm₂), length(opm₂))
    for i in 1:length(opm₂)
        for j in 1:length(opm₂)
            for m in 1:length(vals2)
                ccd[i, j] += exp(im*vals[1]*t)*exp(-vals2[m]*t*im)*conj(dot(vecs2[:,m],opm₂[i]*vecs[:,1]))*dot(vecs2[:,m],opm₂[j]*vecs[:,1])
            end
        end
    end
    return -im*ccd
end

function trrho(beta, lattice, hilbert, term)
    bs = BinaryBases(8)
    ops = OperatorGenerator(bonds(lattice, 1), hilbert, term)
    table = Table(hilbert, OperatorIndexToTuple(:spin, :site, :orbital))
    Hₘ = matrix(expand(ops), (bs, bs), table) 
    vals, vecs = eigen(Matrix(Hₘ))
    Z = 0
    for n in 1:length(vals)
        Z += exp(-vals[n]*beta)
    end
    return Z
end

@testset "ED benchmark" begin
    elt = ComplexF64
    N = 8
    L = 8
    unitcell = Lattice([0.0, 0.0]; vectors=[[1.0, 0.0]])
    lattice = Lattice(unitcell, (L,), ('o',))
    hilbert = Hilbert(site=>Fock{:f}(1, 2) for site=1:length(lattice))
    table = Table(hilbert, Metric(EDKind(hilbert), hilbert))
    t = Hopping(:t, ComplexF64(-1.0), 1; amplitude = b->b.points[1].site < b.points[2].site ? 1+0.5im : 1-0.5im)
    U = Hubbard(:U, 8.0)
    truncdims = [64, 64, 128, 256, 256, 256]

    @testset "spin-SU2 x particle-U1" begin
        filling = (1, 2)
        F = L ÷ 2
        st = randFiniteMPS(elt, SU2Irrep, U1Irrep, L; filling=filling)
        H = hubbard(elt, SU2Irrep, U1Irrep, Custom(lattice); t=-1-0.5im, U=8, filling=filling)
        gs, env, E0 = dmrg2!(st, H, truncdims; save=false, verbose=false, alg_eigsolve=ED_EIGSOLVE, etol=1e-12)

        ed = ED(lattice, hilbert, (t, U), ℕ(F))
        eigensystem = eigen(ed; nev=1)
        ψed = eigensystem.vectors[1]
        E_ed = eigensystem.values[1]
        sectors = number_sectors(L, F)
        @test isapprox(E0, E_ed; atol=ED_TOL_ENERGY)

        spin_ops = (
            sp_l=S_plus(elt, SU2Irrep, U1Irrep; side=:L, filling=filling),
            sp_r=S_plus(elt, SU2Irrep, U1Irrep; side=:R, filling=filling),
            sm_l=S_min(elt, SU2Irrep, U1Irrep; side=:L, filling=filling),
            sm_r=S_min(elt, SU2Irrep, U1Irrep; side=:R, filling=filling),
            sz=nothing,
        )
        spin_errors = test_spin_benchmark(gs, ψed, sectors, table, spin_ops, L)

        single_ops = (
            cp_l=e_plus(elt, SU2Irrep, U1Irrep; side=:L, filling=filling),
            cp_r=e_plus(elt, SU2Irrep, U1Irrep; side=:R, filling=filling),
            cm_l=e_min(elt, SU2Irrep, U1Irrep; side=:L, filling=filling),
            cm_r=e_min(elt, SU2Irrep, U1Irrep; side=:R, filling=filling),
        )
        single_errors = test_single_particle_benchmark(gs, ψed, sectors, table, single_ops, L)

        pair_ops = (
            sd=singlet_dagger(elt, SU2Irrep, U1Irrep; filling=filling),
            sl=singlet(elt, SU2Irrep, U1Irrep; filling=filling, side=:R),
            sd_onsite=singlet_dagger(elt, SU2Irrep, U1Irrep; onsite=true, filling=filling),
            sl_onsite=singlet(elt, SU2Irrep, U1Irrep; onsite=true, filling=filling, side=:R),
        )
        pair_errors = test_pairing_benchmark(gs, ψed, sectors, table, pair_ops, L)

        plan = CorrelationPlan(gs)
        add_pairing!(plan, :pair; operators=(pair_ops.sd, pair_ops.sl),
            lattice=Custom(lattice), neighbors=Neighbors(1=>1), orbitals=(1, 1),
            is=[1], js=[3])
        wrapped = [correlator(plan; parallel=mode).pair for mode in (1, 2)]
        @test all(x -> eltype(x) === ComplexF64, wrapped)
        @test isapprox(wrapped[1], wrapped[2]; atol=ED_TOL_OBS)
        @printf("SU2xU1: |ΔE|=%.2e, spin=%.2e/%.2e, single=%.2e/%.2e, pair=%.2e/%.2e\n",
            abs(E0-E_ed), spin_errors..., single_errors..., pair_errors...)
    end

    @testset "spin-SU2 only, Sz = 1/2 sector" begin
        H = hubbard(elt, SU2Irrep, Custom(lattice); t=-1.0-0.5im, U=8.0)
        vs = repeat([Vect[(FermionParity ⊠ SU2Irrep)]((Int(!isinteger(i)), i) => 1 for i in 0:1//2:1),], L - 1)
        st = FiniteMPS(rand, elt, physicalspace(H), vs; right=Vect[(FermionParity ⊠ SU2Irrep)]((1, 1/2) => 1))
        gs, env, E0 = dmrg2!(st, H, truncdims; save=false, verbose=false, alg_eigsolve=ED_EIGSOLVE, etol=1e-12)

        ed = ED(lattice, hilbert, (t, U), 𝕊ᶻ(1//2))
        eigensystem = eigen(ed; nev=1)
        ψed = eigensystem.vectors[1]
        E_ed = eigensystem.values[1]
        sectors = sz_sectors(L, 1//2)
        @test isapprox(E0, E_ed; atol=ED_TOL_ENERGY)

        spin_ops = (
            sp_l=S_plus(elt, SU2Irrep; side=:L),
            sp_r=S_plus(elt, SU2Irrep; side=:R),
            sm_l=S_min(elt, SU2Irrep; side=:L),
            sm_r=S_min(elt, SU2Irrep; side=:R),
            sz=nothing,
        )
        spin_errors = test_spin_benchmark(gs, ψed, sectors, table, spin_ops, L)

        single_ops = (
            cp_l=e_plus(elt, SU2Irrep; side=:L),
            cp_r=e_plus(elt, SU2Irrep; side=:R),
            cm_l=e_min(elt, SU2Irrep; side=:L),
            cm_r=e_min(elt, SU2Irrep; side=:R),
        )
        single_errors = test_single_particle_benchmark(gs, ψed, sectors, table, single_ops, L)

        pair_ops = (
            sd=singlet_dagger(elt, SU2Irrep),
            sl=singlet(elt, SU2Irrep; side=:R),
            sd_onsite=singlet_dagger(elt, SU2Irrep; onsite=true),
            sl_onsite=singlet(elt, SU2Irrep; onsite=true, side=:R),
        )
        pair_errors = test_pairing_benchmark(gs, ψed, sectors, table, pair_ops, L)
        @printf("SU2:    |ΔE|=%.2e, spin=%.2e/%.2e, single=%.2e/%.2e, pair=%.2e/%.2e\n",
            abs(E0-E_ed), spin_errors..., single_errors..., pair_errors...)
    end

    @testset "spin-U1 x particle-U1" begin
        filling = (1, 1)
        F = L
        st = randFiniteMPS(elt, U1Irrep, U1Irrep, L; filling=filling)
        H = hamiltonian((t, U), lattice, hilbert; filling=filling)
        gs, env, E0 = dmrg2!(st, H, truncdims; save=false, verbose=false, alg_eigsolve=ED_EIGSOLVE, etol=1e-12)

        ed = ED(lattice, hilbert, (t, U), ℕ(F))
        eigensystem = eigen(ed; nev=1)
        ψed = eigensystem.vectors[1]
        E_ed = eigensystem.values[1]
        sectors = number_sectors(L, F)
        @test isapprox(E0, E_ed; atol=ED_TOL_ENERGY)

        spin_ops = (
            sp_l=S_plus(elt, U1Irrep, U1Irrep; side=:L, filling=filling),
            sp_r=S_plus(elt, U1Irrep, U1Irrep; side=:R, filling=filling),
            sm_l=S_min(elt, U1Irrep, U1Irrep; side=:L, filling=filling),
            sm_r=S_min(elt, U1Irrep, U1Irrep; side=:R, filling=filling),
            sz=S_z(elt, U1Irrep, U1Irrep; filling=filling),
        )
        spin_errors = test_spin_benchmark(gs, ψed, sectors, table, spin_ops, L)

        single_errors = zeros(Float64, 2, 2)
        for (row, (σ, spin)) in enumerate(((1//2, :up), (-1//2, :down)))
            single_ops = (
                cp_l=e_plus(elt, U1Irrep, U1Irrep; side=:L, spin=spin, filling=filling),
                cp_r=e_plus(elt, U1Irrep, U1Irrep; side=:R, spin=spin, filling=filling),
                cm_l=e_min(elt, U1Irrep, U1Irrep; side=:L, spin=spin, filling=filling),
                cm_r=e_min(elt, U1Irrep, U1Irrep; side=:R, spin=spin, filling=filling),
            )
            single_errors[row,:] .= test_single_particle_benchmark(gs, ψed, sectors, table, single_ops, L, σ)
        end

        pair_errors = test_u1_pairing_benchmark(gs, ψed, sectors, table, L, filling)
        @printf("U1xU1:  |ΔE|=%.2e, spin=%.2e/%.2e, single=%.2e, pair(bond state/kernel, onsite state/kernel)=%.2e/%.2e/%.2e/%.2e\n",
            abs(E0-E_ed), spin_errors..., maximum(single_errors), pair_errors...)
    end
    
    @testset "triangular-lattice form factors and 120-degree spin" begin
        filling = (1, 1)
        Ntri = 8
        tri_unitcell = Lattice([0.0, 0.0]; vectors=[[1.0, 0.0], [0.5, sqrt(3)/2]])
        tri_lattice = Lattice(tri_unitcell, (2, 4), ('p', 'p'))
        tri_hilbert = Hilbert(site=>Fock{:f}(1, 2) for site=1:length(tri_lattice))
        tri_table = Table(tri_hilbert, Metric(EDKind(tri_hilbert), tri_hilbert))
        H = hubbard(elt, SU2Irrep, U1Irrep, Custom(tri_lattice);
            t=-1-0.5im, U=8, filling=filling)
        st = randFiniteMPS(elt, SU2Irrep, U1Irrep, Ntri; filling=filling)
        gs, env, E0 = dmrg2!(st, H, truncdims;
            save=false, verbose=false, alg_eigsolve=ED_EIGSOLVE, etol=1e-12)

        ed = ED(tri_lattice, tri_hilbert, (t, U), ℕ(Ntri))
        eigensystem = eigen(ed; nev=1)
        ψed = eigensystem.vectors[1]
        E_ed = eigensystem.values[1]
        sectors = number_sectors(Ntri, Ntri)
        @test isapprox(E0, E_ed; atol=ED_TOL_ENERGY)

        sld = singlet_dagger(elt, SU2Irrep, U1Irrep; side=:L, filling=filling)
        sl = singlet(elt, SU2Irrep, U1Irrep; side=:R, filling=filling)
        tri_bonds = bonds(tri_lattice, Neighbors(1=>1))
        center_bonds = [filter(b -> any(p -> p.site == i, b.points), tri_bonds) for i in 1:Ntri]
        channels = (
            extended_s = b -> 1.0,
            d1 = b -> cos(2 * azimuth(rcoordinate(b))),
            d2 = b -> sin(2 * azimuth(rcoordinate(b))),
            chiral = b -> cis(2 * azimuth(rcoordinate(b))),
        )
        bond_indices(b) = Tuple(sort([p.site for p in b.points]))
        for f in channels, b in tri_bonds
            @test isapprox(f(reverse(b)), f(b); atol=1e-12)
        end

        center_pairs = [(1, 1), (1, 2), (1, 8), (2, 7), (4, 5)]
        center_is = unique(first.(center_pairs))
        center_js = unique(last.(center_pairs))
        tri = Custom(tri_lattice)
        plan = CorrelationPlan(gs)
        for name in propertynames(channels)
            add_pairing!(plan, name; operators=(sld, sl), lattice=tri,
                neighbors=Neighbors(1=>1), orbitals=(1, 1),
                amplitude=getproperty(channels, name), intralayer=nothing,
                is=center_is, js=center_js)
        end
        results = correlator(plan; parallel=1)
        for name in propertynames(channels)
            f = getproperty(channels, name)
            states = map(1:Ntri) do r
                op = sum(f(b) * ed_bond_singlet(bond_indices(b)...) for b in center_bonds[r])
                return matrix(op, (sectors.minus2, sectors.zero), tri_table) * ψed
            end
            got = results[name]
            for (r, s) in center_pairs
                expected = dot(states[r], states[s])
                value = got[findfirst(==(r), center_is), findfirst(==(s), center_js)]
                @test isapprox(value, expected; atol=ED_TOL_OBS)
            end
        end

        # the four form factors share the same raw values: the joint plan needs no
        # more raw kernel calls than a single-channel plan
        plan_one = CorrelationPlan(gs)
        add_pairing!(plan_one, :extended_s; operators=(sld, sl), lattice=tri,
            neighbors=Neighbors(1=>1), orbitals=(1, 1), amplitude=channels.extended_s,
            intralayer=nothing, is=center_is, js=center_js)
        correlator(plan_one; parallel=1)
        @test raw_call_counts(plan).pair == raw_call_counts(plan_one).pair

        # repeated evaluation recomputes nothing, and a new channel that differs only
        # in its amplitudes reuses the cached raw values
        counts = raw_call_counts(plan)
        results_again = correlator(plan; parallel=1)
        @test raw_call_counts(plan) == counts
        @test results_again.chiral == results.chiral
        add_pairing!(plan, :extended_s_x2; operators=(sld, sl), lattice=tri,
            neighbors=Neighbors(1=>1), orbitals=(1, 1),
            amplitude=b -> 2 * channels.extended_s(b), intralayer=nothing,
            is=center_is, js=center_js)
        results_x2 = correlator(plan; parallel=1)
        @test raw_call_counts(plan) == counts
        # the form factor enters on both centers, so doubling it scales the result by 4
        @test isapprox(results_x2.extended_s_x2, 4 .* results.extended_s; atol=ED_TOL_OBS)

        # threaded and serial evaluation agree
        plan_s = CorrelationPlan(gs)
        plan_t = CorrelationPlan(gs)
        for p in (plan_s, plan_t)
            add_pairing!(p, :chiral; operators=(sld, sl), lattice=tri,
                neighbors=Neighbors(1=>1), orbitals=(1, 1), amplitude=channels.chiral,
                intralayer=nothing, is=center_is, js=center_js)
        end
        @test isapprox(correlator(plan_t; parallel=2).chiral,
            correlator(plan_s; parallel=1).chiral; atol=ED_TOL_OBS)

        spin_ops = (
            sp_l=S_plus(elt, SU2Irrep, U1Irrep; side=:L, filling=filling),
            sp_r=S_plus(elt, SU2Irrep, U1Irrep; side=:R, filling=filling),
            sm_l=S_min(elt, SU2Irrep, U1Irrep; side=:L, filling=filling),
            sm_r=S_min(elt, SU2Irrep, U1Irrep; side=:R, filling=filling),
            sz=nothing,
        )
        test_spin_benchmark(gs, ψed, sectors, tri_table, spin_ops, Ntri)
        Czz, Cpm, Cmp = ed_spin_benchmark(ψed, sectors.zero, tri_table, Ntri)
        C_ed = Czz + (Cpm + Cmp) / 2

        # one-site and two-site channels on the same plan: only their own raw work
        # is computed, the pairing raw values are reused from the cache
        counts_before = raw_call_counts(plan)
        add_one_site!(plan, :density; operator=number(elt, SU2Irrep, U1Irrep; filling=filling),
            lattice=tri, orbital=1)
        add_two_site!(plan, :spin; operators=(spin_ops.sp_l, spin_ops.sm_r),
            lattice=tri, orbital=1)
        results_full = correlator(plan; parallel=1)
        counts_after = raw_call_counts(plan)
        @test counts_after.pair == counts_before.pair
        @test counts_after.onesite == counts_before.onesite + Ntri
        @test counts_after.twosite == counts_before.twosite + Ntri^2
        ed_density = [dot(ψed, matrix(ed_cd(i, 1//2) * ed_c(i, 1//2) +
                ed_cd(i, -1//2) * ed_c(i, -1//2), (sectors.zero, sectors.zero), tri_table), ψed)
            for i in 1:Ntri]
        @test isapprox(results_full.density, ed_density; atol=ED_TOL_OBS)
        @test isapprox(results_full.spin, C_ed; atol=ED_TOL_OBS)

        C_mps = [correlator(gs, spin_ops.sp_l, spin_ops.sm_r, (i,), (j,))
            for i in 1:Ntri, j in 1:Ntri]
        rs = [tri_lattice[i] for i in 1:Ntri]
        ks = [[4π/3, 0.0], [-4π/3, 0.0]]
        sf_ed = static_structure_factor(C_ed, rs, ks)
        sf_mps = static_structure_factor(C_mps, rs, ks)
        @test isapprox(sf_mps, sf_ed; atol=ED_TOL_OBS)
        @printf("triangular: |ΔE|=%.2e, S(K) error=%.2e\n", abs(E0-E_ed),
            maximum(abs.(sf_mps-sf_ed)))
    end

    @testset "fast chargedMPS compression" begin
        filling = (1, 2)
        st = randFiniteMPS(elt, SU2Irrep, U1Irrep, N; filling=filling)
        H = hubbard(elt, SU2Irrep, U1Irrep, Custom(lattice); t=-1-0.5im, U=8, filling=filling)
        gs, env, E0 = dmrg2!(st, H, [64, 64, 128]; save=false, verbose=false)

        cm = e_min(elt, SU2Irrep, U1Irrep; filling=filling)

        # two-site compression (RAM and disk-backed environments) must reproduce
        # the exact chargedMPO contraction to machine precision: the initial
        # guess inherits gs's bond spaces and truncrank(128) keeps everything
        for j in (3, 6)
            ket_exact = chargedMPS(cm, gs, j)
            ket_ram   = chargedMPS(cm, gs, j, myDMRG2(; trunc=truncrank(128), maxiter=20))
            ket_disk  = chargedMPS(cm, gs, j, myDMRG2(; trunc=truncrank(128), maxiter=20); disk=true)
            @test abs(dot(ket_exact, ket_ram)) ≈ norm(ket_exact) * norm(ket_ram) atol=1e-10
            @test abs(dot(ket_exact, ket_disk)) ≈ norm(ket_exact) * norm(ket_disk) atol=1e-10
            @test sweep_dot(gs, cm, ket_ram) ≈ sweep_dot(gs, cm, ket_exact) atol=1e-10
        end

        # in-place form with an explicit mixed HalfFiniteEnvironments
        ψ₀ = randFiniteMPS(eltype(gs[1]), gs, cm)
        envs0 = HalfFiniteEnvironments(ψ₀, chargedMPO(cm, 5, N), gs)
        ψ_ip, envs0, ϵ = chargedMPS!(ψ₀, cm, gs, 5, myDMRG2(; trunc=truncrank(128), maxiter=20))
        ket_exact = chargedMPS(cm, gs, 5)
        @test abs(dot(ket_exact, ψ_ip)) ≈ norm(ket_exact) * norm(ψ_ip) atol=1e-10
        @test ϵ < 1e-6

        # one-site compression cannot grow the bond dimension (lossy by
        # construction, but must stay close at site 6): a `DMRG` polish has a
        # non-truncating gauge, so the zip-up warm start needs an explicit
        # truncation — the bonds are then capped by `alg_zipup`, not by `gs`
        ket1 = chargedMPS(cm, gs, 6, myDMRG1(; maxiter=30); alg_zipup=Zipup(; trunc=truncrank(128)))
        ket_exact = chargedMPS(cm, gs, 6)
        @test all(i -> dim(left_virtualspace(ket1, i)) <= 128, 1:N)
        @test abs(dot(ket_exact, ket1)) / (norm(ket_exact) * norm(ket1)) > 0.8
    end

    @testset "Dynamical Green's function" begin
        lattice = Lattice(unitcell, (4, ), ('o',))
        hilbert = Hilbert(site=>Fock{:f}(1, 2) for site=1:length(lattice))
        gf_ed = dcorrelator_ed(1.0, lattice, hilbert, (t, U))

        filling = (1, 1)
        st = randFiniteMPS(ComplexF64, SU2Irrep, U1Irrep, 4; filling=filling)
        truncdims = [64, 64, 64, 64]
        H = hubbard(ComplexF64, SU2Irrep, U1Irrep, Custom(lattice);t=-1-0.5im, U=8, filling=filling)
        gs, env ,E0 = dmrg2!(st, H, truncdims; save=false, verbose=false);
        cp = e_plus(ComplexF64, SU2Irrep, U1Irrep; filling=filling)
        gf_tdvp = dcorrelator(gs, H, cp, 1:4;
                            verbose=false,
                            save=false,
                            times=0:0.05:1.0,
                            n=3,
                            tdvp1 = myTDVP1_CBE(; D = 128),
                            tdvp2 = myTDVP2(; trunc=truncrank(128)),
                            )
        df = maximum(abs.((gf_tdvp[:,:,end].-gf_ed)))
        @printf("Dynamical Green's function: norm(G_tdvp-G_ed) = %.2e\n", df)
        @test  df < 1e-4
    end

    @testset "Time-split Gorkov Green's function" begin
        Lg = 4
        tg = 0:0.05:0.1
        Hg = hubbard_bilayer_2band(Float64, SU2Irrep, BilayerSquare(1, 1; norbit=2);
            tzz1z=-0.635, txx1z=0.005, txz2z=-0.034,
            muz=-0.691, mux=-0.324, Uz=1.5, Ux=1.5, Up=0.9, J=0.3,
            J1=-0.6, J2=0.3, UpJ2=0.75, spmz=0.2sqrt(2), spmx=0.3sqrt(2))
        vs = repeat([Vect[(FermionParity ⊠ SU2Irrep)](
            (Int(!isinteger(i)), i) => 1 for i in 0:(1//2):1),], Lg - 1)
        st = FiniteMPS(rand, ComplexF64, physicalspace(Hg), vs)
        gs, _, _ = dmrg2!(st, Hg, [8]; save=false, verbose=false,
            max_tailsweeps=1, etol=1e-9)
        cp = e_plus(Float64, SU2Irrep; side=:L)
        cm = e_min(Float64, SU2Irrep; side=:L)
        approxalg = myDMRG2(; tol=1e-8, maxiter=2, trunc=truncrank(64))
        tdvp1, tdvp2 = myTDVP1(), myTDVP2(; trunc=truncrank(64))
        kwargs = (times=tg, n=2, approxalg=approxalg,
            tdvp1=tdvp1, tdvp2=tdvp2, save=false, verbose=false)
        gc = dcorrelator(gs, Hg, cp, 1; anomalous=cm, kwargs...)
        ga = dcorrelator(gs, Hg, cm, Lg + 1; anomalous=cp, kwargs...)
        split = dcorrelator(gs, Hg, cp, cm; block=:gorkov,
            kwargs..., parallel_charged=2, parallel_tdvp2=2, parallel_tdvp1=2)
        @test maximum(abs, split[1:Lg, 1, :] .- (gc.G11 .+ ga.G11)) < 5e-7
        @test maximum(abs, split[1:Lg, Lg + 1, :] .- (gc.G12 .- ga.G12)) < 5e-7
        @test maximum(abs, split[(Lg + 1):(2Lg), 1, :] .- (-gc.G21 .+ ga.G21)) < 5e-7
        @test maximum(abs, split[(Lg + 1):(2Lg), Lg + 1, :] .- (gc.G22 .+ ga.G22)) < 5e-7
    end

    @testset "fast TDVP integration diagnostics" begin
        N = 4
        H = hubbard(ComplexF64, SU2Irrep, U1Irrep, FiniteChain(N);
                    t = -1.0, U = 8.0, filling = (1, 1))
        st = randFiniteMPS(ComplexF64, SU2Irrep, U1Irrep, N; filling = (1, 1))
        for alg in (myTDVP1(; krylovdim = 12),
                    myTDVP2(; trunc = truncrank(64), krylovdim = 12))
            ψref = complex(copy(st))
            ψfast = complex(copy(st))
            envref = MPSKit.environments(ψref, H, ψref)
            envfast = HalfFiniteEnvironments(ψfast, H)
            ψref, envref, _ = MPSKit.timestep!(ψref, H, 0.0, 0.02, alg, envref)
            infos = Any[]
            ψfast, envfast = fast_timestep!(ψfast, H, 0.0, 0.02, alg, envfast;
                                            integration_stats = infos)
            @test abs(dot(ψfast, ψref)) ≈ norm(ψfast) * norm(ψref) atol = 1e-9
            @test length(infos) == (alg isa TDVP ? 4N - 2 : 4N - 6)
            @test count(info -> info.kind == :AC2, infos) ==
                  (alg isa TDVP ? 0 : 2N - 2)
            @test count(info -> info.kind == :C, infos) ==
                  (alg isa TDVP ? 2N - 2 : 0)
            @test all(info -> info.converged == 1, infos)
            @test all(info -> info.krylovdim >= 0, infos)
            @test all(info -> info.numops >= 1 && 0 <= info.t_mv <= info.t_total, infos)
        end
    end

    @testset "Finite temperature" begin
        lattice = Lattice(unitcell, (4, ), ('o',))
        hilbert = Hilbert(site=>Fock{:f}(1, 2) for site=1:length(lattice))
        Z_ed = trrho(2.0, lattice, hilbert, (t, U))# β = 2.0
        H = hubbard(ComplexF64, SU2Irrep, U1Irrep, Custom(lattice);t=-1-0.5im, U=8)
        bs = 0:0.05:1.0 # max bs = β/2
        rho = evolve_mps(H, -im*bs; 
                            tdvp1 = myTDVP1_CBE(;D=128),
                            tdvp2 = myTDVP2(; trunc=truncrank(128)),
                            verbose=false,
                            save=false)
        Z_tdvp = dot(rho, rho)
        @printf("Finite temperature: Z_tdvp = %.12f, Z_ed = %.12f, |ΔZ| = %.2e\n", real(Z_tdvp), real(Z_ed), abs(Z_tdvp-Z_ed))
        @test isapprox(real(Z_tdvp), real(Z_ed); atol = 1e-4)
    end

end

@testset "DMRG update-level checkpoint and resume" begin
    Ly, Lx = 2, 4
    filling = (1, 1)
    coords = snake_2D([[0.0, 1.0], [sqrt(3) / 2, 1 / 2]],
        [o for j in 0:(Lx - 1) for o in (j < Lx - 1 ?
            [fill(iseven(j) ? 1 : -1, Ly - 1); 2] :
            fill(iseven(j) ? 1 : -1, Ly - 1))])
    lattice = Lattice(coords...; vectors = [[0.0, Float64(Ly)]])
    N = length(lattice)
    hilbert = Hilbert(site => Fock{:f}(1, 2) for site = 1:N)
    H = hamiltonian((Hopping(:t, -1.0, 1), Hubbard(:U, 8.0)), lattice, hilbert; filling)
    ψ0 = complex(randFiniteMPS(ComplexF64, U1Irrep, U1Irrep, N; filling))
    Ds = [16, 32]

    function run_captured(f)
        oldout = stdout
        rd, wr = redirect_stdout()
        local out
        try
            f()
            redirect_stdout(oldout)
            close(wr)
            out = read(rd, String)
        finally
            redirect_stdout(oldout)
        end
        return out
    end

    mktempdir() do root
        # uninterrupted reference (in-RAM environments)
        ψref = copy(ψ0)
        _, _, Eref = dmrg2!(ψref, H, Ds; filename = joinpath(root, "ref.jld2"),
            etol = 1e-12, max_tailsweeps = 2, verbose = 0)

        # (a) kill mid-L2R of sweep 1, then resume from a fresh copy of the
        # initial state with disk-backed environments (a process rerun)
        dir1 = joinpath(root, "a")
        ckpt1 = joinpath(dir1, "run.jld2")
        mkpath(dir1)
        ψi = copy(ψ0)
        @test_throws InterruptException dmrg2!(ψi, H, Ds;
            filename = ckpt1, disk = joinpath(dir1, "envs"),
            etol = 1e-12, max_tailsweeps = 2, verbose = 0, _interrupt_after = 5)
        @test isdir(joinpath(dir1, "envs", "run.jld2.updates.d"))
        ψr = copy(ψ0)
        out = run_captured() do
            dmrg2!(ψr, H, Ds; filename = ckpt1, disk = joinpath(dir1, "envs"),
                etol = 1e-12, max_tailsweeps = 2, verbose = 1)
        end
        @test occursin("resuming sweep 1 from right position 5", out)
        @test occursin(r"environments reused: [1-9]", out)
        @test abs(dot(ψr, ψref)) ≈ norm(ψr) * norm(ψref) atol = 1e-8
        @test !isdir(joinpath(dir1, "envs", "run.jld2.updates.d"))

        # (b) kill exactly at the sweep boundary (sweep 1 complete), resume
        # continues at sweep 2
        dir2 = joinpath(root, "b")
        ckpt2 = joinpath(dir2, "run.jld2")
        mkpath(dir2)
        ψb = copy(ψ0)
        @test_throws InterruptException dmrg2!(ψb, H, Ds;
            filename = ckpt2, disk = joinpath(dir2, "envs"),
            etol = 1e-12, max_tailsweeps = 2, verbose = 0, _interrupt_after = 13)
        ψb2 = copy(ψ0)
        out = run_captured() do
            dmrg2!(ψb2, H, Ds; filename = ckpt2, disk = joinpath(dir2, "envs"),
                etol = 1e-12, max_tailsweeps = 2, verbose = 1)
        end
        @test occursin("resuming sweep 1 (sweep complete)", out)
        @test abs(dot(ψb2, ψref)) ≈ norm(ψb2) * norm(ψref) atol = 1e-8

        # (c) DMRG1 + CBE (deterministic rsvd=false), killed in the R2L half
        alg_expand = CBEExpand(; trunc = truncrank(2), rsvd = false)
        ψref1 = copy(ψ0)
        _, _, Eref1 = dmrg1!(ψref1, H, Ds; alg_expand,
            filename = joinpath(root, "ref1.jld2"),
            etol = 1e-12, max_tailsweeps = 2, verbose = 0)
        dir3 = joinpath(root, "c")
        ckpt3 = joinpath(dir3, "run.jld2")
        mkpath(dir3)
        ψc = copy(ψ0)
        @test_throws InterruptException dmrg1!(ψc, H, Ds; alg_expand,
            filename = ckpt3, disk = joinpath(dir3, "envs"),
            etol = 1e-12, max_tailsweeps = 2, verbose = 0, _interrupt_after = 10)
        ψc2 = copy(ψ0)
        _, _, Ec = dmrg1!(ψc2, H, Ds; alg_expand,
            filename = ckpt3, disk = joinpath(dir3, "envs"),
            etol = 1e-12, max_tailsweeps = 2, verbose = 0)
        @test Ec ≈ Eref1 atol = 1e-8
        @test abs(dot(ψc2, ψref1)) ≈ norm(ψc2) * norm(ψref1) atol = 1e-8

        # (d) a mismatching schedule discards the checkpoint directory and
        # starts fresh
        dir4 = joinpath(root, "d")
        ckpt4 = joinpath(dir4, "run.jld2")
        mkpath(dir4)
        ψd = copy(ψ0)
        @test_throws InterruptException dmrg2!(ψd, H, Ds;
            filename = ckpt4, etol = 1e-12, max_tailsweeps = 2, verbose = 0,
            _interrupt_after = 3)
        ψd2 = copy(ψ0)
        @test_logs (:info, r"update-level checkpoint discarded") match_mode = :any begin
            dmrg2!(ψd2, H, [16, 64]; filename = ckpt4,
                etol = 1e-12, max_tailsweeps = 2, verbose = 0)
        end
        @test !isdir(ckpt4 * ".updates.d")

        # (e) an explicit updatedir remains independent of environment backing,
        # including when the resumed run keeps environments in RAM
        dir5 = joinpath(root, "e")
        ckpt5 = joinpath(dir5, "run.jld2")
        updates5 = joinpath(dir5, "updates")
        mkpath(dir5)
        ψe = copy(ψ0)
        @test_throws InterruptException dmrg2!(ψe, H, Ds;
            filename = ckpt5, disk = joinpath(dir5, "envs"), updatedir = updates5,
            etol = 1e-12, max_tailsweeps = 2, verbose = 0, _interrupt_after = 5)
        @test isdir(joinpath(updates5, "run.jld2.updates.d"))
        ψe2 = copy(ψ0)
        out = run_captured() do
            dmrg2!(ψe2, H, Ds; filename = ckpt5, disk = false, updatedir = updates5,
                etol = 1e-12, max_tailsweeps = 2, verbose = 1)
        end
        @test occursin("resuming sweep 1 from right position 5", out)
        @test abs(dot(ψe2, ψref)) ≈ norm(ψe2) * norm(ψref) atol = 1e-8
        @test !isdir(joinpath(updates5, "run.jld2.updates.d"))
    end
end


const SU2SU2_SECTOR = FermionParity ⊠ SU2Irrep ⊠ SU2Irrep

function su2su2_bond_space(k)
    entries = Pair{SU2SU2_SECTOR, Int}[]
    for parity in 0:1, spin in 0:(1//2):(k//2), charge in 0:(1//2):(k//2)
        isodd(Int(2 * spin)) == (parity == 1) || continue
        mod(Int(2 * charge), 2) == mod(k - parity, 2) || continue
        push!(entries, SU2SU2_SECTOR(parity, spin, charge) => 1)
    end
    return Vect[SU2SU2_SECTOR](entries...)
end

function su2su2_test_cases()
    chain_coords = [[Float64(i), 0.0] for i in 0:7]
    chain_bonds = [(i, i + 1) for i in 1:7]
    chain_phases = [isodd(i) ? 1 : -1 for i in 1:8]

    square_coords = [[Float64(x), Float64(y)] for x in 0:1 for y in 0:3]
    square_bonds = Tuple{Int, Int}[]
    for i in 1:8, j in (i + 1):8
        sum(abs.(square_coords[i] - square_coords[j])) == 1 && push!(square_bonds, (i, j))
    end
    square_phases = [isodd(Int(r[1] + r[2])) ? -1 : 1 for r in square_coords]

    a1 = [sqrt(3), 0.0]
    a2 = [sqrt(3) / 2, 3 / 2]
    δ = [sqrt(3) / 2, 1 / 2]
    honeycomb_coords = Vector{Vector{Float64}}()
    honeycomb_phases = Int[]
    A = zeros(Int, 2, 2)
    B = zeros(Int, 2, 2)
    for mx in 1:2, my in 1:2
        r = (mx - 1) * a1 + (my - 1) * a2
        A[mx, my] = length(honeycomb_coords) + 1
        push!(honeycomb_coords, r)
        push!(honeycomb_phases, 1)
        B[mx, my] = length(honeycomb_coords) + 1
        push!(honeycomb_coords, r + δ)
        push!(honeycomb_phases, -1)
    end
    honeycomb_bonds = Tuple{Int, Int}[]
    for mx in 1:2, my in 1:2
        push!(honeycomb_bonds, (A[mx, my], B[mx, my]))
        mx < 2 && push!(honeycomb_bonds, (A[mx + 1, my], B[mx, my]))
        my < 2 && push!(honeycomb_bonds, (A[mx, my + 1], B[mx, my]))
    end

    return (
        chain=(coords=chain_coords, bonds=chain_bonds, phases=chain_phases,
            reference=-34.42083140003747),
        square=(coords=square_coords, bonds=square_bonds, phases=square_phases,
            reference=-35.025922805690726),
        honeycomb=(coords=honeycomb_coords, bonds=honeycomb_bonds, phases=honeycomb_phases,
            reference=-34.602902459767726),
    )
end

function su2su2_dmrg(coords, phases; return_state=false)
    custom = Custom(Lattice(coords...))
    N = length(coords)
    H = hubbard(Float64, SU2Irrep, SU2Irrep, custom; t=-1.0, U=8.0, s=phases)
    pspace = Vect[SU2SU2_SECTOR]((0, 0, 1//2) => 1, (1, 1//2, 0) => 1)
    ψ0 = FiniteMPS(rand, ComplexF64, fill(pspace, N), [su2su2_bond_space(k) for k in 1:(N - 1)])
    alg = DynamicalCorrelators._default_alg_eigsolve(48; tol=1e-10, eager=false)
    ψ, envs, E = dmrg2!(ψ0, H, [32, 64, 128, 256]; save=false, verbose=false,
        alg_eigsolve=alg, etol=1e-10, max_tailsweeps=20)
    return return_state ? (ψ, E) : E
end

function _corr_matrix(gs, left, right)
    L = length(gs)
    return [correlator(gs, left, right, (i,), (j,)) for i in 1:L, j in 1:L]
end

function _dot_matrix(gs, op)
    states = [chargedMPS(op, gs, i) for i in 1:length(gs)]
    return [dot(states[i], states[j]) for i in 1:length(gs), j in 1:length(gs)]
end

function _fermion_correlation_data(gs, symmetry; spin=nothing)
    filling = (1, 1)
    if symmetry === :u1u1
        cpl = e_plus(ComplexF64, U1Irrep, U1Irrep; side=:L, spin, filling)
        cmr = e_min(ComplexF64, U1Irrep, U1Irrep; side=:R, spin, filling)
        cml = e_min(ComplexF64, U1Irrep, U1Irrep; side=:L, spin, filling)
        cpr = e_plus(ComplexF64, U1Irrep, U1Irrep; side=:R, spin, filling)
    elseif symmetry === :su2u1
        cpl = e_plus(ComplexF64, SU2Irrep, U1Irrep; side=:L, filling)
        cmr = e_min(ComplexF64, SU2Irrep, U1Irrep; side=:R, filling)
        cml = e_min(ComplexF64, SU2Irrep, U1Irrep; side=:L, filling)
        cpr = e_plus(ComplexF64, SU2Irrep, U1Irrep; side=:R, filling)
    else
        cpl = e_plus(ComplexF64, SU2Irrep, SU2Irrep; side=:L)
        cmr = e_min(ComplexF64, SU2Irrep, SU2Irrep; side=:R)
        cml = e_min(ComplexF64, SU2Irrep, SU2Irrep; side=:L)
        cpr = e_plus(ComplexF64, SU2Irrep, SU2Irrep; side=:R)
    end
    return (
        Gc=_corr_matrix(gs, cpl, cmr),
        Ac=_corr_matrix(gs, cml, cpr),
        Gd=_dot_matrix(gs, cml),
        Ad=_dot_matrix(gs, cpl),
    )
end

function su2su2_ed(coords)
    N = length(coords)
    lattice = Lattice(coords...)
    hilbert = Hilbert(site => Fock{:f}(1, 2) for site in 1:N)
    terms = (Hopping(:t, -1.0, 1), Hubbard(:U, 8.0), Onsite(:mu, -4.0))
    ed = ED(lattice, hilbert, terms, ℕ(N))
    return eigen(ed; nev=1).values[1]
end

@testset "SU2×SU2 Hubbard open lattices" begin
    for (name, case) in pairs(su2su2_test_cases())
        @testset "$name" begin
            coords, mbonds, phases, reference = case
            N = length(coords)
            @test N == 8
            custom = Custom(Lattice(coords...))
            @test eta_phases(custom; s=:auto) == phases
            qbonds = Set(
                (min(b.points[1].site, b.points[2].site), max(b.points[1].site, b.points[2].site))
                for b in bonds(custom.lattice, Neighbors(1=>1))
            )
            @test qbonds == Set((min(i, j), max(i, j)) for (i, j) in mbonds)

            Eed = su2su2_ed(coords)
            gs_ss, E = su2su2_dmrg(coords, phases; return_state=true)
            error = abs(E - Eed)
            @test isapprox(Eed, reference; atol=1e-10, rtol=1e-12)
            @test isapprox(E, Eed; atol=1e-10, rtol=1e-12)
            @printf("SU2SU2 %-9s N=%d U=8 |ΔE|=%.2e\n", name, N, error)

            if name === :chain
                @testset "correlator and charged-state relations" begin
                    alg = DynamicalCorrelators._default_alg_eigsolve(48; tol=1e-10, eager=false)
                    custom = Custom(Lattice(coords...))
                    Hsu = hubbard(Float64, SU2Irrep, U1Irrep, custom;
                        t=-1.0, U=8.0, mu=4.0, filling=(1, 1))
                    ψsu = randFiniteMPS(ComplexF64, SU2Irrep, U1Irrep, N; md=10, filling=(1, 1))
                    gs_su, envs_su, Esu = dmrg2!(ψsu, Hsu, [32, 64, 128, 256];
                        save=false, verbose=false, alg_eigsolve=alg,
                        etol=1e-10, max_tailsweeps=20)

                    hilbert = Hilbert(site => Fock{:f}(1, 2) for site in 1:N)
                    terms = (Hopping(:t, -1.0, 1), Hubbard(:U, 8.0), Onsite(:mu, -4.0))
                    Hu1 = hamiltonian(terms, custom.lattice, hilbert; filling=(1, 1))
                    ψu1 = randFiniteMPS(ComplexF64, U1Irrep, U1Irrep, N; md=10, filling=(1, 1))
                    gs_u1, envs_u1, Eu1 = dmrg2!(ψu1, Hu1, [32, 64, 128, 256];
                        save=false, verbose=false, alg_eigsolve=alg,
                        etol=1e-10, max_tailsweeps=20)
                    @test isapprox(Esu, E; atol=ED_TOL_OBS)
                    @test isapprox(Eu1, E; atol=ED_TOL_OBS)

                    up = _fermion_correlation_data(gs_u1, :u1u1; spin=:up)
                    down = _fermion_correlation_data(gs_u1, :u1u1; spin=:down)
                    u1 = (;
                        Gc=up.Gc + down.Gc,
                        Ac=up.Ac + down.Ac,
                        Gd=up.Gd + down.Gd,
                        Ad=up.Ad + down.Ad,
                    )
                    su = _fermion_correlation_data(gs_su, :su2u1)
                    ss = _fermion_correlation_data(gs_ss, :su2su2)

                    # U1U1 spin summation gives the SU2U1 multiplet result.
                    for field in (:Gc, :Ac, :Gd, :Ad)
                        @test isapprox(getfield(u1, field), getfield(su, field); atol=ED_TOL_OBS)
                    end

                    # The charged-state dot and the tensor correlator share the
                    # fermionic exchange sign: Gc=Gd and Ac=-Ad.
                    for data in (u1, su)
                        @test isapprox(data.Gc, data.Gd; atol=ED_TOL_OBS)
                        @test isapprox(data.Ac, -data.Ad; atol=ED_TOL_OBS)
                    end
                    # The full SU2SU2 IROP obeys the same fermionic exchange
                    # sign between the tensor correlator and charged-state dot.
                    @test isapprox(ss.Gc, ss.Gd; atol=ED_TOL_OBS)
                    @test isapprox(ss.Ac, -ss.Ad; atol=ED_TOL_OBS)

                    # The full SU2SU2 IROP overlap is Gd+Ad, equivalently
                    # Gc-Ac with the current tensor-correlator convention.
                    @test isapprox(ss.Gd, su.Gd + su.Ad; atol=ED_TOL_OBS)
                    @test isapprox(ss.Ad, su.Gd + su.Ad; atol=ED_TOL_OBS)
                    @test isapprox(ss.Gc, su.Gc - su.Ac; atol=ED_TOL_OBS)
                    @test isapprox(ss.Ac, -(su.Gc - su.Ac); atol=ED_TOL_OBS)
                end
            end
        end
    end
end
