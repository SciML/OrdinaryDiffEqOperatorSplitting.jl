using SciMLTesting
using OrdinaryDiffEqOperatorSplitting
using JET
using Test

run_qa(
    OrdinaryDiffEqOperatorSplitting;
    ei_kwargs = (;
        all_qualified_accesses_are_public = (;
            ignore = (
                # Broadcast overloading has no public spelling for these two:
                # `Base.Broadcast` marks `dotview`, `broadcastable` and
                # `BroadcastStyle` public but not `materialize!` or the
                # `Broadcasted` type they dispatch on, and neither has an alias.
                # src/config_tree.jl needs both to give `opt[...] .= x` its
                # subtree-fill meaning.
                :Broadcasted, :materialize!,
                # https://github.com/SciML/OrdinaryDiffEq.jl/pull/4111 makes this
                # public alongside the rest of the per-algorithm controller
                # defaults. Drop once a release carrying it is registered.
                :failfactor_default,
            ),
        ),
        no_stale_explicit_imports = (;
            ignore = (
                # `MessageLevel` is imported for the `@verbosity_specifier`
                # expansion in src/OrdinaryDiffEqOperatorSplitting.jl, which
                # validates toggle values against it. Source analysis cannot see
                # a use inside a macro expansion, so the import reads as stale.
                :MessageLevel,
            ),
        ),
    ),
)

@testset "time queue re-sync" begin
    OS = OrdinaryDiffEqOperatorSplitting
    BH = OS.BinaryHeaps
    heap = BH.BinaryHeap{Float64, BH.FasterForward}(Float64[])
    times = [0.1, 0.2, 0.3]

    # Past every scheduled time, in either direction, there is nothing to rebuild.
    OS._sync_queue!(heap, times, 0.5, 1.0)
    OS._sync_queue!(heap, times, 0.0, -1.0)
    @test (@allocated OS._sync_queue!(heap, times, 0.5, 1.0)) == 0
    @test (@allocated OS._sync_queue!(heap, times, 0.0, -1.0)) == 0
    @test isempty(heap)

    # Behind and ahead of `t` are the two sides of the same raw times.
    OS._sync_queue!(heap, times, 0.15, 1.0)
    @test length(heap) == 2 && first(heap) == 0.2
    OS._sync_queue!(heap, times, 0.15, -1.0)
    @test length(heap) == 1 && first(heap) == -0.1
end

mutable struct CountingHeap{H}
    heap::H
    pushes::Int
end
Base.isempty(h::CountingHeap) = isempty(h.heap)
Base.first(h::CountingHeap) = first(h.heap)
Base.length(h::CountingHeap) = length(h.heap)
function Base.push!(h::CountingHeap, x)
    h.pushes += 1
    push!(h.heap, x)
    return h
end

@testset "time queue rollback replay" begin
    OS = OrdinaryDiffEqOperatorSplitting
    BH = OS.BinaryHeaps

    for n in (16, 1024)
        times = collect(range(0.0, 1.0; length = n + 1))[2:end]

        # Forward rewind across one consumed stop inserts only that stop.
        fwd = CountingHeap(BH.BinaryHeap{Float64, BH.FasterForward}(times[2:end]), 0)
        OS._replay_queue!(fwd, times, times[1], 0.0, 1.0)
        @test fwd.pushes == 1
        @test length(fwd) == n && first(fwd) == times[1]

        # Backward rewind across one consumed stop inserts only that stop.
        bwd = CountingHeap(
            BH.BinaryHeap{Float64, BH.FasterForward}(-reverse(times[1:(end - 2)])), 0
        )
        OS._replay_queue!(bwd, times, times[end - 1], 1.0, -1.0)
        @test bwd.pushes == 1
        @test length(bwd) == n - 1 && first(bwd) == -times[end - 1]
    end

    # A child-only pending stop stays queued, and an unconsumed boundary stop is not duplicated.
    times = [0.2, 0.4, 0.6]
    heap = CountingHeap(BH.BinaryHeap{Float64, BH.FasterForward}([0.35, 0.4, 0.6]), 0)
    OS._replay_queue!(heap, times, 0.2, 0.0, 1.0)
    @test heap.pushes == 1
    @test length(heap) == 4 && first(heap) == 0.2

    boundary = CountingHeap(BH.BinaryHeap{Float64, BH.FasterForward}([0.2, 0.4, 0.6]), 0)
    OS._replay_queue!(boundary, times, 0.2, 0.0, 1.0)
    @test boundary.pushes == 0
    @test length(boundary) == 3 && first(boundary) == 0.2

    # Rolling back to the current time does nothing and allocates nothing.
    noop = BH.BinaryHeap{Float64, BH.FasterForward}([0.4, 0.6])
    OS._replay_queue!(noop, times, 0.2, 0.2, 1.0)
    @test (@allocated OS._replay_queue!(noop, times, 0.2, 0.2, 1.0)) == 0
end
