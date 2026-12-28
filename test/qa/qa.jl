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
