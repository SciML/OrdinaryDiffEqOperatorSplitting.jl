"""
    tstops_and_saveat_heaps(t0, tf, tstops, saveat)

Build the `tstops` and `saveat` heaps of a node covering `t0` to `tf`.

Both store **`tdir`-scaled** times, the convention OrdinaryDiffEqCore's
`initialize_tstops` follows, so that "the next one" is always the heap minimum and
"ahead of `t`" is always `key > tdir * t`, whichever way the node integrates. It is
also what lets [`reverse_direction!`](@ref) rebuild the queues for either direction: the
alternative, storing raw times and encoding the direction in the heap's ordering,
puts the direction in the heap's *type*, where it cannot be changed in place.
"""
function tstops_and_saveat_heaps(t0, tf, tstops, saveat)
    FT = typeof(tf)
    tdir = tf > t0 ? one(FT) : -one(FT)

    # ensure that tstops includes tf and only has values ahead of t0
    tstops = [filter(t -> t0 < t < tf || tf < t < t0, tstops)..., tf]
    tstops = BinaryHeaps.BinaryHeap{FT, BinaryHeaps.FasterForward}(tdir .* tstops)

    # Keep `t0 < t <= tf` in tdir-space: `save_start` owns the initial point and
    # `save_end` the final one, so leaving either in the heap would duplicate it.
    saveat = if isnothing(saveat)
        FT[]
    elseif saveat isa Number
        saveat > zero(saveat) || error("saveat value must be positive")
        step = tdir * saveat
        collect((t0 + step):step:tf)
    else
        filter(t -> tdir * t0 < tdir * t <= tdir * tf, collect(FT, saveat))
    end
    saveat = BinaryHeaps.BinaryHeap{FT, BinaryHeaps.FasterForward}(tdir .* saveat)

    return tstops, saveat
end

"""
    need_sync(a, b)

Return whether copying solution information from `b` into `a` is necessary.

# Arguments
- `a`: Destination vector or view.
- `b`: Source vector or view.

# Returns
`false` when both arguments provably share the same backing storage and copying
would be redundant; `true` otherwise (including whenever that cannot be decided
cheaply). `SubArray` arguments are compared by parent identity. Plain
`DenseVector`s -- which includes a GPU array package's own contiguous view, since
those are commonly returned as a *new* dense wrapper over the same buffer rather
than a `SubArray` -- are compared by base pointer and length: equal on both means
the same memory. Extend this function for custom array wrappers whose aliasing
relationship cannot be determined by the built-in methods.
"""
need_sync

# Same dense memory extent ⇒ the copy would be a self-copy. `pointer` on a
# `DenseVector` is a cheap host-side field read (no device sync, even for a GPU
# array), so this stays cheap enough to call on every sync.
_same_memory(a, b) = false
_same_memory(a::DenseVector{T}, b::DenseVector{T}) where {T} =
    pointer(a) == pointer(b) && length(a) == length(b)

need_sync(a::AbstractVector, b::AbstractVector) = !_same_memory(a, b)
need_sync(a::SubArray, b::AbstractVector) = a.parent !== b
need_sync(a::AbstractVector, b::SubArray) = a !== b.parent
need_sync(a::SubArray, b::SubArray) = a.parent !== b.parent

"""
    sync_vectors!(a, b)

Copy solution information from `b` into `a` when [`need_sync`](@ref) determines that
their storage does not alias.

# Arguments
- `a`: Destination vector or view.
- `b`: Source vector or view.

# Returns
`nothing`. If no copy is required, `a` is left unchanged.
"""
function sync_vectors!(a, b)
    if need_sync(a, b) && a !== b
        a .= b
    end
    return nothing
end

"""
    forward_sync_subintegrator!(parent_integrator::AnySplitIntegrator, inner_integrator::DEIntegrator, solution_indices, sync)

Synchronize one child with its parent immediately before advancing that child.

# Arguments
- `parent_integrator`: Splitting node that owns the current full solution.
- `inner_integrator`: Direct leaf child to receive its local state.
- `solution_indices`: Indices selecting the child state in the parent's solution.
- `sync`: Synchronizer object for any parameter or cross-child synchronization.

# Interface requirements
The built-in method copies the parent's selected state into `inner_integrator` and
marks its derivative cache stale. To synchronize parameters or coupled child state,
implement `forward_sync_external!(parent_integrator, inner_integrator, sync)` for the
concrete `sync` type.

# Returns
`nothing`.
"""
function forward_sync_subintegrator!(
        parent::AnySplitIntegrator,
        child::DEIntegrator,
        solution_indices,
        sync
    )
    # Skip if we are calling the same subintegrator twice in a row (as in e.g. palindromic methods)
    if is_next_sync_continuous(parent)
        reset_next_sync_continuous(parent)
        return nothing
    end
    # Hand an adaptive child its step size state for the substep it is about to solve.
    #
    #   * The standing proposal is *capped* at the substep length, never overwritten.
    #     Capping keeps the child from re-entering with a proposal beyond the substep
    #     (the sliver-regrowth problem), while a child whose converged step is a
    #     fraction of the substep keeps it: unconditionally handing the whole substep
    #     forces a guaranteed too-large first attempt -- one rejected step plus one
    #     wasted `W` factorization on *every* substep once the inner step is small.
    #
    #   * The controller memory (`errold`/gain) is reset. The state was just rewritten
    #     from the outside, so the stored error history belongs to a different
    #     trajectory; carrying it makes the child's step sequence -- and through it the
    #     splitting error estimate -- an erratic function of the outer step size.
    #     Resetting it keeps the outer estimate smooth, which is what the outer
    #     controller needs to propose acceptable steps.
    #
    # Only for adaptive children. `set_proposed_dt!` writes `dtcache` as well as
    # `dtpropose`, and `dtcache` is exactly what a *fixed* step child reads to size its
    # step -- overwriting it there discards a per-node `dt` and collapses multi-rate
    # subcycling to one inner step per substep.
    if _child_is_adaptive(child) && isdtchangeable(child)
        if abs(SciMLBase.get_proposed_dt(child)) > abs(parent.dt)
            set_proposed_dt!(child, parent.dt)
        end
        _reinit_child_controller!(child)
    end
    forward_sync_internal!(parent.u, child, solution_indices)
    @timeit_debug "external sync" forward_sync_external!(parent, child, sync)
    return nothing
end

# Reset a leaf's step size controller memory at a synchronization point. Guarded by
# `hasfield`: `controller_cache` is an OrdinaryDiffEqCore integrator field, and foreign
# DEIntegrator implementations without one simply keep their controller state.
#
# The stock `reinit_controller!` semantics -- for a PI cache, `errold = qoldinit`
# (1e-4), which throttles the first accepted steps of the substep through the
# `errold^beta2` term -- is kept *deliberately*. It replays the start-of-integration
# ramp at every synchronization, which on an operator whose converged step spans the
# whole substep multiplies its step count (measured ~4x for Heun's PI default; BS3 and
# Tsit5 defaults are unaffected). That cost is the fee for over-resolving the first
# inner steps of each substep, which keeps the inner-error contamination of the
# splitting error estimate below the outer controller's acceptance band. A "neutral"
# reset (`errold = 1`) was measured to halve the cost but inflate the outer rejection
# rate several-fold and the global error by an order of magnitude at tight tolerances.
function _reinit_child_controller!(child::DEIntegrator)
    hasfield(typeof(child), :controller_cache) || return nothing
    OrdinaryDiffEqCore.reinit_controller!(child, child.controller_cache)
    return nothing
end

# Tell a leaf integrator that its state was changed from the outside so it discards
# FSAL information.
function mark_state_modified!(child::DEIntegrator)
    SciMLBase.derivative_discontinuity!(child, true)
    _suppress_duplicate_fsal_reeval!(child)
    return nothing
end

# OrdinaryDiffEqCore 4.14.1 moved the `on_derivative_discontinuity_at_init!` call in
# `loopheader!` out of its `iter == 0` branch, so a standing `derivative_discontinuity`
# now fires it on every iteration -- on top of the per-step FSAL handling that already
# consumes the flag. That is two derivative evaluations per substep instead of one.
#
# The new call is guarded by `!reeval_fsal`, so flagging the refresh as already
# requested suppresses the duplicate. Only from `iter > 0`: before the first step
# nothing else consumes the flag, and that path is what refreshes the stale derivative
# the parent just invalidated.
function _suppress_duplicate_fsal_reeval!(child)
    if hasfield(typeof(child), :reeval_fsal) && hasfield(typeof(child), :iter) &&
            child.iter > 0
        child.reeval_fsal = true
    end
    return nothing
end

# Shared internal helper: copy the parent u slice → child DEIntegrator u. The child's
# rollback anchor `uprev` is the child's own business: `mark_state_modified!` tells it
# that `u` changed from the outside, and a leaf refreshes `uprev` from `u` in the header
# of its next step anyway (OrdinaryDiffEqCore in `on_derivative_discontinuity_at_init!`
# and `apply_step!`). Copying it here as well would write the same state twice.
function forward_sync_internal!(u_source, child::DEIntegrator, solution_indices)
    @views usrc = u_source[solution_indices]
    @timeit_debug "sync vectors" sync_vectors!(child.u, usrc)
    mark_state_modified!(child)
    return nothing
end


"""
    backward_sync_subintegrator!(parent_integrator::AnySplitIntegrator, inner_integrator::DEIntegrator, solution_indices, sync)

Synchronize one advanced child back into its parent.

# Arguments
- `parent_integrator`: Splitting node that owns the full solution.
- `inner_integrator`: Direct leaf child whose state is copied back.
- `solution_indices`: Indices selecting the child state in the parent's solution.
- `sync`: Synchronizer object for parameter or cross-child synchronization.

# Interface requirements
The built-in method copies the child state into the parent's selected state. To
synchronize parameters or coupled child state, implement
`backward_sync_external!(parent_integrator, inner_integrator, sync)` for the concrete
`sync` type.

# Returns
`nothing`.
"""
function backward_sync_subintegrator!(
        parent::AnySplitIntegrator,
        child::DEIntegrator,
        solution_indices,
        sync
    )
    backward_sync_internal!(parent.u, child, solution_indices)
    @timeit_debug "external sync" backward_sync_external!(parent, child, sync)
    return nothing
end

function backward_sync_internal!(u_dest, child::DEIntegrator, solution_indices)
    @views udst = u_dest[solution_indices]
    @timeit_debug "sync vectors" begin
        sync_vectors!(udst, child.u)
    end
    return nothing
end

# ---------------------------------------------------------------------------
# forward_sync_external! / backward_sync_external!
# These handle parameter synchronisation via the `sync` object.
# ---------------------------------------------------------------------------

"""
    forward_sync_external!(parent_integrator, inner_integrator, sync)

Synchronize external state into a child immediately before that child advances.

# Arguments
- `parent_integrator`: Splitting parent that owns the full state.
- `inner_integrator`: Direct child receiving the synchronized state.
- `sync`: Synchronizer object selected in the [`GenericSplitFunction`](@ref) tree.

# Interface requirements
Implement this method for a concrete `sync` type when parameters or coupled child
state must be refreshed before the child solves. The default
[`NoExternalSynchronization`](@ref) implementation is a no-op.

# Returns
`nothing`.

This is a developer extension API, not a supported end-user API.
"""
function forward_sync_external! end

"""
    backward_sync_external!(parent_integrator, inner_integrator, sync)

Synchronize external state after a child has advanced.

# Arguments
- `parent_integrator`: Splitting parent that owns the full state.
- `inner_integrator`: Direct child whose result may update coupled state.
- `sync`: Synchronizer object selected in the [`GenericSplitFunction`](@ref) tree.

# Interface requirements
Implement this method for a concrete `sync` type when parameters or coupled child
state must be refreshed after the child solves. The default
[`NoExternalSynchronization`](@ref) implementation is a no-op.

# Returns
`nothing`.

This is a developer extension API, not a supported end-user API.
"""
function backward_sync_external! end

# NoExternalSynchronization: no-op for all parent/child combinations
forward_sync_external!(parent::DEIntegrator, child::DEIntegrator, ::NoExternalSynchronization) = nothing
backward_sync_external!(parent::DEIntegrator, child::DEIntegrator, ::NoExternalSynchronization) = nothing
forward_sync_external!(parent::OperatorSplittingIntegrator, child::DEIntegrator, ::NoExternalSynchronization) = nothing
backward_sync_external!(parent::OperatorSplittingIntegrator, child::DEIntegrator, ::NoExternalSynchronization) = nothing

# OperatorSplittingIntegrator parent with DEIntegrator child: parameter sync
function forward_sync_external!(
        parent::OperatorSplittingIntegrator,
        child::DEIntegrator,
        sync
    )
    return synchronize_solution_with_parameters!(parent, child.p, sync)
end
function backward_sync_external!(
        parent::OperatorSplittingIntegrator,
        child::DEIntegrator,
        sync
    )
    return synchronize_solution_with_parameters!(parent, child.p, sync)
end


function synchronize_solution_with_parameters!(
        parent::OperatorSplittingIntegrator, p, sync
    )
    @warn "Outer synchronizer not dispatched for parameter type $(typeof(p)) with synchronizer type $(typeof(sync))." maxlog = 1
    return nothing
end
function synchronize_solution_with_parameters!(
        parent::OperatorSplittingIntegrator, ::NullParameters, sync
    )
    return nothing
end

# Time stuff
function _fix_dt_at_bounds!(integrator::AnySplitIntegrator)
    # dtmin/dtmax are magnitudes; clamp |dt| and restore the direction. dtmin wins
    # over dtmax if the two conflict.
    dtmax = abs(integrator.opts.dtmax)
    dtmin = abs(DiffEqBase.timedepentdtmin(integrator))
    integrator.dt = integrator.tdir * max(min(abs(integrator.dt), dtmax), dtmin)
    return nothing
end

"""
    reverse_direction!(integrator, schedule[, pending])

Flip an already-initialized integrator's direction of integration in place.

Negating `dt` alone does not work: `fix_dt_at_bounds!` re-signs it to `tdir` and would
replace it with `+dtmin` before `perform_step!` saw it.

Rebuild the active heaps from the solve's schedule so an event can be reached again
after changing direction. Return the pending stage targets and save points so the
caller can restore them when it flips back. Those keys belong to the original
direction and may have fallen behind the clock by then.
"""
function reverse_direction!(integrator::DEIntegrator, schedule, pending = nothing)
    opts = integrator.opts
    pending === nothing && _record_leaf_stops!(integrator, schedule)
    saved = if pending === nothing
        _take_stage_targets!(opts.saveat, integrator.tdir)
    else
        pending
    end

    integrator.tdir = -integrator.tdir
    integrator.dt = -integrator.dt
    integrator.dtcache = -integrator.dtcache
    integrator.dtpropose = -integrator.dtpropose
    opts.dtmax = -opts.dtmax

    t, tdir = integrator.t, integrator.tdir
    _restore_leaf_stage_stops!(integrator, t, schedule)
    _stage_time_heap!(opts.saveat, t, tdir, pending === nothing ? () : saved)

    return saved
end

function reverse_direction!(sub::SplitSubIntegrator, schedule, pending = nothing)
    local_stops = _local_tstops(schedule, sub)
    targets = if pending === nothing
        _take_stage_targets!(sub.tstops, sub.tdir, schedule.tstops, local_stops)
    else
        pending[1]
    end
    sub.tdir = -sub.tdir
    sub.dt = -sub.dt
    sub.dtcache = -sub.dtcache

    scheduled = Iterators.flatten((schedule.tstops, local_stops))
    _stage_time_heap!(sub.tstops, sub.t, sub.tdir, scheduled, pending === nothing ? () : targets)

    # `add_tstop!` propagates eagerly to every descendant, so a child left facing the
    # old direction would reject the reversed node's next tstop as behind it.
    children = if pending === nothing
        map(child -> reverse_direction!(child, schedule), sub.child_subintegrators)
    else
        map((child, saved) -> reverse_direction!(child, schedule, saved), sub.child_subintegrators, pending[2])
    end
    return targets, children
end

function _take_stage_targets!(heap, tdir, shared = (), local_stops = ())
    isempty(heap) && return ()
    times = typeof(tdir)[]
    while !isempty(heap)
        t = tdir * pop!(heap)
        t ∉ shared && t ∉ local_stops && push!(times, t)
    end
    return times
end

function _stage_time_heap!(heap, t, tdir, schedule, pending = (); include_current = false)
    empty!(heap)
    threshold = tdir * t
    for time in Iterators.flatten((schedule, pending))
        key = tdir * time
        if key > threshold || (include_current && key == threshold)
            push!(heap, key)
        end
    end
    return heap
end

function _restore_leaf_stage_stops!(leaf, t, schedule)
    tdir = leaf.tdir
    _stage_time_heap!(leaf.opts.tstops, t, tdir, schedule.tstops, _local_tstops(schedule, leaf))
    _stage_time_heap!(leaf.opts.d_discontinuities, t, tdir, schedule.discontinuities; include_current = true)
    return _record_leaf_stop_count!(leaf, schedule)
end

function _reanchor_stage_queues!(leaf::DEIntegrator, t, schedule)
    (schedule.tracks_local_stops && t != leaf.t) || return nothing
    _record_leaf_stops!(leaf, schedule)
    return _restore_leaf_stage_stops!(leaf, t, schedule)
end

function _reanchor_stage_queues!(sub::SplitSubIntegrator, t, schedule)
    (schedule.tracks_local_stops && t != sub.t) || return nothing
    local_stops = _local_tstops(schedule, sub)
    targets = _take_stage_targets!(sub.tstops, sub.tdir, schedule.tstops, local_stops)
    scheduled = Iterators.flatten((schedule.tstops, local_stops))
    _stage_time_heap!(sub.tstops, t, sub.tdir, scheduled, targets)
    return nothing
end

_local_tstops(schedule, child) = get(schedule.local_tstops, child, ())

function _leaf_stage_options(prob, alg, options, schedule)
    schedule.tracks_local_stops || return options
    callbacks = DiffEqBase.CallbackSet(get(options, :callback, nothing))
    function remember_stops(u, t, leaf)
        # Conditions run after the leaf's limiters and before the integrator consumes
        # its stop at t. Returning false leaves the state and saving unchanged.
        endpoint = get(schedule.leaf_stage_endpoints, leaf, nothing)
        _record_pending_leaf_stops!(leaf, schedule, endpoint)
        return false
    end
    recorder = SciMLBase.DiscreteCallback(
        remember_stops, Returns(nothing); initialize = Returns(nothing), save_positions = (false, false)
    )
    saveat = get(options, :saveat, ())
    dense = get(options, :dense) do
        get(options, :save_everystep, false) && isempty(saveat) &&
            !OrdinaryDiffEqCore.default_linear_interpolation(prob, alg)
    end
    calck = get(options, :calck, !isempty(callbacks) || dense || !isempty(saveat))
    return merge(options, (; callback = DiffEqBase.CallbackSet(callbacks, recorder), calck))
end

_may_reverse_stages(::SciMLBase.AbstractODEAlgorithm) = false
_may_reverse_stages(::AbstractOperatorSplittingAlgorithm) = true
function _may_reverse_stages(alg::Union{LieTrotterGodunov, StrangMarchuk, PalindromicPairLieTrotterGodunov})
    return any(_may_reverse_stages, alg.inner_algs)
end

function _record_local_tstop!(schedule::StageSchedule{T}, child, t) where {T}
    times = get!(Set{T}, schedule.local_tstops, child)
    push!(times, t)
    return nothing
end

_record_subtree_stop!(schedule, child::DEIntegrator, t) = _record_local_tstop!(schedule, child, t)

function _record_subtree_stop!(schedule, sub::SplitSubIntegrator, t)
    _record_local_tstop!(schedule, sub, t)
    for child in sub.child_subintegrators
        _record_subtree_stop!(schedule, child, t)
    end
    return nothing
end

_record_leaf_stops!(::SplitSubIntegrator, schedule) = nothing

function _record_leaf_stop_count!(leaf, schedule)
    schedule.tracks_local_stops || return nothing
    schedule.leaf_stop_counts[leaf] = length(leaf.opts.tstops)
    return nothing
end

function _record_leaf_stops!(leaf::DEIntegrator, schedule)
    heap = leaf.opts.tstops
    length(heap) > schedule.leaf_stop_counts[leaf] || return nothing
    _record_pending_leaf_stops!(leaf, schedule)
    return _record_leaf_stop_count!(leaf, schedule)
end

function _record_pending_leaf_stops!(leaf, schedule, endpoint = nothing)
    # A limiter or callback can add a stop as the step consumes another one.
    # Inspect the pending entries even if the queue has the same size.
    local_stops = _local_tstops(schedule, leaf)
    for key in DiffEqBase.get_tstops_array(leaf)
        t = leaf.tdir * key
        if t == endpoint
            endpoint = nothing
        elseif t ∉ schedule.tstops && t ∉ local_stops
            _record_local_tstop!(schedule, leaf, t)
        end
    end
    return nothing
end

_restore_current_discontinuity!(::SplitSubIntegrator, schedule) = nothing

function _restore_current_discontinuity!(leaf::DEIntegrator, schedule)
    leaf.t in schedule.discontinuities || return nothing
    # A splitting node can snap a leaf back onto a discontinuity after the leaf
    # has already consumed the event and advanced one ulp past it.
    key = leaf.tdir * leaf.t
    heap = leaf.opts.d_discontinuities
    while !isempty(heap) && first(heap) < key
        pop!(heap)
    end
    (isempty(heap) || first(heap) != key) && push!(heap, key)
    return nothing
end

# Check time-step information consistency
validate_time_point(integrator::AnySplitIntegrator) = validate_time_point(integrator, integrator.child_subintegrators)
function validate_time_point(parent, child::SplitSubIntegrator)
    @assert parent.t == child.t "(parent.t=$(parent.t) != child.t=$(child.t))"
    return validate_time_point(child, child.child_subintegrators)
end

@unroll function validate_time_point(parent, children::Tuple)
    @unroll for child in children
        validate_time_point(parent, child)
    end
end

function validate_time_point(parent, child::DEIntegrator)
    return @assert child.t == parent.t "(parent.t=$(parent.t) != child.t=$(child.t))"
end

# ---------------------------------------------------------------------------
# child_failed: check whether a child failed
#
# Leaves are checked through `SciMLBase.check_error`, not their stored retcode:
# fixed-step leaf integrators complete `step!` with NaN state without flagging it
# themselves, and the failure has to be caught *before* the surrounding step is
# accepted so that the escalation protocol can retry from a clean `uprev`.
# ---------------------------------------------------------------------------
child_failed(child::DEIntegrator) =
    SciMLBase.check_error(child) ∉ (ReturnCode.Default, ReturnCode.Success)

child_failed(child::SplitSubIntegrator) =
    child.status.retcode ∉ (ReturnCode.Default, ReturnCode.Success)
