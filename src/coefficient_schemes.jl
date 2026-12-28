"""
    SplittingCoefficients(stages::NTuple{N, T}...)

Coefficients of an `S`-stage splitting scheme over `N` operators, one tuple per stage:
stage `j` advances operator `i` by `stages[j][i] * dt`.

This is the generalization to `N` operators of the two-operator (`AB`) and
three-operator (`ABC`) coefficient tables of
[AuzHofKetKoc:2017:psm](@cite); their tables are the `N = 2` and `N = 3` cases.

Each operator's coefficients must sum to one, the consistency condition, and that is
checked here. The remaining order conditions are not, so a table that constructs
successfully can still fail to attain the order it claims.
"""
struct SplittingCoefficients{S, N, T}
    a::NTuple{S, NTuple{N, T}}

    # Do not simplify this to `NTuple{S, NTuple{N, T}}`: the empty tuple matches it for
    # any element type, leaving parameters unbound for `S == 0` (and `T` unbound for
    # `N == 0`). A leading element plus a counted `Vararg` rules both out.
    function SplittingCoefficients(
            stage1::Tuple{T, Vararg{T, K}},
            rest::Tuple{T, Vararg{T, K}}...
        ) where {T, K}
        a = (stage1, rest...)
        N = K + 1
        S = length(a)
        for i in 1:N
            total = sum(a[j][i] for j in 1:S)
            total ≈ one(T) || throw(
                ArgumentError(
                    lazy"operator $i's coefficients sum to $total rather than 1, so the scheme is not consistent."
                )
            )
        end
        return new{S, N, T}(a)
    end
end

"""
    coefficients(alg)

The [`SplittingCoefficients`](@ref) table of a coefficient-driven splitting algorithm.
"""
function coefficients end

"""
    order(alg)

Order of consistency of a splitting algorithm, counting the splitting error only.
"""
function order end

struct SplittingCoefficientsCache{uType, uprevType, coeffType} <: AbstractOperatorSplittingCache
    u::uType
    uprev::uprevType
    coeffs::coeffType
end

function _perform_step!(
        parent,
        children::Tuple,
        cache::SplittingCoefficientsCache,
        dt
    )
    _table_stages!(parent, children, cache.coeffs.a, dt, 1, 1)
    return
end

@unroll function _table_stages!(parent, children, stages::Tuple, dt, first_index, stride)
    @unroll for stage in stages
        _table_stage!(parent, children, stage, dt, first_index, stride)
        parent.force_stepfail && return
    end
end

@unroll function _table_stage!(parent, children::Tuple, stage, dt, first_index, stride)
    i = first_index
    @unroll for child in children
        coefficient = stage[i]
        if !iszero(coefficient)
            _advance_child!(parent, child, i, oftype(dt, coefficient * dt))
            parent.force_stepfail && return
        end
        i += stride
    end
end

order(::LieTrotterGodunov) = 1
order(::PalindromicPairLieTrotterGodunov) = 2
order(::StrangMarchuk) = 2
coefficients(alg::LieTrotterGodunov) =
    SplittingCoefficients(ntuple(_ -> 1 // 1, length(alg.inner_algs)))

function _require_two_operators(scheme, inner_algs)
    n = length(inner_algs)
    n == 2 || throw(
        ArgumentError(
            lazy"$scheme is a two-operator (AB) table but got $n operators. Group the operators into a nested GenericSplitFunction to use it with more."
        )
    )
    return nothing
end

"""
    Ruth3 <: AbstractOperatorSplittingAlgorithm

Third-order splitting scheme of [Rut:1983:cim](@cite), in three stages.

Its coefficients are exactly rational, and -- as is unavoidable for any real
splitting scheme of order three or above -- some of them are negative, so parts of
the step run backward in time.

As for every splitting scheme here the order statement covers the *splitting* error
only, and presumes the inner solvers resolve their subproblems accurately relative
to it.
"""
struct Ruth3{AlgTupleType <: Tuple} <: AbstractOperatorSplittingAlgorithm
    inner_algs::AlgTupleType

    function Ruth3(inner_algs::Tuple)
        _require_two_operators("Ruth3", inner_algs)
        return new{typeof(inner_algs)}(inner_algs)
    end
end

const RUTH3_COEFFICIENTS = SplittingCoefficients(
    (7 // 24, 2 // 3), (3 // 4, -2 // 3), (-1 // 24, 1 // 1)
)

coefficients(::Ruth3) = RUTH3_COEFFICIENTS
order(::Ruth3) = 3

"""
    Yoshida4 <: AbstractOperatorSplittingAlgorithm

Fourth-order splitting scheme of [Yos:1990:cho](@cite), the "triple jump".

Built by composing three Strang steps of lengths ``w_1 h``, ``w_0 h`` and ``w_1 h``
with ``w_1 = 1/(2 - 2^{1/3})`` and ``w_0 = -2^{1/3} w_1``, then merging the adjacent
flows the composition leaves next to each other. That merging is what makes it eight
flow evaluations rather than nine, and it leaves the last stage's second coefficient
zero.

``w_0`` is negative, so a substantial part of each step runs backward in time -- the
second operator's cumulative time reaches ``1.35\\,h`` before returning through
``-0.35\\,h``.

As for every splitting scheme here the order statement covers the *splitting* error
only, and presumes the inner solvers resolve their subproblems accurately relative
to it.
"""
struct Yoshida4{AlgTupleType <: Tuple} <: AbstractOperatorSplittingAlgorithm
    inner_algs::AlgTupleType

    function Yoshida4(inner_algs::Tuple)
        _require_two_operators("Yoshida4", inner_algs)
        return new{typeof(inner_algs)}(inner_algs)
    end
end

function _yoshida4_coefficients(unit)
    two = unit + unit
    root = cbrt(two)
    w1 = unit / (two - root)
    w0 = -root * w1
    outer = w1 / two
    middle = (w1 + w0) / two
    return SplittingCoefficients((outer, w1), (middle, w0), (middle, w1), (outer, zero(w1)))
end

const YOSHIDA4_COEFFICIENTS = _yoshida4_coefficients(1.0)

coefficients(::Yoshida4) = YOSHIDA4_COEFFICIENTS
order(::Yoshida4) = 4

Base.show(io::IO, alg::Union{Ruth3, Yoshida4}) =
    print(io, nameof(typeof(alg)), " (", join(alg.inner_algs, " -> "), ")")

function init_cache(
        f::GenericSplitFunction, alg::Union{Ruth3, Yoshida4};
        uprev::AbstractArray, u::AbstractVector,
    )
    return SplittingCoefficientsCache(u, uprev, coefficients(alg))
end

function _init_cache(f::GenericSplitFunction, alg::Yoshida4, dt; uprev, u)
    unit = one(dt)
    unit isa Float64 && return init_cache(f, alg; uprev, u)
    return SplittingCoefficientsCache(u, uprev, _yoshida4_coefficients(unit))
end

"""
    AdjointPair(base) <: AbstractOperatorSplittingAlgorithm

Adaptive splitting scheme of order `p+1` built from a `base` scheme of odd order `p`,
following [AuzHofKetKoc:2017:psm](@cite), eq. (3.2).

One step runs `base` and its adjoint ``\\mathcal{S}^*`` from the same initial value.
Their leading error terms are ``C h^{p+1}`` and ``(-1)^p C h^{p+1}``, so for odd `p`
the signs oppose: the average is a solution of order `p+1`, and half the difference is
an asymptotically correct estimate of the base scheme's local error, which drives the
step size controller. A step therefore costs twice the base scheme.

The base scheme must supply a [`SplittingCoefficients`](@ref) table through
`coefficients` and a matching cache through `init_cache` (as [`Ruth3`](@ref) does), and
its order must be **odd**. For even `p` the two leading terms are
*equal* rather than opposite, so averaging cancels nothing and the difference stops
being an error estimate.

``\\mathcal{S}^*(h, u) = \\mathcal{S}^{-1}(-h, u)`` is the base scheme's entire flat
sequence of flows reversed, every coefficient keeping its sign and its operator, so it
reuses the same table and needs no extra coefficients.

[`PalindromicPairLieTrotterGodunov`](@ref) is this construction at `p = 1`.

As everywhere here, the order and the estimate cover the *splitting* error only and
presume the inner solvers resolve their subproblems accurately relative to it.
"""
struct AdjointPair{BaseType, AlgTupleType <: Tuple} <: AbstractOperatorSplittingAlgorithm
    base::BaseType
    inner_algs::AlgTupleType # aliases `base.inner_algs`, so the tree machinery works unchanged

    function AdjointPair(base::AbstractOperatorSplittingAlgorithm)
        p = order(base)
        isodd(p) || throw(
            ArgumentError(
                lazy"AdjointPair needs a base scheme of odd order, got order $p. For even orders a scheme and its adjoint share the same leading error term, so averaging them raises no order and their difference is not an error estimate."
            )
        )
        hasmethod(coefficients, Tuple{typeof(base)}) || throw(
            ArgumentError(
                lazy"AdjointPair reverses the base scheme's coefficient table, but $(typeof(base)) has no `coefficients` method."
            )
        )
        return new{typeof(base), typeof(base.inner_algs)}(base, base.inner_algs)
    end
end

function Base.show(io::IO, alg::AdjointPair)
    print(io, "AdjointPair (")
    Base.show(io, alg.base)
    return print(io, ")")
end

coefficients(alg::AdjointPair) = coefficients(alg.base)
order(alg::AdjointPair) = order(alg.base) + 1

@inline SciMLBase.isadaptive(::AdjointPair) = true
# The estimate measures the *base* scheme's leading error, not the pair's.
alg_adaptive_order(alg::AdjointPair) = order(alg.base)

struct AdjointPairCache{uType, uprevType, uforwardType, coeffType} <: AbstractOperatorSplittingCache
    u::uType
    uprev::uprevType
    uforward::uforwardType # end state of the base sequence; reused as the residual buffer
    coeffs::coeffType
end

function init_cache(
        f::GenericSplitFunction, alg::AdjointPair;
        uprev::AbstractArray, u::AbstractVector,
    )
    return AdjointPairCache(u, uprev, similar(u), coefficients(alg))
end

function _perform_step!(
        parent,
        children::Tuple,
        cache::AdjointPairCache,
        dt
    )
    (; uforward, coeffs) = cache

    _table_stages!(parent, children, coeffs.a, dt, 1, 1)
    parent.force_stepfail && return
    uforward .= parent.u

    # Rewind to the initial state of the step; uprev is untouched while stepping.
    parent.u .= parent.uprev
    rollback_children!(parent)

    _table_stages!(
        parent, reverse(children), reverse(coeffs.a), dt, length(children), -1
    )
    parent.force_stepfail && return

    parent.u .= (parent.u .+ uforward) ./ 2
    if parent.controller_cache !== nothing
        (; abstol, reltol, internalnorm) = parent.opts
        @. uforward = (parent.u - uforward) /
            (abstol + max(abs(parent.u), abs(parent.uprev)) * reltol)
        OrdinaryDiffEqCore.set_EEst!(parent, internalnorm(uforward, parent.t + dt))
    end
    return
end
