"""
    parameterize(model, predictor)

Return a copy of `predictor` in which the weights of every `Affine`, `Scale` and `Conv2d`
layer are JuMP parameters (`Parameter`) in `model`, initialized with the trained values.
Layers without weights are returned unchanged. `Pipeline`, `ReducedSpace` and
`AffineCombination` are searched recursively. Layers whose weights cannot be parameterized
(`LayerNorm`, `GCNConv`, `TAGConv`) throw an `ArgumentError`.

Embed the result with `MathOptAI.add_predictor` and get the parameters with
[`weight_parameters`](@ref).

---

    parameterize(model, values::AbstractArray)

Return an array shaped like `values` of new JuMP parameters in `model`, initialized with
`values`. Use it to implement `parameterize` for a custom predictor.
"""
parameterize(::JuMP.AbstractModel, predictor::MathOptAI.AbstractPredictor) = predictor

function parameterize(model::JuMP.AbstractModel, values::AbstractArray)
    return map(v -> JuMP.@variable(model, set = JuMP.Parameter(v)), values)
end

function parameterize(model::JuMP.AbstractModel, predictor::MathOptAI.Affine)
    return MathOptAI.Affine(parameterize(model, predictor.A), parameterize(model, predictor.b))
end

function parameterize(model::JuMP.AbstractModel, predictor::MathOptAI.Scale)
    scale = parameterize(model, predictor.scale)
    return MathOptAI.Scale(scale, parameterize(model, predictor.bias))
end

function parameterize(model::JuMP.AbstractModel, predictor::MathOptAI.Conv2d)
    return MathOptAI.Conv2d(
        parameterize(model, predictor.weight),
        parameterize(model, predictor.bias);
        predictor.input_size,
        predictor.stride,
        predictor.padding,
    )
end

function parameterize(model::JuMP.AbstractModel, predictor::MathOptAI.Pipeline)
    return MathOptAI.Pipeline(
        MathOptAI.AbstractPredictor[parameterize(model, l) for l in predictor.layers],
    )
end

function parameterize(model::JuMP.AbstractModel, predictor::MathOptAI.ReducedSpace)
    return MathOptAI.ReducedSpace(parameterize(model, predictor.predictor))
end

function parameterize(model::JuMP.AbstractModel, predictor::MathOptAI.AffineCombination)
    return MathOptAI.AffineCombination(
        MathOptAI.AbstractPredictor[parameterize(model, p) for p in predictor.predictors],
        predictor.weights,
        predictor.constant,
    )
end

# Predictors whose weights MathOptAI cannot store as parameters: `LayerNorm` shares the
# weight type with its numeric `eps`, and the graph layers compute their normalized
# adjacency matrix in the weight type
const _Unsupported = Union{MathOptAI.LayerNorm, MathOptAI.GCNConv, MathOptAI.TAGConv}

function parameterize(::JuMP.AbstractModel, predictor::_Unsupported)
    msg = "cannot parameterize the weights of $(nameof(typeof(predictor)))"
    throw(ArgumentError(msg))
end

"""
$(TYPEDSIGNATURES)

Return the parameter arrays of a predictor built by [`parameterize`](@ref) as a flat list in
pipeline order: `A` and `b` for each `Affine` layer, `scale` and `bias` for each `Scale`
layer, `weight` and `bias` for each `Conv2d` layer.
"""
function weight_parameters(predictor::MathOptAI.AbstractPredictor)
    return _weight_parameters!(Array{JuMP.VariableRef}[], predictor)
end

_weight_parameters!(out, ::MathOptAI.AbstractPredictor) = out

function _weight_parameters!(out, p::MathOptAI.Affine{JuMP.VariableRef})
    return push!(out, p.A, p.b)
end

function _weight_parameters!(out, p::MathOptAI.Scale{JuMP.VariableRef})
    return push!(out, p.scale, p.bias)
end

function _weight_parameters!(out, p::MathOptAI.Conv2d{JuMP.VariableRef})
    return push!(out, p.weight, p.bias)
end

function _weight_parameters!(out, p::MathOptAI.Pipeline)
    foreach(l -> _weight_parameters!(out, l), p.layers)
    return out
end

function _weight_parameters!(out, p::MathOptAI.AffineCombination)
    foreach(l -> _weight_parameters!(out, l), p.predictors)
    return out
end

_weight_parameters!(out, p::MathOptAI.ReducedSpace) = _weight_parameters!(out, p.predictor)

"""
$(TYPEDSIGNATURES)

Build a predictor (for example from a Lux `(chain, ps, st)` tuple), [`parameterize`](@ref)
it and embed it in `model` with input `x`. Return the output `y` and the flat parameter list
from [`weight_parameters`](@ref).

`reduced_space` and other keyword arguments are passed on as in `MathOptAI.add_predictor`.
"""
function add_trainable_predictor(
        model::JuMP.AbstractModel,
        predictor,
        x::Vector;
        reduced_space::Bool = false,
        kwargs...,
    )
    p = parameterize(model, _build_predictor(predictor; kwargs...))
    y, _ = MathOptAI.add_predictor(model, p, x; reduced_space)
    return y, weight_parameters(p)
end

function _build_predictor(p::MathOptAI.AbstractPredictor; kwargs...)
    if !isempty(kwargs)
        msg = "keyword arguments $(join(keys(kwargs), ", ")) are only used to build a " *
            "predictor, but the predictor is already a `MathOptAI.AbstractPredictor`"
        throw(ArgumentError(msg))
    end
    return p
end
_build_predictor(p; kwargs...) = MathOptAI.build_predictor(p; kwargs...)
