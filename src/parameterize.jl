"""
$(TYPEDSIGNATURES)

Return a copy of `predictor` in which the weights of every `Affine` and `Scale` layer are
JuMP parameters (`Parameter`) in `model`, initialized with the trained values converted to
`Float64`. Other layers are returned unchanged.

Embed the result with `MathOptAI.add_predictor` and get the parameters with
[`weight_parameters`](@ref).
"""
parameterize(::JuMP.AbstractModel, predictor::MathOptAI.AbstractPredictor) = predictor

function parameterize(model::JuMP.AbstractModel, predictor::MathOptAI.Affine)
    A = _parameters(model, predictor.A)
    b = _parameters(model, predictor.b)
    return MathOptAI.Affine(A, b)
end

function parameterize(model::JuMP.AbstractModel, predictor::MathOptAI.Scale)
    scale = _parameters(model, predictor.scale)
    bias = _parameters(model, predictor.bias)
    return MathOptAI.Scale(scale, bias)
end

function parameterize(model::JuMP.AbstractModel, predictor::MathOptAI.Pipeline)
    return MathOptAI.Pipeline(
        MathOptAI.AbstractPredictor[parameterize(model, l) for l in predictor.layers],
    )
end

function parameterize(model::JuMP.AbstractModel, predictor::MathOptAI.ReducedSpace)
    return MathOptAI.ReducedSpace(parameterize(model, predictor.predictor))
end

function _parameters(model::JuMP.AbstractModel, values::AbstractArray)
    return map(v -> JuMP.@variable(model, set = JuMP.Parameter(Float64(v))), values)
end

"""
$(TYPEDSIGNATURES)

Return the parameter arrays of a predictor built by [`parameterize`](@ref) as a flat list in
pipeline order: `A` and `b` for each `Affine` layer, `scale` and `bias` for each `Scale`
layer.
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

function _weight_parameters!(out, p::MathOptAI.Pipeline)
    foreach(l -> _weight_parameters!(out, l), p.layers)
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

_build_predictor(p::MathOptAI.AbstractPredictor; kwargs...) = p
_build_predictor(p; kwargs...) = MathOptAI.build_predictor(p; kwargs...)
