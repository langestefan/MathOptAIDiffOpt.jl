"""
    MathOptAIDiffOpt

Glue between MathOptAI.jl and DiffOpt.jl: train a neural network that is embedded in a JuMP
model end to end, with gradients of a loss on the optimal decisions taken by DiffOpt's
reverse mode.

The core works on MathOptAI predictors and on a flat list of weight arrays in pipeline
order (`[A₁, b₁, A₂, b₂, ...]` for `Affine` layers, `[scale, bias]` for `Scale` layers,
`[weight, bias]` for `Conv2d` layers).
Package extensions translate between this list and a machine learning framework.
"""
module MathOptAIDiffOpt

using DocStringExtensions: TYPEDSIGNATURES
import DiffOpt
import JuMP
import MathOptAI

export parameterize,
    weight_parameters,
    add_trainable_predictor,
    sync!,
    weight_gradient,
    solve_decisions!,
    solve_and_gradient,
    weight_arrays,
    restructure_gradient

include("parameterize.jl")
include("gradients.jl")

"""
    weight_arrays(framework_model, ps)

Return the weights held in `ps` as a flat list of arrays, in the order of
[`weight_parameters`](@ref).

Methods are defined by package extensions, for example `weight_arrays(chain::Lux.Chain, ps)`
once Lux is loaded.
"""
function weight_arrays end

"""
    restructure_gradient(framework_model, ps, grads)

Convert the flat gradient list `grads` from [`solve_and_gradient`](@ref) into the gradient
structure that the framework's optimizer expects for `ps`.

Methods are defined by package extensions, for example
`restructure_gradient(chain::Lux.Chain, ps, grads)` once Lux is loaded.
"""
function restructure_gradient end

end
