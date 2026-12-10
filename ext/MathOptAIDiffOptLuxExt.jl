module MathOptAIDiffOptLuxExt

import Lux
import MathOptAIDiffOpt

# Lux layers whose parameters MathOptAI turns into an `Affine` or `Scale` layer
const WeightLayer = Union{Lux.Dense, Lux.Scale}

_has_weights(::WeightLayer, ::Any) = true
function _has_weights(layer, ps)
    isempty(ps) && return false
    msg = "unsupported Lux layer with parameters: $(typeof(layer)). " *
        "Only `Dense` and `Scale` layers may hold parameters."
    throw(ArgumentError(msg))
end

function MathOptAIDiffOpt.weight_arrays(chain::Lux.Chain, ps::NamedTuple)
    arrays = AbstractArray[]
    for (layer, p) in zip(chain.layers, ps)
        if _has_weights(layer, p)
            push!(arrays, p.weight, vec(p.bias))
        end
    end
    return arrays
end

function MathOptAIDiffOpt.restructure_gradient(
        chain::Lux.Chain,
        ps::NamedTuple,
        grads::AbstractVector,
    )
    n = count(((layer, p),) -> _has_weights(layer, p), zip(chain.layers, ps))
    if length(grads) != 2n
        throw(
            DimensionMismatch(
                "expected $(2n) gradient arrays for this chain, got $(length(grads))",
            ),
        )
    end
    layers = Any[]
    i = 1
    for (layer, p) in zip(chain.layers, ps)
        if _has_weights(layer, p)
            push!(layers, (weight = _like(p.weight, grads[i]), bias = _like(p.bias, grads[i + 1])))
            i += 2
        else
            push!(layers, NamedTuple())
        end
    end
    return NamedTuple{keys(ps)}(Tuple(layers))
end

function _like(target::AbstractArray, x::AbstractArray)
    if length(target) != length(x)
        throw(DimensionMismatch("gradient of size $(size(x)), expected $(size(target))"))
    end
    return convert(typeof(target), reshape(x, size(target)))
end

end
