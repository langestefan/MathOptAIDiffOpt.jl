"""
$(TYPEDSIGNATURES)

Set the parameters in `params` to the values in `arrays`, a flat list with the same order
and shapes (see [`weight_parameters`](@ref)). Values are converted to `Float64`.
"""
function sync!(params::AbstractVector, arrays::AbstractVector)
    if length(params) != length(arrays)
        throw(
            DimensionMismatch(
                "expected $(length(params)) weight arrays, got $(length(arrays))",
            ),
        )
    end
    for (i, (p, a)) in enumerate(zip(params, arrays))
        if size(p) != size(a)
            throw(
                DimensionMismatch(
                    "weight array $i has size $(size(a)), expected $(size(p))",
                ),
            )
        end
        JuMP.set_parameter_value.(p, Float64.(a))
    end
    return params
end

"""
$(TYPEDSIGNATURES)

Return the reverse-mode sensitivities of `model` with respect to `params`, after
`DiffOpt.reverse_differentiate!`, as a flat list with the same order and shapes as `params`.
"""
function weight_gradient(model::JuMP.Model, params::AbstractVector)
    return [DiffOpt.get_reverse_parameter.(model, p) for p in params]
end

"""
$(TYPEDSIGNATURES)

Set the weights to `arrays`, solve `model`, and differentiate a loss on the optimal
`decisions` with respect to the weights.

`dloss(z)` must return the gradient of the loss with respect to the decisions at their
optimal values `z`. Return `(z, grads)` with `grads` shaped like `params`, or `nothing` if
the solve did not find a feasible solution.

`model` must be a DiffOpt model, for example `DiffOpt.nonlinear_diff_model(Ipopt.Optimizer)`.

```julia
z, grads = solve_and_gradient(model, params, arrays, decisions) do z
    return 2 .* (z .- target) # gradient of sum((z .- target) .^ 2)
end
```
"""
function solve_and_gradient(
        dloss,
        model::JuMP.Model,
        params::AbstractVector,
        arrays::AbstractVector,
        decisions::AbstractVector{JuMP.VariableRef},
    )
    sync!(params, arrays)
    JuMP.optimize!(model)
    if !JuMP.is_solved_and_feasible(model)
        return nothing
    end
    z = JuMP.value.(decisions)
    DiffOpt.empty_input_sensitivities!(model)
    DiffOpt.set_reverse_variable.(model, decisions, dloss(z))
    DiffOpt.reverse_differentiate!(model)
    return z, weight_gradient(model, params)
end
