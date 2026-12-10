using DiffOpt, Ipopt, JuMP, Lux, MathOptAI, MathOptAIDiffOpt, Optimisers, Random, Test

# Learn f_W so that z*(ξ) = argmin over -2 ≤ z ≤ 2 of (z - ξ)² + f_W(z) equals 0.5ξ
chain = Lux.Chain(Lux.Dense(1 => 8, Lux.tanh), Lux.Dense(8 => 1))
ps, st = Lux.setup(Random.Xoshiro(0), chain)

model = DiffOpt.nonlinear_diff_model(Ipopt.Optimizer)
set_silent(model)
@variable(model, -2 <= z <= 2)
@variable(model, ξ in Parameter(0.0))
y, params = add_trainable_predictor(model, (chain, ps, st), [z])
@objective(model, Min, (z - ξ)^2 + y[1])

samples = range(-1.5, 1.5; length = 8)

function sample_gradient(ps, ξv)
    set_parameter_value(ξ, ξv)
    return solve_and_gradient(model, params, weight_arrays(chain, ps), [z]) do zs
        return 2 .* (zs .- 0.5ξv)
    end
end

function mean_loss(ps)
    losses = map(samples) do ξv
        set_parameter_value(ξ, ξv)
        zs = solve_decisions!(model, params, weight_arrays(chain, ps), [z])
        return (zs[1] - 0.5ξv)^2
    end
    return sum(losses) / length(losses)
end

@testset "loss falls during training" begin
    trained = deepcopy(ps)
    initial = mean_loss(trained)
    opt = Optimisers.setup(Optimisers.Adam(0.05f0), trained)
    for _ in 1:30, ξv in samples
        out = sample_gradient(trained, ξv)
        out === nothing && continue
        grads = restructure_gradient(chain, trained, out[2])
        opt, trained = Optimisers.update!(opt, trained, grads)
    end
    final = mean_loss(trained)
    @info "toy training" initial final
    @test final < 0.5 * initial
end
