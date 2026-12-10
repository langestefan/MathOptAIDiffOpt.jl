using DiffOpt, Ipopt, JuMP, MathOptAI, MathOptAIDiffOpt, Test

# z*(W) = argmin over lo ≤ z ≤ hi of (z - ξ)² + f_W(z), with a small tanh network f_W
const W = [
    [0.3; -0.2; 0.4;;],
    [0.1, -0.1, 0.2],
    [0.5 -0.3 0.2],
    [0.05],
]
const TARGET = [0.3]

function build(; lo = -2.0, hi = 2.0, ξ = 0.8)
    model = DiffOpt.nonlinear_diff_model(Ipopt.Optimizer)
    set_silent(model)
    set_attribute(model, "tol", 1.0e-10)
    @variable(model, lo <= z <= hi)
    predictor = MathOptAI.Pipeline(
        MathOptAI.Affine(W[1], W[2]),
        MathOptAI.Tanh(),
        MathOptAI.Affine(W[3], W[4]),
    )
    y, params = add_trainable_predictor(model, predictor, [z])
    @objective(model, Min, (z - ξ)^2 + y[1])
    return model, [z], params
end

loss(z) = sum(abs2, z .- TARGET)
dloss(z) = 2 .* (z .- TARGET)

function finite_difference(model, z, params; h = 1.0e-5)
    function loss_at(arrays)
        sync!(params, arrays)
        optimize!(model)
        return loss(value.(z))
    end
    return map(eachindex(W)) do k
        map(CartesianIndices(W[k])) do I
            plus, minus = deepcopy(W), deepcopy(W)
            plus[k][I] += h
            minus[k][I] -= h
            return (loss_at(plus) - loss_at(minus)) / 2h
        end
    end
end

@testset "matches finite differences (inactive bound)" begin
    model, z, params = build()
    zstar, grads = solve_and_gradient(dloss, model, params, W, z)
    @test -2 < zstar[1] < 2
    @test size.(grads) == size.(W)
    fd = finite_difference(model, z, params)
    for (g, f) in zip(grads, fd)
        @test g ≈ f rtol = 1.0e-4 atol = 1.0e-8
    end
    @test any(g -> any(!iszero, g), grads)
end

@testset "zero gradient at an active bound" begin
    model, z, params = build(; lo = -0.2, hi = 0.2, ξ = 1.5)
    zstar, grads = solve_and_gradient(dloss, model, params, W, z)
    @test zstar[1] ≈ 0.2 atol = 1.0e-6
    fd = finite_difference(model, z, params)
    for (g, f) in zip(grads, fd)
        @test g ≈ f atol = 1.0e-6
        @test all(x -> abs(x) < 1.0e-6, g)
    end
end

@testset "failed solve returns nothing" begin
    model, z, params = build()
    @constraint(model, z[1] >= 3)
    @test solve_and_gradient(dloss, model, params, W, z) === nothing
end

@testset "sync! checks shapes" begin
    model, z, params = build()
    @test_throws DimensionMismatch sync!(params, W[1:3])
    @test_throws DimensionMismatch sync!(params, [W[2], W[1], W[3], W[4]])
end
