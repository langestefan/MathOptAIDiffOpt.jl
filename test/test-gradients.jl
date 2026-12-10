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
    loss_at(arrays) = loss(solve_decisions!(model, params, arrays, z))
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
    @test solve_decisions!(model, params, W, z) === nothing
end

@testset "sync! checks shapes" begin
    model, z, params = build()
    @test_throws DimensionMismatch sync!(params, W[1:3])
    @test_throws DimensionMismatch sync!(params, [W[2], W[1], W[3], W[4]])
end

@testset "quadratic_diff_model" begin
    # z* = 0.8 - A / 2 for the objective (z - 0.8)² + A z + b, so dz*/dA = -1/2
    model = DiffOpt.quadratic_diff_model(Ipopt.Optimizer)
    set_silent(model)
    @variable(model, -2 <= z <= 2)
    predictor = MathOptAI.Affine([0.3;;], [0.1])
    y, params = add_trainable_predictor(model, predictor, [z]; reduced_space = true)
    @objective(model, Min, (z - 0.8)^2 + y[1])
    zstar, grads = solve_and_gradient(dloss, model, params, [[0.3;;], [0.1]], [z])
    @test zstar[1] ≈ 0.65 atol = 1.0e-6
    @test grads[1][1] ≈ 2 * (0.65 - TARGET[1]) * -0.5 atol = 1.0e-6
    @test grads[2][1] ≈ 0.0 atol = 1.0e-6
end

@testset "Conv2d weights" begin
    # z is the corner pixel of a 3×3 image. The kernel is flipped (a true convolution), so
    # only weight[2, 2] multiplies z and z* = 0.8 - weight[2, 2] / 2
    weight = reshape([0.2, -0.1, 0.3, 0.4], 2, 2, 1, 1)
    arrays = [weight, [0.1]]
    image = [0.5, -0.4, 0.2, 0.1, 0.3, -0.2, 0.6, 0.0, 0.4]
    model = DiffOpt.nonlinear_diff_model(Ipopt.Optimizer)
    set_silent(model)
    set_attribute(model, "tol", 1.0e-10)
    @variable(model, -2 <= z <= 2)
    conv = MathOptAI.Conv2d(weight, [0.1]; input_size = (3, 3, 1))
    y, params = add_trainable_predictor(model, conv, [z; image[2:end]])
    @test size.(params) == size.(arrays)
    @objective(model, Min, (z - 0.8)^2 + sum(y))
    zstar, grads = solve_and_gradient(dloss, model, params, arrays, [z])
    @test zstar[1] ≈ 0.8 - weight[2, 2] / 2 atol = 1.0e-6
    h = 1.0e-5
    for k in eachindex(arrays), I in eachindex(arrays[k])
        plus, minus = deepcopy(arrays), deepcopy(arrays)
        plus[k][I] += h
        minus[k][I] -= h
        fd = (
            loss(solve_decisions!(model, params, plus, [z])) -
                loss(solve_decisions!(model, params, minus, [z]))
        ) / 2h
        @test grads[k][I] ≈ fd atol = 1.0e-6
    end
end
