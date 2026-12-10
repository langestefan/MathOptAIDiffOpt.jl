using DiffOpt, Ipopt, JuMP, MathOptAI, MathOptAIDiffOpt, Test

A1 = Float32[1 -2; 0.5 1; -1 0.3]
b1 = Float32[0.1, -0.2, 0.3]
s = Float32[2, -1, 0.5]
sb = Float32[0, 1, -1]
A2 = Float32[1 1 -1]
b2 = Float32[0.5]
activation = MathOptAI.Tanh()
predictor = MathOptAI.Pipeline(
    MathOptAI.Affine(A1, b1),
    activation,
    MathOptAI.Scale(s, sb),
    MathOptAI.Affine(A2, b2),
)
x0 = [0.3, -0.7]
expected = A2 * (s .* tanh.(A1 * x0 .+ b1) .+ sb) .+ b2

function solve_embedded(; reduced_space)
    model = DiffOpt.nonlinear_diff_model(Ipopt.Optimizer)
    set_silent(model)
    @variable(model, x[i in 1:2] == x0[i])
    y, params = add_trainable_predictor(model, predictor, x; reduced_space)
    @objective(model, Min, sum(y))
    optimize!(model)
    return model, y, params
end

@testset "parameters replace the weights" begin
    model = Model()
    p = parameterize(model, predictor)
    params = weight_parameters(p)
    @test length(params) == 6
    @test all(all(is_parameter, w) for w in params)
    @test all(
        parameter_value.(w) == Float64.(a) for
            (w, a) in zip(params, (A1, b1, s, sb, A2, b2))
    )
    @test p.layers[2] === activation
    @test parameterize(model, activation) === activation
    @test isempty(weight_parameters(predictor))
end

@testset "solve matches the predictor (reduced_space = $rs)" for rs in (false, true)
    model, y, params = solve_embedded(; reduced_space = rs)
    @test is_solved_and_feasible(model)
    @test value.(y) ≈ expected atol = 1.0e-6
    @test length(params) == 6
end
