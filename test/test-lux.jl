using JuMP, Lux, MathOptAI, MathOptAIDiffOpt, Optimisers, Random, Test

chain = Lux.Chain(
    Lux.Dense(2 => 3, Lux.tanh),
    Lux.WrappedFunction(Lux.softmax),
    Lux.Scale(3),
    Lux.Dense(3 => 1),
)
ps, st = Lux.setup(Random.Xoshiro(1), chain)

@testset "weight_arrays pairs with weight_parameters" begin
    arrays = weight_arrays(chain, ps)
    @test length(arrays) == 6
    model = Model()
    @variable(model, x[1:2])
    _, params = add_trainable_predictor(model, (chain, ps, st), x)
    @test size.(params) == size.(arrays)
    @test all(parameter_value.(p) == Float64.(a) for (p, a) in zip(params, arrays))
end

@testset "restructure_gradient round trip" begin
    arrays = weight_arrays(chain, ps)
    grads = restructure_gradient(chain, ps, [Float64.(a) for a in arrays])
    @test keys(grads) == keys(ps)
    @test grads == ps
    @test grads.layer_1.weight isa typeof(ps.layer_1.weight)
    @test grads.layer_2 == NamedTuple()
    state = Optimisers.setup(Optimisers.Adam(0.01f0), ps)
    _, ps2 = Optimisers.update(state, ps, grads)
    @test ps2.layer_1.weight != ps.layer_1.weight
    @test_throws DimensionMismatch restructure_gradient(chain, ps, arrays[1:4])
end

@testset "clear error for unsupported layers with parameters" begin
    bad = Lux.Chain(Lux.Dense(2 => 2), Lux.LayerNorm((2,)))
    bad_ps, _ = Lux.setup(Random.Xoshiro(1), bad)
    @test_throws ArgumentError weight_arrays(bad, bad_ps)
end

@testset "restructure_gradient keeps layer names" begin
    named = Lux.Chain(; enc = Lux.Dense(2 => 3, Lux.tanh), dec = Lux.Dense(3 => 1))
    named_ps, _ = Lux.setup(Random.Xoshiro(1), named)
    grads = restructure_gradient(named, named_ps, weight_arrays(named, named_ps))
    @test keys(grads) == (:enc, :dec)
    @test grads == named_ps
end
