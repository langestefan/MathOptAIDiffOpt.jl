# # Input Convex Neural Networks with Lux.jl

# This tutorial replicates MathOptAI's
# [Input Convex Neural Networks with Flux.jl](https://lanl-ansi.github.io/MathOptAI.jl/stable/tutorials/input_convex/)
# tutorial with [Lux.jl](https://github.com/LuxDL/Lux.jl). It then goes one step
# further and trains the network *through* an optimization problem with
# MathOptAIDiffOpt: the network learns from observed optimal decisions instead of
# from function values.
#
# Run it from the repository root with `julia --project=examples examples/input_convex_lux.jl`.
# Figures are written to `examples/output/`.

# ## Required packages

using JuMP
import DiffOpt
import HiGHS
import Ipopt
import Lux
import MathOptAI
import MathOptAIDiffOpt
import Optimisers
import Plots
import Random
import SCS
import Zygote

output_dir = mkpath(joinpath(@__DIR__, "output"))

# ## Building the ICNN

# Consider a neural network with the following structure:

# ```math
# \begin{aligned}
# z_1 & = \sigma_1(D_1 x + b_1) \\
# z_k & = \sigma_k(W_{k-1} z_{k-1} + b_k + D_k x), \ \forall k = 2, \ldots, K
# \end{aligned}
# ```
# If the weights $W$ are non-negative and $\sigma$ is a convex, non-decreasing
# activation function, then the output of the network $z_K$ is convex with
# respect to $x$, and we say that the network is an Input Convex Neural Network
# (ICNN). As in the Flux tutorial, we keep $W$ non-negative by passing the raw
# weights through softplus.

# Lux separates a layer from its parameters, so the layer only stores the
# architecture:

struct InputConvexNN <: Lux.AbstractLuxLayer
    dim_in::Int
    dims::Vector{Int}
    σ::Vector{Function}
end

function InputConvexNN(dim_in::Int, layers::Pair{Int, <:Function}...)
    return InputConvexNN(dim_in, collect(first.(layers)), Function[last(l) for l in layers])
end

function Lux.initialparameters(rng::Random.AbstractRNG, nn::InputConvexNN)
    dims, K = nn.dims, length(nn.dims)
    return (
        D = Tuple(Lux.glorot_uniform(rng, dims[k], nn.dim_in) for k in 1:K),
        W = Tuple(Lux.glorot_uniform(rng, dims[k], dims[k - 1]) for k in 2:K),
        b = Tuple(Lux.glorot_uniform(rng, dims[k]) for k in 1:K),
    )
end

# The softplus that makes $W$ non-negative. The second method lets us use the
# same function on JuMP parameters later in this tutorial.

positive(w::Real) = Lux.softplus(w)
positive(w::JuMP.AbstractJuMPScalar) = log(1 + exp(w))

# The forward pass takes a matrix with one sample per column:

function (nn::InputConvexNN)(x::AbstractMatrix, ps, st)
    z = nn.σ[1].(ps.D[1] * x .+ ps.b[1])
    for k in 2:length(nn.dims)
        z = nn.σ[k].(positive.(ps.W[k - 1]) * z .+ ps.b[k] .+ ps.D[k] * x)
    end
    return z, st
end

# Here's an example:

rng = Random.Xoshiro(1234)
layer = InputConvexNN(8, 2 => Lux.relu, 1 => Lux.relu)
ps, st = Lux.setup(rng, layer)
first(layer(rand(rng, Float32, 8, 1), ps, st))

# ## Building the Predictor

# To embed the network into JuMP, we convert `(layer, ps, st)` into a MathOptAI
# predictor with [`MathOptAI.build_predictor`](https://lanl-ansi.github.io/MathOptAI.jl/stable/api/#build_predictor).
# The activation functions are converted to MathOptAI predictors here as well,
# using the `config` dictionary.

struct InputConvexPredictor{T} <: MathOptAI.AbstractPredictor
    D::Vector{Matrix{T}}
    W::Vector{Matrix{T}}
    b::Vector{Vector{T}}
    σ::Vector{MathOptAI.AbstractPredictor}
end

function MathOptAI.build_predictor(
        (nn, ps, _)::Tuple{InputConvexNN, NamedTuple, NamedTuple};
        config::Dict = Dict{Any, Any}(),
    )
    σ = MathOptAI.AbstractPredictor[MathOptAI.build_predictor(f; config) for f in nn.σ]
    return InputConvexPredictor(collect(ps.D), collect(ps.W), collect(ps.b), σ)
end

# Next, we implement [`MathOptAI.add_predictor`](https://lanl-ansi.github.io/MathOptAI.jl/stable/api/#add_predictor)
# for the predictor:

function MathOptAI.add_predictor(
        model::JuMP.AbstractModel,
        nn::InputConvexPredictor,
        x::Vector,
    )
    formulation = MathOptAI.PipelineFormulation(nn, Any[])
    p = MathOptAI.Affine(nn.D[1], nn.b[1])
    z, inner = MathOptAI.add_predictor(model, p, x)
    push!(formulation.layers, inner)
    z, inner = MathOptAI.add_predictor(model, nn.σ[1], z)
    push!(formulation.layers, inner)
    for k in 2:length(nn.D)
        p = MathOptAI.Affine([positive.(nn.W[k - 1]) nn.D[k]], nn.b[k])
        z, inner = MathOptAI.add_predictor(model, p, [z; x])
        push!(formulation.layers, inner)
        z, inner = MathOptAI.add_predictor(model, nn.σ[k], z)
        push!(formulation.layers, inner)
    end
    return z, formulation
end

# With that, we are now ready to embed these networks into JuMP.

# ## Embed ICNN into JuMP

# Let us build a small ICNN first.

layer = InputConvexNN(2, 3 => Lux.relu, 1 => Lux.relu)
ps, st = Lux.setup(rng, layer)

# We can now embed the network into a JuMP model. We choose to embed the
# `Lux.relu` using `MathOptAI.ReLUSOS1`:

model = Model()
@variable(model, x[1:2])
config = Dict(Lux.relu => MathOptAI.ReLUSOS1)
z, formulation = MathOptAI.add_predictor(model, (layer, ps, st), x; config);

#-

z

#-

formulation

# ## Epigraph formulations

# The nice thing about ICNNs is that we can formulate their epigraph and avoid
# adding binary variables to the model. For that, we can use
# `MathOptAI.ReLUEpigraph`.

# Let's first train a model to predict the relationship $y = x^2$. (Note that
# this is a very basic training loop.)

function fit_square(layer; epochs = 1_000)
    ps, st = Lux.setup(Random.Xoshiro(1234), layer)
    X = reshape(collect(-2.0f0:0.1f0:2.0f0), 1, :)
    optimizer_state = Optimisers.setup(Optimisers.Adam(5.0f-2), ps)
    for _ in 1:epochs
        gradient = only(Zygote.gradient(p -> sum(abs2, first(layer(X, p, st)) .- X .^ 2), ps))
        Optimisers.update!(optimizer_state, ps, gradient)
    end
    return ps, st
end

layer = InputConvexNN(1, 10 => Lux.relu, 1 => Lux.relu)
ps, st = fit_square(layer)

# Now we can embed the trained network into a JuMP model:

model = Model(HiGHS.Optimizer)
set_silent(model)
@variable(model, x[1:1])
config = Dict(Lux.relu => MathOptAI.ReLUEpigraph)
y, _ = MathOptAI.add_predictor(model, (layer, ps, st), x; config)
@objective(model, Min, only(y))
model

# Because we used the `MathOptAI.ReLUEpigraph` predictor, there are no binary or
# integer variables in our model.
#
# Moreover, we can show that the objective value `y` is convex with respect to
# `x`:

function plot_fit(model, x, filename)
    x_value, y_value = -2:0.1:2, Float64[]
    for xi in x_value
        fix(x[1], xi)
        optimize!(model)
        ## To prove we are not solving a MIP, require dual solutions.
        assert_is_solved_and_feasible(model; dual = true)
        push!(y_value, objective_value(model))
    end
    plt = Plots.plot(x_value, y_value; xlabel = "x", ylabel = "y", label = "Trained")
    Plots.plot!(plt, x_value, x_value .^ 2; label = "Target", linestyle = :dash)
    Plots.savefig(plt, joinpath(output_dir, filename))
    return plt
end

plot_fit(model, x, "relu_epigraph.png")

# ## Conic Formulation

# We can also use `MathOptAI.SoftPlusConicEpigraph` in the activation
# functions. The resulting conic formulation can be solved using `SCS` or any
# other conic solver.

layer = InputConvexNN(1, 10 => Lux.softplus, 1 => Lux.softplus)
ps, st = fit_square(layer)

# Next, we embed the neural network using `MathOptAI.SoftPlusConicEpigraph`.

model = Model(SCS.Optimizer)
set_silent(model)
@variable(model, x[1:1])
config = Dict(Lux.softplus => MathOptAI.SoftPlusConicEpigraph)
y, _ = MathOptAI.add_predictor(model, (layer, ps, st), x; config)
@objective(model, Min, only(y))
model

# Let's draw the same plot to see the differences in fit with `softplus`.

plot_fit(model, x, "softplus_conic.png")

# ## Nonlinear Formulation

# We can also use `MathOptAI.SoftPlusEpigraph` in the activation functions. The
# resulting global nonlinear formulation can be solved using `Ipopt` or any
# other nonlinear solver.

model = Model(Ipopt.Optimizer)
set_silent(model)
@variable(model, x[1:1])
config = Dict(Lux.softplus => MathOptAI.SoftPlusEpigraph)
y, _ = MathOptAI.add_predictor(model, (layer, ps, st), x; config)
@objective(model, Min, only(y))
model

# Let's draw the same plot to see the differences in fit with `softplus`.

plot_fit(model, x, "softplus_nonlinear.png")

# ## Training through the optimization problem

# So far we trained the network on function values $y = x^2$, and then
# optimized over its input. Often we cannot observe the function itself, only the
# decisions that minimize it. Suppose a decision maker solves
#
# ```math
# x^\star(\xi) = \arg\min_{x \in [-2, 2]} f(x) - \xi x
# ```
#
# for an unknown convex cost $f$ and a price $\xi$ that we observe. We record
# the pairs $(\xi_i, x^\star_i)$. Here the true cost is $f(x) = x^2$, so
# $x^\star(\xi) = \xi / 2$.

ξ_data = collect(-3.0:0.5:3.0)
x_data = ξ_data ./ 2

# We model $f$ with an ICNN $f_W$ and choose $W$ so that the minimizers of
# $f_W(x) - \xi x$ match the observed decisions:
#
# ```math
# \min_W \sum_i \left(x^\star_W(\xi_i) - x^\star_i\right)^2
# ```
#
# The loss depends on $W$ only through the solution of an optimization problem.
# MathOptAIDiffOpt computes its gradient with DiffOpt: the network weights become
# JuMP parameters, the problem is solved with Ipopt, and reverse-mode
# differentiation of the optimality conditions gives
# $\partial x^\star / \partial W$. Because $f_W$ is convex, the inner problem
# has a global minimum that Ipopt finds reliably, and the epigraph
# formulation stays exact.

# The package handles `Lux.Chain`s of `Dense` and `Scale` layers on its own. For
# our custom network we add four short methods. `parameterize` replaces the
# weights with JuMP parameters, and `weight_parameters` lists them in a fixed
# order. `MathOptAIDiffOpt.parameterize(model, A)` turns one array into
# parameters:

function MathOptAIDiffOpt.parameterize(model::JuMP.AbstractModel, nn::InputConvexPredictor)
    parameters(A) = MathOptAIDiffOpt.parameterize(model, A)
    return InputConvexPredictor(parameters.(nn.D), parameters.(nn.W), parameters.(nn.b), nn.σ)
end

function MathOptAIDiffOpt.weight_parameters(nn::InputConvexPredictor{VariableRef})
    return Array{VariableRef}[nn.D..., nn.W..., nn.b...]
end

# `weight_arrays` and `restructure_gradient` translate between Lux's parameters
# and that flat list:

function MathOptAIDiffOpt.weight_arrays(::InputConvexNN, ps::NamedTuple)
    return AbstractArray[ps.D..., ps.W..., ps.b...]
end

function MathOptAIDiffOpt.restructure_gradient(nn::InputConvexNN, ps::NamedTuple, grads)
    K = length(nn.dims)
    like(target, g) = convert(typeof(target), g)
    return (
        D = Tuple(like.(ps.D, grads[1:K])),
        W = Tuple(like.(ps.W, grads[(K + 1):(2K - 1)])),
        b = Tuple(like.(ps.b, grads[2K:(3K - 1)])),
    )
end

# Now we build the decision problem once. The network is embedded with
# `add_trainable_predictor`, and the price $\xi$ is a JuMP parameter that we
# change for every sample:

layer = InputConvexNN(1, 10 => Lux.softplus, 1 => Lux.softplus)
ps, st = Lux.setup(Random.Xoshiro(1), layer)

model = DiffOpt.nonlinear_diff_model(Ipopt.Optimizer)
set_silent(model)
@variable(model, -2 <= x <= 2)
@variable(model, ξ in Parameter(0.0))
config = Dict(Lux.softplus => MathOptAI.SoftPlusEpigraph)
y, params = MathOptAIDiffOpt.add_trainable_predictor(model, (layer, ps, st), [x]; config)
@objective(model, Min, only(y) - ξ * x)

# For each sample, `solve_and_gradient` copies the current weights into the
# model, solves it, and returns the decision together with the gradient of the
# loss with respect to every weight array. We pass it the derivative of the
# loss with respect to the decision. When we only need the decision,
# `solve_decisions!` skips the differentiation:

function decision_and_gradient(ps, ξi, xi)
    set_parameter_value(ξ, ξi)
    arrays = MathOptAIDiffOpt.weight_arrays(layer, ps)
    return MathOptAIDiffOpt.solve_and_gradient(model, params, arrays, [x]) do x_star
        return 2 .* (x_star .- xi)
    end
end

function decision(ps, ξi)
    set_parameter_value(ξ, ξi)
    arrays = MathOptAIDiffOpt.weight_arrays(layer, ps)
    return only(MathOptAIDiffOpt.solve_decisions!(model, params, arrays, [x]))
end

function decision_loss(ps)
    losses = map((ξi, xi) -> (decision(ps, ξi) - xi)^2, ξ_data, x_data)
    return sum(losses) / length(losses)
end

# The training loop is an ordinary Optimisers.jl loop:

optimizer_state = Optimisers.setup(Optimisers.Adam(5.0f-2), ps)
history = [decision_loss(ps)]
for epoch in 1:100
    for i in Random.shuffle(Random.Xoshiro(epoch), eachindex(ξ_data))
        result = decision_and_gradient(ps, ξ_data[i], x_data[i])
        result === nothing && continue # skip samples where the solve failed
        gradient = MathOptAIDiffOpt.restructure_gradient(layer, ps, result[2])
        Optimisers.update!(optimizer_state, ps, gradient)
    end
    push!(history, decision_loss(ps))
end
println("decision loss: $(first(history)) → $(last(history))")

#-

plt = Plots.plot(
    0:(length(history) - 1), history;
    xlabel = "epoch", ylabel = "mean squared decision error",
    yscale = :log10, label = nothing,
)
Plots.savefig(plt, joinpath(output_dir, "decision_loss.png"))
plt

# The learned decisions follow the true decision rule $x^\star = \xi / 2$:

ξ_grid = -3:0.1:3
x_learned = map(ξi -> decision(ps, ξi), ξ_grid)
plt = Plots.plot(ξ_grid, x_learned; xlabel = "ξ", ylabel = "x*", label = "Learned")
Plots.plot!(plt, ξ_grid, ξ_grid ./ 2; label = "Target", linestyle = :dash)
Plots.scatter!(plt, ξ_data, x_data; label = "Observed")
Plots.savefig(plt, joinpath(output_dir, "decisions.png"))
plt

# Note that the decisions only determine $f$ up to an additive constant, since
# adding a constant to $f$ does not change its minimizers. The network has
# learned the *shape* of the cost, $f_W'(x) \approx 2x$, without ever seeing a
# value of $f$.
