using MathOptAIDiffOpt
using Test

using Aqua: Aqua

@testset "Aqua tests" begin
    @info "...with Aqua.jl"
    Aqua.test_all(MathOptAIDiffOpt)
end

if v"1.12" <= VERSION < v"1.14" # JET compatibility
    using JET: JET
    @testset "JET tests" begin
        @info "...with JET.jl"
        JET.test_package(MathOptAIDiffOpt; target_modules = (MathOptAIDiffOpt,))
    end
end
