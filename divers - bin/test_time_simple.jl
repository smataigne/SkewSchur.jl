using LinearAlgebra, Plots, BenchmarkTools, LaTeXStrings
include("../src/hamiltoschur.jl")
include("../src/other_schur.jl")

BLAS.set_num_threads(4)
function test()
    n = 10000
    A = randn(n, n)
    B = randn(n, n)
    Ac = randn(ComplexF64, n, n)
    Bc = randn(ComplexF64, n, n)
    t = 0.0
    tc = 0.0
    for _ in 1:5
        t += @elapsed A * B
        tc += @elapsed Ac * Bc
    end
    t = t / 5
    tc = tc / 5
    println("Time for real matrix multiplication: $t seconds")
    println("Time for complex matrix multiplication: $tc seconds")
    println("Speedup for complex matrix multiplication: $(t / tc) times")
end
test()