"""
    ArticleRetrieval2.jl

This script retrieves the results of artical 2: "Slow transition to low-dimensional chaos
in heavy tailed RNNs".
"""

## Summary
push!(LOAD_PATH, joinpath(dirname(@__FILE__), "src"))
using HeavyRNN
using Random
using Statistics
using Plots

## Critical gain predictions (fig. 1A)

alphas = [1.0, 1.5, 2.0]
Ns = round.(Int, 10 .^ range(1, 4, length=20))
num_realizations = 100

results = Dict{Float64, Vector{Float64}}()

for a in alphas
    g_crits = [predict_critical_gain(N, a; n_samples=num_realizations) for N in Ns]
    results[a] = g_crits
end

# Plotting
p = plot(Ns, results[1.0], 
         label="α=1.0", 
         xscale=:log10, 
         yscale=:log10, 
         xlabel="N", 
         ylabel="g*", 
         marker=:circle, 
         markersize=3)

plot!(p, Ns, results[1.5], label="α=1.5", marker=:square, markersize=3)
plot!(p, Ns, results[2.0], label="α=2.0", linestyle=:dash, marker=:diamond, markersize=3)

hline!(p, [1/sqrt(2)], label="Gaussian limit", linestyle=:dot, color=:black)
title!(p, "Log-Log: Predicted critical gain g* vs N")
savefig(p, "critical_gain_prediction.png")
p

## Critical gain varification (fig. 1B)

N = 3000
T = 100
alpha = 1.0
ϵ = 0.1
gains = range(0.0, 0.5, length=20)

n_realizations = 20

res_annealed = Dict{Float64, Float64}()
res_quenched = Dict{Int, Dict{Float64, Float64}}()

# annealed run
for g in gains
    # create RNN with N, alpha, g
    rnn = RNN(N, g, make_symmetric_stable_sampler(alpha), make_discrete_post_activation(tanh))

    # run simulation for T steps, annealed mode
    reset_state!(rnn, randn(N)) # random initial state
    run_simulation!(rnn, T, Anneale())
    
    # get last state
    final_state = rnn.state

    # compute and save % of nonactive neurons (|state| > ϵ)
    active_fraction = mean(abs.(final_state) .> ϵ)

    res_annealed[g] = active_fraction
end

# quenched run
for i in 1:n_realizations
    
    res_i = Dict{Float64, Float64}()

    for g in gains
        rnn = RNN(N, g, make_symmetric_stable_sampler(alpha), make_discrete_post_activation(tanh))
        reset_state!(rnn, randn(N))
        run_simulation!(rnn, T, Quenched())
        final_state = rnn.state
        active_fraction = mean(abs.(final_state) .> ϵ)

        res_i[g] = active_fraction
    end

    res_quenched[i] = res_i
    
end