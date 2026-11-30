# GPU simulation for run_bigN.py:  x(t+1) = tanh(g W0 x(t) + sigma * noise)
#
#   julia --project=. sim_gpu.jl W0.f32 N g T_warm T_rec sigma x0_scale seed out.f32
#   julia --project=. sim_gpu.jl W0.f32 N g --check          # prints (g W0 v)[1:3], v_i = sin(i)
#
# W0.f32 is numpy's row-major float32 dump of W0 (N x N). Read column-major it is W0', so the step
# uses transpose(W0'). out.f32 receives the PRE-activation h(t) = g W0 x(t) + sigma*noise for the
# T_rec recorded steps, column-major N x T_rec (numpy: fromfile(...).reshape(T_rec, N)). Python
# takes x = tanh(h) in float64: storing x itself in float32 would round near-saturated units to
# exactly +-1 and erase their (tiny but real) variance.
using CUDA, LinearAlgebra, Random

function main()
    Wfile, N, g = ARGS[1], parse(Int, ARGS[2]), parse(Float32, ARGS[3])
    Wt = Array{Float32}(undef, N, N)
    read!(Wfile, Wt)
    dW = CuArray(Wt)
    Wt = nothing; GC.gc()
    dW .*= g

    if ARGS[4] == "--check"
        v = CuArray(Float32.(sin.(1:N)))
        println("CHECK ", join(Array(transpose(dW) * v)[1:3], " "))
        return
    end

    Twarm, Trec = parse(Int, ARGS[4]), parse(Int, ARGS[5])
    sigma, x0s = parse(Float32, ARGS[6]), parse(Float32, ARGS[7])
    seed, outfile = parse(Int, ARGS[8]), ARGS[9]

    rng = CUDA.RNG(seed)                 # seeded, so a run is reproducible
    x = x0s .* randn(rng, Float32, N)
    h = CUDA.zeros(Float32, N)
    xi = similar(h)
    chunk = 500
    buf = CUDA.zeros(Float32, N, chunk)
    H = Array{Float32}(undef, N, Trec)
    t0 = time()
    for t in 1:(Twarm + Trec)
        mul!(h, transpose(dW), x)
        randn!(rng, xi)
        h .+= sigma .* xi
        x .= tanh.(h)
        if t > Twarm
            j = (t - Twarm - 1) % chunk + 1
            view(buf, :, j) .= h
            if j == chunk || t == Twarm + Trec
                s = t - Twarm - j + 1
                H[:, s:s+j-1] = Array(view(buf, :, 1:j))
            end
        end
    end
    CUDA.synchronize()
    write(outfile, H)
    println("SIM_DONE N=$N steps=$(Twarm + Trec) secs=$(round(time() - t0, digits=1))")
end

main()
