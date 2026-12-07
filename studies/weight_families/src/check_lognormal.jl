using Pkg; Pkg.activate("."; io=devnull)
using HeavyRNN, Random, Statistics, LinearAlgebra, Printf, NPZ
BLAS.set_num_threads(10)

N = 3025
seed = 20261102

"Moments of the entries of one unit-gain W0."
function entry_stats(W)
    w = vec(W); n = length(w)
    m  = mean(w); s2 = mean(abs2, w)
    k  = mean(x->x^4, w) / s2^2
    (mean=m, rms=sqrt(s2), kurt=k, skew=mean(x->x^3,w)/s2^1.5,
     frac_gt3=count(x->abs(x)>3*sqrt(s2), w)/n,
     maxabs=maximum(abs, w)/sqrt(s2))
end

println("="^78)
println("1. ENTRY DISTRIBUTION -- is the sampler drawing what its docstring claims?")
println("="^78)
@printf("%-26s %10s %8s %10s %9s %9s %9s\n",
        "family","mean/rms","rms","kurtosis","predicted","P(|w|>3s)","max/s")
for (name, fam, p) in [("gauss", "gauss", 0.0),
                       ("lognormal sigma=0.25","lognormal",0.25),
                       ("lognormal sigma=0.5","lognormal",0.5),
                       ("lognormal sigma=1  (USED)","lognormal",1.0),
                       ("lognormal sigma=2","lognormal",2.0),
                       ("levy alpha=2","levy",2.0)]
    rnn = build_family_rnn(fam, N, p, seed)
    st  = entry_stats(rnn.W)
    pred = fam=="lognormal" ? exp(4*p^2) : (fam=="gauss" || p==2.0 ? 3.0 : NaN)
    @printf("%-26s %10.2e %8.4f %10.3f %9.3f %9.5f %9.1f\n",
            name, st.mean/st.rms, st.rms, st.kurt, pred, st.frac_gt3, st.maxabs)
end
println("\nGaussian reference: kurtosis 3, P(|w|>3s) = 0.0027")

println()
println("="^78)
println("2. SPECTRUM -- does a non-Gaussian entry law still give the circular law?")
println("="^78)
@printf("%-26s %8s %10s %10s %10s\n","family","rho","frac<rho/2","frac<rho/sqrt2","|Im|/rho of top")
for (name, fam, p) in [("gauss","gauss",0.0),
                       ("lognormal sigma=0.25","lognormal",0.25),
                       ("lognormal sigma=1  (USED)","lognormal",1.0),
                       ("lognormal sigma=2","lognormal",2.0),
                       ("lognormal sigma=3","lognormal",3.0),
                       ("levy alpha=2","levy",2.0),
                       ("levy alpha=1.5","levy",1.5),
                       ("levy alpha=1","levy",1.0)]
    rnn = build_family_rnn(fam, N, p, seed)
    ev  = eigvals(rnn.W); a = abs.(ev); rho = maximum(a)
    top = ev[argmax(a)]
    @printf("%-26s %8.4f %10.3f %10.3f %10.3f\n",
            name, rho, count(<(rho/2),a)/N, count(<(rho/sqrt(2)),a)/N, abs(imag(top))/rho)
end
println("\nCircular law (uniform on the disc): rho -> 1, frac<rho/2 = 0.25, frac<rho/sqrt2 = 0.50")

println()
println("="^78)
println("3. SIGN INDEPENDENCE and sigma->0 limit")
println("="^78)
for p in (0.25, 1.0, 2.0)
    rnn = build_family_rnn("lognormal", N, p, seed); w = vec(rnn.W)
    sgn = sign.(w); mag = abs.(w)
    @printf("sigma=%.2f  corr(sign,|w|) = %+9.2e   P(+) = %.4f   median|w|/rms = %.4f  (lognormal predicts %.4f)\n",
            p, cor(sgn, mag), count(>(0),sgn)/length(w),
            median(mag)/sqrt(mean(abs2,w)), exp(-p^2))
end
rnn0 = build_family_rnn("lognormal", N, 1e-6, seed)
@printf("sigma->0   : all |w| equal? spread = %.3e  (Rademacher limit, not Gaussian)\n",
        (maximum(abs,rnn0.W)-minimum(abs,rnn0.W))/mean(abs,rnn0.W))

# dump entries + spectra for the figure
d = Dict{String,Any}()
for (k, fam, p) in [("gauss","gauss",0.0), ("ln0p25","lognormal",0.25),
                    ("ln1","lognormal",1.0), ("ln2","lognormal",2.0),
                    ("levy2","levy",2.0), ("levy1p5","levy",1.5), ("levy1","levy",1.0)]
    r = build_family_rnn(fam, N, p, seed)
    w = vec(r.W); w ./= sqrt(mean(abs2, w))
    d["w_"*k] = Float32.(w[1:37:end])              # ~250k entries, enough for a density
    ev = eigvals(r.W); ev ./= maximum(abs, ev)
    d["ev_"*k] = Float32.(hcat(real(ev), imag(ev)))
end
npzwrite(ENV["SCRATCH"]*"/lognorm_check.npz", d)
println("\nwrote entries + spectra for plotting")
